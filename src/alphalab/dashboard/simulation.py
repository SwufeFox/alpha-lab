"""Run the dashboard's expressions on the local BRAIN-style simulator."""

from __future__ import annotations

import ast
from collections import OrderedDict
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from math import isfinite
from pathlib import Path
from threading import Event, Lock

import polars as pl

from alphalab.dashboard.models import DashboardConfig, EvaluationRequest, InstrumentValue, PreviewRow
from alphalab.dsl import AlphaParseError
from alphalab.dsl.parser import _validate_ast_depth
from alphalab.sim.engine import SimResult, simulate
from alphalab.sim.expr import MAX_DEPTH, prepare, referenced_fields
from alphalab.sim.metrics import Metrics, yearly
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import UNIVERSES, FeatureStore

PREVIEW_INSTRUMENTS = 8
PREVIEW_ASSIGNMENTS = 8
SIMULATION_CACHE_MAX_ENTRIES = 32
SIMULATION_CACHE_MAX_BYTES = 16 * 1024 * 1024

SimCacheKey = tuple[str, float, str, date, date, bool]


@dataclass(frozen=True, slots=True)
class _CachedRun:
    result: SimResult
    preview: tuple[PreviewRow, ...]


class _InFlight:
    __slots__ = ("done", "value", "error")

    def __init__(self) -> None:
        self.done = Event()
        self.value: _CachedRun | None = None
        self.error: BaseException | None = None


def _estimated_size(obj: object) -> int:
    estimator = getattr(obj, "estimated_size", None)
    return int(estimator()) if callable(estimator) else 0


def _estimate_entry_bytes(entry: _CachedRun) -> int:
    result = entry.result
    size = (
        _estimated_size(result.weights)
        + _estimated_size(result.pnl)
        + _estimated_size(result.pnl_extended)
        + _estimated_size(result.traded)
        + _estimated_size(result.long_count)
        + _estimated_size(result.short_count)
        + len(result.dates) * 56
    )
    for row in entry.preview:
        size += len(row.name) + 64 + len(row.instruments) * 64
    return size


class _SimulationCache:
    """Bounded LRU cache for compact simulation results and preview rows."""

    def __init__(self, *, max_entries: int, max_bytes: int) -> None:
        if max_entries < 0:
            raise ValueError(f"max_entries must be >= 0, got {max_entries}")
        if max_bytes < 0:
            raise ValueError(f"max_bytes must be >= 0, got {max_bytes}")
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._entries: OrderedDict[SimCacheKey, tuple[_CachedRun, int]] = OrderedDict()
        self.bytes = 0
        self.evictions = 0

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def get(self, key: SimCacheKey) -> _CachedRun | None:
        found = self._entries.get(key)
        if found is None:
            return None
        self._entries.move_to_end(key)
        return found[0]

    def put(self, key: SimCacheKey, entry: _CachedRun) -> None:
        size = _estimate_entry_bytes(entry)
        existing = self._entries.pop(key, None)
        if existing is not None:
            self.bytes -= existing[1]
        if self.max_entries == 0 or self.max_bytes == 0 or size > self.max_bytes:
            return
        while self._entries and (
            len(self._entries) >= self.max_entries or self.bytes + size > self.max_bytes
        ):
            _, (_, old_size) = self._entries.popitem(last=False)
            self.bytes -= old_size
            self.evictions += 1
        self._entries[key] = (entry, size)
        self.bytes += size

    def clear(self) -> None:
        self._entries.clear()
        self.bytes = 0
        self.evictions = 0


class DashboardDataError(ValueError):
    """The installed market data cannot support the requested simulation."""


def _partitions(directory: Path) -> dict[int, Path]:
    return {int(p.stem[5:]): p for p in directory.glob("year=[0-9][0-9][0-9][0-9].parquet") if p.is_file()}


def _simulation_expression(expression: str) -> tuple[str, float]:
    source = prepare(expression)
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        raise AlphaParseError(f"Invalid expression syntax at line {exc.lineno}: {exc.msg}") from exc
    except RecursionError as exc:
        raise AlphaParseError("Expression is too deeply nested") from exc

    _validate_ast_depth(tree, MAX_DEPTH)

    final = tree.body[-1] if tree.body else None
    truncation = 0.0
    if isinstance(final, ast.Expr) and isinstance(final.value, ast.Call):
        call = final.value
        if isinstance(call.func, ast.Name) and call.func.id == "truncate":
            if len(call.args) != 2 or call.keywords:
                raise ValueError("use truncate(expression, cap) as the final expression")
            cap = call.args[1]
            if not isinstance(cap, ast.Constant) or type(cap.value) not in (int, float) or not 0 <= cap.value <= 1:
                raise ValueError("truncate cap must be a number from 0 to 1")
            truncation = float(cap.value)
            final.value = call.args[0]
            source = ast.unparse(tree)
    return source, truncation


class DashboardSimulation:
    def __init__(
        self,
        storage_root: Path,
        conventions: Conventions | None = None,
        *,
        cache_max_entries: int = SIMULATION_CACHE_MAX_ENTRIES,
        cache_max_bytes: int = SIMULATION_CACHE_MAX_BYTES,
    ):
        root = storage_root / "lake" / "alphalab"
        self.store = FeatureStore(root)
        self.conventions = Conventions.load() if conventions is None else conventions
        self._lock = Lock()
        self._cache_lock = Lock()
        self._cache = _SimulationCache(max_entries=cache_max_entries, max_bytes=cache_max_bytes)
        self._inflight: dict[SimCacheKey, _InFlight] = {}
        if not (root / "master" / "calendar.parquet").is_file():
            raise DashboardDataError(f"missing simulator calendar under {root / 'master'}; run alab build master")
        self._returns = _partitions(root / "features" / "returns")
        if not self._returns:
            raise DashboardDataError(f"missing returns under {root / 'features'}; run alab build features --dataset pv1")
        self._universes = {name: _partitions(root / "universe" / name.lower()) for name in UNIVERSES}
        if not self._universes["TOP3000"]:
            raise DashboardDataError(f"missing TOP3000 membership under {root / 'universe'}; run alab build universe")

        years = self._returns.keys() & self._universes["TOP3000"].keys()
        calendar = set(self.store.sessions(date.min, date.max).tolist())
        available: set[date] = set()
        for year in years:
            available.update(pl.read_parquet(self._returns[year], columns=["date"])["date"].to_list())
        available &= calendar
        if not available:
            raise DashboardDataError("calendar, returns and TOP3000 membership have no common trading dates")
        self._available_dates = frozenset(available)
        self.config = DashboardConfig(
            startDate=min(available), endDate=max(available),
            universes=[name for name in UNIVERSES if years.intersection(self._universes[name])],
        )

    def validate_window(self, query: EvaluationRequest) -> set[int]:
        if query.universe not in self.config.universes:
            raise DashboardDataError(f"{query.universe} is unavailable; run alab build universe")
        if query.startDate < self.config.startDate or query.endDate > self.config.endDate:
            raise ValueError(f"choose dates within {self.config.startDate} to {self.config.endDate}")
        sessions = self.store.sessions(query.startDate, query.endDate).tolist()
        if not sessions:
            raise ValueError("the chosen window contains no trading sessions")
        if self._available_dates.isdisjoint(sessions):
            raise DashboardDataError("the chosen window has no local returns; run alab build features --dataset pv1")
        years = {session.year for session in sessions}
        for name in {"TOP3000", query.universe}:
            if missing := years - self._universes[name].keys():
                raise DashboardDataError(f"missing {name} membership for {sorted(missing)}; run alab build universe")
        if missing := years - self._returns.keys():
            raise DashboardDataError(f"missing returns for {sorted(missing)}; run alab build features --dataset pv1")
        return years

    def run(self, query: EvaluationRequest, *, preview: bool = False) -> tuple[SimResult, list[PreviewRow]]:
        years = self.validate_window(query)
        expression, truncation = _simulation_expression(query.expression)
        source_fields = referenced_fields(expression, self.store.fields())
        for name in sorted(source_fields):
            source = "_vwap_all" if name == "vwap" and self.conventions.vwap_source == "all" else name
            if missing := years - _partitions(self.store.root / "features" / source).keys():
                raise DashboardDataError(f"missing {source} for {sorted(missing)}; run alab build features --dataset pv1")
        settings = SimSettings(
            universe=query.universe, startDate=query.startDate.isoformat(), endDate=query.endDate.isoformat(),
            neutralization="NONE", truncation=truncation,
        )
        include_next_session = False
        if query.endDate < self.config.endDate:
            next_session = self.store.sessions(query.endDate + timedelta(days=1), self.config.endDate)[:1]
            include_next_session = len(next_session) > 0 and next_session[0].item() in self._available_dates

        key: SimCacheKey = (
            expression, truncation, query.universe, query.startDate, query.endDate, include_next_session,
        )
        with self._cache_lock:
            cached = self._cache.get(key)
            if cached is not None:
                return cached.result, (list(cached.preview) if preview else [])
            flight = self._inflight.get(key)
            if flight is None:
                flight = _InFlight()
                self._inflight[key] = flight
                leader = True
            else:
                leader = False

        if not leader:
            flight.done.wait()
            if flight.error is not None:
                raise flight.error
            assert flight.value is not None
            return flight.value.result, (list(flight.value.preview) if preview else [])

        entry: _CachedRun | None = None
        error: BaseException | None = None
        try:
            out: list[PreviewRow] = []
            with self._lock:
                result = simulate(
                    expression, settings, self.store, self.conventions,
                    inspect_output=lambda name, frame, members: _sample_output(
                        name, frame, members, query, self.conventions, out
                    ),
                    include_next_session=include_next_session,
                    keep_weights=False,
                )
            if not result.dates:
                raise ValueError("the chosen window contains no sessions after applying simulator conventions")
            entry = _CachedRun(result=result, preview=tuple(out))
        except BaseException as exc:
            error = exc
            raise
        finally:
            with self._cache_lock:
                if entry is not None:
                    try:
                        self._cache.put(key, entry)
                    except BaseException:
                        pass
                    flight.value = entry
                else:
                    flight.error = error
                self._inflight.pop(key, None)
                flight.done.set()

        return entry.result, (list(entry.preview) if preview else [])


def _sample_output(
    name: str, frame: pl.DataFrame, member: pl.DataFrame, query: EvaluationRequest, conventions: Conventions,
    out: list[PreviewRow],
) -> None:
    final = name == "Expression output"
    if not final and len(out) >= PREVIEW_ASSIGNMENTS:
        return
    windows = [(date.fromisoformat(start), date.fromisoformat(end)) for start, end in conventions.excluded_windows]
    for row in range(frame.height - 1, -1, -1):
        day = frame["date"][row]
        if day < query.startDate:
            return
        if any(start <= day <= end for start, end in windows):
            continue
        columns = [col for col, included in zip(frame.columns[1:], member.row(row)[1:], strict=True) if included]
        if not columns:
            continue
        samples = []
        for col in columns[:PREVIEW_INSTRUMENTS]:
            value = frame[col][row]
            if isinstance(value, (bool, int, float)):
                value = float(value) if isfinite(value) else None
            samples.append(InstrumentValue(id=col, value=value if isinstance(value, (str, float)) else None))
        sample = PreviewRow(name=name, date=day, instruments=samples)
        if final:
            out.insert(0, sample)
        else:
            out.append(sample)
        return


def api_metrics(overall: Metrics, result: SimResult) -> dict:
    annual = yearly(result).rename({
        "turnover_pct": "turnover", "returns_pct": "returns", "drawdown_pct": "drawdown",
    }).with_columns(pl.col("turnover", "returns", "drawdown") / 100)
    return {
        "metrics": asdict(overall),
        "yearly": annual.to_dicts(),
        "pnl": result.pnl.with_columns(pl.col("pnl").cum_sum().alias("cumulative")).to_dicts(),
    }
