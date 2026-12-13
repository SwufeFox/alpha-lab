"""Grid search of the simulator's ``Conventions`` against a private BRAIN calibration export.

Inputs (local only, git-ignored): ``configs/brain_calibration/`` with ``summary.csv`` (id, expression, sharpe,
turnover_pct, fitness), ``yearly.csv`` (id, year, sharpe), ``matched.csv`` (id, ``settings.*`` = BRAIN settings) and
``pnl/<id>.csv`` (BRAIN's cumulative dollars; differenced to daily, March 2020 absent).

Per alpha and convention (``evaluate``): simulate under the alpha's BRAIN settings and compare with ``metrics`` and
``yearly``. Errors are ours minus BRAIN; turnover's is relative (ours / BRAIN - 1); ``pnl_corr`` is the Pearson
correlation of daily PnL on the dates both series have; ``yearly_sign_match`` counts years whose Sharpe signs agree.
An alpha referencing an unavailable field or one with no value in [startDate, endDate] is not evaluable:
its numbers are nan, its ``missing`` names the fields, and acceptance ignores it.

``full`` runs the original 64-combination search. ``smoke`` varies PnL lag and price adjustment (4 runs).
``batch2`` varies execution price, truncation order and the daily size/liquidity rule around saved conventions.
``brain-full`` compares two VWAP feeds, two price adjustments and three universe rules with target-day VWAP
execution and pre-neutralization clipping fixed. ``brain-smoke`` compares the two price adjustments alone.
Universe variants are built from the equity_daily panel and served through ``FeatureStore.with_universes``.
Ranking uses median daily PnL correlation on evaluable alphas with |BRAIN Sharpe| >= 0.5, with ties in grid order.
The batch-two search prefers a passing result and otherwise diagnoses the best-scoring candidate.
``finish`` saves the winning conventions unless ``--dry-run`` is set. It writes a private Markdown report to the
mirror and uploads it unless ``--local-only`` is set. Non-dry runs outside the smoke grids record the verdict
in ``acceptance.json`` beside the report.

Parallel run: a task replays one alpha across conventions sharing its universe and expression inputs.
The universes are built first in a short-lived process. Each worker shares the parsed BRAIN export and keeps
one FeatureStore (year cache plus one view's window caches):
measured on the smoke run (2017-10 → 2024-01 window), ~5.0 GB peak RSS and ~6.2 GB peak commit per worker. The
default worker count (``default_workers``) keeps the pool under 20 GB and under the memory available now;
polars/numba threads per worker = cores // workers. Every finished (conventions, alpha) pair is appended to a local
run file (``<date>-<grid>.jsonl`` next to the reports; ``--resume`` continues the latest one if its inputs match);
a failed task is retried once in a fresh worker, a second failure stops the run.

BRAIN's PnL omits 2020-03 (dropped, not accumulated): ``load_brain`` raises if a step after missing sessions exceeds
5 x the alpha's daily std.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import math
import multiprocessing
import os
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from alphalab.build.features_model51 import FIELDS as MODEL51_FIELDS
from alphalab.build.features_pv1 import FIELDS as PV1_FIELDS
from alphalab.build.universe import DEFAULT_SIZES, UniverseRule, build_universes, rule_meta
from alphalab.data.features.registry import VALID_FIELD_NAMES
from alphalab.fields.field_map import FIELD_MAP_PATH, load_field_map
from alphalab.lake.client import check_mirror_destinations, clear_etag
from alphalab.sim.calibration_evidence import _RECEIPT, conventions_json, write_calibration_receipt
from alphalab.sim.engine import WARMUP_SESSIONS, _Simulation, _simulate_variants, _validate
from alphalab.sim.expr import _check_missing_expression, variable_names, vector_misuse
from alphalab.sim.metrics import _pnl_stats, _sharpe
from alphalab.sim.settings import CONFIG_DIR, CONVENTIONS_PATH, Conventions, SimSettings
from alphalab.sim.store import FeatureStore
from alphalab.utils.private import private_temp_base, refuse_inside_git

log = logging.getLogger(__name__)

CALIB_DIR = CONFIG_DIR / "brain_calibration"
_CALIBRATION_FIELDS = frozenset((*PV1_FIELDS, *MODEL51_FIELDS)) | VALID_FIELD_NAMES
REPORT_PREFIX = "alphalab/reports/calibration/"
WORKER_GB = 6.5  # peak committed memory per worker (smoke run: ~6.2 GB commit, ~5.0 GB RSS)
POOL_BUDGET_GB = 20.0  # the pool's peak stays under this
RESERVE_GB = 1.5  # of the machine's available memory, left for the parent and everything else
THREAD_VARS = ("POLARS_MAX_THREADS", "NUMBA_NUM_THREADS")
GAP_STEP_SIGMAS = 5.0  # a BRAIN daily step after missing sessions larger than this x the daily std is an error

# acceptance (spec §6.2)
MIN_ABS_SHARPE = 0.5  # the correlation checks cover alphas with |BRAIN Sharpe| >= this
MIN_CORR_MEDIAN = 0.85
MIN_CORR_EACH = 0.70
MAX_SHARPE_ERR = 0.2
MAX_TURNOVER_REL_ERR = 0.15
MAX_FITNESS_ERR = 0.2
MIN_YEARLY_SIGN = 4  # of the 5 calibration years
# Later manifest batches are diagnostic universe, history, field and group probes.
ACCEPTANCE_BATCHES = ("batch2",)

# Batch 2 settled these (B10/B04/B05 truncation fingerprints; the vwap-execution fit on high-turnover alphas)
GRID_BASE = Conventions(pnl_lag=1, truncation_mode="clip_once_pre_neutralize", execution="vwap",
                        pasteurize_inputs=True)
# name -> rule. BRAIN re-ranks daily, holds ~4-5% more than N, and its probe counts sit between a liquidity and a
# size ranking (batch-2 probes); of the in-memory candidates scored on the full fit, these two cap_adv rules led
UNIVERSE_RULES = {
    "adv20_monthly": UniverseRule(),
    "capadv20_daily_b10": UniverseRule(metric="cap_adv", rebalance="daily", buffer=0.1),
    "capadv60_daily_b05": UniverseRule(metric="cap_adv", lookback=60, rebalance="daily", buffer=0.05),
}
BRAIN_FULL_GRID = {
    "vwap_source": ("rth", "all"),
    "price_adjustment": ("raw", "backadjusted"),
    "universe": tuple(UNIVERSE_RULES),  # -> universe_rule
}
BRAIN_SMOKE_GRID = {"price_adjustment": ("raw", "backadjusted")}
FULL_GRID = {
    "pnl_lag": (0, 1),
    "price_adjustment": ("raw", "backadjusted"),
    "vwap_source": ("rth", "all"),
    "truncation_mode": ("clip_rescale_iter", "clip_once"),
    "rebalance": ("monthly", "quarterly"),
    "pasteurize_inputs": (True, False),
}
SMOKE_GRID = {k: FULL_GRID[k] for k in ("pnl_lag", "price_adjustment")}
_KNOBS = tuple(FULL_GRID)
_BRAIN_KNOBS = tuple(BRAIN_FULL_GRID)
_SMOKE_GRIDS = ("smoke", "brain-smoke")
GridSize = Literal["full", "smoke", "batch2", "brain-full", "brain-smoke"]


@dataclass(frozen=True)
class AlphaFit:
    """Ours vs BRAIN for one alpha under one convention (see module docstring); nan numbers when ``missing``."""

    id: str
    pnl_corr: float
    sharpe_err: float
    turnover_rel_err: float
    fitness_err: float
    yearly_sign_match: int
    missing: tuple[str, ...] = ()
    local_turnover: float | None = None


@dataclass(frozen=True, eq=False)
class BrainAlpha:
    id: str
    expression: str
    settings: SimSettings
    sharpe: float
    turnover: float  # fraction
    fitness: float
    yearly_sharpe: dict[int, float]
    pnl: pl.DataFrame  # date, pnl: daily dollars


def grid(size: GridSize = "full", *, base: Conventions | None = None) -> list[Conventions]:
    if size == "batch2":
        base = Conventions() if base is None else base
        rules = dict.fromkeys([
            base.universe_rule,
            *(UniverseRule(metric="size_liquidity", rebalance="daily", lookback=days, stay_in_buffer=buffer,
                           eligible_subtypes=base.universe_rule.eligible_subtypes)
              for days, buffer in itertools.product((20, 60), (0.0, 0.05))),
        ])
        candidates = [replace(base, universe_rule=rule, truncation_mode=truncation, execution="close",
                              execution_price=price) for rule, truncation, price in itertools.product(
                                  rules, ("clip_rescale_iter", "clip_once", "clip_before_neutralize"),
                                  ("close", "vwap"))]
        return candidates if base in candidates else [base, *candidates]
    grids = {"full": FULL_GRID, "smoke": SMOKE_GRID, "brain-full": BRAIN_FULL_GRID, "brain-smoke": BRAIN_SMOKE_GRID}
    if size not in grids:
        raise ValueError(f"grid size must be one of {', '.join((*grids, 'batch2'))}, got {size!r}")
    knobs = grids[size]
    baseline = GRID_BASE if size in ("brain-full", "brain-smoke") else Conventions()
    out = []
    for values in itertools.product(*knobs.values()):
        kw = dict(zip(knobs, values, strict=True))
        rule = UNIVERSE_RULES[kw.pop("universe")] if "universe" in kw else baseline.universe_rule
        if "rebalance" in kw:
            rule = replace(rule, rebalance=kw.pop("rebalance"))
        out.append(replace(baseline, universe_rule=rule, **kw))
    return out


def _universe_name(rule: UniverseRule) -> str:
    return next((k for k, v in UNIVERSE_RULES.items() if v == rule), str(rule_meta(rule)))


def _knobs(c: Conventions, *, batch2: bool = False, brain_grid: bool = False) -> dict:
    if brain_grid:
        return {k: _universe_name(c.universe_rule) if k == "universe" else getattr(c, k) for k in _BRAIN_KNOBS}
    values = {k: c.universe_rule.rebalance if k == "rebalance" else getattr(c, k) for k in _KNOBS}
    if batch2:
        values.update(execution=c.execution, execution_price=c.execution_price, universe_metric=c.universe_rule.metric,
                      universe_lookback=c.universe_rule.lookback, stay_in_buffer=c.universe_rule.stay_in_buffer)
    return values


def _check_gap_steps(aid: str, daily: pl.DataFrame, sessions: np.ndarray) -> None:
    """Raise unless every daily step that follows missing calendar sessions is at most GAP_STEP_SIGMAS x the daily
    std of the other rows. BRAIN drops omitted days (2020-03) instead of accumulating them, so the step across the
    gap is one day's PnL (measured on the 20 calibration alphas: |step / std| <= 3.2 on 2020-04-01); this guards
    that assumption."""
    days = daily["date"].to_numpy().astype("datetime64[D]")
    pnl = daily["pnl"].to_numpy()
    skipped = np.zeros(len(days), dtype=np.int64)  # calendar sessions strictly between a row and the previous row
    skipped[1:] = np.searchsorted(sessions, days[1:], "left") - np.searchsorted(sessions, days[:-1], "right")
    after = skipped > 0
    if not after.any() or (~after).sum() < 2:
        return
    sd = float(np.std(pnl[~after], ddof=1))
    for k in np.flatnonzero(after):
        if abs(pnl[k]) > GAP_STEP_SIGMAS * sd:
            sigmas = abs(pnl[k]) / sd if sd else math.inf
            raise ValueError(
                f"{aid}: BRAIN daily PnL {pnl[k]:.0f} on {days[k]} after {skipped[k]} missing sessions is "
                f"{sigmas:.1f} x the daily std ({sd:.0f}) > {GAP_STEP_SIGMAS:g}: the cumulative series "
                "seems to carry the omitted days' PnL; check configs/brain_calibration/pnl before calibrating"
            )


def _pnl_exports(paths: list[Path]) -> dict[str, pl.DataFrame]:
    """Read BRAIN PnL in one scan, with each file's cumulative series differenced independently."""
    if not paths:
        return {}
    try:
        daily = (
            pl.scan_csv(paths, try_parse_dates=True, schema_overrides={"pnl": pl.Float64},
                        include_file_paths="file", glob=False)
            .select("file", pl.col("date").cast(pl.Date), "pnl")
            .sort("file", "date", maintain_order=True)
            .with_columns(pl.col("pnl").diff().over("file").fill_null(pl.col("pnl")))
            .collect()
        )
    except pl.exceptions.PolarsError:
        # Older exports can have different column order or extra columns in individual CSVs.
        out = {}
        for path in paths:
            cum = pl.read_csv(path, try_parse_dates=True)
            cum = cum.select(pl.col("date").cast(pl.Date), pl.col("pnl").cast(pl.Float64)).sort("date")
            out[path.name] = cum.select("date", pnl=pl.col("pnl").diff().fill_null(pl.col("pnl")))
        return out
    return {Path(file).name: part for (file,), part in daily.partition_by("file", as_dict=True, include_key=False).items()}


def _manifest_batches(calib_dir: Path, batches: Sequence[str] | None) -> Iterable[Path]:
    for folder in sorted(calib_dir.iterdir()):
        if batches is not None and folder.name not in batches:
            continue
        if folder.is_dir() and (folder / "matched.csv").is_file() and (calib_dir / f"{folder.name}.csv").is_file():
            yield folder


def _checked_daily(aid: str, daily: pl.DataFrame, cal: np.ndarray | None, strict: bool,
                   dropped: list[str] | None) -> pl.DataFrame | None:
    if daily.is_empty():  # no positions to check
        return daily
    if cal is None:
        span = np.arange(np.datetime64(daily["date"].min(), "D"), np.datetime64(daily["date"].max(), "D") + 1)
        cal = span[np.is_busday(span)]
    try:
        _check_gap_steps(aid, daily, cal)
    except ValueError as e:
        if strict:
            raise
        log.warning("dropping %s: %s", aid, e)
        if dropped is not None:
            dropped.append(aid)
        return None
    return daily


def load_brain(calib_dir: Path = CALIB_DIR, sessions: Sequence[date] | np.ndarray | None = None,
               batches: Sequence[str] | None = None, strict: bool = True,
               dropped: list[str] | None = None) -> dict[str, BrainAlpha]:
    """The calibration alphas by id (sorted): expression, BRAIN settings, overall/yearly stats and daily PnL.

    Batch 1 is ``summary.csv`` + ``yearly.csv`` + ``matched.csv`` + ``pnl/``. Every later batch is a manifest
    ``<name>.csv`` (id, expression, ...) next to a directory ``<name>/`` written by ``scripts/brain_pnl.py
    --manifest``: ``matched.csv`` (``is.*`` stats, ``settings.*``), ``pnl/<id>.csv`` (cumulative) and
    ``yearly-stats/<id>.csv``; only the manifest rows found in ``matched.csv`` are loaded.

    ``sessions``: the trading calendar for the post-gap check (``_check_gap_steps``); default weekdays, so rows
    after a holiday are checked too. ``batches``: the manifest batch names to load (``None`` = every one found);
    calibration runs pass ``ACCEPTANCE_BATCHES``. ``strict=False``: an alpha whose series fails the gap check is
    logged (one warning) and left out instead of raising; its id is appended to ``dropped`` when given. Sparse
    probe alphas have naturally spiky PnL; calibration and acceptance keep ``strict=True``.
    """
    calib_dir = Path(calib_dir)
    summary = pl.read_csv(calib_dir / "summary.csv", schema_overrides={"id": pl.String}).sort("id").rows(named=True)
    matched = defaultdict(list)
    for row in pl.read_csv(calib_dir / "matched.csv", schema_overrides={"id": pl.String}).iter_rows(named=True):
        matched[row["id"]].append(row)
    ids = list(dict.fromkeys(s["id"] for s in summary))
    yearly_sharpe = defaultdict(dict)
    by_year = (
        pl.read_csv(calib_dir / "yearly.csv", schema_overrides={"id": pl.String})
        .filter(pl.col("id").is_in(ids))
        .select("id", "year", pl.col("sharpe").cast(pl.Float64))
    )
    for aid, year, sharpe in by_year.iter_rows():
        yearly_sharpe[aid][year] = sharpe

    paths = []
    for aid in ids:
        if len(matched[aid]) != 1:
            raise ValueError(f"{aid}: {len(matched[aid])} rows in matched.csv, expected 1")
        paths.append(calib_dir / "pnl" / f"{aid}.csv")
    series = _pnl_exports(paths)
    empty = pl.DataFrame(schema={"date": pl.Date, "pnl": pl.Float64})
    cal = None if sessions is None else np.sort(np.asarray(sessions, dtype="datetime64[D]"))
    out: dict[str, BrainAlpha] = {}
    for s in summary:
        aid = s["id"]
        daily = _checked_daily(aid, series.get(f"{aid}.csv", empty), cal, strict, dropped)
        if daily is None:
            continue
        brain_settings = {k.removeprefix("settings."): v for k, v in matched[aid][0].items()
                          if k.startswith("settings.")}
        out[aid] = BrainAlpha(
            id=aid, expression=s["expression"], settings=SimSettings.from_brain(brain_settings),
            sharpe=float(s["sharpe"]), turnover=float(s["turnover_pct"]) / 100, fitness=float(s["fitness"]),
            yearly_sharpe=yearly_sharpe[aid],
            pnl=daily,
        )
    for folder in _manifest_batches(calib_dir, batches):
        manifest = calib_dir / f"{folder.name}.csv"
        exprs = dict(pl.read_csv(manifest, infer_schema_length=0).select("id", "expression").iter_rows())
        rows = pl.read_csv(folder / "matched.csv", infer_schema_length=0).sort("id").rows(named=True)
        names = dict.fromkeys(f"{r['id']}.csv" for r in rows if r["id"] in exprs and r["id"] not in out)
        series = _pnl_exports([folder / "pnl" / name for name in names])
        for r in rows:
            aid = r["id"]
            if aid not in exprs or aid in out:
                continue
            settings = SimSettings.from_brain(_typed_settings(
                {k.removeprefix("settings."): v for k, v in r.items() if k.startswith("settings.") and v is not None}))
            daily = _checked_daily(aid, series.get(f"{aid}.csv", empty), cal, strict, dropped)
            if daily is None:
                continue
            y = pl.read_csv(folder / "yearly-stats" / f"{aid}.csv")
            out[aid] = BrainAlpha(
                id=aid, expression=exprs[aid], settings=settings, sharpe=float(r["is.sharpe"]),
                turnover=float(r["is.turnover"]), fitness=float(r["is.fitness"]),
                yearly_sharpe=dict(zip(y["year"].to_list(), y["sharpe"].cast(pl.Float64).to_list(), strict=True)),
                pnl=daily,
            )
    return dict(sorted(out.items()))


def _typed_settings(d: dict) -> dict:
    """String-typed settings (a csv read with infer_schema_length=0) back to SimSettings' field types."""
    out = dict(d)
    for k in ("delay", "decay"):
        if k in out:
            out[k] = int(float(out[k]))
    if "truncation" in out:
        out["truncation"] = float(out["truncation"])
    return out


def _sim_window(store: FeatureStore, s: SimSettings) -> tuple[date, date]:
    """The engine's store window for ``s``: warm-up start, and the first session after endDate (else endDate)."""
    start, end = date.fromisoformat(s.startDate), date.fromisoformat(s.endDate)
    cal = store.sessions(date.min, end)
    i0 = int(np.searchsorted(cal, np.datetime64(start, "D")))
    if i0 >= len(cal):
        raise ValueError(f"no sessions in [{start}, {end}]")
    lo = cal[max(0, i0 - WARMUP_SESSIONS)].item()
    nxt = store.sessions(end + timedelta(days=1), date.max)[:1]
    return lo, nxt[0].item() if len(nxt) else end


@lru_cache(maxsize=1)
def _known_calibration_fields(path: Path, mtime: int) -> tuple[frozenset[str], frozenset[str]]:
    fields = load_field_map(path) if mtime else {}
    vectors = frozenset(name for name, spec in fields.items() if spec.kind == "VECTOR")
    return _CALIBRATION_FIELDS.union(fields), vectors


def _missing_fields(b: BrainAlpha, conv: Conventions, store: FeatureStore) -> tuple[str, ...]:
    """Referenced fields the store lacks (e.g. fundamentals before M3), then fields with no value in
    [startDate, endDate], read as the engine reads them (cache-friendly). A VECTOR field is read with
    ``load_vector`` and has no value when every list is null."""
    lo, _ = _sim_window(store, b.settings)
    start, end = date.fromisoformat(b.settings.startDate), date.fromisoformat(b.settings.endDate)
    offset = int(np.searchsorted(store.sessions(lo, end), np.datetime64(start, "D")))
    available = store.fields()
    fields = variable_names(b.expression)
    unresolved = fields - available
    if conv.vwap_source == "all" and "_vwap_all" in available:
        unresolved.discard("vwap")
    mapped_vectors = frozenset()
    if unresolved:
        try:
            mtime = FIELD_MAP_PATH.stat().st_mtime_ns
        except FileNotFoundError:
            mtime = 0
        known, mapped_vectors = _known_calibration_fields(FIELD_MAP_PATH, mtime)
        fields.intersection_update(available | known)
    out = []
    vectors = set()
    for f in sorted(fields):
        src = "_vwap_all" if f == "vwap" and conv.vwap_source == "all" else f
        if src not in available:
            out.append(f)
            if f in mapped_vectors:
                vectors.add(f)
            continue
        if store.kind(src, lo, end) == "VECTOR":
            vectors.add(f)
            body = store.load_vector(src, lo, end)
        else:
            body = store.load(src, lo, end, adjust=conv.price_adjustment)
        body = body.slice(offset)
        if not any(column.null_count() < body.height for column in body.get_columns()[1:]):
            out.append(f)
    if out:
        if (bad := vector_misuse(b.expression, vectors)) is not None:
            raise ValueError(f"VECTOR field {bad} must be wrapped in vec_avg or vec_sum")
        _check_missing_expression(b.expression, fields)
    return tuple(out)


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def _fit(b: BrainAlpha, conv: Conventions, store: FeatureStore) -> AlphaFit:
    _validate(b.settings, conv)
    missing = _missing_fields(b, conv, store)
    if missing:
        return AlphaFit(b.id, math.nan, math.nan, math.nan, math.nan, 0, missing)
    sim = next(_simulate_variants(b.expression, b.settings, store, (conv,)))
    return _compare_fit(b, sim, conv)


def _compare_fit(b: BrainAlpha, sim: _Simulation, conv: Conventions) -> AlphaFit:
    if not len(sim.pnl):
        raise ValueError("empty pnl series")
    sharpe, _, turnover, fitness = _pnl_stats(sim.pnl_extended, sim.traded, conv.booksize, conv.annualization)

    brain_days = b.pnl["date"].to_numpy()
    rows = np.searchsorted(sim.dates, brain_days)
    source = np.flatnonzero(rows < len(sim.dates))
    rows = rows[source]
    same_day = sim.dates[rows] == brain_days[source]
    pnl_corr = _pearson(sim.pnl[rows[same_day]], b.pnl["pnl"].to_numpy()[source[same_day]])

    years = sim.dates.astype("datetime64[Y]").astype(np.int32) + 1970
    signs = 0
    for year in np.unique(years):
        if year in b.yearly_sharpe:
            pnl = sim.pnl[years == year]
            sign = np.sign(_sharpe(pnl, float(pnl.mean()), conv.annualization))
            signs += int(sign == np.sign(b.yearly_sharpe[year]))
    if b.turnover:
        turnover_error = turnover / b.turnover - 1
    else:
        turnover_error = 0.0 if turnover == 0 else math.inf
    return AlphaFit(
        id=b.id,
        pnl_corr=pnl_corr,
        sharpe_err=sharpe - b.sharpe,
        turnover_rel_err=turnover_error,
        fitness_err=fitness - b.fitness,
        yearly_sign_match=signs,
        local_turnover=turnover,
    )


def evaluate(conv: Conventions, store: FeatureStore, calib_dir: Path = CALIB_DIR,
             ids: Sequence[str] | None = None) -> list[AlphaFit]:
    """Fits of the calibration alphas (all, sorted by id, or ``ids`` in order) under ``conv``."""
    brain = load_brain(calib_dir, store.sessions(date.min, date.max), ACCEPTANCE_BATCHES)
    return [_fit(brain[aid], conv, store) for aid in (sorted(brain) if ids is None else ids)]


def _corrs(fits: Iterable[AlphaFit], brain_sharpes: dict[str, float]) -> list[float]:
    """Correlations of the evaluable alphas with |BRAIN Sharpe| >= MIN_ABS_SHARPE; nan -> -1."""
    return [-1.0 if math.isnan(f.pnl_corr) else f.pnl_corr for f in fits
            if not f.missing and abs(brain_sharpes[f.id]) >= MIN_ABS_SHARPE]


def _not_evaluable(fits: Iterable[AlphaFit]) -> list[str]:
    return [f"{f.id}: not evaluable (missing data: {', '.join(f.missing)})" for f in fits if f.missing]


def _failures(fits: list[AlphaFit], brain_sharpes: dict[str, float]) -> list[str]:
    """Each failed spec §6.2 check on the evaluable fits, by alpha with its numbers."""
    fails: list[str] = []
    corrs = _corrs(fits, brain_sharpes)
    if not corrs:
        fails.append(f"no evaluable alphas with |BRAIN Sharpe| >= {MIN_ABS_SHARPE}")
    elif not (med := float(np.median(corrs))) >= MIN_CORR_MEDIAN:
        fails.append(f"median pnl_corr {med:.3f} < {MIN_CORR_MEDIAN:.2f} over {len(corrs)} alphas with "
                     f"|BRAIN Sharpe| >= {MIN_ABS_SHARPE}")
    for f in fits:
        if f.missing:
            continue
        s = brain_sharpes[f.id]
        if abs(s) >= MIN_ABS_SHARPE and not f.pnl_corr >= MIN_CORR_EACH:
            fails.append(f"{f.id}: pnl_corr {f.pnl_corr:.3f} < {MIN_CORR_EACH:.2f} (BRAIN Sharpe {s:+.2f})")
        if not abs(f.sharpe_err) <= MAX_SHARPE_ERR:
            fails.append(f"{f.id}: sharpe_err {f.sharpe_err:+.3f} (|err| > {MAX_SHARPE_ERR})")
        if not abs(f.turnover_rel_err) <= MAX_TURNOVER_REL_ERR:
            fails.append(f"{f.id}: turnover_rel_err {f.turnover_rel_err:+.1%} (|err| > {MAX_TURNOVER_REL_ERR:.0%})")
        if not abs(f.fitness_err) <= MAX_FITNESS_ERR:
            fails.append(f"{f.id}: fitness_err {f.fitness_err:+.3f} (|err| > {MAX_FITNESS_ERR})")
        if f.yearly_sign_match < MIN_YEARLY_SIGN:
            fails.append(f"{f.id}: yearly Sharpe sign matches {f.yearly_sign_match} < {MIN_YEARLY_SIGN} years")
    return fails


def accept(fits: list[AlphaFit], brain_sharpes: dict[str, float]) -> tuple[bool, list[str]]:
    """Spec §6.2 on the evaluable fits: (passed, messages). Messages list each not-evaluable alpha (no effect on
    the verdict), then each failed check by alpha with its numbers."""
    fails = _failures(fits, brain_sharpes)
    return not fails, _not_evaluable(fits) + fails


def _score(fits: list[AlphaFit], brain_sharpes: dict[str, float]) -> float:
    corrs = _corrs(fits, brain_sharpes)
    return float(np.median(corrs)) if corrs else math.nan


def rank(results: list[tuple[Conventions, list[AlphaFit]]],
         brain_sharpes: dict[str, float]) -> list[tuple[Conventions, list[AlphaFit], float]]:
    """(conventions, fits, score) best first; score = median correlation (module docstring), nan last."""
    scored = [(c, fits, _score(fits, brain_sharpes)) for c, fits in results]
    return sorted(scored, key=lambda r: math.inf if math.isnan(r[2]) else -r[2])


# --- report ---


def _f(x: float, spec: str) -> str:
    return "n/a" if math.isnan(x) else format(x, spec)


def render_report(ranked: list[tuple[Conventions, list[AlphaFit], float]], brain: dict[str, BrainAlpha],
                  best_yaml: str, *, dry_run: bool, conventions_path: Path, meta: dict[str, str],
                  batch2: bool = False, brain_grid: bool = False) -> str:
    """Markdown report: verdict, not-evaluable alphas, failures, best conventions, per-alpha fits, grid ranking."""
    best, fits, score = ranked[0]
    best_knobs = _knobs(best, batch2=batch2, brain_grid=brain_grid)
    columns = tuple(best_knobs)
    sharpes = {k: v.sharpe for k, v in brain.items()}
    fails = _failures(fits, sharpes)
    evaluable, missing = [f for f in fits if not f.missing], [f for f in fits if f.missing]
    gaps = ", ".join(f"{f.id} ({'/'.join(f.missing)})" for f in missing)
    lines = [
        f"# Simulator calibration against BRAIN ({date.today().isoformat()})",
        "",
        f"- verdict: **{'FAIL' if fails else 'PASS'}** on {len(evaluable)} evaluable of {len(fits)} alphas"
        + (f"; not evaluable (missing data): {gaps}" if missing else ""),
        f"- best: {', '.join(f'{k}={v}' for k, v in best_knobs.items())} "
        f"(median pnl_corr {_f(score, '.3f')})",
        f"- conventions: {'dry run, ' + str(conventions_path) + ' not written' if dry_run else 'written to ' + str(conventions_path)}",
        *[f"- {k}: {v}" for k, v in meta.items()],
        "",
        "## Not evaluable (missing data)",
        "",
    ]
    if missing:
        lines += ["| id | missing fields |", "|---|---|", *[f"| {f.id} | {', '.join(f.missing)} |" for f in missing],
                  "", "Acceptance is judged on the other alphas; rerun when the data exists.", ""]
    else:
        lines += ["None.", ""]
    lines += [
        "## Acceptance (spec §6.2)",
        "",
        f"- pnl_corr: median >= {MIN_CORR_MEDIAN} and each >= {MIN_CORR_EACH} (|BRAIN Sharpe| >= {MIN_ABS_SHARPE})",
        f"- |Sharpe error| <= {MAX_SHARPE_ERR}; |turnover relative error| <= {MAX_TURNOVER_REL_ERR:.0%}; "
        f"|fitness error| <= {MAX_FITNESS_ERR}; yearly Sharpe sign matches >= {MIN_YEARLY_SIGN} of 5 years",
        "",
        *([f"- {m}" for m in fails] or ["All checks pass."]),
        "",
        "## Best conventions",
        "",
        "```yaml",
        best_yaml.rstrip(),
        "```",
        "",
        "## Per-alpha fit (best conventions)",
        "",
        "| id | BRAIN Sharpe | our Sharpe | pnl_corr | Sharpe err | BRAIN turnover % | our turnover % "
        "| turnover rel err | BRAIN fitness | our fitness | fitness err | yearly sign match |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for f in fits:
        b = brain[f.id]
        if f.missing:
            lines.append(f"| {f.id} | {b.sharpe:.2f} | not evaluable (missing data: {', '.join(f.missing)}) "
                         "| | | | | | | | | |")
            continue
        local_turnover = f.local_turnover if f.local_turnover is not None else b.turnover * (1 + f.turnover_rel_err)
        lines.append(
            f"| {f.id} | {b.sharpe:.2f} | {b.sharpe + f.sharpe_err:.2f} | {_f(f.pnl_corr, '.3f')} "
            f"| {f.sharpe_err:+.2f} | {100 * b.turnover:.2f} | {100 * local_turnover:.2f} "
            f"| {f.turnover_rel_err:+.1%} | {b.fitness:.2f} | {b.fitness + f.fitness_err:.2f} "
            f"| {f.fitness_err:+.2f} | {f.yearly_sign_match}/{len(b.yearly_sharpe)} |"
        )
    lines += [
        "",
        "## Grid ranking (median pnl_corr over evaluable alphas with "
        f"|BRAIN Sharpe| >= {MIN_ABS_SHARPE})",
        "",
        f"| rank | {' | '.join(columns)} | median corr | min corr | failed checks |",
        "|---|" + "---|" * (len(columns) + 3),
    ]
    for i, (c, cfits, sc) in enumerate(ranked, 1):
        corrs = _corrs(cfits, sharpes)
        values = " | ".join(str(v) for v in _knobs(c, batch2=batch2, brain_grid=brain_grid).values())
        lines.append(f"| {i} | {values} | {_f(sc, '.3f')} "
                     f"| {_f(min(corrs) if corrs else math.nan, '.3f')} | {len(_failures(cfits, sharpes))} |")
    return "\n".join(lines) + "\n"


def finish(results: list[tuple[Conventions, list[AlphaFit]]], brain: dict[str, BrainAlpha], *, dry_run: bool,
           conventions_path: Path, client, report_key: str, meta: dict[str, str],
           grid_size: GridSize = "full", upload: bool = True) -> int:
    """Rank the fits and record the winning convention, receipt and private report."""
    save_receipt = not dry_run and grid_size not in _SMOKE_GRIDS
    path = Path(client.local_path(report_key))
    check_mirror_destinations(path)
    if save_receipt:
        refuse_inside_git([path.with_name(_RECEIPT)], "the calibration receipt")
    sharpes = {k: v.sharpe for k, v in brain.items()}
    ranked = rank(results, sharpes)
    batch2 = grid_size == "batch2"
    if batch2:
        # Keep median correlation as the order among results with the same acceptance outcome.
        ranked.sort(key=lambda r: bool(_failures(r[1], sharpes)))
    best, fits, _ = ranked[0]
    ok, _ = accept(fits, sharpes)
    best_yaml = best.to_yaml()
    if not dry_run:
        best.dump(conventions_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clear_etag(path)
    report = render_report(ranked, brain, best_yaml, dry_run=dry_run, conventions_path=conventions_path, meta=meta,
                           batch2=batch2, brain_grid=grid_size in ("brain-full", "brain-smoke"))
    report_bytes = report.replace("\n", os.linesep).encode("utf-8")
    path.write_bytes(report_bytes)
    if save_receipt:
        write_calibration_receipt(path, hashlib.sha256(report_bytes).hexdigest(), best, accepted=ok)
    if upload:
        client.put_file(path, report_key)
    return 0 if ok else 1


# --- parallel grid run ---


def write_rule_universes(root: Path, convs: list[Conventions], settings: Iterable[SimSettings],
                         out_dir: Path) -> dict[UniverseRule, dict[str, str]]:
    """Build each grid universe rule's universes (the sizes ``settings`` use) in memory with ``build_universes``,
    over the simulation windows of the store at ``root``, and park them as parquet in ``out_dir`` for the workers:
    {rule: {"TOP3000": path}}."""
    refuse_inside_git([out_dir], "the calibration universe copy")
    store, settings = FeatureStore(Path(root)), list(settings)
    sizes = {3000} | {int(s.universe.upper().removeprefix("TOP")) for s in settings}
    windows = [_sim_window(store, s) for s in settings]
    lo, hi = min(w[0] for w in windows), max(w[1] for w in windows)
    calendar = store.sessions(date.min, hi + timedelta(days=40)).tolist()
    narrow = [day for day in calendar if day >= lo - timedelta(days=400)]
    panel = (
        pl.scan_parquet(str(store.root / "panel" / "equity_daily" / "year=*.parquet"))
        .select("date", "sec_id", "close", "volume", "cap", "security_subtype")
        .filter(pl.col("date") <= calendar[-1])
    )
    files: dict[UniverseRule, dict[str, str]] = {}
    for k, rule in enumerate(dict.fromkeys(c.universe_rule for c in convs)):
        files[rule] = {}
        # Buffered membership is path-dependent. Replay from the same origin and
        # with the same intermediate parent universes as the production build.
        build_sizes = sizes if not rule.stay_in_buffer else sizes | {n for n in DEFAULT_SIZES if n >= min(sizes)}
        buffered = rule.stay_in_buffer or rule.buffer or rule.size_buffers or rule.confirm != 1 or rule.min_stay
        days = calendar if buffered else narrow
        universes = build_universes(panel.filter(pl.col("date") >= days[0]), days,
                                    tuple(sorted(build_sizes, reverse=True)), rule)
        for n in sorted(sizes, reverse=True):
            path = Path(out_dir) / f"rule{k}_top{n}.parquet"
            refuse_inside_git([path], "the calibration universe copy")
            universes[n].filter(pl.col("date").is_between(lo, hi)).write_parquet(path)
            files[rule][f"TOP{n}"] = str(path)
    return files


_WORKER: dict = {}


def _spawn_pool(**kw) -> ProcessPoolExecutor:
    """A process pool whose workers start with ``spawn`` on every platform: Linux's default ``fork`` of a parent
    that already runs polars' thread pool can deadlock the child."""
    return ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn"), **kw)


def _init_worker(root: str, files: dict[UniverseRule, dict[str, str]], calib_dir: str,
                 brain: dict[str, BrainAlpha] | None = None) -> None:
    _WORKER.clear()
    _WORKER.update(store=FeatureStore(Path(root)), files=files, calib=Path(calib_dir), brain=brain, view=(None, None))


def _peak_memory_mb() -> tuple[float | None, float | None]:
    """This process's (peak RSS, peak committed private memory) in MiB, None where the platform does not say."""
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, None  # Linux: KiB
    except ImportError:
        pass
    try:
        import psutil

        mi = psutil.Process().memory_info()
        return mi.peak_wset / 2**20, mi.peak_pagefile / 2**20  # Windows
    except (ImportError, AttributeError):
        return None, None


def _worker_inputs(conv: Conventions) -> tuple[FeatureStore, dict[str, BrainAlpha]]:
    rule, view = _WORKER["view"]
    if rule != conv.universe_rule:  # one view at a time: its window caches go with it
        rule = conv.universe_rule
        view = _WORKER["store"].with_universes({n: pl.read_parquet(p) for n, p in _WORKER["files"][rule].items()})
        _WORKER["view"] = (rule, view)
    brain = _WORKER["brain"]
    if brain is None:
        brain = load_brain(_WORKER["calib"], view.sessions(date.min, date.max), ACCEPTANCE_BATCHES)
        _WORKER["brain"] = brain
    return view, brain


def _evaluate_task(i: int, conv: Conventions, ids: list[str]):
    """Worker entry point for one convention and a list of alphas."""
    t0 = time.monotonic()
    view, brain = _worker_inputs(conv)
    fits = [_fit(brain[aid], conv, view) for aid in ids]
    return i, list(ids), fits, _peak_memory_mb(), time.monotonic() - t0, os.getpid()


def _evaluate_job(job: list[tuple[int, Conventions, list[str]]], task: Callable):
    if len(job) == 1:
        i, _, fits, peak, elapsed, pid = task(*job[0])
        return [(i, fits)], peak, elapsed, pid

    t0 = time.monotonic()
    first = job[0][1]
    view, brain = _worker_inputs(first)
    alpha = brain[job[0][2][0]]
    for _, conv, _ in job:
        _validate(alpha.settings, conv)
    missing = _missing_fields(alpha, first, view)
    if missing:
        fit = AlphaFit(alpha.id, math.nan, math.nan, math.nan, math.nan, 0, missing)
        fits = [(i, [fit]) for i, _, _ in job]
    else:
        simulations = _simulate_variants(alpha.expression, alpha.settings, view, [conv for _, conv, _ in job])
        fits = [(i, [_compare_fit(alpha, res, conv)]) for (i, conv, _), res in zip(job, simulations, strict=True)]
    return fits, _peak_memory_mb(), time.monotonic() - t0, os.getpid()


def default_workers() -> int:
    """Workers whose peaks fit both POOL_BUDGET_GB and the memory available now (psutil), at least 1."""
    try:
        import psutil
    except ImportError:  # a declared dependency; without it, play safe
        return 1
    budget = min(POOL_BUDGET_GB, psutil.virtual_memory().available / 2**30 - RESERVE_GB)
    return max(1, min(os.cpu_count() or 1, int(budget // WORKER_GB)))


def conv_key(c: Conventions) -> str:
    """Stable id of a Conventions value (sha1 of its sorted JSON; equal values give equal keys in any process)."""
    return hashlib.sha1(conventions_json(c)).hexdigest()[:16]


def _checkpoint_inputs(calib_dir: Path, root: Path) -> str:
    """Identify the BRAIN export and the local files that can affect fits or universe construction."""
    digest = hashlib.sha256(b"calibration-inputs-v4\0")
    brain_files = [calib_dir / f"{name}.csv" for name in ("summary", "matched", "yearly")]
    brain_files.extend(sorted((calib_dir / "pnl").glob("*.csv")))
    for folder in _manifest_batches(calib_dir, ACCEPTANCE_BATCHES):
        brain_files.extend((calib_dir / f"{folder.name}.csv", folder / "matched.csv"))
        for sub in ("pnl", "yearly-stats"):
            brain_files.extend(sorted((folder / sub).glob("*.csv")))
    for path in brain_files:
        digest.update(str(path.relative_to(calib_dir)).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    if FIELD_MAP_PATH.is_file():
        digest.update(hashlib.sha256(FIELD_MAP_PATH.read_bytes()).digest())

    # Lake partitions can be large. Track replacements and in-place edits via file metadata.
    lake_files = [root / "master" / "calendar.parquet"]
    for pattern in ("features/*/year=*.parquet", "features/*/year=*.meta.json", "panel/equity_daily/year=*.parquet",
                    "universe/*/year=*.parquet", "universe/*/year=*.meta.json"):
        lake_files.extend(sorted(root.glob(pattern)))
    digest.update(str(root.resolve()).encode() + b"\0")
    for path in lake_files:
        stat = path.stat()
        digest.update(repr((path.relative_to(root).as_posix(), stat.st_size, stat.st_mtime_ns,
                            stat.st_ctime_ns, stat.st_ino)).encode() + b"\0")
    return digest.hexdigest()


def open_run_file(run_dir: Path, grid_size: str, resume: bool, *, input_key: str | None = None) -> Path:
    """Open the latest checkpoint for the grid on resume if it matches the inputs, otherwise start today's file.

    Preserve today's previous non-empty checkpoint under a timestamped name. Drop a partial final line after
    resuming a checkpoint interrupted during an append.
    """
    run_dir = Path(run_dir)
    found = sorted(run_dir.glob(f"????-??-??-{grid_size}.jsonl")) if resume else []
    header = json.dumps({"inputs": input_key}) + "\n" if input_key is not None else ""
    if found and input_key is not None:
        with found[-1].open(encoding="utf-8") as previous:
            header_line = previous.readline()
        try:
            recorded = json.loads(header_line) if header_line.endswith("\n") else None
        except ValueError:
            recorded = None
        matches = isinstance(recorded, dict) and recorded.get("inputs") == input_key
        if not matches:
            print(f"{found[-1].name}: calibration inputs changed or were not recorded, starting a fresh run",
                  flush=True)
            found = []
    path = found[-1] if found else run_dir / f"{date.today().isoformat()}-{grid_size}.jsonl"
    refuse_inside_git([run_dir, path], "the calibration checkpoint")
    run_dir.mkdir(parents=True, exist_ok=True)
    if not found:
        if path.exists() and path.stat().st_size > 0:
            stamp = datetime.now().strftime("%H%M%S")
            keep = path.with_name(f"{path.stem}.{stamp}.jsonl")
            n = 1
            while keep.exists():
                keep, n = path.with_name(f"{path.stem}.{stamp}_{n}.jsonl"), n + 1
            refuse_inside_git([keep], "the calibration checkpoint backup")
            path.rename(keep)
            print(f"{path.name} kept as {keep.name} (not resumed)", flush=True)
        path.write_text(header, encoding="utf-8")
        return path
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        print(f"{path}: dropping a partial last line (interrupted write)", flush=True)
        path.write_text(text[: text.rfind("\n") + 1], encoding="utf-8")
    return path


def load_checkpoint(path: Path) -> dict[tuple[str, str], AlphaFit]:
    """{(conv_key, alpha id): fit} from a run file (one JSON line per finished pair)."""
    out: dict[tuple[str, str], AlphaFit] = {}
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        if line.strip():
            rec = json.loads(line)
            if i == 0 and "inputs" in rec:
                continue
            fit = rec["fit"]
            out[(rec["key"], rec["id"])] = AlphaFit(**{**fit, "missing": tuple(fit.get("missing", ()))})
    return out


def _checkpoint(path: Path | None, conv: Conventions, fits: list[AlphaFit]) -> None:
    if path is None:
        return
    key = conv_key(conv)
    knobs = _knobs(conv, batch2=True)
    refuse_inside_git([path], "the calibration checkpoint")
    with open(path, "a", encoding="utf-8") as f:
        for fit in fits:
            f.write(json.dumps({"key": key, "id": fit.id, "conventions": knobs,
                                "fit": asdict(fit)}) + "\n")


def _grid_jobs(
    convs: list[Conventions], ids: list[str], finished: dict[int, dict[str, AlphaFit]], workers: int, *, grouped: bool,
) -> list[list[tuple[int, Conventions, list[str]]]]:
    if not grouped:
        chunks = max(1, min(len(ids), math.ceil(2 * workers / len(convs))))
        jobs = []
        for i, conv in enumerate(convs):
            todo = [aid for aid in ids if aid not in finished[i]]
            jobs.extend([(i, conv, todo[j::chunks])] for j in range(min(chunks, len(todo))))
        return jobs

    groups = defaultdict(list)
    for i, conv in enumerate(convs):
        inputs = (conv.universe_rule, conv.price_adjustment, conv.vwap_source,
                  conv.pasteurize_inputs, conv.pasteurize_scope)
        groups[inputs].append((i, conv))
    jobs = []
    for variants in groups.values():
        variants.sort(key=lambda pair: pair[1].truncation_mode)
        for aid in ids:
            job = [(i, conv, [aid]) for i, conv in variants if aid not in finished[i]]
            if job:
                jobs.append(job)
    return jobs


def run_grid(convs: list[Conventions], ids: list[str], root: Path, files: dict[UniverseRule, dict[str, str]],
             calib_dir: Path, workers: int, *, done: dict[tuple[str, str], AlphaFit] | None = None,
             checkpoint: Path | None = None, task: Callable = _evaluate_task,
             executor: Callable = _spawn_pool,
             brain: dict[str, BrainAlpha] | None = None,
             ) -> tuple[list[tuple[Conventions, list[AlphaFit]]], dict[int, tuple]]:
    """Evaluate every convention on every alpha in a process pool: (results in grid order,
    {worker pid: (peak RSS, peak commit) MiB}).

    Pairs in ``done`` (a loaded run file) are not recomputed; each finished pair is appended to ``checkpoint``. A
    failed task is retried once, in a fresh pool after the round; a second failure stops the run (RuntimeError,
    after the running tasks finish and are checkpointed; pending ones are cancelled).
    """
    done = done or {}
    keys = [conv_key(c) for c in convs]
    by_conv = {i: {a: done[(keys[i], a)] for a in ids if (keys[i], a) in done} for i in range(len(convs))}
    tasks = _grid_jobs(convs, ids, by_conv, workers, grouped=task is _evaluate_task)
    order = {r: k for k, r in enumerate(files)}
    tasks.sort(key=lambda job: (all(c.pnl_lag != 0 for _, c, _ in job), order.get(job[0][1].universe_rule, 0)))
    peaks: dict[int, tuple] = {}
    failures: dict[int, int] = {}
    fatal: tuple[str, BaseException] | None = None
    pending, n_done = list(range(len(tasks))), 0
    saved = {k: os.environ.get(k) for k in THREAD_VARS}
    os.environ.update({k: str(max(1, (os.cpu_count() or 1) // workers)) for k in THREAD_VARS})  # read by workers
    try:
        while pending and fatal is None:
            retry = []
            with executor(max_workers=min(workers, len(pending)), initializer=_init_worker,
                          initargs=(str(root), files, str(calib_dir), brain)) as ex:
                futures = {ex.submit(_evaluate_job, tasks[t], task): t for t in pending}
                for fut in as_completed(futures):
                    if fut.cancelled():
                        continue
                    t = futures[fut]
                    job = tasks[t]
                    i, conv, part = job[0]
                    knobs = _knobs(conv, batch2=True)
                    if len(job) == 1:
                        what = f"#{i} {', '.join(f'{k}={v}' for k, v in knobs.items())} [{', '.join(part)}]"
                    else:
                        what = f"#{','.join(str(k) for k, _, _ in job)} [{part[0]}]"
                    try:
                        batch, peak, secs, pid = fut.result()
                    except Exception as e:  # noqa: BLE001 - any task failure (incl. a broken pool) gets one retry
                        failures[t] = failures.get(t, 0) + 1
                        if failures[t] > 1:
                            fatal = (what, e)
                            for f in futures:
                                f.cancel()
                        else:
                            print(f"{what} failed ({e!r}); retrying once in a fresh worker", flush=True)
                            retry.append(t)
                        continue
                    for i, fits in batch:
                        by_conv[i].update({f.id: f for f in fits})
                        _checkpoint(checkpoint, convs[i], fits)
                    peaks[pid] = tuple(max(a or 0.0, b or 0.0) for a, b in zip(peaks.get(pid, (0.0, 0.0)), peak))
                    n_done += 1
                    print(f"[{n_done}/{len(tasks)}] {what}: {sum(len(fits) for _, fits in batch)} fits in {secs:.0f} s",
                          flush=True)
            pending = retry
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    if fatal is not None:
        raise RuntimeError(f"task {fatal[0]} failed twice; finished pairs are in {checkpoint} "
                           "(rerun with --resume)") from fatal[1]
    return [(c, [by_conv[i][a] for a in ids]) for i, c in enumerate(convs)], peaks


def calibration_dir() -> Path:
    configured = os.getenv("ALPHALAB_CALIB_DIR")
    return Path(configured).expanduser() if configured else CALIB_DIR


def run(grid_size: GridSize = "full", dry_run: bool = False, workers: int | None = None,
        calib_dir: Path | None = None, conventions_path: Path = CONVENTIONS_PATH, resume: bool = False, *,
        upload: bool = True) -> int:
    """``alab sim calibrate``: grid search, acceptance, outputs. Exit code 0 when acceptance passes, else 1.

    Finished (conventions, alpha) pairs go to the run file ``alphalab/reports/calibration/<date>-<grid>.jsonl``
    (local only); ``resume`` continues the latest one instead of starting a new one.
    """
    from alphalab.build.master import _git_commit
    from alphalab.lake.client import LakeClient

    t0 = time.monotonic()
    workers = workers or default_workers()
    calib_dir = calibration_dir() if calib_dir is None else Path(calib_dir)
    if not (calib_dir / "summary.csv").exists():
        raise FileNotFoundError(f"{calib_dir}/summary.csv not found (local BRAIN calibration data)")
    temp_base = private_temp_base("the calibration universe copies")
    client = LakeClient.from_env()
    root = client.local_path("alphalab")
    input_key = _checkpoint_inputs(calib_dir, root)
    store = FeatureStore(root)
    brain = load_brain(calib_dir, store.sessions(date.min, date.max), ACCEPTANCE_BATCHES)
    base = Conventions.load(conventions_path) if grid_size == "batch2" and Path(conventions_path).is_file() else None
    convs = grid(grid_size, base=base)
    vwap_sources = {c.vwap_source for c in convs if c.execution == "vwap" or c.execution_price == "vwap"}
    if vwap_sources:
        feeds = {"_vwap_all" if source == "all" else "vwap" for source in vwap_sources}
        missing = ({"close"} | feeds) - store.fields()
        if missing:
            label = "Batch-two" if grid_size == "batch2" else grid_size
            raise ValueError(f"{label} execution data missing: {', '.join(sorted(missing))}. Build pv1 with TAQ VWAP.")
    run_file = open_run_file(client.local_path(REPORT_PREFIX.rstrip("/")), grid_size, resume, input_key=input_key)
    done = load_checkpoint(run_file)
    pending = [conv for conv, key in zip(convs, map(conv_key, convs), strict=True)
               if any((key, aid) not in done for aid in brain)]
    print(f"calibrating {len(convs)} conventions x {len(brain)} alphas on {workers} workers; run file {run_file}"
          f" ({len(done)} finished pairs reused)", flush=True)
    with tempfile.TemporaryDirectory(dir=temp_base, prefix="alab-calibrate-") as tmp:
        files = {}
        if pending:
            with _spawn_pool(max_workers=1) as ex:  # the panel scan's memory leaves with the process
                files = ex.submit(write_rule_universes, root, pending, [a.settings for a in brain.values()],
                                  Path(tmp)).result()
        results, peaks = run_grid(convs, list(brain), root, files, calib_dir, workers, done=done,
                                  checkpoint=run_file, brain=brain)
    if _checkpoint_inputs(calib_dir, root) != input_key:
        raise RuntimeError("calibration inputs changed during the run; start a fresh calibration")
    elapsed = time.monotonic() - t0
    parent = [v or 0.0 for v in _peak_memory_mb()]
    meta = {
        "grid": f"{grid_size} ({len(convs)} combinations)",
        "runtime": f"{elapsed:.0f} s ({elapsed / 60:.1f} min)",
        "workers": f"{workers} ({max(1, (os.cpu_count() or 1) // workers)} polars/numba threads each)",
        "resumed pairs": f"{len(done)} from {run_file.name}" if done else "none",
        "peak RSS / commit per worker (MiB)":
            ", ".join(f"{a:.0f}/{b:.0f}" for a, b in sorted(peaks.values())) or "n/a",
        "peak RSS / commit bound (sum of worker peaks + parent, MiB)":
            "/".join(f"{sum(v[k] for v in peaks.values()) + parent[k]:.0f}" for k in (0, 1)),
        "git commit": _git_commit(),
    }
    suffix = f"-{grid_size}" if grid_size != "full" else ""
    if dry_run and grid_size not in _SMOKE_GRIDS:
        suffix += "-dry-run"
    key = f"{REPORT_PREFIX}{date.today().isoformat()}{suffix}.md"
    code = finish(results, brain, dry_run=dry_run, conventions_path=Path(conventions_path), client=client,
                  report_key=key, meta=meta, grid_size=grid_size, upload=upload)
    location = f" (uploaded to {key})" if upload else " (local only)"
    print(f"{'PASS' if code == 0 else 'FAIL'}; report {client.local_path(key)}{location}; "
          f"{'dry run: conventions not written' if dry_run else f'conventions written to {conventions_path}'}; "
          f"{elapsed:.0f} s")
    return code
