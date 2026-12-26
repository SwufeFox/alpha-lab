"""AlphaLab client - main entry point for financial data access (local-only)."""

from __future__ import annotations

import ast
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
import os
import threading
from typing import TYPE_CHECKING

import polars as pl

_UNIVERSE_SID_CACHE_MAX = 64

from alphalab.api.data.calendar_master import CalendarMaster
from alphalab.api.data.security_master import SecurityMaster
from alphalab.api.exceptions import (
    ConfigurationError,
    DataNotFoundError,
    StorageError,
    ValidationError,
)
from alphalab.api.backend import StorageBackend
from alphalab.api.types import SecurityInfo

if TYPE_CHECKING:
    from collections.abc import Sequence


def _date_bounds(start: date | str | None, end: date | str | None) -> tuple[date, date]:
    if isinstance(start, str):
        start = date.fromisoformat(start)
    if isinstance(end, str):
        end = date.fromisoformat(end)
    return start or date(2000, 1, 1), end or date.today() - timedelta(days=1)


class AlphaLabClient:
    """Client for accessing pre-built feature wide tables.

    Example:
        ```python
        client = AlphaLabClient(data_path="/path/to/data")

        # Look up a symbol
        info = client.lookup("AAPL")

        # Get feature data
        df = client.get("close", symbols=["AAPL", "MSFT"], start="2024-01-01")
        ```
    """

    def __init__(self, data_path: str, max_concurrency: int = 10) -> None:
        if not data_path:
            raise ConfigurationError("data_path is required")
        if (
            isinstance(max_concurrency, bool)
            or not isinstance(max_concurrency, int)
            or max_concurrency < 1
        ):
            raise ConfigurationError("max_concurrency must be an integer >= 1")

        self._max_concurrency = max_concurrency
        self._storage = StorageBackend(data_path=data_path)
        self._security_master = SecurityMaster(self._storage)
        self._calendar_master = CalendarMaster(self._storage)
        self._cache_lock = threading.Lock()
        self._universe_cache: dict[str, tuple[tuple[int, int], tuple[str, ...]]] = {}
        self._universe_sid_cache: OrderedDict[
            tuple[str, date], tuple[tuple[int, int], dict[str, str]]
        ] = OrderedDict()

    def _universe_file_sig(self, name: str) -> tuple[int, int] | None:
        """Return (st_mtime_ns, st_size) for a local universe parquet, or None if unavailable."""
        resolve = getattr(self._storage, "_resolve_path", None)
        if resolve is None:
            return None
        try:
            st = os.stat(resolve(f"data/meta/universe/{name}.parquet"))
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    @property
    def security_master(self) -> SecurityMaster:
        """Access security master for direct lookups."""
        return self._security_master

    @property
    def calendar_master(self) -> CalendarMaster:
        """Access calendar master for trading day lookups."""
        return self._calendar_master

    def lookup(self, identifier: str, as_of: date | None = None) -> SecurityInfo | None:
        """Look up symbol/identifier to SecurityInfo.

        Args:
            identifier: Symbol, CIK, or security_id
            as_of: Point-in-time date (auto for single-match symbols)

        Returns:
            SecurityInfo if found, None otherwise
        """
        return self._security_master.resolve(identifier, as_of)

    def _resolve_sid_to_symbol(
        self,
        symbols: Sequence[str] | None,
        universe: str | None,
        as_of: date,
    ) -> dict[str, str] | None:
        """Resolve universe or symbol list to a security_id -> symbol mapping."""
        sig: tuple[int, int] | None = None
        if universe:
            cache_key = (universe, as_of)
            sig = self._universe_file_sig(universe)
            with self._cache_lock:
                entry = self._universe_sid_cache.get(cache_key)
                if entry is not None and sig is not None and entry[0] == sig:
                    self._universe_sid_cache.move_to_end(cache_key)
                    return dict(entry[1])
            symbol_list = self.universe(universe)
            sig = self._universe_file_sig(universe)
        elif symbols is not None:
            symbol_list = list(symbols)
        else:
            return None

        sid_to_symbol: dict[str, str] = {}
        for sym in symbol_list:
            info = self._security_master.resolve(sym, as_of=as_of)
            if info is not None:
                sid_to_symbol[info.security_id] = sym

        if universe and sig is not None:
            with self._cache_lock:
                cache_key = (universe, as_of)
                self._universe_sid_cache[cache_key] = (sig, sid_to_symbol)
                self._universe_sid_cache.move_to_end(cache_key)
                while len(self._universe_sid_cache) > _UNIVERSE_SID_CACHE_MAX:
                    self._universe_sid_cache.popitem(last=False)
            return dict(sid_to_symbol)
        return sid_to_symbol

    def _get_field(
        self,
        field: str,
        start: date,
        end: date,
        sid_to_symbol: dict[str, str] | None,
    ) -> pl.DataFrame:
        """Load a single feature wide table using a pre-resolved symbol mapping."""
        from alphalab.data.features.registry import VALID_FIELD_NAMES

        if field not in VALID_FIELD_NAMES:
            raise ValidationError(
                f"Unknown feature field: '{field}'. "
                f"Valid fields: {sorted(VALID_FIELD_NAMES)[:10]}..."
            )

        # Scan feature file lazily and inspect schema once
        path = f"data/features/{field}.arrow"
        lf = self._storage.scan_ipc(path)
        try:
            schema = lf.collect_schema()
        except Exception as e:
            raise StorageError("scan_ipc", path, e) from e

        available_cols = set(schema.names())
        if "Date" not in available_cols:
            raise pl.exceptions.ColumnNotFoundError("Date")

        # Project requested security_id columns before collecting rows
        rename_map: dict[str, str] | None = None
        if sid_to_symbol is not None:
            sid_cols = [sid for sid in sid_to_symbol if sid in available_cols]
            if not sid_cols:
                raise DataNotFoundError("features", f"field={field}")
            lf = lf.select("Date", *sid_cols)
            rename_map = {sid: sid_to_symbol[sid] for sid in sid_cols}

        # Inspect Date column first to slice sorted tables without full-width filter/sort
        try:
            date_expr = (
                pl.col("Date").str.to_date()
                if schema["Date"] == pl.String
                else pl.col("Date")
            )
            date_col = lf.select(date_expr).collect().to_series()

            if (
                date_col.dtype == pl.Date
                and date_col.null_count() == 0
                and date_col.is_sorted()
            ):
                lo = int(date_col.search_sorted(start, side="left"))
                hi = int(date_col.search_sorted(end, side="right"))
                lf = lf.slice(lo, max(0, hi - lo))
                if schema["Date"] == pl.String:
                    lf = lf.with_columns(pl.col("Date").str.to_date())
                if rename_map is not None:
                    lf = lf.rename(rename_map)
            else:
                if schema["Date"] == pl.String:
                    lf = lf.with_columns(pl.col("Date").str.to_date())
                lf = lf.filter(
                    (pl.col("Date") >= start) & (pl.col("Date") <= end)
                )
                if rename_map is not None:
                    lf = lf.rename(rename_map)
                lf = lf.sort("Date")

            return lf.collect()
        except (
            pl.exceptions.ColumnNotFoundError,
            pl.exceptions.ComputeError,
            pl.exceptions.DuplicateError,
            pl.exceptions.InvalidOperationError,
            pl.exceptions.SchemaError,
        ):
            raise
        except Exception as e:
            raise StorageError("scan_ipc", path, e) from e

    def get(
        self,
        field: str,
        symbols: Sequence[str] | None = None,
        universe: str | None = None,
        start: date | str | None = None,
        end: date | str | None = None,
    ) -> pl.DataFrame:
        """Get pre-built feature wide table.

        Args:
            field: Feature field name (e.g., "close", "assets", "returns")
            symbols: Symbol(s) to include (columns). If None, all columns returned.
            universe: Universe name to resolve symbols from (e.g., "top3000")
            start: Start date filter
            end: End date filter

        Returns:
            Wide DataFrame with Date + symbol columns
        """
        from alphalab.data.features.registry import VALID_FIELD_NAMES

        if field not in VALID_FIELD_NAMES:
            raise ValidationError(
                f"Unknown feature field: '{field}'. "
                f"Valid fields: {sorted(VALID_FIELD_NAMES)[:10]}..."
            )

        start, end = _date_bounds(start, end)
        sid_to_symbol = self._resolve_sid_to_symbol(symbols, universe, as_of=start)
        return self._get_field(field, start=start, end=end, sid_to_symbol=sid_to_symbol)

    def _extract_field_refs(self, expr: str) -> set[str]:
        """Parse expression AST to find field names that need auto-loading."""
        from alphalab.data.features.registry import VALID_FIELD_NAMES
        import alphalab.dsl.operators as operators

        tree = ast.parse(expr, mode="exec")
        names: set[str] = set()
        assigned: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                names.add(node.id)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        assigned.add(t.id)

        op_names = {n for n in dir(operators) if not n.startswith("_")}
        builtins = {"abs", "min", "max", "log", "sqrt", "sign"}
        return (names & VALID_FIELD_NAMES) - assigned - op_names - builtins

    def query(
        self,
        expr: str,
        symbols: Sequence[str] | None = None,
        universe: str | None = None,
        start: date | str | None = None,
        end: date | str | None = None,
    ) -> pl.DataFrame:
        """Evaluate multi-line alpha expression with auto-field loading.

        Fields referenced in the expression are automatically loaded via get().
        Supports variable assignment and semicolons for multi-statement expressions.

        Args:
            expr: Alpha expression (e.g., "rank(-ts_delta(close, 5))")
            symbols: Symbol(s) to include
            universe: Universe name to resolve symbols from
            start: Start date filter
            end: End date filter

        Returns:
            Wide DataFrame with Date + symbol columns
        """
        from alphalab.dsl import compute

        start, end = _date_bounds(start, end)

        # Auto-detect field references
        fields = self._extract_field_refs(expr)
        sorted_fields = sorted(fields)

        # Resolve universe and symbol mapping once across all fields
        sid_to_symbol = (
            self._resolve_sid_to_symbol(symbols, universe, as_of=start)
            if sorted_fields
            else None
        )

        # Load each field (concurrently when multiple fields and max_concurrency > 1)
        if len(sorted_fields) <= 1 or self._max_concurrency <= 1:
            variables: dict[str, pl.DataFrame] = {
                f: self._get_field(
                    f, start=start, end=end, sid_to_symbol=sid_to_symbol
                )
                for f in sorted_fields
            }
        else:
            max_workers = min(self._max_concurrency, len(sorted_fields))
            loaded: dict[str, pl.DataFrame] = {}
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(
                        self._get_field,
                        f,
                        start=start,
                        end=end,
                        sid_to_symbol=sid_to_symbol,
                    ): f
                    for f in sorted_fields
                }
                try:
                    for future in as_completed(futures):
                        loaded[futures[future]] = future.result()
                except BaseException:
                    for pending in futures:
                        pending.cancel()
                    raise
            variables = {f: loaded[f] for f in sorted_fields}

        return compute(expr, **variables)

    def universe(self, name: str = "top3000") -> list[str]:
        """Load universe of symbols."""
        sig = self._universe_file_sig(name)
        with self._cache_lock:
            entry = self._universe_cache.get(name)
            if entry is not None and sig is not None and entry[0] == sig:
                return list(entry[1])

        path = f"data/meta/universe/{name}.parquet"
        try:
            df = self._storage.read_parquet(path, columns=["symbol"])
            symbols = tuple(df["symbol"].unique(maintain_order=True).to_list())
        except Exception as e:
            raise DataNotFoundError("universe", name) from e

        sig = self._universe_file_sig(name)
        with self._cache_lock:
            stale = [k for k in self._universe_sid_cache if k[0] == name]
            for k in stale:
                del self._universe_sid_cache[k]
            if sig is not None:
                self._universe_cache[name] = (sig, symbols)
            else:
                self._universe_cache.pop(name, None)
        return list(symbols)

    def clear_cache(self) -> None:
        """Clear cached universe symbol lists and resolved security mappings."""
        with self._cache_lock:
            self._universe_cache.clear()
            self._universe_sid_cache.clear()

    def close(self) -> None:
        """Clean up resources."""
        self.clear_cache()

    def __enter__(self) -> AlphaLabClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
