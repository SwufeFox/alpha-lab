"""Build wide tables from raw fundamental data with forward-fill."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import polars as pl

from alphalab.data.features.registry import _DERIVED_FORMULAS


class FundamentalFeatureBuilder:
    """Reads raw fundamental parquet files and produces wide tables with forward-fill."""

    def __init__(self, data_path: str, logger: logging.Logger | None = None) -> None:
        self._data_path = Path(data_path)
        self._logger = logger or logging.getLogger(__name__)

    def _read_concept(
        self, security_id: str, concept: str
    ) -> tuple[str, pl.DataFrame | None]:
        """Read a single concept for one security, returning (as_of_date, value)."""
        path = (
            self._data_path / "data" / "raw" / "fundamental" / security_id / "fundamental.parquet"
        )
        if not path.exists():
            return security_id, None
        try:
            df = pl.read_parquet(str(path))
            if df.schema["as_of_date"] == pl.String:
                df = df.with_columns(pl.col("as_of_date").str.to_date())
            filtered = df.filter(pl.col("concept") == concept)
            if len(filtered) == 0:
                return security_id, None
            filtered = filtered.filter(pl.col("value").cast(pl.Float64).is_finite())
            if "end" in filtered.columns:
                end = pl.col("end")
                end = end.str.to_date() if filtered.schema["end"] == pl.String else end.cast(pl.Date)
                filtered = filtered.with_columns(
                    end.fill_null(pl.col("as_of_date")).alias("end")
                ).filter(pl.col("end") <= pl.col("as_of_date"))
                # An amendment to an older period must not supersede a newer period.
                filtered = (
                    filtered.sort("as_of_date", "end", maintain_order=True)
                    .unique("as_of_date", keep="last", maintain_order=True)
                    .filter(pl.col("end").to_physical() == pl.col("end").to_physical().cum_max())
                )
            else:
                filtered = filtered.unique("as_of_date", keep="last").sort("as_of_date")
            result = filtered.select(
                pl.col("as_of_date").alias("Date").set_sorted(),
                pl.col("value").cast(pl.Float64).alias(security_id),
            )
            return security_id, result
        except Exception as exc:
            self._logger.debug(f"Failed reading {path} for {concept}: {exc}")
            return security_id, None

    def build_raw(
        self,
        field_name: str,
        concept: str,
        trading_days: list[date],
        security_ids: list[str],
    ) -> pl.DataFrame:
        """Build wide table for a raw fundamental concept with forward-fill."""
        calendar = pl.DataFrame({"Date": pl.Series(trading_days, dtype=pl.Date)}).sort("Date")
        results: dict[str, pl.Series] = {}

        with ThreadPoolExecutor(max_workers=20) as pool:
            futures = {
                pool.submit(self._read_concept, sid, concept): sid
                for sid in security_ids
            }
            for future in as_completed(futures):
                sid, df = future.result()
                if df is not None and len(df) > 0:
                    results[sid] = calendar.join_asof(df, on="Date", strategy="backward").get_column(sid)

        return calendar.with_columns(results[sid] for sid in sorted(results))

    # ── Arithmetic helpers ──

    @staticmethod
    def _common_sids(security_ids: list[str], *dfs: pl.DataFrame) -> list[str]:
        """Return security_ids present in all DataFrames."""
        common = set(security_ids)
        for df in dfs:
            common &= set(df.columns)
        common.discard("Date")
        return sorted(common)

    @staticmethod
    def _binop(a: pl.DataFrame, b: pl.DataFrame, sids: list[str], op: str) -> pl.DataFrame:
        """Align operands by Date and apply one step of a derived formula."""
        lhs_suffix, rhs_suffix = ("_num", "_den") if op == "/" else ("", "_b")
        merged = a.select("Date", *[pl.col(c).alias(f"{c}{lhs_suffix}") for c in sids]).join(
            b.select("Date", *[pl.col(c).alias(f"{c}{rhs_suffix}") for c in sids]),
            on="Date",
            how="left",
        )

        def expression(sid: str) -> pl.Expr:
            lhs = pl.col(f"{sid}{lhs_suffix}")
            rhs = pl.col(f"{sid}{rhs_suffix}")
            if op == "/":
                return pl.when(rhs != 0).then(lhs / rhs).otherwise(None)
            if op == "+":
                return lhs + rhs
            if op == "-":
                return lhs - rhs
            raise ValueError(f"Unknown derived field operation: {op}")

        return merged.select("Date", *[expression(sid).alias(sid) for sid in sids])

    def _empty_wide(self, trading_days: list[date]) -> pl.DataFrame:
        """Return a timestamp-only DataFrame (used when no common sids exist)."""
        return pl.DataFrame({"Date": trading_days})

    # ── Derived field builder ──

    def build_derived(
        self,
        field_name: str,
        built: dict[str, pl.DataFrame],
        trading_days: list[date],
        security_ids: list[str],
    ) -> pl.DataFrame:
        """Build derived fundamental fields from already-built dependencies."""

        if field_name in _DERIVED_FORMULAS:
            dependencies, operations = _DERIVED_FORMULAS[field_name]
            result, *remaining = (built[key] for key in dependencies)
            sids = self._common_sids(security_ids, result, *remaining)
            if not sids:
                return self._empty_wide(trading_days)
            for op, operand in zip(operations, remaining, strict=True):
                result = self._binop(result, operand, sids, op)
            return result

        # QoQ growth approximation
        if field_name == "sales_growth":
            sales = built["sales"]
            cols = [c for c in sales.columns if c != "Date" and c in set(security_ids)]
            if not cols:
                return self._empty_wide(trading_days)
            return sales.select(
                "Date",
                *[(pl.col(c) / pl.col(c).shift(63) - 1).alias(c) for c in cols],
            )

        raise ValueError(f"Unknown derived field: {field_name}")
