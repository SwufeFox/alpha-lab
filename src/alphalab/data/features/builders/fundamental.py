"""Build wide tables from raw fundamental data with forward-fill."""

from __future__ import annotations

import logging
import os
from collections.abc import Collection, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import polars as pl

from alphalab.data.features.registry import _DERIVED_FORMULAS

_BASE_COLUMNS = ("as_of_date", "concept", "value")
_DEFAULT_MAX_WORKERS = min(8, max(1, os.cpu_count() or 4))


class _LazyFundamentalBatch(Mapping[str, pl.DataFrame]):
    """Memory-bounded batch view that holds sparse filings and forward-fills one field on demand."""

    def __init__(
        self,
        calendar: pl.DataFrame,
        field_to_concept: dict[str, str],
        sparse_by_concept: dict[str, dict[str, pl.DataFrame]],
    ) -> None:
        self._calendar = calendar
        self._field_to_concept = field_to_concept
        self._sparse_by_concept = sparse_by_concept

    def _materialize(self, concept: str) -> pl.DataFrame:
        sparse = self._sparse_by_concept.get(concept)
        if not sparse:
            return self._calendar
        return self._calendar.with_columns(
            self._calendar.join_asof(sparse[sid], on="Date", strategy="backward").get_column(sid)
            for sid in sorted(sparse)
        )

    def __getitem__(self, field_name: str) -> pl.DataFrame:
        concept = self._field_to_concept[field_name]
        return self._materialize(concept)

    def pop(self, field_name: str) -> pl.DataFrame:
        concept = self._field_to_concept.pop(field_name)
        df = self._materialize(concept)
        if concept not in self._field_to_concept.values():
            self._sparse_by_concept.pop(concept, None)
        return df

    def __iter__(self) -> Iterator[str]:
        return iter(self._field_to_concept)

    def __len__(self) -> int:
        return len(self._field_to_concept)


class FundamentalFeatureBuilder:
    """Reads raw fundamental parquet files and produces wide tables with forward-fill."""

    def __init__(self, data_path: str, logger: logging.Logger | None = None) -> None:
        self._data_path = Path(data_path)
        self._logger = logger or logging.getLogger(__name__)

    @staticmethod
    def _read_parquet_projected(path: Path) -> pl.DataFrame:
        """Read only the columns required for fundamental feature building."""
        schema = pl.read_parquet_schema(str(path))
        cols = list(_BASE_COLUMNS)
        if "end" in schema:
            cols.append("end")
        return pl.read_parquet(str(path), columns=cols)

    @staticmethod
    def _deduplicate_concept(df: pl.DataFrame, security_id: str) -> pl.DataFrame:
        """Apply point-in-time deduplication and monotonic end-date rules for one concept."""
        if "end" in df.columns:
            # An amendment to an older period must not supersede a newer period.
            deduped = (
                df.sort("as_of_date", "end", maintain_order=True)
                .unique("as_of_date", keep="last", maintain_order=True)
                .filter(pl.col("end").to_physical() == pl.col("end").to_physical().cum_max())
            )
        else:
            deduped = df.unique("as_of_date", keep="last").sort("as_of_date")
        return deduped.select(
            pl.col("as_of_date").alias("Date").set_sorted(),
            pl.col("value").cast(pl.Float64).alias(security_id),
        )

    def _read_concepts(
        self, security_id: str, concepts: Collection[str]
    ) -> tuple[str, dict[str, pl.DataFrame]]:
        """Read multiple concepts for one security in a single projected Parquet pass."""
        path = (
            self._data_path / "data" / "raw" / "fundamental" / security_id / "fundamental.parquet"
        )
        if not path.exists():
            return security_id, {}
        try:
            df = self._read_parquet_projected(path)
            filtered = df.filter(pl.col("concept").is_in(concepts))
            if len(filtered) == 0:
                return security_id, {}
            if filtered.schema["as_of_date"] == pl.String:
                filtered = filtered.with_columns(pl.col("as_of_date").str.to_date())
            filtered = filtered.filter(pl.col("value").cast(pl.Float64).is_finite())
            if len(filtered) == 0:
                return security_id, {}
            if "end" in filtered.columns:
                end = pl.col("end")
                end = (
                    end.str.to_date()
                    if filtered.schema["end"] == pl.String
                    else end.cast(pl.Date)
                )
                filtered = filtered.with_columns(
                    end.fill_null(pl.col("as_of_date")).alias("end")
                ).filter(pl.col("end") <= pl.col("as_of_date"))
                if len(filtered) == 0:
                    return security_id, {}

            concept_dfs: dict[str, pl.DataFrame] = {}
            for (concept_name,), group in filtered.partition_by(
                "concept", as_dict=True, maintain_order=True
            ).items():
                result = self._deduplicate_concept(group, security_id)
                if len(result) > 0:
                    concept_dfs[concept_name] = result
            return security_id, concept_dfs
        except MemoryError:
            raise
        except Exception as exc:
            self._logger.warning(f"Failed reading {path}: {exc}")
            return security_id, {}

    def _read_concept(
        self, security_id: str, concept: str
    ) -> tuple[str, pl.DataFrame | None]:
        """Read a single concept for one security, returning (as_of_date, value)."""
        sid, concept_dfs = self._read_concepts(security_id, (concept,))
        return sid, concept_dfs.get(concept)

    def build_raw_batch(
        self,
        field_concepts: Sequence[tuple[str, str]],
        trading_days: list[date],
        security_ids: list[str],
    ) -> Mapping[str, pl.DataFrame]:
        """Read sparse filings for multiple raw fundamental concepts in one Parquet pass
        and materialize each forward-filled wide table lazily on access."""
        if not field_concepts:
            return {}

        calendar = pl.DataFrame({"Date": pl.Series(trading_days, dtype=pl.Date)}).sort("Date")
        field_to_concept: dict[str, str] = {}
        sparse_by_concept: dict[str, dict[str, pl.DataFrame]] = {}
        for field_name, concept in field_concepts:
            field_to_concept[field_name] = concept
            sparse_by_concept.setdefault(concept, {})

        requested_concepts = tuple(sparse_by_concept)

        with ThreadPoolExecutor(max_workers=_DEFAULT_MAX_WORKERS) as pool:
            futures = {
                pool.submit(
                    self._read_concepts, sid, requested_concepts
                ): sid
                for sid in security_ids
            }
            for future in as_completed(futures):
                sid, concept_dfs = future.result()
                for concept, df in concept_dfs.items():
                    sparse_by_concept[concept][sid] = df

        return _LazyFundamentalBatch(calendar, field_to_concept, sparse_by_concept)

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

        with ThreadPoolExecutor(max_workers=_DEFAULT_MAX_WORKERS) as pool:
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
                return pl.when(rhs.is_finite() & (rhs != 0)).then(lhs / rhs).otherwise(None)
            if op == "+":
                return lhs + rhs
            if op == "-":
                return lhs - rhs
            raise ValueError(f"Unknown derived field operation: {op}")

        return merged.select("Date", *[expression(sid).alias(sid) for sid in sids])

    def _empty_wide(self, trading_days: list[date]) -> pl.DataFrame:
        """Return a timestamp-only DataFrame (used when no common sids exist)."""
        return pl.DataFrame({"Date": pl.Series(trading_days, dtype=pl.Date)}).sort("Date")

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
