"""Build wide tables from raw daily ticks data."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import polars as pl


class TicksFeatureBuilder:
    """Reads raw ticks parquet files and produces wide (time × security_id) tables."""

    def __init__(self, data_path: str, logger: logging.Logger | None = None) -> None:
        self._data_path = Path(data_path)
        self._logger = logger or logging.getLogger(__name__)

    def _read_columns(
        self,
        security_id: str,
        columns: Sequence[str],
        calendar: pl.DataFrame,
    ) -> tuple[str, dict[str, pl.Series] | None]:
        """Read requested columns from one security's ticks file and align once to calendar."""
        path = self._data_path / "data" / "raw" / "ticks" / "daily" / security_id / "ticks.parquet"
        if not path.exists():
            return security_id, None
        read_cols = ["timestamp", *(c for c in columns if c != "timestamp")]
        try:
            try:
                df = pl.read_parquet(str(path), columns=read_cols)
            except pl.exceptions.ColumnNotFoundError:
                schema = pl.read_parquet_schema(str(path))
                if "timestamp" not in schema:
                    return security_id, None
                present = [c for c in columns if c != "timestamp" and c in schema]
                if not present:
                    return security_id, None
                df = pl.read_parquet(str(path), columns=["timestamp", *present])

            if len(df) == 0:
                return security_id, None
            if df.schema["timestamp"] == pl.String:
                df = df.with_columns(pl.col("timestamp").str.to_date())
            df = df.rename({"timestamp": "Date"})

            aligned = calendar.join(df, on="Date", how="left", maintain_order="left")
            if len(aligned) != len(calendar):
                df = df.unique("Date", keep="last", maintain_order=True)
                aligned = calendar.join(df, on="Date", how="left", maintain_order="left")

            series_by_col = {
                col: aligned.get_column(col).alias(security_id)
                for col in aligned.columns
                if col != "Date"
            }
            return security_id, series_by_col
        except MemoryError:
            raise
        except Exception as exc:
            self._logger.debug(f"Failed reading {path}: {exc}")
            return security_id, None

    def build_direct_batch(
        self,
        field_columns: Sequence[tuple[str, str]],
        trading_days: list[date],
        security_ids: list[str],
    ) -> dict[str, pl.DataFrame]:
        """Build wide tables for multiple direct ticks columns in one Parquet pass per security."""
        if not field_columns:
            return {}

        calendar = pl.DataFrame({"Date": pl.Series(trading_days, dtype=pl.Date)}).sort("Date")
        unique_cols = tuple(dict.fromkeys(col for _, col in field_columns))
        col_series: dict[str, dict[str, pl.Series]] = {col: {} for col in unique_cols}

        with ThreadPoolExecutor(max_workers=20) as pool:
            futures = {
                pool.submit(self._read_columns, sid, unique_cols, calendar): sid
                for sid in security_ids
            }
            for future in as_completed(futures):
                sid, series_by_col = future.result()
                if series_by_col:
                    for col, series in series_by_col.items():
                        col_series[col][sid] = series

        assembled: dict[str, pl.DataFrame] = {}
        for col in unique_cols:
            series_map = col_series.pop(col)
            if series_map:
                assembled[col] = calendar.with_columns(
                    series_map[sid] for sid in sorted(series_map)
                )
            else:
                assembled[col] = calendar

        return {field_name: assembled[ticks_column] for field_name, ticks_column in field_columns}

    def build_direct(
        self,
        field_name: str,
        ticks_column: str,
        trading_days: list[date],
        security_ids: list[str],
    ) -> pl.DataFrame:
        """Build wide table for a direct ticks column (close, open, etc.)."""
        return self.build_direct_batch(
            [(field_name, ticks_column)], trading_days, security_ids
        )[field_name]

    @staticmethod
    def _value_cols(df: pl.DataFrame, security_ids: list[str]) -> list[str]:
        """Return columns present in both the DataFrame and security_ids list."""
        sid_set = set(security_ids)
        return [c for c in df.columns if c != "Date" and c in sid_set]

    def build_computed(
        self,
        field_name: str,
        built: dict[str, pl.DataFrame],
        trading_days: list[date],
        security_ids: list[str],
    ) -> pl.DataFrame:
        """Build computed ticks-derived fields (returns, adv20, cap, split)."""
        if field_name == "returns":
            close = built["close"]
            cols = self._value_cols(close, security_ids)
            return close.select(
                "Date",
                *[(pl.col(c) / pl.col(c).shift(1) - 1).alias(c) for c in cols],
            )

        if field_name == "adv20":
            volume = built["volume"]
            cols = self._value_cols(volume, security_ids)
            return volume.select(
                "Date",
                *[pl.col(c).rolling_mean(window_size=20).alias(c) for c in cols],
            )

        if field_name == "cap":
            close = built["close"]
            sharesout = built["sharesout"]
            common_sids = sorted(
                set(close.columns) & set(sharesout.columns) - {"Date"}
            )
            if not common_sids:
                return pl.DataFrame({"Date": trading_days})
            merged = close.select("Date", *common_sids).join(
                sharesout.select("Date", *[pl.col(c).alias(f"{c}_so") for c in common_sids]),
                on="Date",
                how="left",
            )
            return merged.select(
                "Date",
                *[(pl.col(c) * pl.col(f"{c}_so")).alias(c) for c in common_sids],
            )

        if field_name == "split":
            # Stub: return 1.0 for all
            calendar = pl.DataFrame({"Date": trading_days})
            return calendar.with_columns([pl.lit(1.0).alias(sid) for sid in security_ids])

        raise ValueError(f"Unknown computed ticks field: {field_name}")
