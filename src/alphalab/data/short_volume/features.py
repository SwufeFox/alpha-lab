"""Build strictly PIT wide Polars / Arrow IPC matrices from FINRA RegSHO data."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

import polars as pl

SHORT_VOLUME_FIELDS: tuple[str, ...] = (
    "finra_short_vol",
    "finra_short_exempt_vol",
    "finra_total_vol",
    "finra_short_ratio",
    "finra_short_exempt_ratio",
    "finra_short_ratio_z20",
    "finra_short_ratio_chg5",
)


def _empty_calendar(trading_days: Sequence[date]) -> pl.DataFrame:
    return pl.DataFrame({"Date": pl.Series(list(trading_days), dtype=pl.Date)}).sort("Date")


def _pivot_to_calendar(
    df: pl.DataFrame,
    calendar: pl.DataFrame,
    id_col: str,
    value_col: str,
    ordered_ids: list[str],
) -> pl.DataFrame:
    """Pivot long (date, id, value) onto exact calendar dates without forward-fill."""
    if len(df) == 0 or not ordered_ids:
        return calendar.clone()

    pivoted = (
        df.select(
            pl.col("date").cast(pl.Date).alias("Date"),
            pl.col(id_col).cast(pl.String),
            pl.col(value_col).cast(pl.Float64),
        )
        .pivot(on=id_col, index="Date", values=value_col, aggregate_function="sum")
    )
    aligned = calendar.join(pivoted, on="Date", how="left", maintain_order="left")
    present = [sid for sid in ordered_ids if sid in aligned.columns]
    if not present:
        return calendar.clone()
    return aligned.select("Date", *[pl.col(sid).cast(pl.Float64) for sid in present])


def build_short_volume_features(
    long_df: pl.DataFrame,
    trading_days: Sequence[date],
    security_ids: Sequence[str],
    symbol_to_sid: Mapping[str, str] | None = None,
    id_col: str = "symbol",
    z_window: int = 20,
    z_min_samples: int = 10,
    chg_window: int = 5,
) -> dict[str, pl.DataFrame]:
    """Build all 7 strictly PIT FINRA short-volume wide matrices (Date x security_id).

    PIT discipline:
        - Each FINRA record aligns strictly on exact trade date ``Date == date``.
        - No forward-fill across missing trading dates.
        - ``finra_short_ratio_z20`` and ``finra_short_ratio_chg5`` are strictly
          backward-looking (causal) along the sorted trading calendar.
    """
    calendar = _empty_calendar(trading_days)
    ordered_ids = sorted(set(security_ids))
    if len(long_df) == 0 or not ordered_ids or len(calendar) == 0:
        return {name: calendar.clone() for name in SHORT_VOLUME_FIELDS}

    df = long_df
    if df.schema["date"] == pl.String:
        df = df.with_columns(pl.col("date").str.to_date())

    target_col = id_col
    if symbol_to_sid is not None:
        normalized_map = {k.strip().upper(): str(v) for k, v in symbol_to_sid.items()}
        df = df.with_columns(
            pl.col(id_col)
            .cast(pl.String)
            .str.strip_chars()
            .str.to_uppercase()
            .replace_strict(normalized_map, default=None)
            .alias("security_id")
        ).filter(pl.col("security_id").is_not_null())
        target_col = "security_id"
    else:
        df = df.with_columns(pl.col(id_col).cast(pl.String))

    df = df.filter(pl.col(target_col).is_in(ordered_ids))
    if len(df) == 0:
        return {name: calendar.clone() for name in SHORT_VOLUME_FIELDS}

    short_vol = _pivot_to_calendar(df, calendar, target_col, "short_vol", ordered_ids)
    short_exempt_vol = _pivot_to_calendar(df, calendar, target_col, "short_exempt_vol", ordered_ids)
    total_vol = _pivot_to_calendar(df, calendar, target_col, "total_vol", ordered_ids)

    value_cols = [c for c in total_vol.columns if c != "Date"]
    if not value_cols:
        return {name: calendar.clone() for name in SHORT_VOLUME_FIELDS}

    # Compute safe ratios on exact-aligned wide matrices
    ratio_src = short_vol.select("Date", *[pl.col(c).alias(f"{c}__sv") for c in value_cols]).join(
        short_exempt_vol.select("Date", *[pl.col(c).alias(f"{c}__sev") for c in value_cols]),
        on="Date",
        how="left",
    ).join(
        total_vol.select("Date", *[pl.col(c).alias(f"{c}__tv") for c in value_cols]),
        on="Date",
        how="left",
    )

    short_ratio = ratio_src.select(
        "Date",
        *[
            pl.when(pl.col(f"{c}__tv").is_finite() & (pl.col(f"{c}__tv") > 0))
            .then(pl.col(f"{c}__sv") / pl.col(f"{c}__tv"))
            .otherwise(None)
            .alias(c)
            for c in value_cols
        ],
    )

    short_exempt_ratio = ratio_src.select(
        "Date",
        *[
            pl.when(pl.col(f"{c}__tv").is_finite() & (pl.col(f"{c}__tv") > 0))
            .then(pl.col(f"{c}__sev") / pl.col(f"{c}__tv"))
            .otherwise(None)
            .alias(c)
            for c in value_cols
        ],
    )

    # Strictly causal rolling z-score and 5-day change on short_ratio
    z_exprs = []
    for c in value_cols:
        col = pl.col(c)
        mean = col.rolling_mean(window_size=z_window, min_samples=z_min_samples)
        std = col.rolling_std(window_size=z_window, min_samples=z_min_samples)
        z_exprs.append(
            pl.when(col.is_finite() & std.is_finite() & (std > 0))
            .then((col - mean) / std)
            .otherwise(None)
            .alias(c)
        )
    short_ratio_z20 = short_ratio.select("Date", *z_exprs)

    short_ratio_chg5 = short_ratio.select(
        "Date",
        *[(pl.col(c) - pl.col(c).shift(chg_window)).alias(c) for c in value_cols],
    )

    return {
        "finra_short_vol": short_vol,
        "finra_short_exempt_vol": short_exempt_vol,
        "finra_total_vol": total_vol,
        "finra_short_ratio": short_ratio,
        "finra_short_exempt_ratio": short_exempt_ratio,
        "finra_short_ratio_z20": short_ratio_z20,
        "finra_short_ratio_chg5": short_ratio_chg5,
    }


class ShortVolumeFeatureBuilder:
    """Reads raw FINRA short-volume parquet under data_path and builds wide tables."""

    def __init__(self, data_path: str | Path, logger: logging.Logger | None = None) -> None:
        self._data_path = Path(data_path)
        self._logger = logger or logging.getLogger(__name__)

    def _read_raw(self) -> pl.DataFrame | None:
        single = self._data_path / "data" / "raw" / "short_volume" / "short_volume.parquet"
        if single.is_file():
            try:
                return pl.read_parquet(str(single))
            except Exception as exc:
                self._logger.warning(f"Failed reading {single}: {exc}")
                return None

        raw_dir = self._data_path / "data" / "raw" / "short_volume"
        if raw_dir.is_dir():
            files = sorted(raw_dir.glob("*.parquet"))
            if files:
                try:
                    return pl.concat([pl.read_parquet(str(f)) for f in files], how="vertical")
                except Exception as exc:
                    self._logger.warning(f"Failed reading {raw_dir}: {exc}")
                    return None
        return None

    def build_batch(
        self,
        field_names: Sequence[str],
        trading_days: Sequence[date],
        security_ids: Sequence[str],
        symbol_to_sid: Mapping[str, str] | None = None,
    ) -> dict[str, pl.DataFrame]:
        if not field_names:
            return {}
        raw = self._read_raw()
        if raw is None or len(raw) == 0:
            cal = _empty_calendar(trading_days)
            return {name: cal.clone() for name in field_names}

        id_col = "security_id" if "security_id" in raw.columns else "symbol"
        effective_map = None if id_col == "security_id" else symbol_to_sid
        all_built = build_short_volume_features(
            raw,
            trading_days=trading_days,
            security_ids=security_ids,
            symbol_to_sid=effective_map,
            id_col=id_col,
        )
        return {name: all_built[name] for name in field_names}
