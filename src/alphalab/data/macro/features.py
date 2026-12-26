"""Build strictly PIT macro regime tables and broadcast wide matrices from FRED data."""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

import polars as pl

from alphalab.data.macro.client import FRED_SERIES_BY_FIELD, FRED_SERIES_SPECS

MACRO_RAW_FIELDS: tuple[str, ...] = tuple(spec.field_name for spec in FRED_SERIES_SPECS)

MACRO_FIELDS: tuple[str, ...] = (
    "fred_hy_oas",
    "fred_ig_oas",
    "fred_t10y2y",
    "fred_t10y3m",
    "fred_dff",
    "fred_t10yie",
    "fred_dtwexbgs",
    "fred_walcl",
    "fred_tga",
    "fred_rrp",
    "fred_net_usd_liq",
    "fred_nfci",
)


def _empty_calendar(trading_days: Sequence[date]) -> pl.DataFrame:
    return pl.DataFrame({"Date": pl.Series(list(trading_days), dtype=pl.Date)}).sort("Date")


def build_macro_table(
    long_df: pl.DataFrame,
    trading_days: Sequence[date],
    lag_overrides: Mapping[str, int] | None = None,
) -> pl.DataFrame:
    """Align FRED macro series onto ``trading_days`` strictly by PIT ``as_of_date``.

    PIT discipline:
        - If ``as_of_date`` is present in ``long_df`` and no override is supplied for
          a field, uses ``as_of_date`` directly.
        - If ``observation_date`` is present and ``as_of_date`` is absent (or an
          override is supplied in ``lag_overrides``), computes
          ``as_of_date = observation_date + pit_lag_days``.
        - Joins backward (`as_of_date <= Date`) so future releases are never visible.
        - Computes ``fred_net_usd_liq = (fred_walcl - fred_tga) / 1000.0 - fred_rrp``
          (Billions USD) strictly AFTER individual lagged alignment.
    """
    calendar = _empty_calendar(trading_days)
    if len(calendar) == 0:
        return calendar.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in MACRO_FIELDS])

    overrides = lag_overrides or {}
    df = long_df
    if len(df) > 0:
        if "observation_date" in df.columns and df.schema["observation_date"] == pl.String:
            df = df.with_columns(pl.col("observation_date").str.to_date())
        if "as_of_date" in df.columns and df.schema["as_of_date"] == pl.String:
            df = df.with_columns(pl.col("as_of_date").str.to_date())

    aligned_cols: dict[str, pl.Series] = {}
    for field_name in MACRO_RAW_FIELDS:
        if len(df) == 0 or "field_name" not in df.columns:
            aligned_cols[field_name] = pl.Series(field_name, [None] * len(calendar), dtype=pl.Float64)
            continue

        sub = df.filter(pl.col("field_name") == field_name)
        if len(sub) == 0:
            aligned_cols[field_name] = pl.Series(field_name, [None] * len(calendar), dtype=pl.Float64)
            continue

        if field_name in overrides or "as_of_date" not in sub.columns:
            default_lag = FRED_SERIES_BY_FIELD[field_name].pit_lag_days
            lag_days = overrides.get(field_name, default_lag)
            if lag_days < 0:
                raise ValueError(f"Negative PIT lag not allowed for {field_name}: {lag_days}")
            sub = sub.with_columns(
                (pl.col("observation_date") + pl.duration(days=lag_days)).alias("as_of_date")
            )

        sub = (
            sub.filter(pl.col("value").cast(pl.Float64).is_finite())
            .sort("as_of_date")
            .unique(subset=["as_of_date"], keep="last", maintain_order=True)
            .select(
                pl.col("as_of_date").cast(pl.Date).alias("Date").set_sorted(),
                pl.col("value").cast(pl.Float64).alias(field_name),
            )
        )
        if len(sub) == 0:
            aligned_cols[field_name] = pl.Series(field_name, [None] * len(calendar), dtype=pl.Float64)
        else:
            joined = calendar.join_asof(sub, on="Date", strategy="backward")
            aligned_cols[field_name] = joined.get_column(field_name)

    table = calendar.with_columns([aligned_cols[f] for f in MACRO_RAW_FIELDS])

    # Derived Net USD Liquidity in Billions USD:
    # WALCL (Millions USD) - WTREGEN (Millions USD) converted to Billions, minus RRPONTSYD (Billions USD).
    walcl = pl.col("fred_walcl")
    tga = pl.col("fred_tga")
    rrp = pl.col("fred_rrp")
    net_liq_expr = (
        pl.when(walcl.is_finite() & tga.is_finite() & rrp.is_finite())
        .then((walcl - tga) / 1000.0 - rrp)
        .otherwise(None)
        .alias("fred_net_usd_liq")
    )
    table = table.with_columns(net_liq_expr)
    return table.select("Date", *MACRO_FIELDS)


def build_macro_wide_features(
    macro_table: pl.DataFrame,
    security_ids: Sequence[str],
    fields: Sequence[str] = MACRO_FIELDS,
) -> dict[str, pl.DataFrame]:
    """Broadcast macro time series across ``security_ids`` into Date x security_id wide matrices."""
    ordered_ids = sorted(set(security_ids))
    result: dict[str, pl.DataFrame] = {}
    base = macro_table.select(pl.col("Date").cast(pl.Date))
    for field_name in fields:
        if not ordered_ids or field_name not in macro_table.columns:
            result[field_name] = base.clone()
            continue
        series = macro_table.get_column(field_name).cast(pl.Float64)
        result[field_name] = base.with_columns(
            [series.alias(sid) for sid in ordered_ids]
        )
    return result


class MacroFeatureBuilder:
    """Reads raw FRED parquet under data_path and builds broadcast wide tables."""

    def __init__(self, data_path: str | Path, logger: logging.Logger | None = None) -> None:
        self._data_path = Path(data_path)
        self._logger = logger or logging.getLogger(__name__)

    def _read_raw(self) -> pl.DataFrame | None:
        path = self._data_path / "data" / "raw" / "macro" / "fred.parquet"
        if not path.is_file():
            return None
        try:
            return pl.read_parquet(str(path))
        except Exception as exc:
            self._logger.warning(f"Failed reading {path}: {exc}")
            return None

    def build_batch(
        self,
        field_names: Sequence[str],
        trading_days: Sequence[date],
        security_ids: Sequence[str],
    ) -> dict[str, pl.DataFrame]:
        if not field_names:
            return {}
        raw = self._read_raw()
        if raw is None or len(raw) == 0:
            cal = _empty_calendar(trading_days)
            return {name: cal.clone() for name in field_names}
        macro_table = build_macro_table(raw, trading_days=trading_days)
        return build_macro_wide_features(macro_table, security_ids=security_ids, fields=field_names)
