"""Build strictly PIT wide Polars / Arrow IPC matrices from Form 4 and Form 8-K data."""

from __future__ import annotations

import logging
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

import polars as pl

INSIDER_FIELDS: tuple[str, ...] = (
    "insider_buy_usd",
    "insider_sell_usd",
    "insider_net_usd",
    "insider_buy_count",
    "insider_sell_count",
    "insider_net_ratio_60d",
    "insider_officer_buy_flag",
)

EVENT_8K_FIELDS: tuple[str, ...] = (
    "event_8k_any",
    "event_8k_earnings",
    "event_8k_exec_chg",
    "days_since_8k",
)


def _empty_calendar(trading_days: Sequence[date]) -> pl.DataFrame:
    return pl.DataFrame({"Date": pl.Series(list(trading_days), dtype=pl.Date)}).sort("Date")


def _map_pit_date(filing_date: date, sorted_days: list[date]) -> date | None:
    """Map an in-window filing date to the first trading day >= filing_date (zero look-ahead).

    Filings strictly before ``sorted_days[0]`` or strictly after ``sorted_days[-1]``
    belong outside the window and return ``None`` so historical filings never pile up
    on ``sorted_days[0]``. Weekend/holiday filings strictly inside the window map
    forward to the next trading session.
    """
    if not sorted_days or filing_date < sorted_days[0] or filing_date > sorted_days[-1]:
        return None
    idx = bisect_left(sorted_days, filing_date)
    if idx >= len(sorted_days):
        return None
    return sorted_days[idx]


def _resolve_id_column(
    df: pl.DataFrame,
    id_col: str,
    id_map: Mapping[str, str] | None,
) -> tuple[pl.DataFrame, str]:
    if id_map is None:
        return df.with_columns(pl.col(id_col).cast(pl.String)), id_col
    norm = {str(k).strip().upper(): str(v) for k, v in id_map.items()}
    mapped = df.with_columns(
        pl.col(id_col)
        .cast(pl.String)
        .str.strip_chars()
        .str.to_uppercase()
        .replace_strict(norm, default=None)
        .alias("_mapped_sid")
    ).filter(pl.col("_mapped_sid").is_not_null())
    return mapped, "_mapped_sid"


def build_insider_features(
    tx_df: pl.DataFrame,
    trading_days: Sequence[date],
    security_ids: Sequence[str],
    id_col: str = "security_id",
    symbol_to_sid: Mapping[str, str] | None = None,
    ratio_window: int = 60,
) -> dict[str, pl.DataFrame]:
    """Build all 7 strictly PIT Form 4 insider trading wide matrices (Date x security_id).

    PIT discipline:
        - Uses ONLY ``filing_date`` (never ``transaction_date``).
        - Non-trading-day filings map forward to the first trading day ``>= filing_date``.
        - ``insider_net_ratio_60d`` is strictly backward-looking over ``ratio_window``
          trading sessions; equals ``None`` when 60-day gross buy+sell USD is 0.
    """
    calendar = _empty_calendar(trading_days)
    ordered_ids = sorted(set(security_ids))
    if not ordered_ids or len(calendar) == 0:
        return {name: calendar.clone() for name in INSIDER_FIELDS}

    sorted_days = calendar["Date"].to_list()
    zeros_frame = calendar.with_columns([pl.lit(0.0).alias(sid) for sid in ordered_ids])
    nulls_frame = calendar.with_columns([pl.lit(None, dtype=pl.Float64).alias(sid) for sid in ordered_ids])

    if len(tx_df) == 0:
        return {
            "insider_buy_usd": zeros_frame.clone(),
            "insider_sell_usd": zeros_frame.clone(),
            "insider_net_usd": zeros_frame.clone(),
            "insider_buy_count": zeros_frame.clone(),
            "insider_sell_count": zeros_frame.clone(),
            "insider_net_ratio_60d": nulls_frame.clone(),
            "insider_officer_buy_flag": zeros_frame.clone(),
        }

    df = tx_df
    if df.schema["filing_date"] == pl.String:
        df = df.with_columns(pl.col("filing_date").str.to_date())
    df, target_col = _resolve_id_column(df, id_col, symbol_to_sid)
    df = df.filter(pl.col(target_col).is_in(ordered_ids))
    if len(df) == 0:
        return {
            "insider_buy_usd": zeros_frame.clone(),
            "insider_sell_usd": zeros_frame.clone(),
            "insider_net_usd": zeros_frame.clone(),
            "insider_buy_count": zeros_frame.clone(),
            "insider_sell_count": zeros_frame.clone(),
            "insider_net_ratio_60d": nulls_frame.clone(),
            "insider_officer_buy_flag": zeros_frame.clone(),
        }

    # Map each filing_date strictly PIT to the first trading day >= filing_date
    pit_dates = [_map_pit_date(fd, sorted_days) for fd in df["filing_date"].to_list()]
    df = df.with_columns(pl.Series("Date", pit_dates, dtype=pl.Date)).filter(
        pl.col("Date").is_not_null()
    )
    if len(df) == 0:
        return {
            "insider_buy_usd": zeros_frame.clone(),
            "insider_sell_usd": zeros_frame.clone(),
            "insider_net_usd": zeros_frame.clone(),
            "insider_buy_count": zeros_frame.clone(),
            "insider_sell_count": zeros_frame.clone(),
            "insider_net_ratio_60d": nulls_frame.clone(),
            "insider_officer_buy_flag": zeros_frame.clone(),
        }

    code_upper = pl.col("transaction_code").cast(pl.String).str.strip_chars().str.to_uppercase()
    is_buy = code_upper == "P"
    is_sell = code_upper == "S"
    usd = pl.col("usd_value").cast(pl.Float64)
    is_officer = (
        pl.col("is_officer").cast(pl.Boolean).fill_null(False)
        if "is_officer" in df.columns
        else pl.lit(False)
    )

    daily = df.group_by(["Date", target_col]).agg(
        pl.when(is_buy).then(usd).otherwise(0.0).sum().alias("buy_usd"),
        pl.when(is_sell).then(usd).otherwise(0.0).sum().alias("sell_usd"),
        is_buy.cast(pl.Float64).sum().alias("buy_count"),
        is_sell.cast(pl.Float64).sum().alias("sell_count"),
        (is_buy & is_officer).any().cast(pl.Float64).alias("officer_buy_flag"),
    )

    def _pivot_fill_zero(val_col: str) -> pl.DataFrame:
        piv = daily.pivot(on=target_col, index="Date", values=val_col, aggregate_function="sum")
        aligned = calendar.join(piv, on="Date", how="left", maintain_order="left")
        exprs = [
            pl.col(sid).cast(pl.Float64).fill_null(0.0).alias(sid)
            if sid in aligned.columns
            else pl.lit(0.0).alias(sid)
            for sid in ordered_ids
        ]
        return aligned.select("Date", *exprs)

    buy_usd_df = _pivot_fill_zero("buy_usd")
    sell_usd_df = _pivot_fill_zero("sell_usd")
    buy_cnt_df = _pivot_fill_zero("buy_count")
    sell_cnt_df = _pivot_fill_zero("sell_count")
    officer_buy_df = _pivot_fill_zero("officer_buy_flag").select(
        "Date",
        *[pl.when(pl.col(sid) > 0.0).then(1.0).otherwise(0.0).alias(sid) for sid in ordered_ids],
    )

    # Combine buy & sell for net_usd and rolling 60d net ratio
    joined = buy_usd_df.select("Date", *[pl.col(s).alias(f"{s}__b") for s in ordered_ids]).join(
        sell_usd_df.select("Date", *[pl.col(s).alias(f"{s}__s") for s in ordered_ids]),
        on="Date",
        how="left",
    )

    net_usd_df = joined.select(
        "Date",
        *[(pl.col(f"{s}__b") - pl.col(f"{s}__s")).alias(s) for s in ordered_ids],
    )

    ratio_exprs = []
    for s in ordered_ids:
        b60 = pl.col(f"{s}__b").rolling_sum(window_size=ratio_window, min_samples=1)
        s60 = pl.col(f"{s}__s").rolling_sum(window_size=ratio_window, min_samples=1)
        gross60 = b60 + s60
        ratio_exprs.append(
            pl.when(gross60 > 0.0)
            .then((b60 - s60) / gross60)
            .otherwise(None)
            .alias(s)
        )
    net_ratio_60d_df = joined.select("Date", *ratio_exprs)

    return {
        "insider_buy_usd": buy_usd_df,
        "insider_sell_usd": sell_usd_df,
        "insider_net_usd": net_usd_df,
        "insider_buy_count": buy_cnt_df,
        "insider_sell_count": sell_cnt_df,
        "insider_net_ratio_60d": net_ratio_60d_df,
        "insider_officer_buy_flag": officer_buy_df,
    }


def build_8k_features(
    events_df: pl.DataFrame,
    trading_days: Sequence[date],
    security_ids: Sequence[str],
    id_col: str = "security_id",
    symbol_to_sid: Mapping[str, str] | None = None,
) -> dict[str, pl.DataFrame]:
    """Build all 4 strictly PIT Form 8-K event wide matrices (Date x security_id).

    PIT discipline:
        - Event indicators map each ``filing_date`` to the first trading day ``>= filing_date``.
        - ``days_since_8k`` uses backward ``join_asof`` over all filings with
          ``filing_date <= Date`` (including pre-window filings), yielding
          ``(Date - last_filing_date).days`` as Float64 and ``None`` before any filing.
    """
    calendar = _empty_calendar(trading_days)
    ordered_ids = sorted(set(security_ids))
    if not ordered_ids or len(calendar) == 0:
        return {name: calendar.clone() for name in EVENT_8K_FIELDS}

    sorted_days = calendar["Date"].to_list()
    zeros_frame = calendar.with_columns([pl.lit(0.0).alias(sid) for sid in ordered_ids])
    nulls_frame = calendar.with_columns([pl.lit(None, dtype=pl.Float64).alias(sid) for sid in ordered_ids])

    if len(events_df) == 0:
        return {
            "event_8k_any": zeros_frame.clone(),
            "event_8k_earnings": zeros_frame.clone(),
            "event_8k_exec_chg": zeros_frame.clone(),
            "days_since_8k": nulls_frame.clone(),
        }

    df = events_df
    if df.schema["filing_date"] == pl.String:
        df = df.with_columns(pl.col("filing_date").str.to_date())
    df, target_col = _resolve_id_column(df, id_col, symbol_to_sid)
    df = df.filter(pl.col(target_col).is_in(ordered_ids))
    if len(df) == 0:
        return {
            "event_8k_any": zeros_frame.clone(),
            "event_8k_earnings": zeros_frame.clone(),
            "event_8k_exec_chg": zeros_frame.clone(),
            "days_since_8k": nulls_frame.clone(),
        }

    # 1. days_since_8k uses ALL filings with filing_date <= Date (including pre-window)
    days_cols: list[pl.Series] = []
    for sid in ordered_ids:
        sub = (
            df.filter(pl.col(target_col) == sid)
            .select(pl.col("filing_date").alias("Date"))
            .unique()
            .sort("Date")
            .with_columns(pl.col("Date").alias("last_8k_date"))
        )
        if len(sub) == 0:
            days_cols.append(pl.Series(sid, [None] * len(calendar), dtype=pl.Float64))
        else:
            joined = calendar.join_asof(
                sub.with_columns(pl.col("Date").set_sorted()),
                on="Date",
                strategy="backward",
            )
            diff = joined.select(
                (pl.col("Date") - pl.col("last_8k_date")).dt.total_days().cast(pl.Float64).alias(sid)
            ).get_column(sid)
            days_cols.append(diff)
    days_since_8k_df = calendar.with_columns(days_cols)

    # 2. Daily indicators mapped to first trading day >= filing_date
    pit_dates = [_map_pit_date(fd, sorted_days) for fd in df["filing_date"].to_list()]
    in_window = df.with_columns(pl.Series("Date", pit_dates, dtype=pl.Date)).filter(
        pl.col("Date").is_not_null()
    )
    if len(in_window) == 0:
        return {
            "event_8k_any": zeros_frame.clone(),
            "event_8k_earnings": zeros_frame.clone(),
            "event_8k_exec_chg": zeros_frame.clone(),
            "days_since_8k": days_since_8k_df,
        }

    has_2_02 = (
        pl.col("item_2_02").cast(pl.Boolean).fill_null(False)
        if "item_2_02" in in_window.columns
        else pl.lit(False)
    )
    has_5_02 = (
        pl.col("item_5_02").cast(pl.Boolean).fill_null(False)
        if "item_5_02" in in_window.columns
        else pl.lit(False)
    )

    daily = in_window.group_by(["Date", target_col]).agg(
        pl.lit(1.0).alias("any_8k"),
        has_2_02.any().cast(pl.Float64).alias("earnings_8k"),
        has_5_02.any().cast(pl.Float64).alias("exec_chg_8k"),
    )

    def _pivot_flag(val_col: str) -> pl.DataFrame:
        piv = daily.pivot(on=target_col, index="Date", values=val_col, aggregate_function="max")
        aligned = calendar.join(piv, on="Date", how="left", maintain_order="left")
        exprs = [
            pl.when(pl.col(sid).cast(pl.Float64).fill_null(0.0) > 0.0)
            .then(1.0)
            .otherwise(0.0)
            .alias(sid)
            if sid in aligned.columns
            else pl.lit(0.0).alias(sid)
            for sid in ordered_ids
        ]
        return aligned.select("Date", *exprs)

    return {
        "event_8k_any": _pivot_flag("any_8k"),
        "event_8k_earnings": _pivot_flag("earnings_8k"),
        "event_8k_exec_chg": _pivot_flag("exec_chg_8k"),
        "days_since_8k": days_since_8k_df,
    }


class EdgarEventsFeatureBuilder:
    """Reads raw Form 4 / Form 8-K parquet files under data_path and builds wide tables."""

    def __init__(self, data_path: str | Path, logger: logging.Logger | None = None) -> None:
        self._data_path = Path(data_path)
        self._logger = logger or logging.getLogger(__name__)

    def _read_parquet_if_exists(self, rel_path: Path) -> pl.DataFrame | None:
        path = self._data_path / rel_path
        if not path.is_file():
            return None
        try:
            return pl.read_parquet(str(path))
        except Exception as exc:
            self._logger.warning(f"Failed reading {path}: {exc}")
            return None

    def build_form4_batch(
        self,
        field_names: Sequence[str],
        trading_days: Sequence[date],
        security_ids: Sequence[str],
        symbol_to_sid: Mapping[str, str] | None = None,
    ) -> dict[str, pl.DataFrame]:
        if not field_names:
            return {}
        raw = self._read_parquet_if_exists(Path("data/raw/insiders/form4.parquet"))
        if raw is None or len(raw) == 0:
            cal = _empty_calendar(trading_days)
            return {name: cal.clone() for name in field_names}
        id_col = "security_id" if "security_id" in raw.columns else "symbol"
        effective_map = None if id_col == "security_id" else symbol_to_sid
        built = build_insider_features(
            raw,
            trading_days=trading_days,
            security_ids=security_ids,
            id_col=id_col,
            symbol_to_sid=effective_map,
        )
        return {name: built[name] for name in field_names}

    def build_8k_batch(
        self,
        field_names: Sequence[str],
        trading_days: Sequence[date],
        security_ids: Sequence[str],
        symbol_to_sid: Mapping[str, str] | None = None,
    ) -> dict[str, pl.DataFrame]:
        if not field_names:
            return {}
        raw = self._read_parquet_if_exists(Path("data/raw/insiders/form8k.parquet"))
        if raw is None or len(raw) == 0:
            cal = _empty_calendar(trading_days)
            return {name: cal.clone() for name in field_names}
        id_col = "security_id" if "security_id" in raw.columns else "symbol"
        effective_map = None if id_col == "security_id" else symbol_to_sid
        built = build_8k_features(
            raw,
            trading_days=trading_days,
            security_ids=security_ids,
            id_col=id_col,
            symbol_to_sid=effective_map,
        )
        return {name: built[name] for name in field_names}
