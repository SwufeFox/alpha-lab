"""Measure feature coverage on the most liquid 800 names in a local dataset."""

from __future__ import annotations

import argparse
import os
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from dotenv import load_dotenv

WINDOW = 20
TOP = 800
TARGET = 0.9
FIELD_USES = {
    "close": "returns, valuation, and price signals",
    "volume": "volume and liquidity signals",
    "open": "open-to-close returns and overnight gaps",
    "high": "price ranges and volatility",
    "low": "price ranges and volatility",
    "sharesout": "market cap and per-share factors",
    "equity": "book-to-price and return on equity",
    "income": "earnings yield, return on equity, and return on assets",
    "revenue": "sales yield and sales growth",
    "assets": "return on assets and asset growth",
    "liabilities": "liabilities-to-assets",
    "sector": "sector neutralization",
}


def _scan(path: Path) -> pl.LazyFrame:
    frame = pl.scan_ipc(path)
    day = pl.col("Date")
    day = day.str.to_date() if frame.collect_schema()["Date"] == pl.String else day.cast(pl.Date)
    return frame.with_columns(day)


def _liquid_universe(features: Path, as_of: date | None) -> tuple[date, list[str]]:
    close = _scan(features / "close.arrow")
    volume = _scan(features / "volume.arrow")
    if as_of is not None:
        close = close.filter(pl.col("Date") <= as_of)
    close = close.sort("Date", descending=True).head(WINDOW).collect().sort("Date")
    if close.height != WINDOW or close["Date"].n_unique() != WINDOW:
        raise ValueError(f"Need {WINDOW} distinct daily close rows ending on the audit date")
    audit_date = close["Date"][-1]
    if as_of is not None and audit_date != as_of:
        raise ValueError(f"No close data for {as_of}")
    ids = sorted((set(close.columns) & set(volume.collect_schema().names())) - {"Date"})
    if not ids:
        return audit_date, []
    volume = volume.filter(pl.col("Date").is_between(close["Date"][0], audit_date))
    aligned = close.select("Date").join(
        volume.select("Date", *ids).collect(), on="Date", how="left", validate="1:1", maintain_order="left"
    )
    prices = close.select(pl.col(ids).cast(pl.Float64)).to_numpy()
    shares = aligned.select(pl.col(ids).cast(pl.Float64)).to_numpy()
    dollar_volume = prices * shares
    valid = np.all(np.isfinite(dollar_volume) & (prices > 0) & (shares >= 0), axis=0)
    ranked = [(ids[i], float(dollar_volume[:, i].mean())) for i in np.flatnonzero(valid)]
    ranked = [row for row in ranked if row[1] > 0]
    ranked.sort(key=lambda row: (-row[1], row[0]))
    return audit_date, [sid for sid, _ in ranked[:TOP]]


def _count(path: Path, field: str, as_of: date, ids: list[str]) -> int | None:
    if not path.is_file():
        return None
    source = pl.scan_parquet(path).rename({"date": "Date"}) if path.suffix == ".parquet" else _scan(path)
    available = set(source.collect_schema().names())
    selected = [sid for sid in ids if sid in available]
    if not selected:
        return 0
    frame = source.filter(pl.col("Date") == as_of).select(selected).collect()
    if frame.height == 0:
        return 0
    if frame.height > 1:
        raise ValueError(f"Multiple rows for {as_of} in {path.name}")
    if field == "sector":
        return sum(value is not None and bool(str(value).strip()) for value in frame.row(0))
    return int(np.count_nonzero(np.isfinite(frame.cast(pl.Float64).to_numpy())))


def audit_coverage(data_path: Path, as_of: date | None = None) -> tuple[date, int, dict[str, int | None]]:
    """Return the audit date, universe size, and covered names per required field.

    Eligibility requires a positive price and nonnegative share volume on each
    of the last 20 sessions through the audit date. A count of None identifies
    an absent feature artifact.
    """
    features = data_path / "data" / "features"
    audit_date, ids = _liquid_universe(features, as_of)
    return audit_date, len(ids), {
        field: _count(features / f"{field}.arrow", field, audit_date, ids) for field in FIELD_USES
    }


def audit_lake_coverage(lake_root: Path, as_of: date | None = None) -> tuple[date, int, dict[str, int | None]]:
    """Rank common stocks from equity_daily and audit their wide Parquet feature coverage."""
    panel = lake_root / "panel" / "equity_daily"
    years = sorted(panel.glob("year=*.parquet"))
    if not years:
        raise FileNotFoundError(f"No equity_daily Parquet partitions under {panel}")
    cutoff = as_of if as_of is not None else pl.scan_parquet(years[-1]).select(pl.col("date").max()).collect().item()
    if cutoff is None:
        raise ValueError("The latest equity_daily partition has no sessions")
    calendar = pl.scan_parquet(lake_root / "master" / "calendar.parquet")
    days = (calendar.select("date").filter(pl.col("date") <= cutoff).unique()
            .sort("date", descending=True).head(WINDOW).collect()["date"])
    if len(days) != WINDOW or days[0] != cutoff:
        raise ValueError(f"Need {WINDOW} trading sessions through {cutoff}")
    partitions = [panel / f"year={y}.parquet" for y in sorted({d.year for d in days})]
    dollar_volume = pl.col("close") * pl.col("volume")
    ranked = (
        pl.scan_parquet(partitions)
        .filter(pl.col("date").is_in(days.implode()), pl.col("security_subtype") == "COM",
                pl.col("close") > 0, pl.col("volume") >= 0, dollar_volume.is_finite())
        .group_by("sec_id").agg(pl.col("date").n_unique().alias("sessions"), pl.len().alias("rows"),
                               dollar_volume.mean().alias("adv_dollars"))
        .filter(pl.col("sessions") == WINDOW, pl.col("rows") == WINDOW, pl.col("adv_dollars") > 0)
        .sort(["adv_dollars", "sec_id"], descending=[True, False]).limit(TOP)
        .select("sec_id").collect()["sec_id"]
    )
    ids = ranked.cast(pl.String).to_list()
    return cutoff, len(ids), {
        field: _count(lake_root / "features" / field / f"year={cutoff.year}.parquet", field, cutoff, ids)
        for field in FIELD_USES
    }


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=os.getenv("LOCAL_STORAGE_PATH"))
    parser.add_argument("--as-of", type=date.fromisoformat, help="Trading date (default is the latest close)")
    parser.add_argument("--lake", action="store_true", help="Audit the Parquet mirror under lake/alphalab")
    args = parser.parse_args()
    if args.data_path is None:
        parser.error("set LOCAL_STORAGE_PATH or pass --data-path")
    try:
        if args.lake:
            audit_date, size, counts = audit_lake_coverage(args.data_path / "lake" / "alphalab", args.as_of)
        else:
            audit_date, size, counts = audit_coverage(args.data_path, args.as_of)
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        parser.exit(1, f"Coverage audit unavailable: {exc}\n")

    print(f"{audit_date}  Eligible universe: {size}/{TOP}, ranked by 20-session average dollar volume")
    print(f"{'Field':<12} {'Coverage':>10}  Factors affected by gaps")
    for field, count in counts.items():
        coverage = "no file" if count is None else f"{count / size:.1%}" if size else "n/a"
        gaps = FIELD_USES[field] if count is None or count < size else ""
        print(f"{field:<12} {coverage:>10}  {gaps}")
    return int(size != TOP or any(count is None or count / TOP <= TARGET for count in counts.values()))


if __name__ == "__main__":
    raise SystemExit(main())
