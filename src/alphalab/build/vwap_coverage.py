"""Audit local TOP3000 VWAP coverage and the pv1 RTH passthrough."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import polars as pl

from alphalab.lake.verify import Check

_KEYS = ["date", "sec_id"]


def _positive(column: str) -> pl.Expr:
    value = pl.col(column)
    return value.is_finite() & (value > 0)


def _coverage(count: int, total: int) -> str:
    return f"{count:,}/{total:,} ({count / total:.2%})" if total else "0/0 (no observations)"


def _gather_vwap(members: pl.DataFrame, feature: pl.DataFrame, sec_ids: list[int]) -> pl.DataFrame:
    """Address PV1 by its date and security axes without expanding the key grid."""
    dates = feature["date"]
    if dates.n_unique() != feature.height:
        # Check all selected dates, including dates without a matching member column.
        raise pl.exceptions.ComputeError("join keys did not fulfill 1:1 validation")

    # A column-major offset exists only when both axes exist. The value at
    # that offset can itself be null, which still counts as a present cell.
    index_type = pl.get_index_type()
    day = pl.col("date").replace_strict(dates, pl.int_range(feature.height, dtype=index_type, eager=True), default=None)
    security = pl.col("sec_id").replace_strict(
        sec_ids, pl.int_range(len(sec_ids), dtype=index_type, eager=True), default=None,
    )
    positions = members.select(security * feature.height + day).to_series()
    # The projection places the date first and the values in sec_ids order.
    values = pl.concat(feature.get_columns()[1:], rechunk=True).gather(positions)
    return members.with_columns(feature_vwap=values, feature_cell=positions.is_not_null())


def _join_vwap(members: pl.DataFrame, panel: pl.DataFrame, path: Path) -> pl.LazyFrame:
    wide = pl.scan_parquet(path)
    schema = wide.collect_schema()
    sec_ids = [sec_id for sec_id in members["sec_id"].unique() if str(sec_id) in schema]
    long = None
    if not sec_ids:
        members = members.with_columns(feature_vwap=pl.lit(None, dtype=pl.Float64), feature_cell=pl.lit(False))
    else:
        cols = [str(sec_id) for sec_id in sec_ids]
        by_date = pl.col("date").is_in(members["date"].unique().implode())
        keys = {"date": pl.Date, "sec_id": pl.Int64}
        panel_values = dict.fromkeys(("close", "volume", "vwap_rth", "vwap_all"), pl.Float64)
        if (
            members.schema == keys
            and panel.schema == {**keys, **panel_values}
            and schema.get("date") == pl.Date
            and all(schema[col] == pl.Float64 for col in cols)
        ):
            feature = wide.select(pl.col(["date", *cols])).filter(by_date).collect()
            members = _gather_vwap(members, feature, sec_ids)
        else:
            # Keep Polars' coercion and error details for partitions outside the published PV1 schema.
            long = (
                wide.select("date", *cols)
                .filter(by_date)
                .unpivot(on=cols, index="date", variable_name="sec_id", value_name="feature_vwap")
                .with_columns(pl.col("sec_id").cast(pl.Int64), feature_cell=pl.lit(True))
            )

    panel_rows = panel.lazy().select(*_KEYS, "close", "volume", "vwap_rth", panel_row=pl.lit(True))
    rows = members.lazy().join(panel_rows, on=_KEYS, how="left", validate="1:1")
    return rows if long is None else rows.join(long, on=_KEYS, how="left", validate="1:1")


def _check_year(root: Path, year: int) -> list[Check]:
    prefix = f"vwap:{year}"
    partition = f"year={year}.parquet"
    sources = [Path(source) / partition for source in ("universe/top3000", "panel/equity_daily", "features/vwap")]
    missing = [source.as_posix() for source in sources if not (root / source).is_file()]
    if missing:
        return [Check(f"{prefix}:partitions", "FAIL", f"Missing local partitions: {', '.join(missing)}")]

    membership_path, panel_path, feature_path = (root / source for source in sources)
    try:
        members = pl.read_parquet(membership_path, columns=_KEYS)
        panel = pl.read_parquet(panel_path, columns=[*_KEYS, "close", "volume", "vwap_rth", "vwap_all"])
        for name, frame in (("TOP3000", members), ("equity_daily", panel)):
            wrong_year = pl.col("date").dt.year().ne(year).fill_null(True)
            if frame.select((wrong_year | pl.col("sec_id").is_null()).any()).item():
                return [Check(f"{prefix}:partitions", "FAIL", f"{name} has null keys or dates outside {year}")]

        null_close, leaks = panel.select(
            pl.col("close").is_null().sum().alias("null_close"),
            (pl.col("close").is_null() & pl.any_horizontal(pl.col("vwap_rth", "vwap_all").is_not_null()))
            .sum().alias("leaked_vwap"),
        ).row(0)
        rows = _join_vwap(members, panel, feature_path)
        panel_present = pl.col("panel_row").fill_null(False)
        normal_trade = _positive("close") & _positive("volume")
        panel_vwap = _positive("vwap_rth")
        feature_vwap = _positive("feature_vwap")
        missing_cell = panel_present & ~pl.col("feature_cell").fill_null(False)
        value_differs = pl.col("vwap_rth").ne_missing(pl.col("feature_vwap"))
        stats = rows.select(
            (~panel_present).sum().alias("missing_panel"),
            (panel_present & pl.col("close").is_null()).sum().alias("null_close"),
            normal_trade.sum().alias("trades"),
            (normal_trade & panel_vwap).sum().alias("panel_covered"),
            (normal_trade & feature_vwap).sum().alias("feature_covered"),
            missing_cell.sum().alias("missing_cell"),
            (missing_cell | value_differs).sum().alias("mismatched"),
        ).collect().row(0, named=True)
    except (OSError, pl.exceptions.PolarsError) as error:
        return [Check(f"{prefix}:partitions", "FAIL", f"Unable to audit local partitions: {error}")]

    total = members.height
    trades = stats["trades"]
    panel_covered = stats["panel_covered"]
    feature_covered = stats["feature_covered"]
    return [
        Check(
            f"{prefix}:coverage", "PASS" if trades and panel_covered and feature_covered else "FAIL",
            f"RTH panel {_coverage(panel_covered, trades)} and pv1 {_coverage(feature_covered, trades)} "
            f"of normal TOP3000 trading rows (finite positive close and volume). "
            f"Of {total:,} TOP3000 membership rows, {stats['missing_panel']:,} have no panel row and "
            f"{stats['null_close']:,} have a null close. Covered normal trades are "
            f"{_coverage(panel_covered, total)} (panel) and {_coverage(feature_covered, total)} (pv1) "
            f"of all membership rows.",
        ),
        Check(
            f"{prefix}:null_close", "PASS" if not leaks else "FAIL",
            f"{leaks:,}/{null_close:,} null-close rows across {panel.height:,} panel rows carry RTH or all-session VWAP.",
        ),
        Check(
            f"{prefix}:pv1", "PASS" if total and not stats["mismatched"] else "FAIL",
            f"{stats['mismatched']:,}/{total:,} TOP3000 rows differ between pv1 vwap and panel vwap_rth, "
            f"including {stats['missing_cell']:,} missing feature cells for existing panel rows.",
        ),
    ]


def check_vwap(lake_root: Path, years: Iterable[int] | None = None) -> list[Check]:
    """Check one year at a time under the local ``alphalab`` lake root.

    Reports RTH coverage over normal trades and all TOP3000 rows. Both VWAP
    variants must be null on any null-close panel row. The pv1 parity check
    compares the default RTH feature for every TOP3000 membership key.
    """
    if years is None:
        years = (
            int(path.stem.removeprefix("year="))
            for path in (lake_root / "universe/top3000").glob("year=[0-9][0-9][0-9][0-9].parquet")
            if path.is_file()
        )
    requested = sorted(set(years))
    if not requested:
        return [Check("vwap:years", "FAIL", "No TOP3000 years selected or found under universe/top3000")]
    return [check for year in requested for check in _check_year(lake_root, year)]
