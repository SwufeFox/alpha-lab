"""BRAIN analyst4 fields as wide date x sec_id matrices, built from the normalized IBES tables in ``alphalab/estimates/``.

Layout is pv1's: ``alphalab/features/<field>/year=YYYY.parquet`` (+ ``.meta.json``), column ``date`` (every calendar
session of the year) then one Float64 column per security, named ``str(sec_id)``, ascending.

A row is usable on session d iff the NY date of its ``available_at`` (the session after the key date) is <= d.

Rules
-----
* ``ibes_stat``: the latest ``consensus`` row of (measure, fpi) on d, carried forward; null more than
  ``STAT_STALE_DAYS`` (120) days after the shown ``statpers``. FY1 (fpi "1") rolls to the FY2 row (the latest fpi "2"
  row whose ``fpedats`` is later) once the shown fiscal year's annual actual is usable or ``fpedats`` + 120 days has
  passed, whichever comes first. ``stat`` picks the column: mean/median/high/low/std/number/up/down.
* ``ibes_actual``: the latest announced actual of (measure, pdicity), carried forward, null more than 400 days after
  its ``anndats``.
* ``ibes_guidance``: among the guidance rows usable on d whose period (``prd_yr``/``prd_mon``) has no usable actual yet
  (the ANN/QTR actual of the same measure and period month; without an actual the row ends 400 days after the
  period end), the one for the nearest future period, else the most recent past one; latest announcement first.
  mid = mean(val_1, val_2) ignoring nulls, min / max likewise.
* ``ibes_flag`` (hypothesis, see Task 8): the latest FY1 ``detail`` event of any analyst (ties: later ``anndats``, then
  higher code), coded 1 = the analyst's first estimate for the period (any fpi: an earlier FY2 estimate counts),
  2 = value changed from the analyst's previous estimate, 3 = same value; carried 90 days after ``anndats``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
import datetime as dt
import logging
from pathlib import Path

import polars as pl

from alphalab.build.features_pv1 import UPLOAD_PREFIX, write_wide
from alphalab.build.master import _git_commit
from alphalab.fields.field_map import FieldSpec
from alphalab.lake.client import LakeClient

log = logging.getLogger(__name__)

EST_PREFIX = "alphalab/estimates/"
CALENDAR_KEY = "alphalab/master/calendar.parquet"
DATASET = "analyst4"
FAMILIES = ("ibes_stat", "ibes_actual", "ibes_guidance", "ibes_flag")
TABLES = ("consensus", "detail", "actuals", "guidance")
STAT_COLS = {
    "mean": "meanest", "median": "medest", "high": "highest", "low": "lowest",
    "std": "stdev", "number": "numest", "up": "numup", "down": "numdown",
}
STAT_STALE_DAYS = 120
ROLL_DAYS = 120
ACTUAL_STALE_DAYS = 400
FLAG_DAYS = 90
SEC_BATCH = 500
DEFAULT_YEARS = range(2009, 2027)


def _days(n: int) -> dt.timedelta:
    return dt.timedelta(days=n)


def _avail() -> pl.Expr:
    """NY date of ``available_at`` (00:00 New York of the session after the key date)."""
    return pl.col("available_at").dt.convert_time_zone("America/New_York").dt.date().alias("avail")


def _grid(secs: pl.Series, sessions: list[dt.date]) -> pl.DataFrame:
    return pl.DataFrame({"sec_id": secs.cast(pl.Int64)}).join(pl.DataFrame({"date": sessions}), how="cross").sort("date")


def _asof(grid: pl.DataFrame, rows: pl.DataFrame, order: list[str]) -> pl.DataFrame:
    """Per (sec_id, date): the last row of ``rows`` (sorted by avail, then ``order``) with avail <= date."""
    return grid.join_asof(
        rows.sort(["avail", *order]), left_on="date", right_on="avail", by="sec_id", strategy="backward",
        check_sortedness=False,
    )


def _older(col: str, n: int) -> pl.Expr:
    return (pl.col("date") - pl.col(col)).dt.total_days() > n


def _actual_avail(est: dict[str, pl.LazyFrame], measure: str, pdicity: str, y0: dt.date, y1: dt.date) -> pl.LazyFrame:
    """(sec_id, pends, act_avail): first session an actual of the period is usable."""
    return (
        est["actuals"].filter((pl.col("measure") == measure) & (pl.col("pdicity") == pdicity)
                              & (pl.col("pends") >= y0 - _days(500)))
        .with_columns(_avail()).filter(pl.col("avail") <= y1)
        .group_by("sec_id", "pends").agg(pl.col("avail").min().alias("act_avail"))
    )


def _consensus(est, measure: str, fpi: str, cols: list[str], y0: dt.date, y1: dt.date) -> pl.DataFrame:
    return (
        est["consensus"].filter((pl.col("measure") == measure) & (pl.col("fpi") == fpi)
                                & (pl.col("statpers") >= y0 - _days(STAT_STALE_DAYS + 1)))
        .with_columns(_avail()).filter(pl.col("avail") <= y1)
        .select("sec_id", "avail", "statpers", "fpedats", *[pl.col(c).cast(pl.Float64) for c in cols])
        .collect()
    )


def _stat_group_long(
    group: list[FieldSpec], est, sessions: list[dt.date], y0: dt.date, y1: dt.date
) -> Iterator[tuple[FieldSpec, pl.DataFrame]]:
    measure, fpi = group[0].params["measure"], str(group[0].params["fpi"])
    cols = list(dict.fromkeys(STAT_COLS[s.params["stat"]] for s in group))
    prim = _consensus(est, measure, fpi, cols, y0, y1)
    if prim.is_empty():
        return
    order = ["statpers", "fpedats"]
    if fpi == "1":
        actual = _actual_avail(est, measure, "ANN", y0, y1).collect()
        prim = prim.join(actual, left_on=["sec_id", "fpedats"], right_on=["sec_id", "pends"], how="left").with_columns(
            pl.min_horizontal(pl.col("fpedats") + pl.duration(days=ROLL_DAYS), pl.col("act_avail")).alias("roll")
        )
    else:
        prim = prim.with_columns(pl.lit(None, dtype=pl.Date).alias("roll"))
    grid = _grid(prim["sec_id"].unique().sort(), sessions)
    shown = _asof(grid, prim.drop("act_avail", strict=False), order)
    fresh = ~_older("statpers", STAT_STALE_DAYS) & pl.col("statpers").is_not_null()
    if fpi != "1":
        shown = shown.with_columns(fresh.alias("_fresh")).select(
            "date", "sec_id",
            *[pl.when(pl.col("_fresh")).then(pl.col(c)).alias(c) for c in cols],
        )
    else:
        nxt_rename = {"statpers": "statpers2", "fpedats": "fpedats2", **{c: f"{c}_2" for c in cols}}
        nxt = _consensus(est, measure, "2", cols, y0, y1).rename(nxt_rename)
        shown = shown.join_asof(
            nxt.sort("avail", "statpers2", "fpedats2"), left_on="date", right_on="avail", by="sec_id",
            strategy="backward", check_sortedness=False, suffix="_n",
        )
        rolled = pl.col("roll").is_not_null() & (pl.col("date") >= pl.col("roll"))
        use_next = pl.col("fpedats2") > pl.col("fpedats")
        next_fresh = ~_older("statpers2", STAT_STALE_DAYS)
        shown = shown.with_columns(
            fresh.alias("_fresh"),
            rolled.alias("_rolled"),
            (use_next & next_fresh).alias("_use_next"),
        ).select(
            "date", "sec_id",
            *[
                pl.when(pl.col("_rolled"))
                .then(pl.when(pl.col("_use_next")).then(pl.col(f"{c}_2")))
                .otherwise(pl.when(pl.col("_fresh")).then(pl.col(c)))
                .alias(c)
                for c in cols
            ],
        )
    for spec in group:
        col = STAT_COLS[spec.params["stat"]]
        yield spec, shown.select("date", "sec_id", pl.col(col).alias(spec.id))


def _stat_long(spec: FieldSpec, est, sessions: list[dt.date], y0: dt.date, y1: dt.date) -> pl.DataFrame | None:
    return next((df for _, df in _stat_group_long([spec], est, sessions, y0, y1)), None)


def _actual_long(spec: FieldSpec, est, sessions: list[dt.date], y0: dt.date, y1: dt.date) -> pl.DataFrame | None:
    p = spec.params
    rows = (
        est["actuals"].filter((pl.col("measure") == p["measure"]) & (pl.col("pdicity") == p["pdicity"])
                              & (pl.col("anndats") >= y0 - _days(ACTUAL_STALE_DAYS + 1)))
        .with_columns(_avail()).filter(pl.col("avail") <= y1)
        .select("sec_id", "avail", "anndats", "pends", pl.col("value").cast(pl.Float64).alias("v"))
        .collect()
    )
    if rows.is_empty():
        return None
    shown = _asof(_grid(rows["sec_id"].unique().sort(), sessions), rows, ["anndats", "pends"])
    return shown.select(
        "date", "sec_id", pl.when(~_older("anndats", ACTUAL_STALE_DAYS)).then(pl.col("v")).alias(spec.id)
    )


def _guidance_group_long(
    group: list[FieldSpec], est, sessions: list[dt.date], y0: dt.date, y1: dt.date
) -> Iterator[tuple[FieldSpec, pl.DataFrame]]:
    measure, pdicity = group[0].params["measure"], group[0].params["pdicity"]
    stats = list(dict.fromkeys(s.params["stat"] for s in group))
    pair = [pl.col("val_1"), pl.col("val_2")]
    stat_exprs = {
        "mid": pl.mean_horizontal(*pair), "min": pl.min_horizontal(*pair), "max": pl.max_horizontal(*pair),
    }
    val_cols = [stat_exprs[st].cast(pl.Float64).alias(st) for st in stats]
    act = _actual_avail(est, measure, pdicity, y0, y1).with_columns(
        pl.col("pends").dt.year().alias("prd_yr"), pl.col("pends").dt.month().alias("prd_mon")
    ).group_by("sec_id", "prd_yr", "prd_mon").agg(pl.col("act_avail").min())
    rows = (
        est["guidance"].filter((pl.col("measure") == measure) & (pl.col("pdicity") == pdicity)
                               & pl.col("prd_yr").is_not_null() & pl.col("prd_mon").is_not_null())
        .with_columns(_avail(), pl.date(pl.col("prd_yr"), pl.col("prd_mon"), 1).dt.month_end().alias("period_end"))
        .filter((pl.col("avail") <= y1) & (pl.col("period_end") >= y0 - _days(ACTUAL_STALE_DAYS)))
        .join(act, on=["sec_id", "prd_yr", "prd_mon"], how="left")
        .with_columns(
            pl.coalesce("act_avail", pl.col("period_end") + pl.duration(days=ACTUAL_STALE_DAYS)).alias("expire")
        )
        .filter(pl.col("expire") > y0)
        .select("sec_id", "avail", "anndats", "period_end", "expire", *val_cols)
        .collect()
    )
    if rows.is_empty():
        return
    secs = rows["sec_id"].unique().sort()
    parts = []
    for i in range(0, len(secs), SEC_BATCH):
        batch = secs[i:i + SEC_BATCH]
        live = (
            _grid(batch, sessions).join(rows.filter(pl.col("sec_id").is_in(batch)), on="sec_id")
            .filter((pl.col("avail") <= pl.col("date")) & (pl.col("date") < pl.col("expire")))
            .with_columns((pl.col("period_end") < pl.col("date")).alias("past"))
            # future periods first, nearest first; then past periods without an actual, most recent first
            .with_columns(
                pl.when(pl.col("past")).then(-pl.col("period_end").cast(pl.Int32)).otherwise(pl.col("period_end").cast(pl.Int32)).alias("dist")
            )
            .sort(["sec_id", "date", "past", "dist", "avail", "anndats"], descending=[False, False, False, False, True, True])
            .unique(subset=["sec_id", "date"], keep="first", maintain_order=True)
        )
        parts.append(live.select("date", "sec_id", *stats))
    long = pl.concat(parts)
    if long.is_empty():
        return
    for spec in group:
        st = spec.params["stat"]
        yield spec, long.select("date", "sec_id", pl.col(st).alias(spec.id))


def _guidance_long(spec: FieldSpec, est, sessions: list[dt.date], y0: dt.date, y1: dt.date) -> pl.DataFrame | None:
    return next((df for _, df in _guidance_group_long([spec], est, sessions, y0, y1)), None)


def _flag_long(spec: FieldSpec, est, sessions: list[dt.date], y0: dt.date, y1: dt.date) -> pl.DataFrame | None:
    p = spec.params
    fpi = str(p["fpi"])
    key = ["sec_id", "analys", "estimator", "fpedats"]
    rows = (
        est["detail"].filter((pl.col("measure") == p["measure"]) & (pl.col("fpedats") >= y0 - _days(250)))
        .with_columns(_avail()).filter(pl.col("avail") <= y1)
        .select("sec_id", "analys", "estimator", "fpedats", "anndats", "avail", "fpi", "value")
        .collect()
        .sort([*key, "anndats", "avail"])
        .with_columns(pl.col("value").shift(1).over(key).alias("prev"), pl.int_range(pl.len()).over(key).alias("n"))
        .with_columns(
            pl.when(pl.col("n") == 0).then(1.0)
            .when(pl.col("value") == pl.col("prev")).then(3.0)
            .otherwise(2.0).alias("v")
        )
        .filter((pl.col("fpi") == fpi) & (pl.col("anndats") >= y0 - _days(FLAG_DAYS + 1)))
    )
    if rows.is_empty():
        return None
    shown = _asof(_grid(rows["sec_id"].unique().sort(), sessions), rows, ["anndats", "v"])
    return shown.select("date", "sec_id", pl.when(~_older("anndats", FLAG_DAYS)).then(pl.col("v")).alias(spec.id))


_BUILDERS = {
    "ibes_stat": _stat_long, "ibes_actual": _actual_long, "ibes_guidance": _guidance_long, "ibes_flag": _flag_long,
}


# estimates tables each family reads
FAMILY_TABLES = {
    "ibes_stat": ("consensus", "actuals"), "ibes_actual": ("actuals",),
    "ibes_guidance": ("guidance", "actuals"), "ibes_flag": ("detail",),
}


def _write_spec(
    spec: FieldSpec,
    long: pl.DataFrame | None,
    year: int,
    out_root: Path,
    inputs: dict[str, str],
    commit: str,
    built_at: str,
    written: dict[str, None],
) -> None:
    if long is None or long.is_empty():
        log.warning("%s: no estimates rows for %d; no file written", spec.id, year)
        return
    meta = {
        "rule": {"family": spec.family, "params": spec.params}, "kind": "MATRIX", "dataset": DATASET,
        "inputs": inputs, "git_commit": commit, "built_at": built_at,
    }
    write_wide(long, spec.id, out_root, None, meta)
    written[spec.id] = None


def build_anl4(
    est: dict[str, pl.LazyFrame],
    specs: list[FieldSpec],
    calendar: list[dt.date],
    out_root: Path,
    years: range,
) -> list[str]:
    """Write every field of ``specs`` for ``years`` under ``out_root/<field>/year=YYYY.parquet``; returns names.

    ``est``: the normalized IBES tables by name (``consensus``, ``detail``, ``actuals``, ``guidance``) as lazy frames.
    One year at a time, grouped by shared slice (``(measure, fpi)`` for ``ibes_stat``, ``(measure, pdicity)`` for
    ``ibes_guidance``); each group loads only its slice of the year.
    """
    for s in specs:
        if s.family not in _BUILDERS:
            raise ValueError(f"{s.id}: family {s.family!r} is not built by analyst4 features")
    out_root = Path(out_root)
    commit, built_at = _git_commit(), dt.datetime.now(dt.timezone.utc).isoformat()
    inputs = {"estimates": EST_PREFIX, "calendar": CALENDAR_KEY}
    skipped: set[str] = set()
    for fam in dict.fromkeys(s.family for s in specs):
        absent = [t for t in FAMILY_TABLES[fam] if t not in est]
        if absent:
            log.warning("%s: estimates table(s) %s have no files; family skipped", fam, ", ".join(absent))
            skipped.add(fam)
    specs = [s for s in specs if s.family not in skipped]
    stat_groups: dict[tuple[str, str], list[FieldSpec]] = defaultdict(list)
    guid_groups: dict[tuple[str, str], list[FieldSpec]] = defaultdict(list)
    other_specs: list[FieldSpec] = []
    for spec in specs:
        if spec.family == "ibes_stat":
            stat_groups[(spec.params["measure"], str(spec.params["fpi"]))].append(spec)
        elif spec.family == "ibes_guidance":
            guid_groups[(spec.params["measure"], spec.params["pdicity"])].append(spec)
        else:
            other_specs.append(spec)
    written: dict[str, None] = {}
    for year in years:
        y0, y1 = dt.date(year, 1, 1), dt.date(year, 12, 31)
        sessions = sorted(d for d in calendar if d.year == year)
        if not sessions:
            log.info("%d: no sessions, skipped", year)
            continue
        for group in stat_groups.values():
            emitted: set[str] = set()
            for spec, long in _stat_group_long(group, est, sessions, y0, y1):
                emitted.add(spec.id)
                _write_spec(spec, long, year, out_root, inputs, commit, built_at, written)
            for spec in group:
                if spec.id not in emitted:
                    log.warning("%s: no estimates rows for %d; no file written", spec.id, year)
        for group in guid_groups.values():
            emitted = set()
            for spec, long in _guidance_group_long(group, est, sessions, y0, y1):
                emitted.add(spec.id)
                _write_spec(spec, long, year, out_root, inputs, commit, built_at, written)
            for spec in group:
                if spec.id not in emitted:
                    log.warning("%s: no estimates rows for %d; no file written", spec.id, year)
        for spec in other_specs:
            long = _BUILDERS[spec.family](spec, est, sessions, y0, y1)
            _write_spec(spec, long, year, out_root, inputs, commit, built_at, written)
        log.info("%d: %d fields written so far", year, len(written))
    return [s.id for s in specs if s.id in written]


def build_features_anl4(client: LakeClient, years: range = DEFAULT_YEARS, fields: set[str] | None = None) -> list[str]:
    """Build analyst4 into the local mirror year by year, uploading every file written to the same key."""
    from alphalab.fields.field_map import load_field_map

    specs = [
        s for s in load_field_map().values()
        if s.dataset == DATASET and s.family in FAMILIES and (fields is None or s.id in fields)
    ]
    est_dir = Path(client.mirror(EST_PREFIX))
    est = {
        n: pl.scan_parquet(str(est_dir / n / "year=*.parquet"), hive_partitioning=False)
        for n in TABLES if any((est_dir / n).glob("year=*.parquet"))
    }
    client.mirror(CALENDAR_KEY)
    calendar = pl.read_parquet(client.local_path(CALENDAR_KEY))["date"].sort().to_list()
    out_root = client.local_path(UPLOAD_PREFIX.rstrip("/"))
    names: dict[str, None] = {}
    for year in years:
        built = build_anl4(est, specs, calendar, out_root, range(year, year + 1))
        uploads = []
        for field in built:
            names[field] = None
            for suffix in ("parquet", "meta.json"):
                path = out_root / field / f"year={year}.{suffix}"
                if path.exists():
                    uploads.append((path, f"{UPLOAD_PREFIX}{field}/{path.name}"))
        client.put_files(uploads)
    return list(names)
