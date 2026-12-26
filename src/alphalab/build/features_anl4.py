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
from dataclasses import dataclass, field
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


_EMPTY_ACTUAL_AVAIL = pl.DataFrame(schema={"sec_id": pl.Int64, "pends": pl.Date, "act_avail": pl.Date})


@dataclass
class _YearData:
    y0: dt.date
    consensus: dict[tuple[str, str], pl.DataFrame] = field(default_factory=dict)
    actuals: dict[tuple[str, str], pl.DataFrame] = field(default_factory=dict)
    guidance: dict[tuple[str, str], pl.DataFrame] = field(default_factory=dict)
    detail: dict[tuple[str], pl.DataFrame] = field(default_factory=dict)
    _actual_avail_cache: dict[tuple[str, str], pl.DataFrame] = field(default_factory=dict)

    def actual_avail(self, measure: str, pdicity: str) -> pl.DataFrame:
        key = (measure, pdicity)
        if key not in self._actual_avail_cache:
            self._actual_avail_cache[key] = _actual_avail(self.actuals.get(key), self.y0)
        return self._actual_avail_cache[key]


def _actual_avail(df: pl.DataFrame | None, y0: dt.date) -> pl.DataFrame:
    """(sec_id, pends, act_avail): first session an actual of the period is usable."""
    if df is None or df.is_empty():
        return _EMPTY_ACTUAL_AVAIL
    return (
        df.filter(pl.col("pends") >= y0 - _days(500))
        .group_by("sec_id", "pends").agg(pl.col("avail").min().alias("act_avail"))
    )


def _consensus(year_data: _YearData, measure: str, fpi: str, cols: list[str]) -> pl.DataFrame:
    df = year_data.consensus.get((measure, fpi))
    if df is None or df.is_empty():
        return pl.DataFrame(schema={
            "sec_id": pl.Int64, "avail": pl.Date, "statpers": pl.Date, "fpedats": pl.Date,
            **{c: pl.Float64 for c in cols},
        })
    return df.select("sec_id", "avail", "statpers", "fpedats", *cols)


def _load_consensus(
    est: dict[str, pl.LazyFrame],
    stat_groups: dict[tuple[str, str], list[FieldSpec]],
    y0: dt.date,
    y1: dt.date,
) -> dict[tuple[str, str], pl.DataFrame]:
    cons_measures = sorted({m for m, _ in stat_groups})
    cons_fpis = sorted({fpi for _, fpi in stat_groups} | ({"2"} if any(fpi == "1" for _, fpi in stat_groups) else set()))
    cons_cols = list(dict.fromkeys(STAT_COLS[s.params["stat"]] for g in stat_groups.values() for s in g))
    cons_df = (
        est["consensus"]
        .filter(
            pl.col("measure").is_in(cons_measures)
            & pl.col("fpi").is_in(cons_fpis)
            & (pl.col("statpers") >= y0 - _days(STAT_STALE_DAYS + 1))
        )
        .with_columns(_avail())
        .filter(pl.col("avail") <= y1)
        .select(
            "measure", "fpi", "sec_id", "avail", "statpers", "fpedats",
            *[pl.col(c).cast(pl.Float64) for c in cons_cols],
        )
        .collect()
    )
    parts = cons_df.partition_by(["measure", "fpi"], as_dict=True, include_key=False)
    del cons_df
    return parts


def _load_actuals(
    est: dict[str, pl.LazyFrame],
    stat_groups: dict[tuple[str, str], list[FieldSpec]],
    guid_groups: dict[tuple[str, str], list[FieldSpec]],
    actual_specs: list[FieldSpec],
    y0: dt.date,
    y1: dt.date,
) -> dict[tuple[str, str], pl.DataFrame]:
    avail_keys = {(m, "ANN") for m, fpi in stat_groups if fpi == "1"} | set(guid_groups)
    actual_keys = {(s.params["measure"], s.params["pdicity"]) for s in actual_specs}
    if not (avail_keys or actual_keys):
        return {}
    act_measures = sorted({m for m, _ in avail_keys | actual_keys})
    act_pdicities = sorted({pd for _, pd in avail_keys | actual_keys})
    if avail_keys and actual_keys:
        date_pred = (pl.col("pends") >= y0 - _days(500)) | (pl.col("anndats") >= y0 - _days(ACTUAL_STALE_DAYS + 1))
    elif avail_keys:
        date_pred = pl.col("pends") >= y0 - _days(500)
    else:
        date_pred = pl.col("anndats") >= y0 - _days(ACTUAL_STALE_DAYS + 1)
    act_cols: list[str | pl.Expr] = ["measure", "pdicity", "sec_id", "avail", "pends"]
    if actual_keys:
        act_cols.extend(["anndats", pl.col("value").cast(pl.Float64)])
    act_df = (
        est["actuals"]
        .filter(pl.col("measure").is_in(act_measures) & pl.col("pdicity").is_in(act_pdicities) & date_pred)
        .with_columns(_avail())
        .filter(pl.col("avail") <= y1)
        .select(*act_cols)
        .collect()
    )
    parts = act_df.partition_by(["measure", "pdicity"], as_dict=True, include_key=False)
    del act_df
    return parts


def _load_guidance(
    est: dict[str, pl.LazyFrame],
    guid_groups: dict[tuple[str, str], list[FieldSpec]],
    y0: dt.date,
    y1: dt.date,
) -> dict[tuple[str, str], pl.DataFrame]:
    guid_measures = sorted({m for m, _ in guid_groups})
    guid_pdicities = sorted({pd for _, pd in guid_groups})
    guid_df = (
        est["guidance"]
        .filter(
            pl.col("measure").is_in(guid_measures)
            & pl.col("pdicity").is_in(guid_pdicities)
            & pl.col("prd_yr").is_not_null()
            & pl.col("prd_mon").is_not_null()
        )
        .with_columns(_avail(), pl.date(pl.col("prd_yr"), pl.col("prd_mon"), 1).dt.month_end().alias("period_end"))
        .filter((pl.col("avail") <= y1) & (pl.col("period_end") >= y0 - _days(ACTUAL_STALE_DAYS)))
        .select("measure", "pdicity", "sec_id", "avail", "anndats", "prd_yr", "prd_mon", "period_end", "val_1", "val_2")
        .collect()
    )
    parts = guid_df.partition_by(["measure", "pdicity"], as_dict=True, include_key=False)
    del guid_df
    return parts


def _load_detail(
    est: dict[str, pl.LazyFrame],
    flag_specs: list[FieldSpec],
    y0: dt.date,
    y1: dt.date,
) -> dict[tuple[str], pl.DataFrame]:
    flag_measures = sorted({s.params["measure"] for s in flag_specs})
    det_df = (
        est["detail"]
        .filter(pl.col("measure").is_in(flag_measures) & (pl.col("fpedats") >= y0 - _days(250)))
        .with_columns(_avail())
        .filter(pl.col("avail") <= y1)
        .select("measure", "sec_id", "analys", "estimator", "fpedats", "anndats", "avail", "fpi", "value")
        .collect()
    )
    parts = det_df.partition_by("measure", as_dict=True, include_key=False)
    del det_df
    return parts


def _stat_group_long(
    group: list[FieldSpec], year_data: _YearData, sessions: list[dt.date], y0: dt.date, y1: dt.date
) -> Iterator[tuple[FieldSpec, pl.DataFrame]]:
    measure, fpi = group[0].params["measure"], str(group[0].params["fpi"])
    cols = list(dict.fromkeys(STAT_COLS[s.params["stat"]] for s in group))
    prim = _consensus(year_data, measure, fpi, cols)
    if prim.is_empty():
        return
    order = ["statpers", "fpedats"]
    if fpi == "1":
        actual = year_data.actual_avail(measure, "ANN")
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
        nxt = _consensus(year_data, measure, "2", cols).rename(nxt_rename)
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


def _actual_long(
    spec: FieldSpec, year_data: _YearData, sessions: list[dt.date], y0: dt.date, y1: dt.date
) -> pl.DataFrame | None:
    p = spec.params
    part = year_data.actuals.get((p["measure"], p["pdicity"]))
    if part is None or part.is_empty():
        return None
    rows = (
        part.filter(pl.col("anndats") >= y0 - _days(ACTUAL_STALE_DAYS + 1))
        .select("sec_id", "avail", "anndats", "pends", pl.col("value").cast(pl.Float64).alias("v"))
    )
    if rows.is_empty():
        return None
    shown = _asof(_grid(rows["sec_id"].unique().sort(), sessions), rows, ["anndats", "pends"])
    return shown.select(
        "date", "sec_id", pl.when(~_older("anndats", ACTUAL_STALE_DAYS)).then(pl.col("v")).alias(spec.id)
    )


def _guidance_group_long(
    group: list[FieldSpec], year_data: _YearData, sessions: list[dt.date], y0: dt.date, y1: dt.date
) -> Iterator[tuple[FieldSpec, pl.DataFrame]]:
    measure, pdicity = group[0].params["measure"], group[0].params["pdicity"]
    g_rows = year_data.guidance.get((measure, pdicity))
    if g_rows is None or g_rows.is_empty():
        return
    stats = list(dict.fromkeys(s.params["stat"] for s in group))
    pair = [pl.col("val_1"), pl.col("val_2")]
    stat_exprs = {
        "mid": pl.mean_horizontal(*pair), "min": pl.min_horizontal(*pair), "max": pl.max_horizontal(*pair),
    }
    val_cols = [stat_exprs[st].cast(pl.Float64).alias(st) for st in stats]
    act = year_data.actual_avail(measure, pdicity).with_columns(
        pl.col("pends").dt.year().alias("prd_yr"), pl.col("pends").dt.month().alias("prd_mon")
    ).group_by("sec_id", "prd_yr", "prd_mon").agg(pl.col("act_avail").min())
    rows = (
        g_rows.join(act, on=["sec_id", "prd_yr", "prd_mon"], how="left")
        .with_columns(
            pl.coalesce("act_avail", pl.col("period_end") + pl.duration(days=ACTUAL_STALE_DAYS)).alias("expire")
        )
        .filter(pl.col("expire") > y0)
        .select("sec_id", "avail", "anndats", "period_end", "expire", *val_cols)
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


def _flag_long(
    spec: FieldSpec, year_data: _YearData, sessions: list[dt.date], y0: dt.date, y1: dt.date
) -> pl.DataFrame | None:
    p = spec.params
    part = year_data.detail.get((p["measure"],))
    if part is None or part.is_empty():
        return None
    fpi = str(p["fpi"])
    key = ["sec_id", "analys", "estimator", "fpedats"]
    rows = (
        part.sort([*key, "anndats", "avail"])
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
    One year at a time, loading and releasing each table per family phase so peak RSS stays bounded.
    """
    for s in specs:
        if s.family not in FAMILIES:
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
    actual_specs: list[FieldSpec] = []
    flag_specs: list[FieldSpec] = []
    for spec in specs:
        if spec.family == "ibes_stat":
            stat_groups[(spec.params["measure"], str(spec.params["fpi"]))].append(spec)
        elif spec.family == "ibes_guidance":
            guid_groups[(spec.params["measure"], spec.params["pdicity"])].append(spec)
        elif spec.family == "ibes_actual":
            actual_specs.append(spec)
        else:
            flag_specs.append(spec)
    written: dict[str, None] = {}
    for year in years:
        y0, y1 = dt.date(year, 1, 1), dt.date(year, 12, 31)
        sessions = sorted(d for d in calendar if d.year == year)
        if not sessions:
            log.info("%d: no sessions, skipped", year)
            continue
        year_data = _YearData(y0=y0)
        year_data.actuals = _load_actuals(est, stat_groups, guid_groups, actual_specs, y0, y1)
        if stat_groups:
            year_data.consensus = _load_consensus(est, stat_groups, y0, y1)
            for group in stat_groups.values():
                emitted: set[str] = set()
                for spec, long in _stat_group_long(group, year_data, sessions, y0, y1):
                    emitted.add(spec.id)
                    _write_spec(spec, long, year, out_root, inputs, commit, built_at, written)
                for spec in group:
                    if spec.id not in emitted:
                        log.warning("%s: no estimates rows for %d; no file written", spec.id, year)
            year_data.consensus.clear()
        if guid_groups:
            year_data.guidance = _load_guidance(est, guid_groups, y0, y1)
            for group in guid_groups.values():
                emitted = set()
                for spec, long in _guidance_group_long(group, year_data, sessions, y0, y1):
                    emitted.add(spec.id)
                    _write_spec(spec, long, year, out_root, inputs, commit, built_at, written)
                for spec in group:
                    if spec.id not in emitted:
                        log.warning("%s: no estimates rows for %d; no file written", spec.id, year)
            year_data.guidance.clear()
        for spec in actual_specs:
            long = _actual_long(spec, year_data, sessions, y0, y1)
            _write_spec(spec, long, year, out_root, inputs, commit, built_at, written)
        year_data.actuals.clear()
        year_data._actual_avail_cache.clear()
        if flag_specs:
            year_data.detail = _load_detail(est, flag_specs, y0, y1)
            for spec in flag_specs:
                long = _flag_long(spec, year_data, sessions, y0, y1)
                _write_spec(spec, long, year, out_root, inputs, commit, built_at, written)
            year_data.detail.clear()
        del year_data
        log.info("%d: %d fields written so far", year, len(written))
    return [s.id for s in specs if s.id in written]


def _parse_year_file(path: Path) -> int | None:
    stem = path.stem
    if not stem.startswith("year="):
        return None
    suffix = stem[5:]
    return int(suffix) if suffix.isdigit() else None


def _table_files(est_dir: Path, table: str) -> list[tuple[int, Path]]:
    table_dir = est_dir / table
    if not table_dir.is_dir():
        return []
    files: list[tuple[int, Path]] = []
    for p in table_dir.glob("year=*.parquet"):
        y = _parse_year_file(p)
        if y is not None:
            files.append((y, p))
    files.sort()
    return files


def _prune_table_files(table: str, files: list[tuple[int, Path]], year: int) -> list[Path]:
    if table == "consensus":
        return [p for y, p in files if year - 1 <= y <= year]
    return [p for y, p in files if y <= year]


def build_features_anl4(client: LakeClient, years: range = DEFAULT_YEARS, fields: set[str] | None = None) -> list[str]:
    """Build analyst4 into the local mirror year by year, uploading every file written to the same key."""
    from alphalab.fields.field_map import load_field_map

    specs = [
        s for s in load_field_map().values()
        if s.dataset == DATASET and s.family in FAMILIES and (fields is None or s.id in fields)
    ]
    est_dir = Path(client.mirror(EST_PREFIX))
    needed_tables = [t for t in TABLES if any(t in FAMILY_TABLES[s.family] for s in specs)]
    table_files = {n: files for n in needed_tables if (files := _table_files(est_dir, n))}
    empty_schemas: dict[str, pl.Schema] = {}
    client.mirror(CALENDAR_KEY)
    calendar = pl.read_parquet(client.local_path(CALENDAR_KEY))["date"].sort().to_list()
    out_root = client.local_path(UPLOAD_PREFIX.rstrip("/"))
    names: dict[str, None] = {}
    for year in years:
        est: dict[str, pl.LazyFrame] = {}
        for n, files in table_files.items():
            selected = _prune_table_files(n, files, year)
            if selected:
                est[n] = pl.scan_parquet([str(p) for p in selected], hive_partitioning=False)
            else:
                if n not in empty_schemas:
                    empty_schemas[n] = pl.scan_parquet(str(files[0][1]), hive_partitioning=False).collect_schema()
                est[n] = pl.LazyFrame(schema=empty_schemas[n])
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
