"""BRAIN option9 (Quantcha "Option Analytics") per-tenor fields as wide date x sec_id matrices, from OptionMetrics
per-expiry aggregates (``data/wrds_us/optionm_all/opprcd_agg<YYYY>``: per secid, date, expiry and call/put the
contract count, open interest, volume and open-interest-weighted strike +- mid; built server-side by
``scripts/wrds_us_archive.py`` group ``extra3``) and the standardized-option forward (``stdopd``).

Layout is pv1's: ``alphalab/features/<field>/year=YYYY.parquet`` (+ ``.meta.json``).

Rules (Quantcha QOA methodology)
-----
* Per expiry (days to expiry ``dte`` = expiry - date, at least 1):
  * ``pcr_oi`` / ``pcr_vol`` = put / call open interest (volume): null without calls (none or a total of 0), 0 with
    calls and no puts;
  * ``call_breakeven`` = open-interest-weighted mean of strike + mid over the quoted calls (best bid > 0),
    ``put_breakeven`` = the same of strike - mid over the quoted puts, ``option_breakeven`` = both pooled.
* ``<metric>_<N>``: linear interpolation in ``dte`` between the latest expiry with dte <= N and the earliest with
  dte >= N; with only one side, that expiry's value (Quantcha: the closest expiry outside the range). A side whose
  metric is null leaves the other side's value.
* ``forward_price_<N>``: ``stdopd.forward_price`` of the call at the standardized tenor (the option8 tenor map: 20 =
  linear between 10 and 30, 1080 = 730). A stand-in: Quantcha's synthetic forward needs per-contract quotes.
* Every field carries its last value forward up to ``CARRY_SESSIONS`` sessions over days without one (expiries with
  no quotes or open interest that day), across year boundaries (batch 12: carrying 60 sessions matches BRAIN's
  coverage and fits best; 5 and 20 fit less, 250 no better).
* The all-expiry ratios ``pcr_oi_all`` / ``pcr_vol_all`` are built by ``features_option8`` from ``opvold``.
"""

from __future__ import annotations

from collections.abc import Iterator
import datetime as dt
import logging
from pathlib import Path

import numpy as np
import polars as pl

from alphalab.build.features_option8 import (
    ID_MAP_KEY,
    IV_TENORS,
    OM_PREFIX,
    STD_DAYS,
    _run_counts,
    _run_starts,
    map_secid,
)
from alphalab.build.features_pv1 import UPLOAD_PREFIX, _to_wide, _write
from alphalab.build.master import _git_commit
from alphalab.lake.client import LakeClient

log = logging.getLogger(__name__)

DATASET = "option9"
DEFAULT_YEARS = range(2009, 2026)
TENORS = IV_TENORS
METRICS = ("pcr_oi", "pcr_vol", "call_breakeven", "put_breakeven", "option_breakeven")
FIELDS = tuple(f"{m}_{n}" for m in METRICS for n in TENORS) + tuple(f"forward_price_{n}" for n in TENORS)
CARRY_SESSIONS = 60
CALENDAR_KEY = "alphalab/master/calendar.parquet"


def carry(long: pl.DataFrame, field: str, sessions: list[dt.date], prior: pl.DataFrame | None = None,
          limit: int = CARRY_SESSIONS) -> pl.DataFrame:
    """Wide ``date`` + ``str(sec_id)`` on exactly ``sessions``, each column forward-filled up to ``limit`` sessions;
    ``prior`` (the previous year's wide file) warms the fill up across the year boundary. All-null columns dropped."""
    cols = sorted(set(long["sec_id"].to_list()) | {int(c) for c in (prior.columns[1:] if prior is not None else [])})
    frame = pl.DataFrame({"date": pl.Series(sessions, dtype=pl.Date)})
    wide = frame.join(_to_wide(long, field, cols), on="date", how="left") if not long.is_empty() else frame.with_columns(
        [pl.lit(None, dtype=pl.Float64).alias(str(c)) for c in cols])
    if prior is not None and prior.height:
        wide = pl.concat([prior.tail(limit).with_columns(pl.exclude("date").cast(pl.Float64)), wide], how="diagonal")
    wide = wide.with_columns(pl.exclude("date").forward_fill(limit=limit)).filter(pl.col("date") >= sessions[0])
    keep = [c for c in wide.columns[1:] if wide[c].null_count() < wide.height]
    return wide.select("date", *keep)


def per_expiry(agg: pl.DataFrame) -> pl.DataFrame:
    """``agg``: rows ``sec_id, date, exdate, cp_flag, oi, vol, oi_quoted, oi_x_strike_plus_mid,
    oi_x_strike_minus_mid``. Returns ``sec_id, date, dte`` + METRICS, one row per expiry (dte >= 1)."""
    a = agg.with_columns((pl.col("exdate") - pl.col("date")).dt.total_days().alias("dte")).filter(pl.col("dte") >= 1)
    side = a.group_by("sec_id", "date", "dte", "cp_flag").agg(
        pl.col("oi").sum(), pl.col("vol").sum(), pl.col("oi_quoted").sum(),
        pl.col("oi_x_strike_plus_mid").sum(), pl.col("oi_x_strike_minus_mid").sum())
    c = side.filter(pl.col("cp_flag") == "C").drop("cp_flag")
    p = side.filter(pl.col("cp_flag") == "P").drop("cp_flag")
    e = c.join(p, on=["sec_id", "date", "dte"], how="full", coalesce=True, suffix="_p")

    def ratio(m: str) -> pl.Expr:
        calls, puts = pl.col(m), pl.col(f"{m}_p").fill_null(0.0)
        return pl.when(calls.is_not_null() & (calls > 0)).then(puts / calls)

    def mean(num: pl.Expr, den: pl.Expr) -> pl.Expr:
        return pl.when(den > 0).then(num / den)

    return e.select(
        "sec_id", "date", "dte",
        ratio("oi").alias("pcr_oi"), ratio("vol").alias("pcr_vol"),
        mean(pl.col("oi_x_strike_plus_mid"), pl.col("oi_quoted")).alias("call_breakeven"),
        mean(pl.col("oi_x_strike_minus_mid_p"), pl.col("oi_quoted_p")).alias("put_breakeven"),
        mean(pl.col("oi_x_strike_plus_mid").fill_null(0.0) + pl.col("oi_x_strike_minus_mid_p").fill_null(0.0),
             pl.col("oi_quoted").fill_null(0.0) + pl.col("oi_quoted_p").fill_null(0.0)).alias("option_breakeven"),
    )


def _prepare_tenor_arrays(
    e: pl.DataFrame, metrics: tuple[str, ...]
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]], int] | None:
    """Filter invalid dte, sort once by (sec_id, date, dte), and extract compact arrays (releasing e_sorted)."""
    dte_dtype = e.schema["dte"]
    if dte_dtype.is_float():
        e = e.filter(pl.col("dte").is_not_null() & pl.col("dte").is_not_nan())
    elif e["dte"].null_count():
        e = e.filter(pl.col("dte").is_not_null())
    if e.height == 0:
        return None
    if dte_dtype.is_unsigned_integer():
        e = e.with_columns(pl.col("dte").cast(pl.Int64))
    e_sorted, starts, _ = _run_starts(e.lazy().sort("sec_id", "date", "dte", maintain_order=True), ["sec_id", "date"])
    del e
    keys = e_sorted[starts].select("date", "sec_id")
    last_idx = e_sorted.height - 1
    ends = np.append(starts[1:], e_sorted.height)
    dte = e_sorted["dte"].to_numpy()
    metric_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for m in metrics:
        s = e_sorted[m].cast(pl.Float64)
        metric_arrays[m] = (s.is_not_null().to_numpy(), s.fill_null(np.nan).to_numpy())
    del e_sorted
    return keys, starts, ends, dte, metric_arrays, last_idx


def _interpolate_tenor_cols(
    n: int,
    metrics: tuple[str, ...],
    starts: np.ndarray,
    ends: np.ndarray,
    dte: np.ndarray,
    metric_arrays: dict[str, tuple[np.ndarray, np.ndarray]],
    last_idx: int,
) -> list[pl.Series]:
    n_le = _run_counts(dte <= n, starts)
    n_ge = _run_counts(dte >= n, starts)
    lo = np.maximum(starts + n_le - 1, 0)
    hi = np.minimum(ends - n_ge, last_idx)
    d_lo, d_hi = dte[lo], dte[hi]
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(d_hi > d_lo, (n - d_lo) / (d_hi - d_lo), 0.0)
    has_lo = n_le > 0
    has_hi = n_ge > 0
    cols: list[pl.Series] = []
    for m in metrics:
        ok, arr = metric_arrays[m]
        has_a = has_lo & ok[lo]
        has_b = has_hi & ok[hi]
        a, b = arr[lo], arr[hi]
        with np.errstate(invalid="ignore"):
            val = np.where(has_a & has_b, a + (b - a) * w, np.where(has_a, a, b))
        cols.append(pl.Series(f"{m}_{n}", val, dtype=pl.Float64).set(pl.Series(~(has_a | has_b)), None))
    return cols


def iter_tenors(
    e: pl.DataFrame, tenors: tuple[int, ...] = TENORS, metrics: tuple[str, ...] = METRICS
) -> Iterator[tuple[int, pl.DataFrame]]:
    """Yield ``(tenor, df)`` one tenor at a time from a single sort pass so peak memory stays bounded."""
    state = _prepare_tenor_arrays(e, metrics)
    if state is None:
        empty_base = {"date": e.schema["date"], "sec_id": e.schema["sec_id"]}
        del e
        for n in tenors:
            yield n, pl.DataFrame(schema={**empty_base, **{f"{m}_{n}": pl.Float64 for m in metrics}})
        return
    del e
    keys, starts, ends, dte, metric_arrays, last_idx = state
    for n in tenors:
        yield n, keys.with_columns(_interpolate_tenor_cols(n, metrics, starts, ends, dte, metric_arrays, last_idx))


def at_tenors(e: pl.DataFrame, tenors: tuple[int, ...] = TENORS, metrics: tuple[str, ...] = METRICS) -> pl.DataFrame:
    """Each metric at all requested ``tenors`` in one sort pass: linear in dte between the bracketing expiries,
    else the one side present (or the non-null side when one side is null)."""
    state = _prepare_tenor_arrays(e, metrics)
    if state is None:
        schema = {"date": e.schema["date"], "sec_id": e.schema["sec_id"],
                  **{f"{m}_{n}": pl.Float64 for n in tenors for m in metrics}}
        return pl.DataFrame(schema=schema)
    keys, starts, ends, dte, metric_arrays, last_idx = state
    cols: list[pl.Series] = []
    for n in tenors:
        cols.extend(_interpolate_tenor_cols(n, metrics, starts, ends, dte, metric_arrays, last_idx))
    return keys.with_columns(cols)


def at_tenor(e: pl.DataFrame, n: int, metrics: tuple[str, ...] = METRICS) -> pl.DataFrame:
    """Each metric at ``n`` days: linear in dte between the bracketing expiries, else the one side present."""
    return at_tenors(e, (n,), metrics)


def forward_fields(std: pl.DataFrame) -> pl.DataFrame:
    """``std``: ``sec_id, date, days, cp_flag, forward_price``. Returns ``date, sec_id`` + forward_price_<N>."""
    x = std.filter((pl.col("cp_flag") == "C") & pl.col("forward_price").is_not_null()).with_columns(
        pl.col("days").cast(pl.Int64))
    w = x.pivot(on="days", index=["sec_id", "date"], values="forward_price", aggregate_function="first")
    for d in (10, 30, 730, *STD_DAYS.values()):
        if str(d) not in w.columns:
            w = w.with_columns(pl.lit(None, dtype=pl.Float64).alias(str(d)))
    cols = [pl.col(str(STD_DAYS[n])).alias(f"forward_price_{n}") for n in STD_DAYS]
    cols.append(((pl.col("10") + pl.col("30")) / 2).alias("forward_price_20"))
    cols.append(pl.col("730").alias("forward_price_1080"))
    return w.select("date", "sec_id", *cols)


def build_features_option9(client: LakeClient, years: range = DEFAULT_YEARS, fields: set[str] | None = None) -> list[str]:
    """Build option9 into the local mirror year by year, uploading every file written to the same key."""
    want = [f for f in FIELDS if fields is None or f in fields]
    unknown = sorted(set(fields or ()) - set(FIELDS))
    if unknown:
        raise ValueError(f"not option9 per-tenor fields: {', '.join(unknown)}")
    client.mirror(ID_MAP_KEY)
    id_map = pl.read_parquet(client.local_path(ID_MAP_KEY))
    out_root = client.local_path(UPLOAD_PREFIX.rstrip("/"))
    meta0 = {"kind": "MATRIX", "dataset": DATASET, "git_commit": _git_commit(),
             "built_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    written: dict[str, None] = {}

    client.mirror(CALENDAR_KEY)
    calendar = pl.read_parquet(client.local_path(CALENDAR_KEY))["date"].sort().to_list()

    def emit(long: pl.DataFrame, f: str, year: int, source: str, uploads: list[tuple[Path, str]]) -> None:
        long = long.select("date", "sec_id", f).filter(pl.col(f).is_not_null() & pl.col(f).is_finite())
        sessions = [d for d in calendar if d.year == year]
        if not sessions:
            return
        prev = out_root / f / f"year={year - 1}.parquet"
        if not prev.exists():
            client.mirror(f"{UPLOAD_PREFIX}{f}/year={year - 1}.")
        prior = pl.read_parquet(prev) if prev.exists() else None
        wide = carry(long, f, sessions, prior)
        if wide.width <= 1:
            return
        _write(wide, f, out_root, year, {**meta0, "rule": {"source": source, "recipe": "see module doc",
                                                           "carry_sessions": CARRY_SESSIONS}})
        for suffix in ("parquet", "meta.json"):
            path = out_root / f / f"year={year}.{suffix}"
            uploads.append((path, f"{UPLOAD_PREFIX}{f}/{path.name}"))
        written[f] = None

    for year in years:
        year_uploads: list[tuple[Path, str]] = []
        tenor_want = [f for f in want if not f.startswith("forward_price_")]
        src = f"{OM_PREFIX}opprcd_agg{year}/"
        if tenor_want and client.list_keys(src):
            d = Path(client.mirror(src))
            agg = map_secid(pl.read_parquet(sorted(d.glob("*.parquet")), columns=[
                "secid", "date", "exdate", "cp_flag", "oi", "vol", "oi_quoted", "oi_x_strike_plus_mid",
                "oi_x_strike_minus_mid"]), id_map)
            e = per_expiry(agg)
            del agg
            req_tenors = tuple(n for n in TENORS if any(f.endswith(f"_{n}") for f in tenor_want))
            req_metrics = tuple(m for m in METRICS if any(f.startswith(f"{m}_") for f in tenor_want))
            tenor_fields = {n: [f for f in tenor_want if f.endswith(f"_{n}")] for n in req_tenors}
            tenor_iter = iter_tenors(e, req_tenors, req_metrics)
            del e
            for n, t_n in tenor_iter:
                for f in tenor_fields[n]:
                    emit(t_n, f, year, src, year_uploads)
                del t_n
        fwd_want = [f for f in want if f.startswith("forward_price_")]
        std_src = f"{OM_PREFIX}stdopd{year}/"
        if fwd_want and client.list_keys(std_src):
            d = Path(client.mirror(std_src))
            std = map_secid(pl.read_parquet(sorted(d.glob("*.parquet")),
                                            columns=["secid", "date", "days", "cp_flag", "forward_price"]), id_map)
            fwd = forward_fields(std)
            del std
            for f in fwd_want:
                emit(fwd, f, year, std_src, year_uploads)
        client.put_files(year_uploads)
        log.info("%d: %d fields written so far", year, len(written))
    return [f for f in want if f in written]
