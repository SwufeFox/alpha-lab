"""Build model51 risk fields from lake returns or an explicit adjusted SPY series.

The BRAIN field map defines beta, correlation, and systematic and unsystematic
risk on paired log returns. Each window includes sessions in (d - window days, d].
It requires history through the left boundary and at least half its session count
in valid pairs (rounded down, with a minimum of two). The risk recipes use either
the sample variance decomposition or the shares r² and 1 - r². Calibration
identified the variance form for BRAIN's systematic risk fields.

The explicit benchmark builder uses decimal returns and requires a full window
of paired exchange sessions. Its local field IDs identify the session windows.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import logging
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import polars as pl

from alphalab.build.features_pv1 import PANEL_PREFIX, UPLOAD_PREFIX, _write, write_wide
from alphalab.build.master import _git_commit
from alphalab.build.universe import CALENDAR_KEY
from alphalab.fields.field_map import FieldSpec, load_field_map
from alphalab.lake.client import LakeClient

log = logging.getLogger(__name__)

DATASET = "model51"
FAMILY = "risk"
RETURNS_PREFIX = "alphalab/features/returns/"
ID_MAP_KEY = "alphalab/master/id_map.parquet"
SEC_CHUNK = 1000
DEFAULT_YEARS = range(2009, 2027)

WINDOWS = (30, 60, 90, 360)
RULES = {
    "beta": "sample covariance of equity and SPY returns / sample variance of SPY returns",
    "corr": "Pearson correlation of equity and SPY returns",
    "systematic_variance": "beta squared times sample variance of SPY returns",
    "residual_variance": "sample variance of equity returns minus systematic variance",
}
FIELDS = tuple(f"model51_{stat}_{window}d" for window in WINDOWS for stat in RULES)
# Covariance uses rolling products and sums. Suppress effectively constant benchmark
# windows and allow small rounding error in the sample variance decomposition.
BENCHMARK_SPREAD_RTOL = 1e-7
VARIANCE_RTOL = 1e-9


def _check_dates(rows: pl.DataFrame, keys: list[str], source: str) -> None:
    if rows.schema.get("date") != pl.Date:
        raise ValueError(f"{source}: date must be Parquet Date")
    if any(rows[key].null_count() for key in keys):
        raise ValueError(f"{source}: null values in key {keys}")
    if rows.select(pl.struct(keys).is_duplicated().any()).item():
        raise ValueError(f"{source}: duplicate key {keys}")


def _scan_returns(path: Path, keys: list[str]) -> pl.LazyFrame:
    scan = pl.scan_parquet(path)
    schema = scan.collect_schema()
    if schema.get("date") != pl.Date:
        raise ValueError(f"{path}: date must be Parquet Date")
    if "sec_id" in keys and ("sec_id" not in schema or not schema["sec_id"].is_integer()):
        raise ValueError(f"{path}: sec_id must be an integer")
    if "returns" not in schema or not schema["returns"].is_numeric():
        raise ValueError(f"{path}: returns must be numeric")
    return scan.select(*keys, pl.col("returns").cast(pl.Float64))


def _check_returns(rows: pl.DataFrame, source: str) -> None:
    if rows.select((~pl.col("returns").is_finite()).any()).item():
        raise ValueError(f"{source}: non-finite returns (use null for missing returns)")


def _check_sessions(rows: pl.DataFrame, calendar: pl.DataFrame, source: str) -> None:
    if not rows.select("date").unique().join(calendar.select("date"), on="date", how="anti").is_empty():
        raise ValueError(f"{source}: date outside the applicable master/calendar sessions")


def _rolling_fields(
    rows: pl.DataFrame, sessions: pl.DataFrame, window: int, year_start: dt.date, selected: dict[str, str]
) -> pl.DataFrame:
    # Benchmark moments are common to all complete windows on each date.
    x = pl.col("spy")
    y = pl.col("returns")
    benchmark = sessions.with_columns(
        _vx=x.rolling_var(window),
        _low=x.rolling_min(window),
        _high=x.rolling_max(window),
    )
    benchmark = benchmark.select(
        "date",
        pl.when(
            (pl.col("_high") - pl.col("_low"))
            > BENCHMARK_SPREAD_RTOL * pl.max_horizontal(pl.col("_high").abs(), pl.col("_low").abs())
        ).then(pl.col("_vx")).alias("_vx"),
    )

    # With unique, sorted session indices, the endpoints span exactly window - 1
    # sessions iff there are no absent equity rows in the window. The rolling
    # covariance additionally requires all window returns to be non-null.
    index = pl.col("session")
    # A fixed shift from each series' first observed return reduces cancellation
    # in rolling covariance without changing any fit with a complete window.
    x_origin = sessions["spy"].drop_nulls().first()
    moments = (
        rows.lazy()
        .filter(index >= sessions["session"][0])
        .with_columns(_spy=x - x_origin, _equity=y - y.drop_nulls().first().over("sec_id"))
        .with_columns(
            _complete=(index - index.shift(window - 1).over("sec_id")) == window - 1,
            _cov=pl.rolling_cov("_spy", "_equity", window_size=window).over("sec_id"),
            _vy=y.rolling_var(window).over("sec_id"),
            _constant=(y.rolling_min(window).over("sec_id") == y.rolling_max(window).over("sec_id")),
        )
        .filter(pl.col("date") >= year_start)
        .select("date", "sec_id", "_complete", "_cov", "_vy", "_constant")
        .join(benchmark.lazy(), on="date", how="left")
        .with_columns(
            _cov=pl.when(pl.col("_constant")).then(0.0).otherwise(pl.col("_cov")),
            _vy=pl.when(pl.col("_constant")).then(0.0).otherwise(pl.col("_vy")),
        )
    )
    vx, vy, cov = pl.col("_vx"), pl.col("_vy"), pl.col("_cov")
    exposure = cov / vx.sqrt()
    systematic = exposure.pow(2)
    valid = (
        pl.col("_complete") & (vx > 0) & vx.is_finite() & vy.is_finite() & cov.is_finite()
        & (vy >= 0) & systematic.is_finite() & (systematic - vy <= VARIANCE_RTOL * vy)
    )
    expressions = {
        "beta": cov / vx,
        "corr": pl.when(vy > 0).then((exposure / vy.sqrt()).clip(-1.0, 1.0)),
        "systematic_variance": systematic,
        "residual_variance": (vy - systematic).clip(lower_bound=0.0),
    }
    return moments.select(
        "date", "sec_id",
        *[
            pl.when(valid & expressions[stat].is_finite()).then(expressions[stat]).alias(field)
            for stat, field in selected.items()
        ],
    ).collect()


def build_benchmark_model51(
    client: LakeClient, benchmark: Path, years: Iterable[int], fields: set[str] | None = None,
) -> list[str]:
    """Build the selected wide fields in the lake mirror and publish their year files.

    The local ``benchmark`` Parquet must contain unique Date ``date`` keys on
    master/calendar and at least one finite numeric return in decimal units in
    ``returns``. Null or omitted observations stay missing. Absent warmup partitions
    or too few preceding sessions yield nulls until a full window is available.
    Years without equity rows are skipped. The field names describe local recipes
    and have no verified BRAIN mapping.
    """
    if fields is not None and (unknown := fields.difference(FIELDS)):
        raise ValueError(f"unknown model51 fields: {', '.join(sorted(unknown))}")
    selected = {
        window: {stat: f"model51_{stat}_{window}d" for stat in RULES
                 if fields is None or f"model51_{stat}_{window}d" in fields}
        for window in WINDOWS
    }
    selected = {window: stats for window, stats in selected.items() if stats}
    years = sorted(set(years))
    if not selected or not years:
        return []

    benchmark_path = Path(benchmark)
    benchmark = _scan_returns(benchmark_path, ["date"]).collect()
    _check_dates(benchmark, ["date"], str(benchmark_path))
    _check_returns(benchmark, str(benchmark_path))
    if benchmark["returns"].null_count() == benchmark.height:
        raise ValueError(f"{benchmark_path}: no SPY return observations")

    calendar = pl.read_parquet(client.mirror(CALENDAR_KEY, suffixes=(".parquet",)), columns=["date"])
    _check_dates(calendar, ["date"], CALENDAR_KEY)
    if calendar.is_empty():
        raise ValueError(f"{CALENDAR_KEY}: no exchange sessions")
    _check_sessions(benchmark, calendar, str(benchmark_path))
    sessions = calendar.sort("date").with_row_index("session").with_columns(pl.col("session").cast(pl.Int32))
    sessions = sessions.join(benchmark.rename({"returns": "spy"}), on="date", how="left", maintain_order="left")
    with benchmark_path.open("rb") as file:
        benchmark_hash = hashlib.file_digest(file, "sha256").hexdigest()
    base = {
        "inputs": {
            "panel": PANEL_PREFIX,
            "calendar": CALENDAR_KEY,
            "benchmark": {"symbol": "SPY", "file": benchmark_path.name, "sha256": benchmark_hash,
                          "column": "returns", "adjusted": True},
        },
        "variance_ddof": 1,
        "ols_intercept": True,
        "window_end": "inclusive",
        "benchmark_spread_rtol": BENCHMARK_SPREAD_RTOL,
        "variance_roundoff_rtol": VARIANCE_RTOL,
        "brain_verification": "unverified",
        "git_commit": _git_commit(),
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }

    out_root = client.local_path(UPLOAD_PREFIX.rstrip("/"))
    partitions: dict[int, Path] = {}
    uploads: list[tuple[Path, str]] = []
    written: set[str] = set()
    for year in years:
        start, end = dt.date(year, 1, 1), dt.date(year, 12, 31)
        current = sessions.filter(pl.col("date").is_between(start, end))
        if current.is_empty():
            log.info("%d: no calendar sessions, skipped", year)
            continue
        first_session = max(0, current["session"][0] - max(selected) + 1)
        year_sessions = sessions.slice(first_session, current["session"][-1] - first_session + 1)
        warmup_start = year_sessions["date"][0]
        parts = []
        for source_year in range(warmup_start.year, year + 1):
            key = f"{PANEL_PREFIX}year={source_year}.parquet"
            if source_year not in partitions:
                partitions[source_year] = client.mirror(key, suffixes=(".parquet",))
            path = partitions[source_year]
            if not path.is_file():
                continue
            scan = _scan_returns(path, ["date", "sec_id"])
            if source_year < year:
                scan = scan.filter(pl.col("date").is_null() | (pl.col("date") >= warmup_start))
            rows = scan.collect()
            _check_dates(rows, ["date", "sec_id"], key)
            _check_returns(rows, key)
            _check_sessions(rows, year_sessions.filter(pl.col("date").dt.year() == source_year), key)
            parts.append(rows.with_columns(pl.col("sec_id").cast(pl.Int64)))
        if not parts:
            continue
        rows = pl.concat(parts)
        target = rows.select("date", "sec_id").filter(pl.col("date") >= start)
        if target.is_empty():
            log.info("%d: no panel rows, skipped", year)
            continue
        securities = target["sec_id"].unique().sort()
        rows = (
            rows.join(securities.to_frame(), on="sec_id", how="semi")
            .join(year_sessions, on="date", how="left")
            .sort("sec_id", "session")
        )
        missing_dates = current.select("date").join(target.select("date").unique(), on="date", how="anti")
        # An all-null row keeps an absent panel session on the wide date axis.
        missing_dates = missing_dates.with_columns(pl.lit(securities[0], dtype=pl.Int64).alias("sec_id"))
        columns = securities.to_list()
        for window, stats in selected.items():
            window_start = max(0, current["session"][0] - window + 1)
            window_sessions = year_sessions.slice(window_start - first_session)
            values = _rolling_fields(rows, window_sessions, window, start, stats)
            for stat, field in stats.items():
                values_long = pl.concat([
                    values.select("date", "sec_id", field),
                    missing_dates.with_columns(pl.lit(None, dtype=pl.Float64).alias(field)),
                ])
                meta = {**base, "rule": RULES[stat], "window_sessions": window, "min_paired_observations": window}
                path = write_wide(values_long, field, out_root, columns, meta)
                for file in (path, path.with_suffix(".meta.json")):
                    uploads.append((file, f"{UPLOAD_PREFIX}{field}/{file.name}"))
                written.add(field)
        log.info("%d: model51 fields for %d securities and %d sessions", year, len(securities), current.height)

    client.put_files(uploads)
    return [field for field in FIELDS if field in written]


def _window_stats(cums: list[np.ndarray], lo: np.ndarray, hi: np.ndarray, full: np.ndarray) -> dict[str, np.ndarray]:
    """Sums over rows [lo, hi) of the cumulative arrays, then moments; NaN with fewer pairs than half the window's
    rows (``(hi - lo) // 2``, at least 2) and on rows whose window is not ``full`` (starts before the history)."""
    n, sx, sy, sxx, syy, sxy = (c[hi] - c[lo] for c in cums)
    need = np.where(full, np.maximum((hi - lo) // 2, 2), np.inf)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        n_ = np.where(n >= need, n, np.nan)
        vx = (sxx - sx * sx / n_) / (n_ - 1)
        vy = (syy - sy * sy / n_) / (n_ - 1)
        cov = (sxy - sx * sy / n_) / (n_ - 1)
        beta = cov / vx
        corr = cov / np.sqrt(vx * vy)
    return {"vx": vx, "vy": vy, "beta": beta, "corr": corr}


def _field(kind: str, form: str, s: dict[str, np.ndarray]) -> np.ndarray:
    beta, corr = s["beta"], s["corr"]
    if kind == "beta":
        out = beta
    elif kind == "correlation":
        out = corr
    elif kind == "systematic":
        out = corr**2 if form == "share" else beta**2 * s["vx"]
    else:
        out = 1 - corr**2 if form == "share" else s["vy"] - beta**2 * s["vx"]
    return np.where(np.isfinite(out), out, np.nan)


def build_model51(
    returns: pl.DataFrame, spy_sec_id: int, specs: list[FieldSpec], out_root: Path, years: range
) -> list[str]:
    """Write the model51 fields of ``specs`` for ``years``. ``returns`` is the wide returns feature over all years
    (prior years warm up the windows); its rows are the sessions. Returns the ids written."""
    for s in specs:
        if s.family != FAMILY:
            raise ValueError(f"{s.id}: family {s.family!r} is not built by model51 features")
    spy_col = str(spy_sec_id)
    if spy_col not in returns.columns:
        raise ValueError(f"SPY sec_id {spy_sec_id} is not a column of returns")
    if not returns["date"].is_sorted():
        returns = returns.sort("date")
    dates = returns["date"].to_list()
    d64 = np.array(dates, dtype="datetime64[D]")
    names = sorted((c for c in returns.columns if c != "date"), key=int)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_all = np.log1p(returns[spy_col].cast(pl.Float64).to_numpy())
    x_all = np.where(np.isfinite(x_all), x_all, np.nan)
    windows = sorted({s.params["window"] for s in specs})
    max_w = windows[-1] if windows else 1
    commit, built_at = _git_commit(), dt.datetime.now(dt.timezone.utc).isoformat()
    inputs = {"returns": RETURNS_PREFIX, "benchmark_sec_id": spy_sec_id}
    written: dict[str, None] = {}
    for year in years:
        idx = [i for i, d in enumerate(dates) if d.year == year]
        if not idx or not specs:
            log.info("%d: no sessions, skipped", year)
            continue
        i0, i1 = idx[0], idx[-1] + 1
        # window rows (d - w days, d]: first row after d - w; cumulative arrays start at the earliest such row
        los = {w: np.searchsorted(d64, d64[i0:i1] - np.timedelta64(w, "D"), side="right") for w in windows}
        full = {w: d64[0] <= d64[i0:i1] - np.timedelta64(w, "D") for w in windows}  # history covers the window
        start = int(los[max_w][0]) if windows else i0
        hi = np.arange(i0, i1) - start + 1  # exclusive row ends into the cumulative arrays
        year_cols = [n for n in names if returns[n][i0:i1].null_count() < i1 - i0]
        x = x_all[start:i1]
        parts: dict[str, list[np.ndarray]] = {s.id: [] for s in specs}
        for c0 in range(0, len(year_cols), SEC_CHUNK):
            cols = year_cols[c0:c0 + SEC_CHUNK]
            with np.errstate(divide="ignore", invalid="ignore"):
                y = np.log1p(returns.select(cols)[start:i1].to_numpy().astype(np.float64, copy=False))
            valid = np.isfinite(y) & np.isfinite(x)[:, None]  # NaN and +-inf (return -1.0) are missing
            xv = np.where(valid, x[:, None], 0.0)
            yv = np.where(valid, y, 0.0)
            pad = np.zeros((1, y.shape[1]))
            cums = [
                np.vstack([pad, np.cumsum(a, axis=0)])
                for a in (valid.astype(np.float64), xv, yv, xv * xv, yv * yv, xv * yv)
            ]
            stats = {w: _window_stats(cums, los[w] - start, hi, full[w]) for w in windows}
            del cums
            for s in specs:
                p = s.params
                parts[s.id].append(_field(p["kind"], p["form"], stats[p["window"]]))
        for s in specs:
            mat = np.hstack(parts[s.id]) if parts[s.id] else np.empty((i1 - i0, 0))
            wide = pl.DataFrame(mat, schema=year_cols, orient="row", nan_to_null=True).with_columns(
                pl.Series("date", dates[i0:i1], dtype=pl.Date)
            ).select("date", *year_cols)
            meta = {
                "rule": {"family": s.family, "params": s.params}, "kind": "MATRIX", "dataset": DATASET,
                "inputs": inputs, "git_commit": commit, "built_at": built_at,
            }
            _write(wide, s.id, Path(out_root), year, meta)
            written[s.id] = None
        log.info("%d: %d fields written so far", year, len(written))
    return [s.id for s in specs if s.id in written]


def _spy_sec_id(id_map: pl.DataFrame, on: dt.date) -> int:
    hit = id_map.filter(
        (pl.col("id_type") == "ticker") & (pl.col("id_value") == "SPY")
        & (pl.col("valid_from") <= on) & (pl.col("valid_to").is_null() | (pl.col("valid_to") >= on))
    )
    if hit.is_empty():
        raise ValueError(f"no SPY row open on {on} in id_map")
    return int(hit["sec_id"][0])


def build_features_model51(
    client: LakeClient, years: Iterable[int] = DEFAULT_YEARS, fields: set[str] | None = None,
) -> list[str]:
    """Build selected BRAIN fields from the field map and upload them to the lake."""
    specs = [
        s for s in load_field_map().values()
        if s.dataset == DATASET and s.family == FAMILY and (fields is None or s.id in fields)
    ]
    years = sorted(set(years))
    if not specs or not years:
        return []
    ret_dir = Path(client.mirror(RETURNS_PREFIX))
    id_map = pl.read_parquet(client.mirror(ID_MAP_KEY))
    spy = _spy_sec_id(id_map, dt.date.today())
    files = {int(p.stem.split("=")[1]): p for p in ret_dir.glob("year=*.parquet")}
    out_root = client.local_path(UPLOAD_PREFIX.rstrip("/"))
    names: dict[str, None] = {}
    for year in years:
        # the 360-calendar-day window reaches into the prior year only
        ys = [y for y in (year - 1, year) if y in files]
        if year not in ys:
            continue
        returns = pl.concat([pl.read_parquet(files[y]) for y in ys], how="diagonal").sort("date")
        uploads = []
        for field in build_model51(returns, spy, specs, out_root, range(year, year + 1)):
            names[field] = None
            for suffix in ("parquet", "meta.json"):
                path = out_root / field / f"year={year}.{suffix}"
                uploads.append((path, f"{UPLOAD_PREFIX}{field}/{path.name}"))
        client.put_files(uploads)
    return list(names)
