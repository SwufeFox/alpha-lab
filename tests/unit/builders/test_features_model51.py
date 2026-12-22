import datetime as dt
import json
from pathlib import Path
from statistics import correlation, covariance, variance

import numpy as np
import polars as pl
import pytest

from alphalab.build import features_model51 as model51
from alphalab.fields.field_map import FieldSpec

BETA = "model51_beta_30d"
SPY = 100
STOCK = 200


class LocalLake:
    def __init__(self, root: Path):
        self.root = root
        self.mirrored = []
        self.uploaded = []

    def local_path(self, key):
        return self.root / key

    def mirror(self, key, suffixes=(".parquet", ".json")):
        self.mirrored.append(key)
        return self.local_path(key)

    def put_file(self, path, key):
        assert path == self.local_path(key)
        assert path.is_file()
        self.uploaded.append(key)

    def put_files(self, items, max_workers=None):
        for path, key in items:
            self.put_file(path, key)


def sessions(start: dt.date, count: int) -> list[dt.date]:
    dates = []
    while len(dates) < count:
        if start.weekday() < 5:
            dates.append(start)
        start += dt.timedelta(days=1)
    return dates


def write_table(frame: pl.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)
    return path


def inputs(tmp_path, dates, spy, panel):
    lake = LocalLake(tmp_path / "lake")
    write_table(pl.DataFrame({"date": dates[::-1]}), lake.local_path(model51.CALENDAR_KEY))
    years = panel.with_columns(year=pl.col("date").dt.year()).partition_by("year", as_dict=True, include_key=False)
    for year, rows in years.items():
        write_table(rows.reverse(), lake.local_path(f"{model51.PANEL_PREFIX}year={year[0]}.parquet"))
    return lake, write_table(spy.reverse(), tmp_path / "spy.parquet")


def equity(dates, returns, sec_id=2):
    return pl.DataFrame({"date": dates, "sec_id": sec_id, "returns": returns})


def wide(lake, field, year=2020):
    return pl.read_parquet(lake.local_path(f"{model51.UPLOAD_PREFIX}{field}/year={year}.parquet"))


def test_all_recipes_with_prior_years_and_sample_variance(tmp_path):
    dates = sessions(dt.date(2018, 5, 7), 455)
    spy = [((i % 11) - 5) / 250 for i in range(len(dates))]
    y = [0.002 + 1.5 * x + ((i % 3) - 1) / 300 for i, x in enumerate(spy)]
    panel = pl.concat([
        equity(dates, y),
        equity(dates, [-2 * x + 0.01 for x in spy], sec_id=4),
        equity(dates, 0.03, sec_id=7),
        equity(dates[:15], y[:15], sec_id=20),
    ])
    lake, benchmark = inputs(tmp_path, dates, pl.DataFrame({"date": dates, "returns": spy}), panel)
    fields = model51.build_benchmark_model51(lake, benchmark, [2020])
    assert fields == [f"model51_{stat}_{w}d" for w in (30, 60, 90, 360)
                      for stat in ("beta", "corr", "systematic_variance", "residual_variance")]
    first = next(i for i, date in enumerate(dates) if date.year == 2020)
    assert dates[first - 359].year == 2018
    for window in (30, 60, 90, 360):
        x_window, y_window = spy[first - window + 1:first + 1], y[first - window + 1:first + 1]
        beta = covariance(x_window, y_window) / variance(x_window)
        systematic = beta ** 2 * variance(x_window)
        expected = {
            "beta": beta,
            "corr": correlation(x_window, y_window),
            "systematic_variance": systematic,
            "residual_variance": variance(y_window) - systematic,
        }
        perfect_fit = {"beta": -2, "corr": -1, "systematic_variance": 4 * variance(x_window), "residual_variance": 0}
        for stat, value in expected.items():
            output = wide(lake, f"model51_{stat}_{window}d")
            assert output.columns == ["date", "2", "4", "7"]
            assert output["date"].to_list() == dates[first:]
            assert output["2"][0] == pytest.approx(value)
            assert output["4"][0] == pytest.approx(perfect_fit[stat])
            assert output["7"][0] == (None if stat == "corr" else 0.0)
    assert f"{model51.PANEL_PREFIX}year=2018.parquet" in lake.mirrored
    assert len(lake.uploaded) == 2 * len(fields)
    assert all("year=2020." in key for key in lake.uploaded)
    meta = json.loads(lake.local_path(f"{model51.UPLOAD_PREFIX}{BETA}/year=2020.meta.json").read_text())
    assert meta["inputs"]["benchmark"]["symbol"] == "SPY"
    assert meta["inputs"]["benchmark"]["file"] == "spy.parquet"
    assert len(meta["inputs"]["benchmark"]["sha256"]) == 64
    assert meta["window_sessions"] == meta["min_paired_observations"] == 30
    assert meta["variance_ddof"] == 1
    assert meta["brain_verification"] == "unverified"


@pytest.mark.parametrize("amplitude", [0.0, 1e-12])
def test_constant_and_numerically_degenerate_benchmark(tmp_path, amplitude):
    dates = sessions(dt.date(2020, 1, 2), 32)
    x = [0.02 + amplitude * (i % 2) for i in range(len(dates))]
    y = [0.01 * (i % 3) for i in range(len(dates))]
    lake, benchmark = inputs(tmp_path, dates, pl.DataFrame({"date": dates, "returns": x}), equity(dates, y))
    fields = {f"model51_{stat}_30d" for stat in ("beta", "corr", "systematic_variance", "residual_variance")}
    assert set(model51.build_benchmark_model51(lake, benchmark, [2020], fields)) == fields
    for field in fields:
        assert wide(lake, field)["2"].null_count() == len(dates)


def test_missing_returns_and_sessions_require_a_new_full_window(tmp_path):
    dates = sessions(dt.date(2020, 1, 2), 130)
    x = [0.005 * (i % 7) for i in range(len(dates))]
    spy = pl.DataFrame({"date": dates, "returns": x}).filter(pl.col("date") != dates[32])
    panel = equity(dates, [None if i == 65 else 2 * v for i, v in enumerate(x)])
    panel = panel.filter(pl.col("date") != dates[98])
    lake, benchmark = inputs(tmp_path, dates, spy, panel)
    assert model51.build_benchmark_model51(lake, benchmark, [2020], {BETA}) == [BETA]
    assert lake.uploaded == [f"{model51.UPLOAD_PREFIX}{BETA}/year=2020.{suffix}" for suffix in ("parquet", "meta.json")]
    output = wide(lake, BETA)
    assert output["date"].to_list() == dates
    expected = [2.0 if i >= 29 and all(not i - 29 <= gap <= i for gap in (32, 65, 98)) else None
                for i in range(len(dates))]
    assert output["2"].to_list() == pytest.approx(expected)


def test_future_returns_do_not_affect_past_fits(tmp_path):
    dates = sessions(dt.date(2019, 12, 2), 75)
    x = [0.005 * (i % 7) for i in range(len(dates))]
    y = [0.01 + 2 * v for v in x]
    cutoff = 46
    changed_x = [v if i <= cutoff else -0.5 * v for i, v in enumerate(x)]
    changed_y = [v if i <= cutoff else 2 * v for i, v in enumerate(y)]
    results = []
    for label, spy, stock in (("base", x, y), ("changed", changed_x, changed_y)):
        lake, benchmark = inputs(tmp_path / label, dates, pl.DataFrame({"date": dates, "returns": spy}), equity(dates, stock))
        model51.build_benchmark_model51(lake, benchmark, [2020], {BETA})
        results.append(wide(lake, BETA))
    for result in results:
        past = result.filter(pl.col("date").is_between(dates[29], dates[cutoff]))["2"]
        assert past.to_list() == pytest.approx([2.0] * len(past))
    assert results[0]["2"][-1] != pytest.approx(results[1]["2"][-1])


@pytest.mark.parametrize("problem, message", [
    ("duplicate", "duplicate key"),
    ("nonfinite", "non-finite returns"),
    ("null_date", "null values in key"),
    ("wrong_date_type", "date must be Parquet Date"),
    ("wrong_return_type", "returns must be numeric"),
    ("off_calendar", "outside the applicable master/calendar"),
])
def test_invalid_benchmark_rejected(tmp_path, problem, message):
    dates = sessions(dt.date(2020, 1, 2), 2)
    spy = pl.DataFrame({"date": dates, "returns": [0.01, 0.02]})
    bad = {
        "duplicate": lambda: pl.concat([spy, spy.head(1)]),
        "nonfinite": lambda: spy.with_columns(returns=pl.lit(float("nan"))),
        "null_date": lambda: spy.with_columns(date=pl.lit(None, dtype=pl.Date)),
        "wrong_date_type": lambda: spy.with_columns(pl.col("date").cast(pl.String)),
        "wrong_return_type": lambda: spy.with_columns(pl.col("returns").cast(pl.String)),
        "off_calendar": lambda: spy.with_columns(date=pl.Series([date + dt.timedelta(days=3) for date in dates])),
    }[problem]()
    lake, benchmark = inputs(tmp_path, dates, bad, equity(dates, 0.0))
    with pytest.raises(ValueError, match=message):
        model51.build_benchmark_model51(lake, benchmark, [2020], {BETA})
    assert not lake.uploaded


def test_duplicate_panel_key_rejected(tmp_path):
    dates = sessions(dt.date(2020, 1, 2), 2)
    panel = equity(dates, [0.03, 0.0])
    spy = pl.DataFrame({"date": dates, "returns": [0.01, 0.02]})
    lake, benchmark = inputs(tmp_path, dates, spy, pl.concat([panel, panel.head(1)]))
    with pytest.raises(ValueError, match="duplicate key"):
        model51.build_benchmark_model51(lake, benchmark, [2020], {BETA})
    assert not lake.uploaded


def spec(kind, window, form="share"):
    return FieldSpec(
        id=f"{kind}_{window}_{form}", dataset="model51", kind="MATRIX", family="risk",
        params={"kind": kind, "window": window, "form": form}, status=("unvalidated",),
    )


def make(spy_ret, stock_ret, extra=None):
    cols = {
        "date": sessions(dt.date(2019, 1, 1), len(spy_ret)),
        str(SPY): spy_ret, str(STOCK): stock_ret, **(extra or {}),
    }
    return pl.DataFrame(cols, schema_overrides={"date": pl.Date})


def run(df, specs, tmp_path, year=2020):
    names = model51.build_model51(df, SPY, specs, tmp_path, range(year, year + 1))
    out = {n: pl.read_parquet(tmp_path / n / f"year={year}.parquet") for n in names}
    return names, out


def win(dates, last, w):
    """Row slice of the window on dates[last]: the sessions in (d - w calendar days, d]."""
    lo = min(i for i, d in enumerate(dates) if d > dates[last] - dt.timedelta(days=w))
    return slice(lo, last + 1)


def synthetic(n=400, seed=0):
    rng = np.random.default_rng(seed)
    spy = rng.normal(0, 0.01, n)
    stock = 1.5 * spy + rng.normal(0, 0.01, n)
    return spy, stock


def test_beta_and_correlation_match_numpy_on_synthetic(tmp_path):
    spy, stock = synthetic()
    df = make(spy.tolist(), stock.tolist())
    specs = [spec("beta", 60), spec("correlation", 60), spec("beta", 360)]
    _, out = run(df, specs, tmp_path)
    x, y = np.log1p(spy), np.log1p(stock)
    dates = df["date"].to_list()
    last = max(i for i, d in enumerate(dates) if d.year == 2020)
    row = out["beta_60_share"].filter(pl.col("date") == dates[last])
    xs, ys = x[win(dates, last, 60)], y[win(dates, last, 60)]
    assert len(xs) < 60  # calendar days, not sessions
    assert abs(row[str(STOCK)][0] - np.cov(xs, ys)[0, 1] / np.var(xs, ddof=1)) < 1e-9
    c = out["correlation_60_share"].filter(pl.col("date") == dates[last])[str(STOCK)][0]
    assert abs(c - np.corrcoef(xs, ys)[0, 1]) < 1e-9
    b360 = out["beta_360_share"].filter(pl.col("date") == dates[last])[str(STOCK)][0]
    xs, ys = x[win(dates, last, 360)], y[win(dates, last, 360)]
    assert abs(b360 - np.cov(xs, ys)[0, 1] / np.var(xs, ddof=1)) < 1e-9
    assert 1.0 < b360 < 2.0


def test_min_pairs_rule(tmp_path):
    spy, stock = synthetic(300)
    dates = sessions(dt.date(2019, 1, 1), len(stock))
    stock = stock.tolist()
    last = max(i for i, d in enumerate(dates) if d.year == 2019)  # a 2019 session; build year 2019
    w = win(dates, last, 30)  # the sessions of the 30 calendar days through `last`
    need = (w.stop - w.start) // 2  # half the window's sessions
    # leave only need - 1 non-null pairs in that window
    for i in range(w.start, last + 1 - (need - 1)):
        stock[i] = None
    df = make(spy.tolist(), stock)
    _, out = run(df, [spec("beta", 30)], tmp_path, year=2019)
    col = out["beta_30_share"]
    assert col[str(STOCK)][last] is None
    # one more pair -> need -> defined
    stock[last - (need - 1)] = float(np.float64(0.001))
    df = make(spy.tolist(), stock)
    _, out = run(df, [spec("beta", 30)], tmp_path, year=2019)
    assert out["beta_30_share"][str(STOCK)][last] is not None


def test_share_and_variance_forms(tmp_path):
    spy, stock = synthetic()
    df = make(spy.tolist(), stock.tolist())
    specs = [
        spec("systematic", 90, "share"), spec("systematic", 90, "variance"),
        spec("unsystematic", 90, "share"), spec("unsystematic", 90, "variance"),
        spec("correlation", 90), spec("beta", 90),
    ]
    _, out = run(df, specs, tmp_path)
    dates = df["date"].to_list()
    last = max(i for i, d in enumerate(dates) if d.year == 2020)
    x, y = np.log1p(spy)[win(dates, last, 90)], np.log1p(stock)[win(dates, last, 90)]
    r = np.corrcoef(x, y)[0, 1]
    beta = np.cov(x, y)[0, 1] / np.var(x, ddof=1)
    row = last - min(i for i, d in enumerate(dates) if d.year == 2020)
    at = lambda k: out[k][str(STOCK)][row]  # noqa: E731
    assert abs(at("systematic_90_share") - r**2) < 1e-9
    assert abs(at("unsystematic_90_share") - (1 - r**2)) < 1e-9
    assert abs(at("systematic_90_variance") - beta**2 * np.var(x, ddof=1)) < 1e-12
    assert abs(at("unsystematic_90_variance") - (np.var(y, ddof=1) - beta**2 * np.var(x, ddof=1))) < 1e-12
    assert abs(at("systematic_90_variance") + at("unsystematic_90_variance") - np.var(y, ddof=1)) < 1e-12


def test_spy_itself_has_beta_one(tmp_path):
    spy, stock = synthetic()
    df = make(spy.tolist(), stock.tolist())
    names, out = run(df, [spec("beta", 30), spec("correlation", 30), spec("unsystematic", 30)], tmp_path)
    last = out["beta_30_share"].height - 1
    assert abs(out["beta_30_share"][str(SPY)][last] - 1) < 1e-9
    assert abs(out["correlation_30_share"][str(SPY)][last] - 1) < 1e-9
    assert abs(out["unsystematic_30_share"][str(SPY)][last]) < 1e-9


def test_layout_meta_and_columns(tmp_path):
    spy, stock = synthetic()
    df = make(spy.tolist(), stock.tolist(), extra={"300": [None] * len(spy)})
    names, out = run(df, [spec("beta", 30)], tmp_path)
    wide = out["beta_30_share"]
    assert wide.columns == ["date", str(SPY), str(STOCK)]  # all-null security omitted
    assert wide.schema[str(STOCK)] == pl.Float64
    assert all(d.year == 2020 for d in wide["date"])
    meta = json.loads((tmp_path / "beta_30_share" / "year=2020.meta.json").read_text())
    assert meta["dataset"] == "model51" and meta["kind"] == "MATRIX"
    assert meta["rule"]["params"]["window"] == 30
    assert {"git_commit", "built_at", "inputs", "field", "year", "rows", "columns"} <= set(meta)


def test_spy_sec_id_from_id_map():
    im = pl.DataFrame({
        "id_type": ["ticker", "ticker", "ticker"], "id_value": ["SPY", "SPY", "QQQ"], "sec_id": [1, 84398, 5],
        "valid_from": [dt.date(2000, 1, 1), dt.date(2010, 1, 1), dt.date(2000, 1, 1)],
        "valid_to": [dt.date(2009, 12, 31), None, None],
    })
    assert model51._spy_sec_id(im, dt.date(2026, 12, 4)) == 84398


def test_minus_one_return_is_missing_not_poison(tmp_path):
    spy, stock = synthetic()
    stock = stock.tolist()
    dates = sessions(dt.date(2019, 1, 1), len(stock))
    first = min(i for i, d in enumerate(dates) if d.year == 2020)
    bad = first + 10
    stock[bad] = -1.0
    df = make(spy.tolist(), stock)
    _, out = run(df, [spec("beta", 30)], tmp_path)
    col = out["beta_30_share"][str(STOCK)]
    j = min(k for k, d in enumerate(dates) if d - dt.timedelta(days=30) >= dates[bad])  # window excludes bad
    i = j - first
    window = win(dates, j, 30)
    xs, ys = np.log1p(spy[window]), np.log1p(np.array(stock[window]))
    assert col[i] is not None
    assert abs(col[i] - np.cov(xs, ys)[0, 1] / np.var(xs, ddof=1)) < 1e-9
    assert col[bad - first] is not None  # the other pairs of the window containing it remain


def test_window_is_calendar_days_across_a_gap(tmp_path):
    """A gap in the calendar shrinks the window's session count: (d - w days, d] holds fewer rows."""
    spy, stock = synthetic(420)
    dates = sessions(dt.date(2019, 1, 1), len(stock))
    keep = [i for i, d in enumerate(dates) if not (dt.date(2020, 3, 2) <= d <= dt.date(2020, 3, 13))]  # 2 weeks shut
    dates = [dates[i] for i in keep]
    spy, stock = spy[keep], stock[keep]
    df = pl.DataFrame({"date": dates, str(SPY): spy.tolist(), str(STOCK): stock.tolist()},
                      schema_overrides={"date": pl.Date})
    _, out = run(df, [spec("beta", 30)], tmp_path)
    last = dates.index(dt.date(2020, 3, 20))
    w = win(dates, last, 30)
    assert w.stop - w.start == 12  # 2020-02-20..2020-03-20 : 7 February + 5 March weekdays
    x, y = np.log1p(spy)[w], np.log1p(stock)[w]
    row = last - min(i for i, d in enumerate(dates) if d.year == 2020)
    got = out["beta_30_share"][str(STOCK)][row]
    assert abs(got - np.cov(x, y)[0, 1] / np.var(x, ddof=1)) < 1e-9


def test_window_reaching_before_the_history_is_null(tmp_path):
    """Where (d - w days, d] starts before the first returns row, the window is incomplete: null, never a value from
    the few rows present."""
    spy, stock = synthetic(300)
    df = make(spy.tolist(), stock.tolist())  # history starts 2019-01-01
    _, out = run(df, [spec("beta", 360), spec("beta", 30)], tmp_path, year=2019)
    first = dt.date(2019, 1, 1)
    b360 = out["beta_360_share"].select("date", pl.col(str(STOCK)).alias("b"))
    early = b360.filter(pl.col("date") < first + dt.timedelta(days=360))  # window opens before the history
    assert early.height > 250 and early["b"].null_count() == early.height
    assert b360.filter(pl.col("date") >= first + dt.timedelta(days=360))["b"].null_count() == 0  # 2019-12-27 on
    b30 = out["beta_30_share"].select("date", pl.col(str(STOCK)).alias("b"))
    early = b30.filter(pl.col("date") < first + dt.timedelta(days=30))
    assert early["b"].null_count() == early.height
    assert b30.filter(pl.col("date") >= first + dt.timedelta(days=31))["b"].null_count() == 0


def test_mapped_builder_publishes_selected_brain_fields(tmp_path):
    lake = LocalLake(tmp_path)
    spy, stock = synthetic()
    returns = make(spy.tolist(), stock.tolist())
    dates = returns["date"].to_list()
    current = returns.filter(pl.col("date").dt.year() == 2020).with_columns(pl.lit(0.0).alias("20"))
    prior = returns.filter(pl.col("date").dt.year() == 2019)
    for year, rows in ((2019, prior), (2020, current)):
        write_table(rows, lake.local_path(f"{model51.RETURNS_PREFIX}year={year}.parquet"))
    id_map = pl.DataFrame({
        "id_type": ["ticker"], "id_value": ["SPY"], "sec_id": [SPY],
        "valid_from": [dt.date(1993, 1, 29)], "valid_to": [None],
    }, schema_overrides={"valid_to": pl.Date})
    write_table(id_map, lake.local_path(model51.ID_MAP_KEY))

    beta = "beta_last_90_days_spy"
    risk = "systematic_risk_last_90_days"
    assert model51.build_features_model51(lake, [2020], {beta, risk}) == [beta, risk]
    assert lake.mirrored == [model51.RETURNS_PREFIX, model51.ID_MAP_KEY]
    assert lake.uploaded == [
        f"{model51.UPLOAD_PREFIX}{field}/year=2020.{suffix}"
        for field in (beta, risk) for suffix in ("parquet", "meta.json")
    ]
    beta_wide = wide(lake, beta)
    assert beta_wide.columns == ["date", "20", str(SPY), str(STOCK)]
    assert beta_wide["date"].to_list() == current["date"].to_list()
    window = win(dates, len(prior), 90)
    x, y = np.log1p(spy[window]), np.log1p(stock[window])
    variance = np.var(x, ddof=1)
    expected_beta = np.cov(x, y)[0, 1] / variance
    assert beta_wide[str(STOCK)][0] == pytest.approx(expected_beta)
    assert wide(lake, risk)[str(STOCK)][0] == pytest.approx(expected_beta ** 2 * variance)
    meta = json.loads(lake.local_path(f"{model51.UPLOAD_PREFIX}{risk}/year=2020.meta.json").read_text())
    assert meta["rule"] == {"family": "risk", "params": {"kind": "systematic", "window": 90, "form": "variance"}}
    assert meta["inputs"] == {"returns": model51.RETURNS_PREFIX, "benchmark_sec_id": SPY}
