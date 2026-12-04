import datetime as dt
import json
from pathlib import Path
from statistics import correlation, covariance, variance

import polars as pl
import pytest

from alphalab.build import features_model51 as model51

BETA = "model51_beta_30d"


class LocalLake:
    def __init__(self, root: Path):
        self.root = root
        self.mirrored = []
        self.uploaded = []

    def local_path(self, key):
        return self.root / key

    def mirror(self, key, suffixes):
        self.mirrored.append(key)
        return self.local_path(key)

    def put_file(self, path, key):
        assert path == self.local_path(key)
        assert path.is_file()
        self.uploaded.append(key)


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
    fields = model51.build_features_model51(lake, benchmark, [2020])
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
    assert set(model51.build_features_model51(lake, benchmark, [2020], fields)) == fields
    for field in fields:
        assert wide(lake, field)["2"].null_count() == len(dates)


def test_missing_returns_and_sessions_require_a_new_full_window(tmp_path):
    dates = sessions(dt.date(2020, 1, 2), 130)
    x = [0.005 * (i % 7) for i in range(len(dates))]
    spy = pl.DataFrame({"date": dates, "returns": x}).filter(pl.col("date") != dates[32])
    panel = equity(dates, [None if i == 65 else 2 * v for i, v in enumerate(x)])
    panel = panel.filter(pl.col("date") != dates[98])
    lake, benchmark = inputs(tmp_path, dates, spy, panel)
    assert model51.build_features_model51(lake, benchmark, [2020], {BETA}) == [BETA]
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
        model51.build_features_model51(lake, benchmark, [2020], {BETA})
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
        model51.build_features_model51(lake, benchmark, [2020], {BETA})
    assert not lake.uploaded


def test_duplicate_panel_key_rejected(tmp_path):
    dates = sessions(dt.date(2020, 1, 2), 2)
    panel = equity(dates, [0.03, 0.0])
    spy = pl.DataFrame({"date": dates, "returns": [0.01, 0.02]})
    lake, benchmark = inputs(tmp_path, dates, spy, pl.concat([panel, panel.head(1)]))
    with pytest.raises(ValueError, match="duplicate key"):
        model51.build_features_model51(lake, benchmark, [2020], {BETA})
    assert not lake.uploaded
