import datetime as dt
import json
from itertools import groupby
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from alphalab.build.universe import UniverseRule, build_universes

D = dt.date


def sessions(start: dt.date, end: dt.date) -> list[dt.date]:
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


CAL = sessions(D(2014, 12, 1), D(2015, 3, 31))
RULE = UniverseRule(lookback=2)  # min 1 observation


def panel(spec: dict, subtype: dict | None = None, last: dict | None = None) -> pl.LazyFrame:
    """spec: sec_id -> (close, volume); a row on every session up to last[sec_id] (default: all)."""
    rows = []
    for sec, (close, vol) in spec.items():
        for d in CAL:
            if last and sec in last and d > last[sec]:
                continue
            c = close(d) if callable(close) else close
            rows.append((d, sec, c, vol, 1000.0, (subtype or {}).get(sec, "COM")))
    return pl.DataFrame(
        rows, schema=["date", "sec_id", "close", "volume", "cap", "security_subtype"], orient="row"
    ).lazy()


def members(u: pl.DataFrame, d: dt.date) -> set[int]:
    return set(u.filter(pl.col("date") == d)["sec_id"])


def test_rank_uses_prior_data_only():
    # sec 2 jumps to a huge dollar volume exactly on 2015-02-02; ranking that day must not see it
    p = panel({1: (10.0, 1000), 2: (lambda d: 1.0 if d < D(2015, 2, 2) else 1e6, 1000)})
    u = build_universes(p, CAL, sizes=(1,), rule=RULE)[1]
    assert members(u, D(2015, 2, 2)) == {1}
    assert members(u, D(2015, 2, 20)) == {1}  # still held, no reranking until March
    assert members(u, D(2015, 3, 2)) == {2}  # March rebalance sees February data


def test_membership_held_between_rebalances():
    p = panel({1: (10.0, 1000), 2: (5.0, 1000), 3: (1.0, 1000)})
    u = build_universes(p, CAL, sizes=(2,), rule=RULE)[2]
    feb = [d for d in CAL if d.month == 2]
    assert all(members(u, d) == {1, 2} for d in feb)
    # no rows before the first rebalance that has prior data (first session has no previous session)
    assert members(u, CAL[0]) == set()
    assert members(u, D(2015, 1, 1)) == {1, 2}


def test_delisted_leaves_universe():
    p = panel({1: (10.0, 1000), 2: (5.0, 1000)}, last={1: D(2015, 2, 10)})
    u = build_universes(p, CAL, sizes=(1,), rule=RULE)[1]
    assert members(u, D(2015, 2, 10)) == {1}
    assert members(u, D(2015, 2, 11)) == set()  # left after its last panel row
    assert members(u, D(2015, 3, 2)) == {2}


def test_eligibility_filter():
    p = panel({1: (100.0, 1000), 2: (10.0, 1000), 3: (1.0, 1000)}, subtype={1: "ETF", 2: "CEF", 3: "COM"})
    u = build_universes(p, CAL, sizes=(3,), rule=RULE)[3]
    assert set(u["sec_id"]) == {3}


def test_nested_sizes():
    spec = {i: (float(i), 1000) for i in range(1, 8)}
    out = build_universes(panel(spec), CAL, sizes=(5, 3, 1), rule=RULE)
    for d in CAL:
        assert members(out[1], d) <= members(out[3], d) <= members(out[5], d)
    assert members(out[3], D(2015, 3, 2)) == {5, 6, 7}


def test_min_observations_and_null_close():
    # lookback 20 -> needs >= 10 valid sessions. At 2015-02-02 the window holds all Jan sessions.
    p = panel({1: (10.0, 1000), 2: (lambda d: 50.0 if d >= D(2015, 1, 26) else None, 1000)})
    u = build_universes(p, CAL, sizes=(2,), rule=UniverseRule())[2]
    assert members(u, D(2015, 2, 2)) == {1}  # sec 2 has only 5 valid sessions
    assert members(u, D(2015, 3, 2)) == {1, 2}  # 20 valid sessions by end of Feb


def test_cap_metric_and_quarterly_rebalance():
    p = panel({1: (1.0, 1), 2: (1.0, 1)}).with_columns(
        pl.when(pl.col("sec_id") == 1).then(10.0).otherwise(20.0).alias("cap")
    )
    u = build_universes(p, CAL, sizes=(1,), rule=UniverseRule(metric="cap", rebalance="quarterly"))[1]
    assert set(u["sec_id"]) == {2}
    assert members(u, D(2015, 3, 31)) == {2}  # one rebalance, held through the quarter


def test_daily_rebalance_reranks_each_session():
    p = panel({1: (10.0, 1000), 2: (lambda d: 1.0 if d < D(2015, 2, 2) else 1e6, 1000)})
    u = build_universes(p, CAL, sizes=(1,), rule=UniverseRule(lookback=1, rebalance="daily"))[1]
    assert members(u, D(2015, 2, 2)) == {1}
    assert members(u, D(2015, 2, 3)) == {2}


def test_daily_adv_ranks_sparse_securities_using_older_observations():
    rebalance = D(2015, 3, 9)
    missed = D(2015, 3, 6)
    p = panel({1: (10.0, 1), 2: (10.0, 1), 3: (20.0, 1)}, last={3: missed}).filter(
        (pl.col("sec_id") != 1) | (pl.col("date") != missed)
    )
    rule = UniverseRule(lookback=2, rebalance="daily")
    u = build_universes(p, CAL, sizes=(1,), rule=rule)[1]
    selected = u.filter(pl.col("date") == rebalance)
    assert selected["sec_id"].to_list() == [1]  # The older observation ties with security 2.
    assert selected["available_at"].to_list() == [dt.datetime(2015, 3, 9, 4, tzinfo=dt.timezone.utc)]


def test_size_liquidity_uses_both_prior_inputs_and_breaks_ties_by_sec_id():
    shock = D(2015, 2, 2)
    next_session = D(2015, 2, 3)
    p = panel({
        1: (10.0, 10),
        2: (lambda d: 1.0 if d < shock else 1000.0, 10),
        3: (1.0, 10),
        4: (1000.0, 10),
        5: (100000.0, 10),
    }, subtype={5: "ETF"}).with_columns(
        pl.when(pl.col("sec_id").is_in([1, 2])).then(100.0)
        .when((pl.col("sec_id") == 3) & (pl.col("date") >= next_session)).then(100000.0)
        .otherwise(1.0).alias("cap")
    )
    rule = UniverseRule(metric="size_liquidity", rebalance="daily")
    out = build_universes(p, CAL, sizes=(1, 2), rule=rule)
    assert members(out[1], shock) == {1}  # tied with 4 before security 2's volume shock
    assert members(out[2], shock) == {1, 4}
    assert members(out[1], next_session) == {2}  # observes 2's shock and precedes use of 3's cap shock
    assert members(out[1], D(2015, 2, 4)) == {3}
    assert set(out[1].filter(pl.col("date") == shock)["available_at"]) == {
        dt.datetime(2015, 2, 2, 5, tzinfo=dt.timezone.utc)
    }


@pytest.mark.parametrize("lookback", [20, 60])
def test_size_liquidity_rolls_over_calendar_sessions(lookback):
    pulse = CAL[5]
    last_in_window = 5 + lookback
    missing = CAL[6:6 + lookback // 2]
    p = (
        panel({1: (10.0, 1), 2: (lambda d: 10000.0 if d == pulse else 1.0, 1)})
        .filter(~((pl.col("sec_id") == 2) & pl.col("date").is_in(missing)))
        .collect().sample(fraction=1.0, shuffle=True, seed=53).lazy()
    )
    rule = UniverseRule(metric="size_liquidity", lookback=lookback, rebalance="daily")
    u = build_universes(p, CAL, sizes=(1,), rule=rule)[1]
    assert members(u, CAL[last_in_window]) == {2}
    assert members(u, CAL[last_in_window + 1]) == {1}


def test_size_liquidity_requires_half_window_and_finite_positive_scores():
    rebalance = D(2015, 2, 2)
    start = CAL[CAL.index(rebalance) - 9]
    p = panel({i: (10.0 if i != 7 else 0.0, 100) for i in range(1, 8)}).filter(
        (pl.col("sec_id") != 2) | (pl.col("date") >= start)
    ).with_columns(
        pl.when(pl.col("sec_id") == 3).then(float("inf"))
        .when(pl.col("sec_id") == 4).then(float("nan"))
        .when(pl.col("sec_id") == 5).then(-1.0)
        .when(pl.col("sec_id") == 6).then(0.0)
        .otherwise(pl.col("cap")).alias("cap")
    )
    rule = UniverseRule(metric="size_liquidity", rebalance="daily")
    u = build_universes(p, CAL, sizes=(7,), rule=rule)[7]
    assert members(u, rebalance) == {1}
    assert members(u, D(2015, 2, 3)) == {1, 2}


def test_size_liquidity_buffer_retains_incumbents_in_nested_universes():
    change = D(2015, 2, 2)
    p = panel({i: (1.0, 1) for i in range(1, 5)}).with_columns(
        pl.when(pl.col("date") < change).then(5 - pl.col("sec_id"))
        .when(pl.col("date") == change).then(pl.col("sec_id").replace([1, 2, 3, 4], [3, 2, 4, 1]))
        .when(pl.col("date") == D(2015, 2, 3)).then(pl.col("sec_id").replace([1, 2, 3, 4], [2, 3, 4, 1]))
        .otherwise(pl.col("sec_id").replace([1, 2, 3, 4], [1, 2, 4, 3])).alias("cap")
    )
    rule = UniverseRule(metric="size_liquidity", rebalance="daily", stay_in_buffer=0.5)
    out = build_universes(p, CAL, sizes=(2, 1), rule=rule)
    assert members(out[1], D(2015, 2, 3)) == {1}  # inclusive rank 2 = 1 + ceil(1 * 0.5)
    assert members(out[2], D(2015, 2, 3)) == {1, 2}
    assert members(out[1], D(2015, 2, 4)) == {2}  # 1 is global rank 3 and 3 is outside the parent
    assert members(out[2], D(2015, 2, 4)) == {1, 2}  # 1 is still within the larger cutoff of 3
    assert members(out[2], D(2015, 2, 5)) == {2, 3}  # 2 stays at rank 3, 3 fills from rank 1
    assert members(out[1], D(2015, 2, 5)) == {3}
    assert all(members(out[1], day) <= members(out[2], day) for day in CAL)

    rule = UniverseRule(metric="size_liquidity", rebalance="daily")
    out = build_universes(p, CAL, sizes=(1, 2), rule=rule)
    assert members(out[1], D(2015, 2, 5)) == {3}
    assert members(out[2], D(2015, 2, 5)) == {3, 4}
    assert all(members(out[1], day) <= members(out[2], day) for day in CAL)


def test_size_liquidity_fills_slots_even_if_all_parent_members_exceed_child_cutoff():
    change = D(2015, 2, 2)
    p = panel({i: (1.0, 1) for i in range(1, 5)}).with_columns(
        pl.when(pl.col("date") < change).then(5 - pl.col("sec_id"))
        .otherwise(pl.col("sec_id").replace([1, 2, 3, 4], [2, 1, 4, 3])).alias("cap")
    )
    rule = UniverseRule(metric="size_liquidity", rebalance="daily", stay_in_buffer=0.75)
    out = build_universes(p, CAL, sizes=(2, 1), rule=rule)
    assert members(out[2], D(2015, 2, 3)) == {1, 2}  # retained at global ranks 3 and 4
    assert members(out[1], D(2015, 2, 3)) == {1}  # rank 3 can fill the vacancy from within the parent


def test_size_liquidity_does_not_use_future_rows_to_keep_securities_active():
    delisting = D(2015, 2, 2)
    gap = D(2015, 2, 3)
    p = panel(
        {1: (lambda d: None if d == delisting else 100.0, 10), 2: (10.0, 10), 3: (1.0, 10)},
        last={1: delisting},
    ).filter(
        ~((pl.col("sec_id") == 2) & (pl.col("date") == gap))
    )
    rule = UniverseRule(metric="size_liquidity", rebalance="daily", stay_in_buffer=0.05)
    u = build_universes(p, CAL, sizes=(1,), rule=rule)[1]
    assert members(u, delisting) == {1}  # a return-only delisting row remains part of the panel
    assert members(u, gap) == {3}
    assert members(u, D(2015, 2, 4)) == {3}  # 2 still has no previous-session cap

    before_future = p.filter(pl.col("date") <= gap)
    prefix = build_universes(before_future, CAL[:CAL.index(gap) + 1], sizes=(1,), rule=rule)[1]
    assert prefix.equals(u.filter(pl.col("date") <= gap))


def test_size_liquidity_buffer_resets_after_sessions_without_candidates():
    gap = D(2015, 2, 2)
    p = panel({1: (1.0, 1), 2: (1.0, 1), 3: (1.0, 1)}).filter(pl.col("date") != gap).with_columns(
        pl.when(pl.col("sec_id") == 3).then(1.0)
        .when((pl.col("date") < gap) == (pl.col("sec_id") == 1)).then(3.0)
        .otherwise(2.0).alias("cap")
    )
    rule = UniverseRule(metric="size_liquidity", rebalance="daily", stay_in_buffer=0.5)
    out = build_universes(p, CAL, sizes=(1, 2), rule=rule)
    assert members(out[1], D(2015, 1, 30)) == {1}
    assert members(out[1], gap) == set()
    assert members(out[1], D(2015, 2, 3)) == set()
    assert members(out[1], D(2015, 2, 4)) == {2}
    assert members(out[2], D(2015, 2, 4)) == {1, 2}


@pytest.mark.parametrize("local_only", [False, True])
def test_build_universe_writes_size_liquidity_metadata(tmp_path, local_only):
    from alphalab.build.universe import CALENDAR_KEY, PANEL_PREFIX, build_universe

    class Lake:
        def local_path(self, key):
            return tmp_path / key

        def mirror(self, prefix):
            assert not local_only
            return self.local_path(prefix)

        def put_file(self, local, key):
            assert not local_only
            assert local == self.local_path(key) and local.exists()

    lake = Lake()
    cal_file = lake.local_path(CALENDAR_KEY)
    cal_file.parent.mkdir(parents=True)
    pl.DataFrame({"date": CAL}).write_parquet(cal_file)
    panel_dir = lake.local_path(PANEL_PREFIX)
    panel_dir.mkdir(parents=True)
    trades = panel({1: (10.0, 10)}).collect()
    for year in (2014, 2015):
        trades.filter(pl.col("date").dt.year() == year).write_parquet(panel_dir / f"year={year}.parquet")

    rule = UniverseRule(metric="size_liquidity", rebalance="daily", stay_in_buffer=0.05)
    out, paths = build_universe(lake, rule, (1,), local_only=local_only)
    assert members(out[1], D(2015, 2, 2)) == {1}
    for year, path in zip((2014, 2015), paths, strict=True):
        assert pl.read_parquet(path).equals(out[1].filter(pl.col("date").dt.year() == year))
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        assert meta["rule"] == {
            "metric": "size_liquidity", "lookback": 20, "rebalance": "daily",
            "eligible_subtypes": ["COM"], "stay_in_buffer": 0.05,
        }


def test_cli_build_universe_uses_conventions_rule(monkeypatch):
    from alphalab import cli
    from alphalab.build import universe as u
    from alphalab.lake import client as lake_client
    from alphalab.sim import settings

    rule = UniverseRule(rebalance="quarterly", lookback=10)
    seen = {}
    monkeypatch.setattr(settings.Conventions, "load", classmethod(lambda cls, path=None: cls(universe_rule=rule)))
    monkeypatch.setattr(lake_client.LakeClient, "from_env", classmethod(lambda cls: object()))

    def fake_build(client, rule=None, **kw):
        seen["rule"] = rule
        return {}, []

    monkeypatch.setattr(u, "build_universe", fake_build)
    assert cli._run_subcommand(["build", "universe"]) == 0
    assert seen["rule"] == rule


def test_rule_meta_round_trip():
    from alphalab.build.universe import rule_meta

    r = UniverseRule(metric="cap", eligible_subtypes=frozenset({"ETF", "COM"}))
    assert rule_meta(r) == {"metric": "cap", "lookback": 20, "rebalance": "monthly", "eligible_subtypes": ["COM", "ETF"]}
    candidate = UniverseRule(metric="size_liquidity", rebalance="daily")
    assert "stay_in_buffer" not in rule_meta(candidate)


def test_outputs_carry_source_and_available_at():
    p = panel({1: (10.0, 1000), 2: (5.0, 1000), 3: (1.0, 1000)})
    out = build_universes(p, CAL, sizes=(2, 1), rule=RULE)
    for u in out.values():
        assert u.columns == ["date", "sec_id", "source", "available_at"]
        assert u.schema["available_at"] == pl.Datetime("us", "UTC") and u.schema["source"] == pl.String
        assert set(u["source"]) == {"alphalab_universe"}
    feb20 = out[2].filter(pl.col("date") == D(2015, 2, 20))
    # membership period starting at the 2015-02-02 rebalance: 00:00 America/New_York (EST) = 05:00 UTC
    assert set(feb20["available_at"]) == {dt.datetime(2015, 2, 2, 5, tzinfo=dt.timezone.utc)}
    summer = sessions(D(2015, 6, 1), D(2015, 7, 31))
    rows = pl.DataFrame({"date": summer, "sec_id": 1, "close": 10.0, "volume": 1000.0, "cap": 1.0,
                         "security_subtype": "COM"}).lazy()
    jul = build_universes(rows, summer, (1,), RULE)[1]
    assert set(jul.filter(pl.col("date") == D(2015, 7, 15))["available_at"]) == {
        dt.datetime(2015, 7, 1, 4, tzinfo=dt.timezone.utc)}  # EDT
    empty = build_universes(p, CAL[:1], sizes=(2,), rule=RULE)[2]
    assert empty.is_empty() and empty.columns == ["date", "sec_id", "source", "available_at"]


def test_write_universes_drops_stale_sidecars_before_writing(tmp_path):
    from alphalab.build.universe import write_universes

    class Lake:
        def __init__(self):
            self.puts = []

        def local_path(self, key):
            return tmp_path / key

        def put_file(self, local, key):
            assert not local.with_name(local.name + ".etag").exists()  # gone before the upload
            self.puts.append(key)

    d = tmp_path / "alphalab" / "universe" / "top1"
    d.mkdir(parents=True)
    for name in ("year=2015.parquet.etag", "year=2015.meta.json.etag"):
        (d / name).write_text("stale")
    u = build_universes(panel({1: (10.0, 1000)}), CAL, sizes=(1,), rule=RULE)
    lake = Lake()
    write_universes(u, lake, RULE, {}, years=range(2015, 2016))
    assert lake.puts == ["alphalab/universe/top1/year=2015.parquet", "alphalab/universe/top1/year=2015.meta.json"]


@pytest.mark.parametrize("rebalance", ["daily", "monthly", "quarterly"])
def test_membership_provenance_and_ranks_ignore_future_prices(rebalance):
    cutoff = D(2015, 1, 1) if rebalance == "quarterly" else D(2015, 2, 2)
    rule = UniverseRule(lookback=2, rebalance=rebalance)
    baseline = panel({1: (10.0, 100), 2: (5.0, 100), 3: (1.0, 100)})
    changed = panel({1: (10.0, 100), 2: (lambda d: 5.0 if d < cutoff else 1e6, 100), 3: (1.0, 100)})
    expected = build_universes(baseline, CAL, sizes=(1, 2), rule=rule)
    through_cutoff = pl.col("date") <= cutoff
    actual = build_universes(changed, CAL, sizes=(1, 2), rule=rule)
    for size in (1, 2):
        assert actual[size].filter(through_cutoff).equals(expected[size].filter(through_cutoff))

    def period(day):
        if rebalance == "daily":
            return day
        months_per_rebalance = 1 if rebalance == "monthly" else 3
        return day.year, (day.month - 1) // months_per_rebalance

    zone = ZoneInfo("America/New_York")
    by_date = {}
    for _, dates in groupby(CAL, key=period):
        first = next(dates)
        if first != CAL[0]:
            timestamp = dt.datetime.combine(first, dt.time.min, zone).astimezone(dt.timezone.utc)
            by_date.update((day, timestamp) for day in (first, *dates))
    for size in (1, 2):
        assert actual[size].height == size * len(by_date)
        assert all(
            source == "alphalab_universe" and available_at == by_date[day]
            for day, _, source, available_at in actual[size].iter_rows()
        )
