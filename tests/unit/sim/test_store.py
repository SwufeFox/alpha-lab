import json
import tempfile
from datetime import date, timedelta
from io import BytesIO
from itertools import combinations_with_replacement, product
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from alphalab.build.universe import UniverseRule
from alphalab.lake import client as lake_client
from alphalab.lake.client import _PENDING_ETAG, mirror_etag
from alphalab.sim.store import FeatureStore, InputChanged, UnreadableInput
from tests.unit.sim.conftest import FakeLake
from tests.unit.sim.conftest import put_field as _put
from tests.unit.sim.conftest import put_universe as _universe
from tests.unit.sim.conftest import write_calendar

D = [date(2020, 12, 30), date(2020, 12, 31), date(2021, 1, 4), date(2021, 1, 5)]


@pytest.fixture
def root(tmp_path):
    write_calendar(tmp_path, D)
    _put(tmp_path, "close", [(d, s, 10.0 * s + i) for i, d in enumerate(D) for s in (1, 2) if not (s == 2 and d == D[0])])
    _universe(tmp_path, "top3000", [(d, 1) for d in D] + [(d, 2) for d in D[1:]] + [(D[3], 3)])
    _universe(tmp_path, "top1000", [(d, 1) for d in D])
    return tmp_path


@pytest.mark.parametrize("target", ("calendar", "members", "rule", "coverage", "kind", "feature", "fingerprints"))
@settings(max_examples=12, deadline=None)
@given(year=st.integers(min_value=1990, max_value=2050), present=st.booleans(),
       marker=st.sampled_from((b"", _PENDING_ETAG)))
def test_standalone_store_rejects_pending_inputs_before_reading_them(target, year, present, marker):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        day = date(year, 1, 2)
        write_calendar(root, [day])
        _universe(root, "top3000", [(day, 1)])
        _universe(root, "topsp500", [(day, 1)], rule=None)
        coverage = root / f"universe/topsp500/year={year}.meta.json"
        coverage.write_text('{"coverage_end": "' + day.isoformat() + '"}')
        _put(root, "example", [(day, 1, 1.0)])
        field = root / f"features/example/year={year}.meta.json"
        field.write_text('{"kind": "VECTOR"}')
        members = root / f"universe/top3000/year={year}.parquet"
        path = {
            "calendar": root / "master/calendar.parquet",
            "members": members,
            "rule": members.with_suffix(".meta.json"),
            "coverage": coverage,
            "kind": field,
            "feature": field.with_name(f"year={year}.parquet"),
            "fingerprints": members,
        }[target]
        if not present:
            path.unlink()
        sidecar = path.with_name(path.name + ".etag")
        sidecar.write_bytes(marker)
        store = FeatureStore(root)
        calls = {
            "calendar": lambda: store.sessions(day, day),
            "members": lambda: store.columns(day, day),
            "rule": lambda: store.universe("TOP3000", day, day, rule=UniverseRule()),
            "coverage": lambda: store.universe("TOPSP500", day, day),
            "kind": lambda: store.kind("example"),
            "feature": lambda: store.load("example", day, day),
            "fingerprints": lambda: store.universe_files("TOP3000"),
        }
        with pytest.raises(InputChanged, match="incomplete mirror publication") as err:
            calls[target]()
        assert path.name in str(err.value)
        if target == "fingerprints":
            assert store.universe_files("TOP3000", fingerprint_years={year + 1}) == {}


@settings(max_examples=12, deadline=None)
@given(offset=st.integers(min_value=0, max_value=25), suffix=st.sampled_from(("parquet", "meta.json")),
       present=st.booleans())
def test_universe_preflight_includes_failed_keys_without_local_files(offset, suffix, present):
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        lake_root = Path(tmp)
        root = lake_root / "alphalab"
        older = date(1990 + offset, 1, 2)
        newer = date(older.year + 1, 1, 2)
        write_calendar(root, [older, newer])
        _universe(root, "top3000", [(older, 1), (newer, 2)])
        rel = f"universe/top3000/year={newer.year}.{suffix}"
        dest = root / rel
        lake = FakeLake(lake_root, {f"alphalab/{rel}": (dest.read_bytes(), "newer")})
        if not present:
            dest.unlink()
        real_replace = lake_client._replace_file

        def deny(path, target, **kwargs):
            if target == dest:
                raise PermissionError("open in another process")
            return real_replace(path, target, **kwargs)

        patch.setattr(lake_client, "_replace_file", deny)
        store = FeatureStore(root, lake)
        store.sync()
        assert set(store.universe_files("TOP3000", fingerprint_years={older.year})) == {older.year}
        store.sync(())
        with pytest.raises(UnreadableInput, match="open in another process"):
            store.universe_files("TOP3000")
        with pytest.raises(UnreadableInput, match="open in another process"):
            store.universe_files("TOP3000", rule=UniverseRule(), fingerprint_years={older.year})
        (root / f"universe/top3000/year={older.year}.meta.json").write_text("invalid JSON")
        with pytest.raises(UnreadableInput, match="open in another process"):
            store.universe("TOP3000", older, newer, rule=UniverseRule())
        patch.undo()
        store.sync()
        assert set(store.universe_files("TOP3000")) == {older.year, newer.year}


@settings(max_examples=12, deadline=None)
@given(year=st.integers(min_value=1980, max_value=2050), remove=st.booleans(),
       years=st.sampled_from(("default", "explicit", "fingerprint")))
def test_pinned_membership_change_takes_precedence_over_unreadable_metadata(year, remove, years):
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = Path(tmp)
        day = date(year, 1, 2)
        _universe(root, "top3000", [(day, 1)])
        data = root / f"universe/top3000/year={year}.parquet"
        sidecar = data.with_suffix(".meta.json.etag")
        store = FeatureStore(root)
        store.universe_files("TOP3000")
        if remove:
            data.unlink()
        else:
            _universe(root, "top3000", [(day, 2)])
        sidecar.write_text("etag")
        stat = Path.stat

        def deny(path, *args, **kwargs):
            if path == sidecar:
                raise PermissionError("unreadable metadata sidecar")
            return stat(path, *args, **kwargs)

        patch.setattr(Path, "stat", deny)
        kwargs = {"default": {}, "explicit": {"years": [year]}, "fingerprint": {"fingerprint_years": {year}}}[years]
        with pytest.raises(InputChanged, match=data.name):
            store.universe_files("TOP3000", rule=UniverseRule(), **kwargs)


def test_load_spans_years(root):
    df = FeatureStore(root).load("close", D[0], D[3])
    assert df.columns == ["date", "1", "2", "3"]
    assert df["date"].to_list() == D
    assert df["1"].to_list() == [10.0, 11.0, 12.0, 13.0]
    assert df["2"].to_list() == [None, 21.0, 22.0, 23.0]  # absent row -> null


def test_frames_align_columns(root):
    _put(root, "open", [(D[1], 1, 5.0)])
    s = FeatureStore(root)
    a, b = s.load("close", D[1], D[3]), s.load("open", D[1], D[3])
    assert a.columns == b.columns == ["date", "1", "2", "3"] == s.universe("TOP3000", D[1], D[3]).columns
    assert a["date"].to_list() == b["date"].to_list()
    assert b.schema["3"] == pl.Float64 and b["3"].null_count() == 3
    assert s.columns(D[1], D[2]) == ["1", "2"]


def test_universe_mask(root):
    m = FeatureStore(root).universe("TOP1000", D[0], D[3])
    assert m.columns == ["date", "1", "2", "3"]
    assert m.schema["1"] == pl.Boolean
    assert m["1"].to_list() == [True] * 4 and m["2"].to_list() == [False] * 4


def test_unknown_field_raises_keyerror(root):
    s = FeatureStore(root)
    with pytest.raises(KeyError):
        s.load("nope", D[0], D[3])
    assert s.fields() == {"close"}


def test_split_continuity_synthetic(root):
    # 2-for-1 split between D[1] and D[2]: raw close 100 -> 50, adjfactor 2 -> 1, cumfacshr 2 -> 1
    rows = lambda vals: [(d, 1, v) for d, v in zip(D, vals)]  # noqa: E731
    _put(root, "close", rows([100.0, 100.0, 50.0, 50.0]))
    _put(root, "adjfactor", rows([2.0, 2.0, 1.0, 1.0]))
    _put(root, "_cumfacshr", rows([2.0, 2.0, 1.0, 1.0]))
    _put(root, "volume", rows([1000.0, 1000.0, 2000.0, 2000.0]))
    _put(root, "returns", rows([0.0, 0.0, 0.0, 0.0]))
    s = FeatureStore(root)
    raw = s.load("close", D[0], D[3])
    assert raw["1"].to_list() == [100.0, 100.0, 50.0, 50.0]
    adj = s.load("close", D[0], D[3], adjust="backadjusted")
    assert adj["1"].to_list() == [50.0] * 4  # raw_t / adjfactor_t * adjfactor_end
    vol = s.load("volume", D[0], D[3], adjust="backadjusted")
    assert vol["1"].to_list() == [2000.0] * 4  # volume * cumfacshr_t / cumfacshr_end
    assert s.load("returns", D[0], D[3], adjust="backadjusted")["1"].to_list() == [0.0] * 4
    assert s.load("adjfactor", D[0], D[3], adjust="backadjusted")["1"].to_list() == [2.0, 2.0, 1.0, 1.0]


def test_sharesout_and_dividend_follow_split_adjustment(root):
    # 4:1 split between D[1] and D[2]: close 40 -> 10, sharesout 5 -> 20, volume 100 -> 400, factors 4 -> 1
    rows = lambda vals: [(d, 1, v) for d, v in zip(D, vals)]  # noqa: E731
    _put(root, "close", rows([40.0, 40.0, 10.0, 10.0]))
    _put(root, "sharesout", rows([5.0, 5.0, 20.0, 20.0]))
    _put(root, "cap", rows([200.0] * 4))
    _put(root, "volume", rows([100.0, 100.0, 400.0, 400.0]))
    _put(root, "dividend", rows([0.4, 0.0, 0.1, 0.0]))
    _put(root, "adjfactor", rows([4.0, 4.0, 1.0, 1.0]))
    _put(root, "_cumfacshr", rows([4.0, 4.0, 1.0, 1.0]))
    s = FeatureStore(root)
    for mode in ("raw", "backadjusted"):
        get = lambda f: s.load(f, D[0], D[3], adjust=mode)["1"].to_numpy()  # noqa: E731
        assert (get("close") * get("sharesout")).tolist() == pytest.approx(get("cap").tolist()), mode
        assert (get("volume") / get("sharesout")).tolist() == pytest.approx([20.0] * 4), mode
        assert get("cap").tolist() == [200.0] * 4, mode  # cap is never adjusted
    adj = lambda f: s.load(f, D[0], D[3], adjust="backadjusted")["1"].to_list()  # noqa: E731
    assert adj("sharesout") == [20.0] * 4  # sharesout * cumfacshr_t / cumfacshr_anchor
    assert adj("dividend") == pytest.approx([0.1, 0.0, 0.1, 0.0])  # dividend / adjfactor_t * adjfactor_anchor
    assert s.load("dividend", D[0], D[3])["1"].to_list() == [0.4, 0.0, 0.1, 0.0]  # raw unchanged


def _split_on_last_day(root):
    # sec 1: 2-for-1 split on D[3] (the calendar's last session), in the next calendar year than D[0..1]
    rows = lambda vals: [(d, 1, v) for d, v in zip(D, vals)]  # noqa: E731
    _put(root, "close", rows([100.0, 100.0, 100.0, 50.0]))
    _put(root, "volume", rows([10.0, 10.0, 10.0, 20.0]))
    _put(root, "adjfactor", rows([2.0, 2.0, 2.0, 1.0]))
    _put(root, "_cumfacshr", rows([2.0, 2.0, 2.0, 1.0]))


def test_backadjusted_value_independent_of_window_end(root):
    _split_on_last_day(root)
    s = FeatureStore(root)
    for field, want in (("close", 50.0), ("volume", 20.0)):
        by_end = [s.load(field, D[0], end, adjust="backadjusted")["1"][0] for end in D]
        assert by_end == [want] * 4, field  # anchored at the store's last calendar session, whatever the window end


def test_anchor_reads_factors_after_window(root):
    _split_on_last_day(root)
    out = FeatureStore(root).load("close", D[0], D[1], adjust="backadjusted")  # window in 2020, split in 2021
    assert out["1"].to_list() == [50.0, 50.0]


def test_as_of_caps_the_calendar_and_anchors_across_pin_changes(root):
    _split_on_last_day(root)
    store = FeatureStore(root)
    store.pin_calendar_sessions()
    view = store.as_of(D[2])

    def assert_cutoff():
        assert view.sessions(D[0], D[3]).tolist() == D[:3]
        assert view.load("close", D[0], D[3], adjust="backadjusted")["1"].to_list() == [100.0] * 3

    assert_cutoff()
    store.year_files("close")
    assert_cutoff()
    store.sync()
    assert_cutoff()
    assert view.snapshot_view().sessions(D[0], D[3]).tolist() == D[:3]
    assert view.as_of(D[3]).sessions(D[0], D[3]).tolist() == D[:3]
    assert store.sessions(D[0], D[3]).tolist() == D


def test_adjustment_skips_factor_partitions_without_future_sessions(root):
    later = date(2023, 1, 3)
    write_calendar(root, [D[0], later])
    _put(root, "close", [(D[0], 1, 100.0)])
    _put(root, "adjfactor", [(D[0], 1, 2.0), (later, 1, 1.0)])
    (root / "features" / "adjfactor" / "year=2021.parquet").write_bytes(b"not a parquet file")
    assert FeatureStore(root).load("close", D[0], D[0], adjust="backadjusted")["1"].to_list() == [50.0]


def test_backadjusted_fields_match_scalar_oracle_for_every_small_window(tmp_path):
    # One security per factor history. Exhaust all 3^4 histories and all ten nonempty windows.
    histories = dict(enumerate(product((None, 1.0, 2.0), repeat=len(D)), start=100))
    shares = {sec: factors[::-1] for sec, factors in histories.items()}
    write_calendar(tmp_path, D)
    _universe(tmp_path, "top3000", [(day, sec) for day in D for sec in histories])
    for name, series in (("adjfactor", histories), ("_cumfacshr", shares)):
        _put(tmp_path, name, [(day, sec, value) for sec, values in series.items()
                              for day, value in zip(D, values, strict=True) if value is not None])

    store = FeatureStore(tmp_path)
    for scale, (field, factors, is_price) in enumerate([
        ("close", histories, True), ("dividend", histories, True),
        ("volume", shares, False), ("sharesout", shares, False),
        ("cap", {}, False), ("returns", {}, False),
    ], start=1):
        raw = {(day, sec): float(scale * (sec + i)) for i, day in enumerate(D) for sec in histories
               if (sec + i) % 7 != 0}
        _put(tmp_path, field, [(day, sec, value) for (day, sec), value in raw.items()])
        observed = {sec: [(day, value) for day, value in zip(D, values, strict=True) if value is not None]
                    for sec, values in factors.items()}
        for lo, hi in combinations_with_replacement(D, 2):
            days = [day for day in D if lo <= day <= hi]
            expected = {}
            for sec in histories:
                eligible = [(day, value) for day, value in observed.get(sec, ()) if day >= lo]
                values = []
                for day in days:
                    value = raw.get((day, sec))
                    if value is not None and eligible:
                        prior = [factor for seen, factor in eligible if seen <= day]
                        local = prior[-1] if prior else eligible[0][1]
                        anchor = eligible[-1][1]
                        value *= anchor / local if is_price else local / anchor
                    values.append(value)
                expected[str(sec)] = values
            frame = store.load(field, lo, hi, adjust="backadjusted")
            assert frame.to_dict(as_series=False) == {"date": days, **expected}, (field, lo, hi)


def test_fixed_adjustment_anchor_does_not_make_window_start_invariant(root):
    _put(root, "close", [(day, 1, 80.0) for day in D])
    _put(root, "adjfactor", [(D[0], 1, 4.0), (D[2], 1, 1.0)])
    store = FeatureStore(root)
    wide = store.load("close", D[0], D[3], adjust="backadjusted")
    narrow = store.load("close", D[1], D[3], adjust="backadjusted")
    # Both have anchor 1. The wide load carries 4 into D[1], while the narrow load fills from D[2].
    assert wide["date"][1] == narrow["date"][0] == D[1]
    assert wide["1"][1] == 20.0
    assert narrow["1"][0] == 80.0


def test_off_calendar_factors_do_not_change_back_adjusted_windows(root):
    _put(root, "close", [(day, sec, 80.0) for day in D for sec in (1, 2)])
    _put(root, "sharesout", [(day, sec, 10.0) for day in D for sec in (1, 2)])
    valid = [(D[2], 1, 2.0), (D[3], 1, 1.0), (D[1], 2, 3.0)]
    fields = {"close": "adjfactor", "sharesout": "_cumfacshr"}
    for factor in fields.values():
        _put(root, factor, valid)
    clean = FeatureStore(root)
    windows = list(combinations_with_replacement(D, 2))
    expected = {(field, lo, hi): clean.load(field, lo, hi, adjust="backadjusted")
                for field in fields for lo, hi in windows}

    # The holiday used to replace sec 1's leading fill and sec 2's anchor for some window ends.
    holiday = date(2021, 1, 1)
    for factor in fields.values():
        _put(root, factor, [*valid, (holiday, 1, 4.0), (holiday, 2, 6.0)])
    dirty = FeatureStore(root)
    for (field, lo, hi), frame in expected.items():
        assert dirty.load(field, lo, hi, adjust="backadjusted").equals(frame), (field, lo, hi)


def test_leading_null_factor_backfilled_from_after_window(root):
    # no factor until D[2]: the leading nulls take the first later factor even when the window ends before it
    _put(root, "close", [(d, 1, 100.0) for d in D])
    _put(root, "adjfactor", [(D[2], 1, 4.0), (D[3], 1, 2.0)])
    s = FeatureStore(root)
    short = s.load("close", D[0], D[1], adjust="backadjusted")["1"].to_list()
    assert short == [50.0, 50.0] == s.load("close", D[0], D[3], adjust="backadjusted")["1"].to_list()[:2]


def test_end_factor_uses_last_non_null_in_window(root):
    # sec 1 delisted after D[1]: its own last factor (2.0) is the anchor factor
    _put(root, "close", [(D[0], 1, 100.0), (D[1], 1, 100.0), (D[2], 2, 5.0), (D[3], 2, 5.0)])
    _put(root, "adjfactor", [(D[0], 1, 4.0), (D[1], 1, 2.0), (D[2], 2, 1.0), (D[3], 2, 1.0)])
    out = FeatureStore(root).load("close", D[0], D[3], adjust="backadjusted")
    assert out["1"].to_list() == [50.0, 100.0, None, None]


def test_bad_adjust_raises(root):
    with pytest.raises(ValueError):
        FeatureStore(root).load("close", D[0], D[3], adjust="x")


def test_null_factor_is_filled_not_dropped(root):
    # factor null mid-window and leading: ffill, then bfill leading; price must survive
    _put(root, "close", [(d, 1, 100.0) for d in D])
    _put(root, "adjfactor", [(D[1], 1, 2.0), (D[3], 1, 2.0)])
    _put(root, "volume", [(d, 1, 10.0) for d in D])
    out = FeatureStore(root).load("close", D[0], D[3], adjust="backadjusted")
    assert out["1"].to_list() == [100.0] * 4  # factor constant 2.0 after fill -> ratio 1


def test_null_factor_mid_window_changes_ratio(root):
    _put(root, "close", [(d, 1, 100.0) for d in D])
    rows = [(D[0], 1, 4.0), (D[3], 1, 2.0)]  # D[1], D[2] null -> carry 4.0
    _put(root, "adjfactor", rows)
    out = FeatureStore(root).load("close", D[0], D[3], adjust="backadjusted")
    assert out["1"].to_list() == [50.0, 50.0, 50.0, 100.0]


def test_no_factor_in_window_is_unadjusted(root):
    _put(root, "close", [(d, 1, 100.0) for d in D])
    _put(root, "adjfactor", [(D[0], 2, 3.0)])  # only sec 2 has a factor
    out = FeatureStore(root).load("close", D[0], D[3], adjust="backadjusted")
    assert out["1"].to_list() == [100.0] * 4


def test_unknown_universe_raises_keyerror(root):
    with pytest.raises(KeyError, match="TOP3000"):
        FeatureStore(root).universe("TOP999", D[0], D[3])


def _members(rows) -> pl.DataFrame:
    return pl.DataFrame({"date": [r[0] for r in rows], "sec_id": [r[1] for r in rows]},
                        schema={"date": pl.Date, "sec_id": pl.Int64})


def test_with_universes_serves_memory_membership_and_columns(root):
    s = FeatureStore(root)
    view = s.with_universes({"top3000": _members([(d, 1) for d in D] + [(D[2], 4)])})
    assert view.columns(D[0], D[3]) == ["1", "4"]  # window columns from the in-memory TOP3000
    m = view.universe("TOP3000", D[0], D[3])
    assert m.columns == ["date", "1", "4"]
    assert m["1"].to_list() == [True] * 4 and m["4"].to_list() == [False, False, True, False]
    close = view.load("close", D[0], D[3])
    assert close.columns == ["date", "1", "4"] and close["1"].to_list() == [10.0, 11.0, 12.0, 13.0]
    assert close["4"].null_count() == 4
    # names not given come from files; the base store is unchanged
    assert view.universe("TOP1000", D[0], D[3])["1"].to_list() == [True] * 4
    assert s.columns(D[0], D[3]) == ["1", "2", "3"]
    assert s.universe("TOP3000", D[0], D[3]).columns == ["date", "1", "2", "3"]


def test_with_universes_shares_feature_year_cache(root):
    s = FeatureStore(root)
    s.load("close", D[0], D[3])
    for p in (root / "features" / "close").glob("*.parquet"):
        p.unlink()  # from now on only the shared year cache can serve close
    view = s.with_universes({"TOP3000": _members([(d, 2) for d in D])})
    assert view.load("close", D[0], D[3])["2"].to_list() == [None, 21.0, 22.0, 23.0]


def test_source_pin_invalidates_a_derived_views_numeric_cache(root):
    store = FeatureStore(root)
    view = store.with_universes({"TOP3000": _members([(d, 1) for d in D])})
    assert view._raw_numeric("close", D[0], D[3])[:, 0].tolist() == [10.0, 11.0, 12.0, 13.0]
    _put(root, "close", [(D[0], 1, 99.0), (D[1], 1, 11.0)])
    store.year_files("close", [2020])

    raw = view._raw_numeric("close", D[0], D[3])
    tail = view._raw_numeric("close", D[0], D[3], ["1"], last_row=True)
    assert raw[:, 0].tolist() == [99.0, 11.0, 12.0, 13.0]
    assert tail.tolist() == [[13.0]]
    assert np.shares_memory(raw, tail)


def test_with_universes_rejects_unknown_name(root):
    with pytest.raises(KeyError, match="TOP3000"):
        FeatureStore(root).with_universes({"TOP999": _members([(D[0], 1)])})


@pytest.mark.parametrize("changed_day", [D[0], D[2]])
@pytest.mark.parametrize("change", [
    {"rebalance": "quarterly"}, {"metric": "cap"}, {"lookback": 60},
    {"eligible_subtypes": frozenset({"COM", "ADR"})},
])
def test_universe_rule_checked_for_every_partition_even_after_unchecked_read(root, changed_day, change):
    changed_rule = UniverseRule(**change)
    _universe(root, "top1000", [(d, 1) for d in D if d.year == changed_day.year], rule=changed_rule)
    store = FeatureStore(root)
    assert store.universe("TOP1000", D[0], D[-1])["1"].to_list() == [True] * 4
    with pytest.raises(ValueError, match=rf"TOP1000.*year={changed_day.year}.*alab build universe"):
        store.universe("TOP1000", D[0], D[-1], rule=UniverseRule())
    assert store.universe("TOP1000", changed_day, changed_day, rule=changed_rule)["1"].to_list() == [True]
    other_day = next(day for day in D if day.year != changed_day.year)
    assert store.universe("TOP1000", other_day, other_day, rule=UniverseRule())["1"].to_list() == [True]


def test_universe_meta_without_buffer_counts_as_zero(root):
    meta = root / "universe" / "top1000" / "year=2021.meta.json"
    d = json.loads(meta.read_text())
    d["rule"].pop("buffer", None)
    meta.write_text(json.dumps(d))
    assert FeatureStore(root).universe("TOP1000", D[0], D[3], rule=UniverseRule())["1"].to_list() == [True] * 4
    with pytest.raises(ValueError, match="buffer"):
        FeatureStore(root).universe("TOP1000", D[0], D[3], rule=UniverseRule(buffer=0.1))


def test_universe_file_without_meta_fails_the_rule_check(root):
    (root / "universe" / "top1000" / "year=2021.meta.json").unlink()
    with pytest.raises(ValueError, match=r"TOP1000.*year=2021.*no recorded rule"):
        FeatureStore(root).universe("TOP1000", D[0], D[3], rule=UniverseRule())


def test_in_memory_universe_exempt_from_rule_check(root):
    view = FeatureStore(root).with_universes({"TOP3000": _members([(d, 1) for d in D])})
    m = view.universe("TOP3000", D[0], D[3], rule=UniverseRule(rebalance="quarterly"))
    assert m["1"].to_list() == [True] * 4
    with pytest.raises(ValueError, match="TOP1000"):  # names not served from memory are still checked
        view.universe("TOP1000", D[0], D[3], rule=UniverseRule(rebalance="quarterly"))


def test_universe_file_extra_columns_ignored(root):
    p = root / "universe" / "top1000" / "year=2021.parquet"
    df = pl.read_parquet(p)
    df.with_columns(source=pl.lit("alphalab_universe"), available_at=pl.lit(None, dtype=pl.Datetime("us", "UTC"))
                    ).write_parquet(p)
    assert FeatureStore(root).universe("TOP1000", D[0], D[3])["1"].to_list() == [True] * 4


def _sp500(root, cover="2021-01-05", rows=None):
    _universe(root, "topsp500", rows or [(d, 2) for d in D], rule=None)
    for p in (root / "universe" / "topsp500").glob("year=*.parquet"):
        p.with_name(p.name.replace(".parquet", ".meta.json")).write_text(json.dumps({"coverage_end": cover}))


def test_topsp500_mask_is_exempt_from_the_rule_check(root):
    _sp500(root)
    m = FeatureStore(root).universe("TOPSP500", D[0], D[3], rule=UniverseRule(rebalance="quarterly"))
    assert m["2"].to_list() == [True] * 4 and m["1"].to_list() == [False] * 4


def test_topsp500_window_past_coverage_raises(root):
    _sp500(root, cover="2021-01-04")
    assert FeatureStore(root).universe("TOPSP500", D[0], D[2])["2"].to_list() == [True] * 3
    with pytest.raises(ValueError, match=r"TOPSP500.*2021-01-05.*through 2021-01-04"):
        FeatureStore(root).universe("TOPSP500", D[0], D[3])


def test_topsp500_missing_year_uses_the_previous_years_last_members(root, caplog):
    import logging

    # no 2021 file (nor meta); 2020's meta covers the window. 2020's last session (D[1]) has members 2 and 3
    _sp500(root, rows=[(D[0], 1), (D[0], 2), (D[1], 2), (D[1], 3)])
    with caplog.at_level(logging.WARNING, logger="alphalab.sim.store"):
        m = FeatureStore(root).universe("TOPSP500", D[0], D[3])
        tail = FeatureStore(root).universe("TOPSP500", D[2], D[3])  # the stand-in year lies before the window
    assert m["1"].to_list() == [True, False, False, False]
    assert m["2"].to_list() == [True] * 4 and m["3"].to_list() == [False, True, True, True]
    assert tail["1"].to_list() == [False, False] and tail["3"].to_list() == [True, True]
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 2 and all("TOPSP500 has no member list for 2021" in w and "2020-12-31" in w for w in warned)


def test_topsp500_missing_year_past_coverage_still_raises(root):
    _sp500(root, cover="2020-12-31", rows=[(d, 2) for d in D[:2]])  # no 2021 file: coverage comes from 2020's meta
    with pytest.raises(ValueError, match=r"TOPSP500.*2021-01-05.*through 2020-12-31"):
        FeatureStore(root).universe("TOPSP500", D[0], D[3])


def test_topsp500_two_missing_years_in_a_row_raise(root):
    _sp500(root)
    for y in (2020, 2021):
        (root / "universe" / "topsp500" / f"year={y}.parquet").unlink()  # 2020's meta (the coverage) stays
    with pytest.raises(ValueError, match="TOPSP500 has no member list for 2020, nor one for 2019"):
        FeatureStore(root).universe("TOPSP500", D[0], D[3])


_DAYS = [date(2020, 12, 26) + timedelta(days=i) for i in range(14)]  # 2020-12-26 -> 2021-01-08
_CALENDARS = st.sets(st.sampled_from(_DAYS), min_size=2).filter(lambda c: {d.year for d in c} == {2020, 2021})
# window bounds: around the sessions, or in a year without sessions or member files before or after them
_BOUNDS = (date(2018, 6, 1), date(2019, 12, 31), *_DAYS, date(2021, 12, 31), date(2022, 6, 30), date(2023, 12, 31))


@settings(max_examples=250, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(cal=_CALENDARS, bounds=st.tuples(st.sampled_from(_BOUNDS), st.sampled_from(_BOUNDS)),
       cover=st.sampled_from(_DAYS))
def test_topsp500_coverage_is_checked_through_the_windows_last_session(cal, bounds, cover):
    """Whatever the calendar, the window and the source's coverage end (each drawn on its own): the TOPSP500 mask is
    refused exactly when a session of the window lies after the coverage end; a window end date after its last
    session (a weekend, a holiday, SELECTION_END) is not a session and needs no coverage (ENG-350). Years of the
    window without a session need no member list either, before or after the sessions (ENG-358)."""
    (lo, hi), days = sorted(bounds), sorted(cal)
    inside = [d for d in days if lo <= d <= hi]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_calendar(root, days)
        _universe(root, "top3000", [(d, 1) for d in days])
        _sp500(root, cover=str(cover), rows=[(d, 1) for d in days])
        try:
            m = FeatureStore(root).universe("TOPSP500", lo, hi)
        except ValueError as e:
            assert inside and inside[-1] > cover, e
            assert f"last session is {inside[-1]}" in str(e) and f"through {cover}" in str(e)
        else:
            assert not inside or inside[-1] <= cover
            assert m["date"].to_list() == inside  # no session, no column
            assert not inside or m["1"].to_list() == [True] * len(inside)


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(cal=_CALENDARS, rows=st.dictionaries(st.sampled_from(_DAYS), st.sampled_from(("both", "sec2", "none"))),
       lo=st.sampled_from(_DAYS), span=st.integers(0, 13))
def test_last_valued_is_the_last_calendar_session_with_a_value(cal, rows, lo, span):
    """Calendar dates and data dates drawn on their own: ``last_valued`` is the last calendar session in the window on
    which any security has a value, also one outside the universes (TOP3000 holds only security 1 here), and None
    when there is none. A row dated off the calendar, or holding only nulls, never counts (ENG-350)."""
    hi, days = lo + timedelta(days=span), sorted(cal)
    value = {"both": (1.0, 2.0), "sec2": (None, 2.0), "none": (None, None)}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_calendar(root, days)
        _universe(root, "top3000", [(d, 1) for d in days])
        _put(root, "returns", [(d, s, v) for d, kind in rows.items() for s, v in zip((1, 2), value[kind])])
        want = max((d for d in days if lo <= d <= hi and rows.get(d, "none") != "none"), default=None)
        assert FeatureStore(root).last_valued("returns", lo, hi) == want


def test_last_valued_skips_a_partition_with_only_dates(root):
    path = root / "features" / "close" / "year=2021.parquet"
    pl.DataFrame({"date": D[2:]}).write_parquet(path)
    assert FeatureStore(root).last_valued("close", D[0], D[3]) == D[1]


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(cal=_CALENDARS, bounds=st.tuples(st.sampled_from(_BOUNDS), st.sampled_from(_BOUNDS)),
       empty=st.dictionaries(st.sampled_from((2018, 2019, 2022, 2023)),
                             st.sampled_from(("other_members", "other_rule", "unreadable"))))
def test_a_year_without_a_session_is_never_read(cal, bounds, empty):
    """Sessions only in 2020-2021; years of the window around them may hold TOP3000, TOP1000 and field files with
    other securities, under another ranking rule, or unreadable bytes. Every read of the window (its columns, a
    universe mask with its rule check, a field, its kind, its last value) gives what the window clipped to its
    sessions gives: a year without a session is never opened (ENG-394)."""
    (lo, hi), days = sorted(bounds), sorted(cal)
    inside = [d for d in days if lo <= d <= hi]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_calendar(root, days)
        _universe(root, "top3000", [(d, 1) for d in days] + [(d, 2) for d in days[1:]])
        _universe(root, "top1000", [(d, 1) for d in days])
        _put(root, "close", [(d, s, 10.0 * s + i) for i, d in enumerate(days) for s in (1, 2)])
        for y, how in empty.items():
            day = date(y, 6, 1)
            if how == "unreadable":
                for f in ("universe/top3000", "universe/top1000", "features/close"):
                    (root / f / f"year={y}.parquet").write_bytes(b"not a parquet file")
            else:
                rule = UniverseRule(lookback=99) if how == "other_rule" else UniverseRule()
                _universe(root, "top3000", [(day, 9)], rule=rule)
                _universe(root, "top1000", [(day, 9)], rule=rule)
                _put(root, "close", [(day, 9, 99.0)])
        s = FeatureStore(root)

        def reads(a, b):
            return (s.columns(a, b), s.universe("TOP1000", a, b, rule=UniverseRule()).rows(),
                    s.universe("TOP3000", a, b, rule=UniverseRule()).rows(), s.load("close", a, b).rows(),
                    s.kind("close", a, b), s.last_valued("close", a, b))

        got = reads(lo, hi)
        if inside:
            assert got == reads(inside[0], inside[-1])
        else:
            assert got[0] == [] and got[1] == got[3] == [] and got[4:] == ("MATRIX", None)


_KINDS = ("matrix", "vector", "no_security", "absent")
_METAS = ("absent", "MATRIX", "VECTOR", "no_kind")


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(files=st.tuples(*[st.sampled_from(_KINDS)] * 3), metas=st.tuples(*[st.sampled_from(_METAS)] * 3),
       bounds=st.tuples(st.sampled_from(range(3)), st.sampled_from(range(3))), in_s3=st.booleans(),
       cal_years=st.sets(st.sampled_from((2020, 2021, 2022)), min_size=1))
def test_a_windows_kind_comes_from_the_year_files_it_reads(files, metas, bounds, in_s3, cal_years):
    """Per year (2020-2022), the year file holds list columns, numbers, no security or is absent, the meta JSON
    records VECTOR, MATRIX, nothing or is absent, and the calendar has a session or not, each drawn on its own; the
    files may be in S3 (read through a mirror) or local. ``kind`` on a window is VECTOR exactly when the first year
    file holding a security, among the window's years with a session, has list columns: no meta JSON, no year
    outside the window and no year without a session decides it (ENG-358, ENG-394)."""
    years = (2020, 2021, 2022)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "src"
        for y, kind, meta in zip(years, files, metas):
            d = src / "features" / "x"
            d.mkdir(parents=True, exist_ok=True)
            day = date(y, 6, 1)
            if kind == "vector":
                pl.DataFrame({"date": [day], "1": pl.Series([[1.0, 2.0]], dtype=pl.List(pl.Float64))}).write_parquet(
                    d / f"year={y}.parquet")
            elif kind == "matrix":
                pl.DataFrame({"date": [day], "1": [1.0]}).write_parquet(d / f"year={y}.parquet")
            elif kind == "no_security":
                pl.DataFrame({"date": [day]}).write_parquet(d / f"year={y}.parquet")
            if meta != "absent":
                (d / f"year={y}.meta.json").write_text(json.dumps({} if meta == "no_kind" else {"kind": meta}))
        if in_s3:
            remote = {f"alphalab/{p.relative_to(src).as_posix()}": (p.read_bytes(), f"e{i}")
                      for i, p in enumerate(sorted(src.rglob("*.*")))}
            lake = FakeLake(tmp / "lake", remote)
            s = FeatureStore(lake.local_path("alphalab"), lake)
        else:
            s = FeatureStore(src)
        write_calendar(s.root, sorted(date(y, 6, 1) for y in cal_years))
        lo, hi = sorted(bounds)
        held = [k for y, k in zip(years[lo:hi + 1], files[lo:hi + 1]) if k in ("matrix", "vector") and y in cal_years]
        want = "VECTOR" if held and held[0] == "vector" else "MATRIX"
        assert s.kind("x", date(years[lo], 1, 1), date(years[hi], 12, 31)) == want


def test_with_universes_accepts_topsp500_without_coverage_meta(root):
    view = FeatureStore(root).with_universes({"TOPSP500": _members([(d, 1) for d in D])})
    assert view.universe("TOPSP500", D[0], D[3])["1"].to_list() == [True] * 4


# --- the files behind a read, with fingerprints (search snapshots) ---
def _frame_bytes(tmp_path, day, value):
    p = tmp_path / f"v{day}-{value}.parquet"
    pl.DataFrame({"date": [day], "1": [value]}).write_parquet(p)
    return p.read_bytes()


def _parquet_bytes(tmp_path, value):
    return _frame_bytes(tmp_path, date(2021, 1, 4), value)


def test_year_files_local_only_are_hashed(root):
    s = FeatureStore(root)
    files = s.year_files("close")
    assert list(files) == [2020, 2021] and all(fp.startswith("sha1:") for fp in files.values())
    assert FeatureStore(root).year_files("close") == files  # same bytes, same fingerprint
    _put(root, "close", [(D[2], 1, 99.0)])  # 2021 rebuilt
    again = FeatureStore(root).year_files("close")
    assert again[2020] == files[2020] and again[2021] != files[2021]
    assert s.year_files("nope") == {}


def test_year_files_with_client_use_s3_etags_and_replace_stale_copies(tmp_path):
    new, old = _parquet_bytes(tmp_path, 2.0), _parquet_bytes(tmp_path, 1.0)
    remote = {f"alphalab/features/x/year={y}.parquet": (new, f"e{y}") for y in (2021, 2022)}
    lake = FakeLake(tmp_path / "lake", remote)
    feats = lake.local_path("alphalab/features/x")
    feats.mkdir(parents=True)
    (feats / "year=2020.parquet").write_bytes(old)  # local-only: no ETag recorded
    (feats / "year=2021.parquet").write_bytes(old)  # a stale mirror copy
    (feats / "year=2021.parquet.etag").write_text("e-old")
    (feats / "year=2022.parquet").write_bytes(new)  # current
    (feats / "year=2022.parquet.etag").write_text("e2022")
    s = FeatureStore(lake.local_path("alphalab"), lake)
    assert s._year("x", 2021)[2][0, 0] == 1.0  # no listing yet: the stale copy is read (and cached)
    files = s.year_files("x")
    assert files[2020].startswith("sha1:") and (files[2021], files[2022]) == ("e2021", "e2022")
    assert s._year("x", 2021)[2][0, 0] == 2.0  # the listing dropped the cache; the stale copy is downloaded again
    assert mirror_etag(feats / "year=2021.parquet") == "e2021"
    assert s._year("x", 2022)[2][0, 0] == 2.0 and s._year("x", 2020)[2][0, 0] == 1.0  # current, local-only
    assert lake.mirrored == ["alphalab/features/x/year=2021."]
    s.year_files("x"), s.year_files("y")
    assert lake.listed.count("alphalab/features/") == 1  # one S3 listing of the feature files per store


_STATES = ("absent", "current", "stale", "local_only")


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.tuples(st.sampled_from(_STATES), st.sampled_from(_STATES)), st.booleans(),
       st.sampled_from(("sync", "other_field", "same_field")), st.tuples(st.booleans(), st.booleans()))
def test_after_the_listing_every_read_is_the_object_fingerprinted(states, read_before, listing_by, in_s3):
    """Whatever the mirror holds per year (nothing, the current copy, a stale copy, a local-only file), whether S3
    still holds the year's object or it was deleted (``in_s3``), whatever was read before and however the S3 listing
    was taken: from then on ``load`` returns what ``year_files`` fingerprints, S3's object for an ETag and the local
    file for a local-only hash, whether read before or after the fingerprints. The mirror copy of a deleted object is
    dropped, not read: a warm mirror reads what a fresh one would (ENG-350)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        days = [date(2020, 12, 31), date(2021, 1, 4)]
        put = {y: (lambda v, d=d: _frame_bytes(tmp, d, v)) for y, d in zip((2020, 2021), days)}
        remote = {f"alphalab/features/x/year={y}.parquet": (put[y](float(y)), f"e{y}")
                  for y, held in zip((2020, 2021), in_s3) if held}
        lake = FakeLake(tmp / "lake", remote)
        root = lake.local_path("alphalab")
        write_calendar(root, days)
        _universe(root, "top3000", [(d, 1) for d in days])
        feats = root / "features" / "x"
        feats.mkdir(parents=True)
        expect = {}
        for (y, state), d, held in zip(zip((2020, 2021), states), days, in_s3):
            p = feats / f"year={y}.parquet"
            if state == "current":
                p.write_bytes(put[y](float(y)))
                p.with_name(p.name + ".etag").write_text(f"e{y}")
            elif state == "stale":
                p.write_bytes(put[y](-1.0))
                p.with_name(p.name + ".etag").write_text("e-old")
            elif state == "local_only":
                p.write_bytes(put[y](-2.0))
            expect[d] = -2.0 if state == "local_only" else float(y) if held else None
        s = FeatureStore(root, lake)
        if read_before:
            s.load("x", days[0], days[1])
        {"sync": s.sync, "other_field": lambda: s.year_files("y"), "same_field": lambda: s.year_files("x")}[listing_by]()
        first = s.load("x", days[0], days[1])["1"].to_list()
        files = s.year_files("x")
        assert first == s.load("x", days[0], days[1])["1"].to_list() == [expect[d] for d in days]
        for y, state, held in zip((2020, 2021), states, in_s3):
            if state == "local_only":
                assert files[y].startswith("sha1:")
            elif held:
                assert files[y] == f"e{y}"
            else:  # deleted in S3: no year, and no copy left in the mirror
                assert y not in files and not (feats / f"year={y}.parquet").exists()


_CHANGES = ("none", "s3", "local")


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.tuples(st.sampled_from(_STATES), st.sampled_from(_STATES)),
       st.tuples(st.sampled_from(_CHANGES), st.sampled_from(_CHANGES)), st.booleans(), st.booleans(), st.booleans())
def test_a_read_is_of_the_fingerprinted_object_or_raises(states, changes, sync_first, read_before, rebuilt):
    """``year_files`` fingerprints a field; before that the store may have taken its S3 listing (``sync_first``) and
    read the field (``read_before``), and the 2020 file may have been rebuilt locally after that read (``rebuilt``:
    rewritten without an ETag, as a local build does). After the fingerprint, each year's S3 object may be replaced
    (``s3``) or its local file rebuilt (``local``).

    A read then returns exactly the fingerprinted objects, never data cached from an earlier object, or raises
    ``InputChanged``, never other data. It raises exactly when a year it reads is no longer its fingerprinted object:
    a local rebuild, or a new S3 object for a year not held locally when fingerprinted (absent or a stale copy). A
    current mirror copy and a local-only file are still the fingerprinted objects after S3 changes."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        days = [date(2020, 12, 31), date(2021, 1, 4)]
        put = {y: (lambda v, d=d: _frame_bytes(tmp, d, v)) for y, d in zip((2020, 2021), days)}
        key = {y: f"alphalab/features/x/year={y}.parquet" for y in (2020, 2021)}
        lake = FakeLake(tmp / "lake", {key[y]: (put[y](float(y)), f"e{y}") for y in (2020, 2021)})
        root = lake.local_path("alphalab")
        write_calendar(root, days)
        _universe(root, "top3000", [(d, 1) for d in days])
        feats = root / "features" / "x"
        feats.mkdir(parents=True)
        value = {2020: 2020.0, 2021: 2021.0}  # what each year holds when fingerprinted
        for y, state in zip((2020, 2021), states):
            p = feats / f"year={y}.parquet"
            if state == "current":
                p.write_bytes(lake.remote[key[y]][0])
                p.with_name(p.name + ".etag").write_text(f"e{y}")
            elif state == "stale":
                p.write_bytes(put[y](-1.0))
                p.with_name(p.name + ".etag").write_text("e-old")
            elif state == "local_only":
                p.write_bytes(put[y](-2.0))
                value[y] = -2.0
        s = FeatureStore(root, lake)
        if sync_first:
            s.sync()
        if read_before:  # mirrors the absent years; with the listing taken, it replaces the stale copies too
            s.load("x", days[0], days[1])
            states = tuple("current" if st_ == "absent" or (st_ == "stale" and sync_first) else st_ for st_ in states)
        if rebuilt:
            p = feats / "year=2020.parquet"
            p.write_bytes(put[2020](55.0))
            p.with_name(p.name + ".etag").unlink(missing_ok=True)
            states, value[2020] = ("local_only", states[1]), 55.0
        s.year_files("x")
        for y, change in zip((2020, 2021), changes):
            p = feats / f"year={y}.parquet"
            if change == "s3":
                lake.remote[key[y]] = (put[y](99.0), "e-changed")
            elif change == "local":
                p.write_bytes(put[y](77.0))
                p.with_name(p.name + ".etag").unlink(missing_ok=True)
        broken = any(c == "local" or (c == "s3" and st_ in ("absent", "stale")) for st_, c in zip(states, changes))
        try:
            got = s.load("x", days[0], days[1])["1"].to_list()
        except InputChanged:
            assert broken
        else:
            assert not broken and got == [value[2020], value[2021]]


def test_calendar_or_universe_changed_after_its_fingerprint_is_not_read(root):
    s = FeatureStore(root)
    s.calendar_fingerprint()
    write_calendar(root, D[:3])
    with pytest.raises(InputChanged, match="master/calendar.parquet"):
        s.sessions(D[0], D[3])
    s = FeatureStore(root)
    assert list(s.universe_files("TOP3000")) == [2020, 2021]
    _universe(root, "top3000", [(D[0], 1)])  # rewrites the 2020 member file
    with pytest.raises(InputChanged, match="universe/top3000/year=2020"):
        s.universe("TOP3000", D[0], D[3])
    (root / "universe" / "top3000" / "year=2021.parquet").unlink()
    s = FeatureStore(root)
    s.universe_files("TOP3000")
    assert s.universe("TOP3000", D[0], D[1])["1"].to_list() == [True, False]  # unchanged 2020: read as before


def test_universe_files_and_their_rule(root):
    s = FeatureStore(root)
    files = s.universe_files("top3000", rule=UniverseRule())
    assert list(files) == [2020, 2021] and all(fp.startswith("sha1:") for fp in files.values())
    with pytest.raises(ValueError, match="TOP3000 year=2020"):
        s.universe_files("TOP3000", rule=UniverseRule(lookback=99))
    assert s.universe_files("TOP500") == {}
    with pytest.raises(KeyError):
        s.universe_files("TOP7")


def test_sync_refreshes_calendar_and_universes_from_s3(root, tmp_path):
    s = FeatureStore(root)
    s.sync(["TOP3000"])  # no client: nothing to do
    assert s.sessions(D[0], D[3]).tolist() == D
    with pytest.raises(KeyError):
        s.sync(["TOP7"])

    cal = tmp_path / "cal.parquet"
    pl.DataFrame({"date": D[:2], "source": "x"}).write_parquet(cal)
    lake = FakeLake(tmp_path / "lake", {"alphalab/master/calendar.parquet": (cal.read_bytes(), "c1")})
    s = FeatureStore(lake.local_path("alphalab"), lake)
    s.sync(["top1000"])
    assert lake.mirrored == ["alphalab/master/calendar.parquet", "alphalab/universe/top1000/"]
    assert s.sessions(D[0], D[3]).tolist() == D[:2] and s.calendar_fingerprint() == "c1"
    pl.DataFrame({"date": D, "source": "x"}).write_parquet(cal)
    lake.remote["alphalab/master/calendar.parquet"] = (cal.read_bytes(), "c2")
    s.sync()
    assert s.sessions(D[0], D[3]).tolist() == D and s.calendar_fingerprint() == "c2"  # the cached calendar is gone


@settings(max_examples=18, deadline=None)
@given(
    stage=st.sampled_from(("unchanged", "before_list", "after_list")),
    delete=st.booleans(),
    value=st.integers(1, 10000),
)
def test_lazy_mirror_reads_only_the_listed_object(stage, delete, value):
    key = "alphalab/features/x/year=2020.parquet"
    day = D[0]
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        temp = Path(tmp)
        root = temp / "alphalab"
        write_calendar(root, [day])
        _universe(root, "top3000", [(day, 1)])
        _put(temp / "original", "x", [(day, 1, float(value))])
        _put(temp / "rebuilt", "x", [(day, 1, float(-value))])
        original = (temp / "original" / "features/x/year=2020.parquet").read_bytes()
        rebuilt = (temp / "rebuilt" / "features/x/year=2020.parquet").read_bytes()
        lake = FakeLake(temp, {key: (original, "original")})
        store = FeatureStore(root, lake)
        assert store.year_files("x") == {2020: "original"}
        assert "x" in store.fields()

        def change():
            if delete:
                del lake.remote[key]
            else:
                lake.remote[key] = (rebuilt, "rebuilt")

        if stage == "before_list":
            change()
        elif stage == "after_list":
            list_keys = lake.list_keys

            def list_then_change(prefix):
                listed = list_keys(prefix)
                if prefix == key.removesuffix("parquet"):
                    change()
                return listed

            patch.setattr(lake, "list_keys", list_then_change)

        path = lake.local_path(key)
        sidecar = path.with_name(path.name + ".etag")
        if stage == "unchanged":
            assert store.load("x", day, day)["1"][0] == float(value)
            assert path.read_bytes() == original and mirror_etag(path) == "original"
        else:
            with pytest.raises(InputChanged, match="features/x/year=2020.parquet"):
                store.load("x", day, day)
            if stage == "after_list" or delete:
                assert not path.exists() and not sidecar.exists()
            else:
                assert path.read_bytes() == rebuilt and mirror_etag(path) == "rebuilt"


@settings(max_examples=10, deadline=None)
@given(value=st.integers(1, 10000), schema=st.booleans())
def test_replacing_a_pinned_feature_during_its_read_raises(value, schema):
    day = D[0]
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = Path(tmp)
        write_calendar(root, [day])
        _universe(root, "top3000", [(day, 1)])
        _put(root, "x", [(day, 1, float(value))])
        store = FeatureStore(root)
        store.year_files("x")
        if not schema:
            store.kind("x", day, day)  # Cache the schema so the replacement happens before reading values.

        real_file = store._file

        def file_then_replace(field, name):
            path = real_file(field, name)
            _put(root, "x", [(day, 1, float(-value))])
            return path

        patch.setattr(store, "_file", file_then_replace)
        with pytest.raises(InputChanged, match="features/x/year=2020.parquet"):
            store.load("x", day, day)


@settings(max_examples=12, deadline=None)
@given(value=st.integers(1, 10000), schema=st.booleans())
def test_republishing_the_pinned_etag_cannot_hide_a_different_parquet_read(value, schema):
    key = "alphalab/features/x/year=2020.parquet"
    day = D[0]
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        temp = Path(tmp)
        root = temp / "alphalab"
        write_calendar(root, [day])
        _universe(root, "top3000", [(day, 1)])
        original = pl.DataFrame({"date": [day], "1": [float(value)]})
        newer = pl.DataFrame({"date": [day], "1": [[-float(value)]] if schema else [-float(value)]})
        old_bytes, new_bytes = BytesIO(), BytesIO()
        original.write_parquet(old_bytes)
        newer.write_parquet(new_bytes)
        first = FakeLake(temp, {key: (old_bytes.getvalue(), "original")})
        second = FakeLake(temp, {key: (new_bytes.getvalue(), "newer")})
        path = first.local_path(key)
        first.mirror(key)
        store = FeatureStore(root, first)
        store.year_files("x")
        if not schema:
            store.kind("x", day, day)

        decoder = "read_parquet_schema" if schema else "read_parquet"
        decode = getattr(pl, decoder)
        observed = []

        def publish_around_read(source, **kwargs):
            if source != path:
                return decode(source, **kwargs)
            second.mirror(key)
            result = decode(source, **kwargs)
            observed.append(result)
            first.mirror(key)
            return result

        patch.setattr(pl, decoder, publish_around_read)
        with pytest.raises(InputChanged, match="replaced during the read"):
            store.load("x", day, day)
        assert mirror_etag(path) == "original"
        assert len(observed) == 1
        if schema:
            assert observed[0]["1"] == pl.List(pl.Float64)
        else:
            assert observed[0]["1"][0] == -float(value)


@pytest.mark.parametrize("schema", [False, True], ids=["values", "schema"])
@settings(max_examples=12, deadline=None)
@given(value=st.integers(1, 10000))
def test_local_parquet_decodes_the_pinned_bytes_across_a_temporary_rewrite(schema, value):
    day = D[0]
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = Path(tmp)
        write_calendar(root, [day])
        _universe(root, "top3000", [(day, 1)])
        _put(root, "x", [(day, 1, float(value))])
        path = root / "features" / "x" / "year=2020.parquet"
        original = path.read_bytes()
        replacement = BytesIO()
        pl.DataFrame({"date": [day], "1": [[-float(value)]] if schema else [-float(value)]}).write_parquet(replacement)

        store = FeatureStore(root)
        assert store.year_files("x")[2020].startswith("sha1:")
        store.columns(day, day)
        if not schema:
            store.kind("x", day, day)

        decoder = "read_parquet_schema" if schema else "read_parquet"
        decode = getattr(pl, decoder)
        reads = 0

        def rewrite_around_decode(source, **kwargs):
            nonlocal reads
            reads += 1
            path.write_bytes(replacement.getvalue())
            try:
                return decode(source, **kwargs)
            finally:
                path.write_bytes(original)

        patch.setattr(pl, decoder, rewrite_around_decode)
        if schema:
            assert store.kind("x", day, day) == "MATRIX"
        else:
            assert store.load("x", day, day)["1"][0] == float(value)
        assert reads == 1
        assert path.read_bytes() == original


# --- ENG-420 (its re-checks ENG-603, ENG-610): the load's year check refuses exactly what ``load`` cannot read ---

_CHECK_DAYS = [date(2020, 6, 1), date(2020, 6, 2), date(2021, 6, 1), date(2021, 6, 2), date(2022, 6, 1),
               date(2022, 6, 2)]


def _rewrite(path: Path, how: str) -> None:
    """Rewrite the year file at ``path``: ``truncated`` to half; or valid Parquet with security column ``1`` renamed,
    holding text, lists of two values or of one value (``list1``), or integers (``int``, which ``load`` reads);
    ``intact`` leaves it as it is."""
    if how == "intact":
        return
    if how == "truncated":
        path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
        return
    df = pl.read_parquet(path)
    one = pl.col("1")
    df = (df.rename({"1": "x1"}) if how == "renamed" else
          df.with_columns(pl.lit("n/a").alias("1")) if how == "text" else
          df.with_columns(pl.concat_list([one, one]).alias("1")) if how == "lists" else
          df.with_columns(pl.concat_list([one]).alias("1")) if how == "list1" else
          df.with_columns(one.cast(pl.Int64)))
    df.write_parquet(path)


@settings(max_examples=60, deadline=None)
@given(how=st.sampled_from(("intact", "int", "truncated", "renamed", "text", "lists", "list1")),
       year=st.sampled_from((2020, 2021, 2022)), first=st.sampled_from((2020, 2021, 2022)))
def test_the_year_check_refuses_exactly_what_load_cannot_read(how, year, first):
    """A scalar field over three years with one year file rewritten. Over a window from ``first`` to the end,
    ``check_years`` (the snapshot loader's check of the simulator's inputs) raises ``UnreadableInput`` naming that
    file exactly when ``load`` over the same window fails, whether the file is the window's first (``load`` takes the
    field's kind from it) or a later one; and only when the window reads the file (ENG-420, ENG-603, ENG-610)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_calendar(root, _CHECK_DAYS)
        _put(root, "close", [(d, s, 10.0 * s + i) for i, d in enumerate(_CHECK_DAYS) for s in (1, 2)])
        _universe(root, "top3000", [(d, s) for d in _CHECK_DAYS for s in (1, 2)])
        _rewrite(root / "features" / "close" / f"year={year}.parquet", how)
        start, end = date(first, 1, 1), _CHECK_DAYS[-1]
        try:
            FeatureStore(root).check_years("close", start, end)
            refused = None
        except UnreadableInput as e:
            refused = e
        try:
            FeatureStore(root).load("close", start, end)
            failed = None
        except Exception as e:
            failed = e
        assert (refused is None) == (failed is None), (refused, failed)
        if refused is not None:
            assert year >= first and f"features/close/year={year}.parquet" in str(refused), refused


def test_check_years_caches_validated_fingerprints_and_invalidates_on_change(root, monkeypatch):
    """A second check_years call on unchanged files skips Parquet schema and date reads while still enforcing pin
    checks; modifying a file or its fingerprint invalidates the cached entry."""
    start, end = D[0], D[-1]
    store = FeatureStore(root)
    pins = store.year_files("close", (2020, 2021))
    assert set(pins) == {2020, 2021}

    schema_reads: list[object] = []
    date_reads: list[tuple[object, object]] = []
    orig_schema = pl.read_parquet_schema
    orig_read = pl.read_parquet

    def spy_schema(source, *args, **kwargs):
        schema_reads.append(source)
        return orig_schema(source, *args, **kwargs)

    def spy_read(source, *args, columns=None, **kwargs):
        if isinstance(source, Path) and source.name == "calendar.parquet":
            return orig_read(source, *args, columns=columns, **kwargs)
        date_reads.append((source, columns))
        return orig_read(source, *args, columns=columns, **kwargs)

    monkeypatch.setattr(pl, "read_parquet_schema", spy_schema)
    monkeypatch.setattr(pl, "read_parquet", spy_read)

    # Cold check_years validates schema + date column for both years and writes the sidecar cache.
    store.check_years("close", start, end)
    assert len(schema_reads) == 2
    assert len(date_reads) == 2
    assert (root / ".validation_cache.json").is_file()

    # Warm check_years on a fresh store with pinned files skips Parquet reads completely.
    schema_reads.clear()
    date_reads.clear()
    warm_store = FeatureStore(root)
    warm_store.year_files("close", (2020, 2021))
    warm_store.check_years("close", start, end)
    assert schema_reads == []
    assert date_reads == []

    # Modifying a pinned file is still caught by _file's pin check even with a warm cache.
    p2021 = root / "features" / "close" / "year=2021.parquet"
    df2021 = orig_read(p2021).with_columns((pl.col("1") + 1.0).alias("1"))
    df2021.write_parquet(p2021)
    with pytest.raises(InputChanged, match="features/close/year=2021.parquet"):
        warm_store.check_years("close", start, end)

    # On a fresh store, the changed fingerprint misses the cache for 2021 only; 2020 remains a cache hit.
    fresh_store = FeatureStore(root)
    fresh_store.year_files("close", (2020, 2021))
    fresh_store.check_years("close", start, end)
    assert len(schema_reads) == 1
    assert len(date_reads) == 1

    # Replacing a file with an invalid schema invalidates the cache and raises UnreadableInput.
    _rewrite(p2021, "text")
    bad_store = FeatureStore(root)
    bad_store.year_files("close", (2020, 2021))
    with pytest.raises(UnreadableInput, match="features/close/year=2021.parquet"):
        bad_store.check_years("close", start, end)


@pytest.mark.parametrize(
    "corrupt_payload",
    [
        "{not valid json",
        json.dumps(["not", "a", "dict"]),
        json.dumps({"version": 999, "entries": {}}),
        json.dumps({"version": 1, "entries": {"features/close/year=2020.parquet": "bad"}}),
        json.dumps({"version": 1, "entries": {"features/close/year=2020.parquet": {"fingerprint": "x", "version": 0}}}),
    ],
)
def test_check_years_recovers_from_corrupt_validation_cache(root, corrupt_payload):
    cache_path = root / ".validation_cache.json"
    cache_path.write_text(corrupt_payload, encoding="utf-8")

    store = FeatureStore(root)
    store.year_files("close", (2020, 2021))
    store.check_years("close", D[0], D[-1])

    repaired = json.loads(cache_path.read_text(encoding="utf-8"))
    assert repaired["version"] == 1
    assert set(repaired["entries"]) == {
        "features/close/year=2020.parquet",
        "features/close/year=2021.parquet",
    }


def test_check_years_falls_back_when_validation_cache_unwritable(root):
    # Making the sidecar path a directory causes both reads and atomic os.replace writes to raise OSError.
    cache_path = root / ".validation_cache.json"
    cache_path.mkdir()

    store = FeatureStore(root)
    store.year_files("close", (2020, 2021))
    store.check_years("close", D[0], D[-1])
    assert cache_path.is_dir()
    assert not list(root.glob(".validation_cache.*.tmp"))


def test_check_years_schema_edge_cases(tmp_path):
    days = [date(2020, 6, 1), date(2020, 6, 2)]
    write_calendar(tmp_path, days)
    field_dir = tmp_path / "features" / "f"
    field_dir.mkdir(parents=True)
    path = field_dir / "year=2020.parquet"

    # date-only file (0 security columns) is valid.
    pl.DataFrame({"date": days}).write_parquet(path)
    FeatureStore(tmp_path).check_years("f", days[0], days[-1])

    # date column not first is rejected.
    pl.DataFrame({"1": [1.0, 2.0], "date": days}).write_parquet(path)
    with pytest.raises(UnreadableInput, match="features/f/year=2020.parquet"):
        FeatureStore(tmp_path).check_years("f", days[0], days[-1])

    # pl.Array column is rejected.
    pl.DataFrame({"date": days, "1": pl.Series([[1.0, 2.0], [3.0, 4.0]], dtype=pl.Array(pl.Float64, 2))}).write_parquet(
        path
    )
    with pytest.raises(UnreadableInput, match="features/f/year=2020.parquet"):
        FeatureStore(tmp_path).check_years("f", days[0], days[-1])


def test_validation_cache_ignored_by_year_files_and_lake_prune(tmp_path):
    lake = FakeLake(tmp_path / "mirror", {})
    root = lake.local_path("alphalab")
    write_calendar(root, D)
    _put(root, "close", [(d, 1, 10.0) for d in D])
    store = FeatureStore(root)
    before = store.year_files("close")
    store.check_years("close", D[0], D[-1])
    assert (root / ".validation_cache.json").is_file()
    assert store.year_files("close") == before

    # LakeClient.prune must ignore the validation cache file (not count it in held bytes or delete it).
    (root / ".validation_cache.pending.tmp").write_text("{}", encoding="utf-8")
    _, _, held_with_cache = lake.prune(max_gb=1.0)
    assert (root / ".validation_cache.json").is_file()
    assert (root / ".validation_cache.pending.tmp").is_file()
    (root / ".validation_cache.json").unlink()
    (root / ".validation_cache.pending.tmp").unlink()
    _, _, held_without_cache = lake.prune(max_gb=1.0)
    assert held_with_cache == held_without_cache


def test_check_years_schema_accepts_boolean_null_and_rejects_non_date(tmp_path):
    days = [date(2020, 6, 1), date(2020, 6, 2)]
    write_calendar(tmp_path, days)
    field_dir = tmp_path / "features" / "f"
    field_dir.mkdir(parents=True)
    path = field_dir / "year=2020.parquet"

    # Boolean and Null security columns are accepted (load() casts them to Float64).
    pl.DataFrame({
        "date": days,
        "1": pl.Series([True, False], dtype=pl.Boolean),
        "2": pl.Series([None, None], dtype=pl.Null),
    }).write_parquet(path)
    FeatureStore(tmp_path).check_years("f", days[0], days[-1])

    # Non-Date `date` column (e.g. String or Int64) is rejected.
    for bad_dates in (["2020-06-01", "2020-06-02"], [1, 2]):
        pl.DataFrame({"date": bad_dates, "1": [1.0, 2.0]}).write_parquet(path)
        with pytest.raises(UnreadableInput, match="features/f/year=2020.parquet"):
            FeatureStore(tmp_path).check_years("f", days[0], days[-1])


def test_check_years_refuses_validation_cache_inside_git_checkout(tmp_path):
    repo = tmp_path / "repo"
    write_calendar(repo, D)
    _put(repo, "close", [(d, 1, 10.0) for d in D])
    (repo / ".git").mkdir(parents=True)

    with pytest.raises(ValueError, match="the validation cache is private"):
        FeatureStore(repo).check_years("close", D[0], D[-1])
    assert not (repo / ".validation_cache.json").exists()
    assert not (repo / ".validation_cache.lock").exists()


def test_check_years_concurrent_cache_writes_preserve_all_entries(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    write_calendar(tmp_path, D)
    fields = [f"f{i}" for i in range(6)]
    for f in fields:
        _put(tmp_path, f, [(d, 1, 10.0) for d in D])

    def run_field(f: str) -> None:
        FeatureStore(tmp_path).check_years(f, D[0], D[-1])

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(run_field, fields))

    payload = json.loads((tmp_path / ".validation_cache.json").read_text(encoding="utf-8"))
    expected = {f"features/{f}/year={y}.parquet" for f in fields for y in (2020, 2021)}
    assert expected.issubset(payload["entries"])


# --- parallel multi-year Parquet reads in FeatureStore ---


def test_parallel_years_matches_sequential_across_dtypes_missing_years_and_lean(tmp_path, monkeypatch):
    years = (2018, 2019, 2020, 2021, 2022, 2023)
    days = [date(y, 6, 1) for y in years] + [date(y, 6, 2) for y in years]
    days.sort()
    write_calendar(tmp_path, days)
    _universe(tmp_path, "top3000", [(d, s) for d in days for s in (1, 2, 3)])

    # Float64 field with a date-only first year (2018) and a missing middle year (2020).
    _put(tmp_path, "close", [
        (d, s, 100.0 * s + i)
        for i, d in enumerate(days)
        if d.year not in (2018, 2020)
        for s in (1, 2)
        if not (s == 2 and d.year == 2021)
    ])
    pl.DataFrame({"date": [d for d in days if d.year == 2018]}).write_parquet(
        tmp_path / "features" / "close" / "year=2018.parquet"
    )

    # Int64 field with a date-only first year (2018) so dtype must come from 2019 in ascending order.
    sector_dir = tmp_path / "features" / "sector"
    sector_dir.mkdir(parents=True)
    pl.DataFrame({"date": [d for d in days if d.year == 2018]}).write_parquet(sector_dir / "year=2018.parquet")
    for y in (2019, 2021, 2022, 2023):
        ydays = [d for d in days if d.year == y]
        pl.DataFrame({
            "date": ydays,
            "1": pl.Series([10 + y] * len(ydays), dtype=pl.Int64),
            "2": pl.Series([20 + y] * len(ydays), dtype=pl.Int64),
        }).write_parquet(sector_dir / f"year={y}.parquet")

    # Multi-year post-window adjustment factors to exercise parallel _after.
    _put(tmp_path, "adjfactor", [
        (d, 1, 8.0 if d.year <= 2019 else 4.0 if d.year == 2021 else 2.0 if d.year == 2022 else 1.0)
        for d in days if d.year != 2020
    ])

    def run_all(store: FeatureStore):
        arr_close, dt_close = store._array("close", days[0], days[-1], keep=not store.lean)
        arr_sec, dt_sec = store._array("sector", days[0], days[-1], keep=not store.lean)
        frame_close = store.load("close", days[0], days[-1])
        frame_sec = store.load("sector", days[0], days[-1])
        # Window ends in 2019 so _after reads 2020 (missing), 2021, 2022, 2023 concurrently.
        adj_early = store.load("close", days[0], date(2019, 12, 31), adjust="backadjusted")
        mat_close = store.matrix("close", days[0], days[-1])
        return arr_close, dt_close, arr_sec, dt_sec, frame_close, frame_sec, adj_early, mat_close

    # Sequential reference (1 worker).
    with monkeypatch.context() as mp:
        mp.setattr("os.cpu_count", lambda: 1)
        seq_store = FeatureStore(tmp_path)
        seq = run_all(seq_store)

    for lean in (False, True):
        par_store = FeatureStore(tmp_path)
        par_store.lean = lean
        par = run_all(par_store)

        assert np.array_equal(par[0], seq[0], equal_nan=True)
        assert not par[0].flags["WRITEABLE"]
        assert par[1] == seq[1] == pl.Float64
        assert np.array_equal(par[2], seq[2], equal_nan=True)
        assert not par[2].flags["WRITEABLE"]
        assert par[3] == seq[3] == pl.Int64
        assert par[4].equals(seq[4])
        assert par[5].equals(seq[5]) and par[5].schema["1"] == pl.Int64
        assert par[6].equals(seq[6])
        assert np.array_equal(par[7], seq[7], equal_nan=True)
        assert not par[7].flags["WRITEABLE"]

        if lean:
            assert len(par_store._sources.years) == 0
        else:
            assert list(par_store._sources.years.keys()) == list(seq_store._sources.years.keys())


def test_parallel_years_bypasses_thread_pool_for_zero_or_one_miss(tmp_path, monkeypatch):
    from alphalab.sim import store as store_mod

    years = (2020, 2021, 2022)
    days = [date(y, 6, 1) for y in years]
    write_calendar(tmp_path, days)
    _universe(tmp_path, "top3000", [(d, 1) for d in days])
    _put(tmp_path, "close", [(d, 1, float(d.year)) for d in days])

    store = FeatureStore(tmp_path)
    # Warm 2020 and 2022 so only 2021 misses, then warm all so 0 miss.
    store._year("close", 2020)
    store._year("close", 2022)

    def forbid_pool(*args, **kwargs):
        raise AssertionError("ThreadPoolExecutor should not be created for <= 1 cache miss")

    monkeypatch.setattr(store_mod, "ThreadPoolExecutor", forbid_pool)

    # Single-year window (1 miss -> bypassed).
    assert store.load("close", days[1], days[1])["1"].to_list() == [2021.0]
    # All years cached (0 misses -> bypassed).
    assert store.load("close", days[0], days[-1])["1"].to_list() == [2020.0, 2021.0, 2022.0]


def test_lean_years_stay_sequential_and_lazy(tmp_path, monkeypatch):
    """Lean mode exists to bound memory: years decode one at a time, never all at once in a pool."""
    from alphalab.sim import store as store_mod

    years = (2020, 2021, 2022)
    days = [date(y, 6, 1) for y in years]
    write_calendar(tmp_path, days)
    _universe(tmp_path, "top3000", [(d, 1) for d in days])
    _put(tmp_path, "close", [(d, 1, float(d.year)) for d in days])

    def forbid_pool(*args, **kwargs):
        raise AssertionError("lean reads must not decode years concurrently")

    monkeypatch.setattr(store_mod, "ThreadPoolExecutor", forbid_pool)
    store = FeatureStore(tmp_path)
    store.lean = True
    loaded: list[int] = []
    real = store._load_year
    monkeypatch.setattr(store, "_load_year", lambda f, y: (loaded.append(y), real(f, y))[1])

    it = store._years("close", years, keep=False)
    assert loaded == []
    next(iter(it))
    assert loaded == [2020]
    assert store.load("close", days[0], days[-1])["1"].to_list() == [2020.0, 2021.0, 2022.0]
    assert len(store._sources.years) == 0


def test_parallel_years_uses_bounded_pool_and_serializes_client_mirror(tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from alphalab.sim import store as store_mod

    years = (2019, 2020, 2021, 2022, 2023)
    days = [date(y, 6, 1) for y in years]
    src = tmp_path / "src"
    _put(src, "close", [(d, 1, float(d.year)) for d in days])
    remote = {
        f"alphalab/features/close/year={y}.parquet": (
            (src / f"features/close/year={y}.parquet").read_bytes(),
            f"e{y}",
        )
        for y in years
    }
    lake = FakeLake(tmp_path / "lake", remote)
    root = lake.local_path("alphalab")
    write_calendar(root, days)
    _universe(root, "top3000", [(d, 1) for d in days])

    main_tid = threading.get_ident()
    mirror_calls: list[tuple[int, str]] = []
    orig_mirror = lake.mirror

    def tracked_mirror(prefix):
        mirror_calls.append((threading.get_ident(), prefix))
        return orig_mirror(prefix)

    monkeypatch.setattr(lake, "mirror", tracked_mirror)

    seen_max_workers: list[int] = []

    class TrackingPool(ThreadPoolExecutor):
        def __init__(self, max_workers=None, *args, **kwargs):
            seen_max_workers.append(max_workers)
            super().__init__(max_workers=max_workers, *args, **kwargs)

    monkeypatch.setattr(store_mod, "ThreadPoolExecutor", TrackingPool)
    monkeypatch.setattr("os.cpu_count", lambda: 8)

    store = FeatureStore(root, lake)
    df = store.load("close", days[0], days[-1])
    assert df["1"].to_list() == [float(y) for y in years]
    # All mirror calls happened on the calling thread in ascending year order.
    assert [tid for tid, _ in mirror_calls] == [main_tid] * len(years)
    assert [prefix for _, prefix in mirror_calls] == [f"alphalab/features/close/year={y}." for y in years]
    # Pool size capped at 4 even with 5 misses and 8 CPUs.
    assert seen_max_workers == [4]


@pytest.mark.parametrize("with_client", [False, True])
def test_parallel_years_raises_earliest_failing_year_deterministically(tmp_path, monkeypatch, with_client):
    import threading

    years = (2018, 2019, 2020, 2021, 2022)
    days = [date(y, 6, 1) for y in years]

    def make_store(tag: str):
        sub = tmp_path / f"case_{with_client}_{tag}"
        sub.mkdir(exist_ok=True)
        if with_client:
            src = sub / "src"
            _put(src, "close", [(d, 1, float(d.year)) for d in days])
            remote = {
                f"alphalab/features/close/year={y}.parquet": (
                    (src / f"features/close/year={y}.parquet").read_bytes(),
                    f"e{y}",
                )
                for y in years
            }
            lake = FakeLake(sub / "lake", remote)
            root = lake.local_path("alphalab")
            write_calendar(root, days)
            _universe(root, "top3000", [(d, 1) for d in days])
            # Pre-mirror all files locally so we can corrupt/modify them deterministically.
            for y in years:
                lake.mirror(f"alphalab/features/close/year={y}.")
            return FeatureStore(root, lake), root
        root = sub / "local"
        write_calendar(root, days)
        _universe(root, "top3000", [(d, 1) for d in days])
        _put(root, "close", [(d, 1, float(d.year)) for d in days])
        return FeatureStore(root), root

    # Case 1: Both 2019 and 2021 are unreadable; delay 2019 so 2021 fails first in wall-clock time.
    store, root = make_store("unreadable")
    (root / "features/close/year=2019.parquet").write_bytes(b"corrupt-2019")
    (root / "features/close/year=2021.parquet").write_bytes(b"corrupt-2021")
    later_failed = threading.Event()
    orig_decode = store._decode_year

    def delayed_decode(path: Path):
        if path.name == "year=2019.parquet":
            later_failed.wait(timeout=2.0)
        try:
            return orig_decode(path)
        finally:
            if path.name == "year=2021.parquet":
                later_failed.set()

    monkeypatch.setattr(store, "_decode_year", delayed_decode)
    with pytest.raises(UnreadableInput, match="features/close/year=2019.parquet"):
        store._array("close", days[0], days[-1])
    assert ("close", 2018) in store._sources.years
    assert ("close", 2019) not in store._sources.years
    assert ("close", 2020) not in store._sources.years

    # Case 2: Both 2019 and 2021 have InputChanged after pinning; 2019 is still raised first.
    store2, root2 = make_store("input_changed")
    store2.year_files("close")
    _put(root2, "close", [(date(2019, 6, 1), 1, -1.0), (date(2021, 6, 1), 1, -2.0)])
    (root2 / "features/close/year=2019.parquet.etag").unlink(missing_ok=True)
    (root2 / "features/close/year=2021.parquet.etag").unlink(missing_ok=True)
    with pytest.raises(InputChanged, match="features/close/year=2019.parquet"):
        store2._array("close", days[0], days[-1])

    # Case 3: 2019 is UnreadableInput while 2021 is InputChanged (file pin mismatch).
    # Earliest failing year (2019 UnreadableInput) must still win over 2021 InputChanged.
    store3, root3 = make_store("mixed")
    (root3 / "features/close/year=2019.parquet").write_bytes(b"corrupt-2019")
    store3.year_files("close")
    _put(root3, "close", [(date(2021, 6, 1), 1, -2.0)])
    (root3 / "features/close/year=2021.parquet.etag").unlink(missing_ok=True)
    with pytest.raises(UnreadableInput, match="features/close/year=2019.parquet"):
        store3._array("close", days[0], days[-1])


def test_universe_mask_caches_validates_and_invalidates(tmp_path):
    """FeatureStore.universe_mask returns a cached, read-only C-contiguous bool array matching universe(),
    enforces the same rule/coverage checks, and is invalidated by _forget() and sync()."""
    from alphalab.build.universe import UniverseRule

    write_calendar(tmp_path, D)
    _universe(tmp_path, "top3000", [(d, s) for d in D for s in (1, 2, 3)], rule=UniverseRule())
    _universe(tmp_path, "top1000", [(D[0], 1), (D[1], 2), (D[2], 1), (D[3], 3)], rule=UniverseRule())
    # TOPSP500 with coverage_end before D[3] to verify coverage enforcement
    _universe(tmp_path, "topsp500", [(D[0], 1), (D[1], 1)], rule=None)
    (tmp_path / "universe" / "topsp500" / f"year={D[1].year}.meta.json").write_text(
        json.dumps({"coverage_end": D[1].isoformat()})
    )

    store = FeatureStore(tmp_path)
    view = store.with_universes({})

    # Rule mismatch raises ValueError just like universe()
    wrong_rule = UniverseRule(lookback=60)
    with pytest.raises(ValueError, match="was built with rule"):
        store.universe_mask("TOP1000", D[0], D[3], rule=wrong_rule)

    # Coverage mismatch raises ValueError just like universe()
    with pytest.raises(ValueError, match="has no membership"):
        store.universe_mask("TOPSP500", D[0], D[3])

    # Unknown universe raises KeyError
    with pytest.raises(KeyError, match="unknown universe"):
        store.universe_mask("NOPE", D[0], D[3])

    # Cached, read-only, C-contiguous boolean array matching universe() DataFrame
    m1 = store.universe_mask("TOP1000", D[0], D[3], rule=UniverseRule())
    m2 = store.universe_mask("TOP1000", D[0], D[3], rule=UniverseRule())
    assert m1 is m2
    assert m1.dtype == np.bool_
    assert m1.flags.c_contiguous is True
    assert m1.flags.writeable is False
    with pytest.raises(ValueError):
        m1[0, 0] = False

    df = store.universe("TOP1000", D[0], D[3], rule=UniverseRule())
    assert np.array_equal(m1, df.drop("date").to_numpy())

    # Populating view's mask cache and clearing via _forget() clears both store and view
    vm1 = view.universe_mask("TOP1000", D[0], D[3], rule=UniverseRule())
    assert ("TOP1000", D[0], D[3]) in store._mask_arrays
    assert ("TOP1000", D[0], D[3]) in view._mask_arrays
    store._forget()
    assert len(store._mask_arrays) == 0
    assert len(view._mask_arrays) == 0

    # After _forget(), a new array is built; sync() also invalidates it
    m3 = store.universe_mask("TOP1000", D[0], D[3], rule=UniverseRule())
    assert m3 is not m1 and np.array_equal(m3, m1)
    assert vm1 is not m3
    store.sync()
    assert len(store._mask_arrays) == 0


@pytest.mark.parametrize(
    ("field_name", "dtype", "rows"),
    [
        ("f32", pl.Float32, [[1.5, None, -2.25], [None, 4.0, 0.0], [3.5, 5.25, None], [0.5, -1.0, 2.0]]),
        ("i64", pl.Int64, [[10, None, 30], [None, 20, 0], [40, 50, None], [60, -5, 70]]),
        ("i32", pl.Int32, [[1, 2, None], [3, None, 4], [None, 5, 6], [7, 8, 9]]),
        ("bcol", pl.Boolean, [[True, False, None], [None, True, False], [False, None, True], [True, True, False]]),
    ],
)
def test_raw_numeric_non_float64_skips_frame_and_preserves_nans(tmp_path, monkeypatch, field_name, dtype, rows):
    """FeatureStore._raw_numeric converts non-Float64 fields directly in NumPy without calling _frame,
    preserving NaN values, read-only flags, and exact equivalence with load()."""
    from tests.unit.sim.conftest import put_matrix

    write_calendar(tmp_path, D)
    _universe(tmp_path, "top3000", [(d, s) for d in D for s in (1, 2, 3)])
    put_matrix(tmp_path, field_name, D, rows, (1, 2, 3), dtype)

    store = FeatureStore(tmp_path)
    expected = store.load(field_name, D[0], D[3]).drop("date").cast(pl.Float64).to_numpy()

    def fail_frame(*args, **kwargs):
        raise AssertionError("_raw_numeric must not call _frame")

    monkeypatch.setattr(store, "_frame", fail_frame)

    got = store._raw_numeric(field_name, D[0], D[3])
    assert got.dtype == np.float64
    assert got.flags.writeable is False
    assert np.array_equal(got, expected, equal_nan=True)

    # Also verify direct NumPy cast path when _array returns a non-float64 array
    arr_f32 = expected.astype(np.float32)
    arr_f32.setflags(write=False)
    monkeypatch.setattr(store, "_array", lambda *a, **k: (arr_f32, pl.Float32))
    casted = store._raw_numeric(field_name, D[0], D[3])
    assert casted.dtype == np.float64
    assert casted.flags.writeable is False
    assert np.array_equal(casted, arr_f32.astype(np.float64), equal_nan=True)






def test_universe_mask_cache_respects_mask_cache_bytes(tmp_path):
    days = [date(2024, 1, 2), date(2024, 1, 3)]
    write_calendar(tmp_path, days)
    _universe(tmp_path, "top3000", [(d, s) for d in days for s in (1, 2, 3, 4)])
    _universe(tmp_path, "top1000", [(d, s) for d in days for s in (1, 2)])

    store = FeatureStore(tmp_path, mask_cache_bytes=0)
    m = store.universe_mask("TOP3000", days[0], days[-1])
    assert m.shape == (2, 4) and m.dtype == bool
    assert len(store._mask_arrays) == 0 and store._mask_arrays.bytes == 0

    store.set_cache_budgets(mask_bytes=m.nbytes)
    _ = store.universe_mask("TOP3000", days[0], days[-1])
    assert len(store._mask_arrays) == 1 and store._mask_arrays.bytes == m.nbytes
    _ = store.universe_mask("TOP1000", days[0], days[-1])
    assert len(store._mask_arrays) == 1 and store._mask_arrays.bytes <= m.nbytes

    store.set_cache_budgets(mask_bytes=0)
    assert len(store._mask_arrays) == 0 and store._mask_arrays.bytes == 0
