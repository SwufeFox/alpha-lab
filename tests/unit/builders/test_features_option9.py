from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from alphalab.build import features_option9 as opt9
from alphalab.build.features_option9 import (
    METRICS,
    TENORS,
    at_tenor,
    at_tenors,
    build_features_option9,
    carry,
    forward_fields,
    per_expiry,
)

D = dt.date(2022, 3, 1)


def _ref_at_tenor(e: pl.DataFrame, n: int, metrics: tuple[str, ...] = METRICS) -> pl.DataFrame:
    """Original group_by + full outer join reference implementation."""
    e = e.sort("sec_id", "date", "dte", maintain_order=True)
    lo = e.filter(pl.col("dte") <= n).group_by("sec_id", "date", maintain_order=True).last()
    hi = e.filter(pl.col("dte") >= n).group_by("sec_id", "date", maintain_order=True).first()
    j = lo.join(hi, on=["sec_id", "date"], how="full", coalesce=True, suffix="_hi")
    w = (pl.when(pl.col("dte_hi") > pl.col("dte"))
         .then((n - pl.col("dte")) / (pl.col("dte_hi") - pl.col("dte")))
         .otherwise(0.0))
    out = []
    for m in metrics:
        a, b = pl.col(m), pl.col(f"{m}_hi")
        out.append(pl.when(a.is_not_null() & b.is_not_null()).then(a + (b - a) * w)
                   .otherwise(pl.coalesce(a, b)).alias(f"{m}_{n}"))
    return j.select("date", "sec_id", *out)


def _agg(rows):
    return pl.DataFrame(rows, schema=["sec_id", "date", "exdate", "cp_flag", "oi", "vol", "oi_quoted",
                                      "oi_x_strike_plus_mid", "oi_x_strike_minus_mid"], orient="row")


def test_per_expiry_ratios_and_breakevens():
    e = per_expiry(_agg([
        (1, D, D + dt.timedelta(days=30), "C", 100.0, 10.0, 100.0, 100.0 * 55.0, 0.0),
        (1, D, D + dt.timedelta(days=30), "P", 50.0, 20.0, 50.0, 0.0, 50.0 * 45.0),
        (1, D, D + dt.timedelta(days=60), "C", 0.0, 0.0, 0.0, 0.0, 0.0),  # no call OI -> ratio null
        (1, D, D, "C", 9.0, 9.0, 9.0, 9.0, 9.0),  # expiring today: dropped
    ])).sort("dte")
    r = e.row(0, named=True)
    assert r["dte"] == 30 and r["pcr_oi"] == pytest.approx(0.5) and r["pcr_vol"] == pytest.approx(2.0)
    assert r["call_breakeven"] == pytest.approx(55.0) and r["put_breakeven"] == pytest.approx(45.0)
    assert r["option_breakeven"] == pytest.approx((5500 + 2250) / 150)
    assert e.row(1, named=True)["pcr_oi"] is None and e.height == 2


def test_at_tenor_interpolates_between_bracketing_expiries_and_falls_back_to_one_side():
    e = pl.DataFrame({"sec_id": [1, 1, 2], "date": [D] * 3, "dte": [20, 40, 50], "pcr_oi": [1.0, 2.0, 3.0]})
    t = {r["sec_id"]: r["pcr_oi_30"] for r in at_tenor(e, 30, ("pcr_oi",)).iter_rows(named=True)}
    assert t[1] == pytest.approx(1.5) and t[2] == pytest.approx(3.0)  # sec 2: only an expiry beyond 30 days


def test_at_tenors_matches_reference_on_edge_cases():
    d2 = D + dt.timedelta(days=1)
    e = pl.DataFrame({
        "sec_id": [
            1, 1,            # bracketing expiries around 30
            2,               # one-sided: only dte > 30
            3,               # one-sided: only dte < 30
            4, 4, 4,         # exact tenor match at 30
            5, 5,            # null on lo side, non-null on hi side
            6, 6,            # non-null on lo side, null on hi side
            7, 7,            # null on both sides
            8, 8,            # NaN vs null: NaN is non-null in Polars
            9, 9,            # duplicate dte at exact tenor 30 (tests maintain_order)
            10, 10, 10,      # duplicate dte at bracketing boundary
        ],
        "date": [D] * 17 + [d2] * 3,
        "dte": [
            20, 40,
            50,
            10,
            15, 30, 60,
            20, 40,
            20, 40,
            20, 40,
            20, 40,
            30, 30,
            20, 20, 40,
        ],
        "pcr_oi": [
            1.0, 3.0,
            4.0,
            5.0,
            1.0, 2.5, 9.0,
            None, 6.0,
            7.0, None,
            None, None,
            float("nan"), 2.0,
            10.0, 20.0,
            1.0, 2.0, 4.0,
        ],
        "pcr_vol": [
            None, None,
            None,
            None,
            None, None, None,
            None, None,
            None, None,
            None, None,
            None, None,
            None, None,
            None, None, None,
        ],
    }, schema_overrides={"pcr_vol": pl.Float64})

    metrics = ("pcr_oi", "pcr_vol")
    tenors = (10, 20, 30, 60)
    got_all = at_tenors(e, tenors, metrics).sort("sec_id", "date")

    for n in tenors:
        ref = _ref_at_tenor(e, n, metrics).sort("sec_id", "date")
        got_one = at_tenor(e, n, metrics).sort("sec_id", "date")
        cols = ["date", "sec_id", *(f"{m}_{n}" for m in metrics)]
        assert_frame_equal(got_one, ref, check_exact=True)
        assert_frame_equal(got_all.select(cols), ref, check_exact=True)

    # Verify NaN stays NaN (not null) for sec_id 8 while sec_id 7 stays null
    by_sec = {r["sec_id"]: r["pcr_oi_30"] for r in got_all.iter_rows(named=True)}
    assert by_sec[7] is None
    assert by_sec[8] != by_sec[8]  # NaN
    # Duplicate dte=30 picks last row (20.0) for lo and first row (10.0) for hi, w=0 -> 20.0
    assert by_sec[9] == 20.0


def test_at_tenors_empty_frame():
    e = pl.DataFrame(schema={"sec_id": pl.Int64, "date": pl.Date, "dte": pl.Int64, **{m: pl.Float64 for m in METRICS}})
    got = at_tenors(e, (10, 30), ("pcr_oi", "call_breakeven"))
    assert got.height == 0
    assert got.schema == {
        "date": pl.Date,
        "sec_id": pl.Int64,
        "pcr_oi_10": pl.Float64,
        "call_breakeven_10": pl.Float64,
        "pcr_oi_30": pl.Float64,
        "call_breakeven_30": pl.Float64,
    }
    got_one = at_tenor(e, 30, ("pcr_oi",))
    assert got_one.height == 0
    assert got_one.schema == {"date": pl.Date, "sec_id": pl.Int64, "pcr_oi_30": pl.Float64}


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.data())
def test_at_tenors_matches_reference_property(data):
    n_rows = data.draw(st.integers(0, 60))
    sec_ids = data.draw(st.lists(st.sampled_from([1, 2, 3, 4]), min_size=n_rows, max_size=n_rows))
    day_offsets = data.draw(st.lists(st.integers(0, 2), min_size=n_rows, max_size=n_rows))
    dtes = data.draw(st.lists(st.sampled_from([1, 10, 15, 20, 30, 45, 60, 90, 360, 1080]), min_size=n_rows, max_size=n_rows))
    val_st = st.one_of(st.none(), st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False), st.just(float("nan")))
    pcr_oi = data.draw(st.lists(val_st, min_size=n_rows, max_size=n_rows))
    pcr_vol = data.draw(st.lists(val_st, min_size=n_rows, max_size=n_rows))
    e = pl.DataFrame({
        "sec_id": pl.Series(sec_ids, dtype=pl.Int64),
        "date": pl.Series([D + dt.timedelta(days=o) for o in day_offsets], dtype=pl.Date),
        "dte": pl.Series(dtes, dtype=pl.Int64),
        "pcr_oi": pl.Series(pcr_oi, dtype=pl.Float64),
        "pcr_vol": pl.Series(pcr_vol, dtype=pl.Float64),
    })
    tenors = (10, 20, 30, 60, 1080)
    metrics = ("pcr_oi", "pcr_vol")
    got = at_tenors(e, tenors, metrics).sort("sec_id", "date")
    for n in tenors:
        ref = _ref_at_tenor(e, n, metrics).sort("sec_id", "date")
        cols = ["date", "sec_id", *(f"{m}_{n}" for m in metrics)]
        assert_frame_equal(got.select(cols), ref, check_exact=True)


def test_build_features_option9_calls_at_tenors_once_per_year(tmp_path: Path, monkeypatch):
    class _FakeLake:
        def __init__(self, root: Path):
            self.root = root
            self.uploads: list[tuple[Path, str]] = []

        def local_path(self, key: str) -> Path:
            return self.root / key

        def mirror(self, key: str) -> Path:
            return self.root / key

        def list_keys(self, prefix: str) -> list[str]:
            d = self.root / prefix
            return sorted(str(p) for p in d.glob("*.parquet")) if d.is_dir() else []

        def put_files(self, uploads: list[tuple[Path, str]]) -> None:
            self.uploads.extend(uploads)

    # Set up id_map, calendar, and one year of opprcd_agg
    id_map = pl.DataFrame({
        "sec_id": [101], "id_type": ["om_secid"], "id_value": ["1"],
        "valid_from": [dt.date(2000, 1, 1)], "valid_to": [None],
    }, schema_overrides={"valid_to": pl.Date})
    id_map_path = tmp_path / opt9.ID_MAP_KEY
    id_map_path.parent.mkdir(parents=True, exist_ok=True)
    id_map.write_parquet(id_map_path)

    cal = pl.DataFrame({"date": [dt.date(2022, 3, 1), dt.date(2022, 3, 2)]})
    cal_path = tmp_path / opt9.CALENDAR_KEY
    cal_path.parent.mkdir(parents=True, exist_ok=True)
    cal.write_parquet(cal_path)

    agg_dir = tmp_path / f"{opt9.OM_PREFIX}opprcd_agg2022"
    agg_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame([
        (1, D, D + dt.timedelta(days=20), "C", 100.0, 10.0, 100.0, 5000.0, 0.0),
        (1, D, D + dt.timedelta(days=20), "P", 50.0, 20.0, 50.0, 0.0, 2000.0),
        (1, D, D + dt.timedelta(days=40), "C", 100.0, 10.0, 100.0, 6000.0, 0.0),
        (1, D, D + dt.timedelta(days=40), "P", 150.0, 40.0, 150.0, 0.0, 6000.0),
    ], schema=["secid", "date", "exdate", "cp_flag", "oi", "vol", "oi_quoted",
               "oi_x_strike_plus_mid", "oi_x_strike_minus_mid"], orient="row").write_parquet(agg_dir / "part-0.parquet")

    calls: list[tuple[tuple[int, ...], tuple[str, ...]]] = []
    real_iter_tenors = opt9.iter_tenors

    def _spy(e, tenors=TENORS, metrics=METRICS):
        calls.append((tenors, metrics))
        return real_iter_tenors(e, tenors, metrics)

    monkeypatch.setattr(opt9, "iter_tenors", _spy)
    lake = _FakeLake(tmp_path)
    want = {"pcr_oi_30", "pcr_oi_60", "call_breakeven_30"}
    written = build_features_option9(lake, years=range(2022, 2023), fields=want)

    assert set(written) == want
    assert calls == [((30, 60), ("pcr_oi", "call_breakeven"))]
    w_pcr30 = pl.read_parquet(tmp_path / "alphalab/features/pcr_oi_30/year=2022.parquet")
    assert w_pcr30["101"].to_list() == [pytest.approx(1.0), pytest.approx(1.0)]


def test_forward_fields_tenor_map():
    std = pl.DataFrame({"sec_id": [1] * 4, "date": [D] * 4, "days": [10.0, 30.0, 122.0, 730.0], "cp_flag": ["C"] * 4,
                        "forward_price": [100.0, 102.0, 105.0, 110.0]})
    r = forward_fields(std).row(0, named=True)
    assert r["forward_price_120"] == 105.0 and r["forward_price_20"] == pytest.approx(101.0) and r["forward_price_1080"] == 110.0


def test_carry_fills_up_to_the_limit_and_across_the_year_boundary():
    s = [dt.date(2022, 1, 3) + dt.timedelta(days=i) for i in range(6)]
    long = pl.DataFrame({"date": [s[1]], "sec_id": [1], "f": [2.0]})
    prior = pl.DataFrame({"date": [dt.date(2021, 12, 31)], "2": [5.0]})
    w = carry(long, "f", s, prior, limit=2)
    assert w["date"].to_list() == s
    assert w["1"].to_list() == [None, 2.0, 2.0, 2.0, None, None]
    assert w["2"].to_list() == [5.0, 5.0, None, None, None, None]  # carried from last year, 2 sessions



def test_at_tenors_handles_float_nan_and_unsigned_dte() -> None:
    from alphalab.build.features_option9 import at_tenors, iter_tenors

    e_float = pl.DataFrame(
        {
            "sec_id": [1, 1, 1],
            "date": [dt.date(2024, 1, 2)] * 3,
            "dte": [10.0, float("nan"), 30.0],
            "pcr_oi": [1.0, 999.0, 3.0],
        }
    )
    got = at_tenors(e_float, tenors=(20,), metrics=("pcr_oi",))
    assert got["pcr_oi_20"].to_list() == [pytest.approx(2.0)]

    e_uint = pl.DataFrame(
        {
            "sec_id": [1, 1],
            "date": [dt.date(2024, 1, 2)] * 2,
            "dte": pl.Series([20, 40], dtype=pl.UInt32),
            "pcr_oi": [1.0, 3.0],
        }
    )
    got_u = at_tenors(e_uint, tenors=(10, 30), metrics=("pcr_oi",))
    assert got_u["pcr_oi_10"].to_list() == [pytest.approx(1.0)]
    assert got_u["pcr_oi_30"].to_list() == [pytest.approx(2.0)]

    streamed = dict(iter_tenors(e_uint, tenors=(10, 30), metrics=("pcr_oi",)))
    assert streamed[10]["pcr_oi_10"].to_list() == [pytest.approx(1.0)]
    assert streamed[30]["pcr_oi_30"].to_list() == [pytest.approx(2.0)]
