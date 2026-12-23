from __future__ import annotations

import datetime as dt
import io
import os
import subprocess
import sys
from unittest import mock

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from alphalab.build.features_option8 import (
    HV_WINDOWS,
    IV_FIELDS,
    OM_PREFIX,
    OPTIONABLE_DAYS,
    SKEW_FIELDS,
    _BKEYS,
    _date_index_map,
    _extract_chunk,
    _optionable_from_arrays,
    _window_rows,
    build_features_option8,
    combine_brackets,
    hv_fields,
    iv_fields,
    map_secid,
    optionable,
    pcr_fields,
    skew_brackets,
    skew_fields,
    skew_year,
    spot_prices,
)

D = dt.date


def test_map_secid_is_point_in_time_and_keeps_the_lower_secid():
    id_map = pl.DataFrame({
        "sec_id": [1, 2, 1], "id_type": ["om_secid"] * 3, "id_value": ["100", "100", "90"],
        "valid_from": [D(2020, 1, 1), D(2021, 1, 1), D(2020, 1, 1)],
        "valid_to": [D(2020, 12, 31), None, None],
    })
    df = pl.DataFrame({"secid": [100.0, 100.0, 90.0, 77.0], "date": [D(2020, 6, 1), D(2021, 6, 1), D(2020, 6, 1), D(2020, 6, 1)],
                       "v": [1.0, 2.0, 3.0, 4.0]})
    out = map_secid(df, id_map).sort("sec_id", "date")
    # 2020-06-01: secids 90 and 100 both reach sec_id 1 -> the lower (90) wins; 2021: secid 100 is sec_id 2; 77 unlinked
    assert out.select("sec_id", "date", "v").rows() == [(1, D(2020, 6, 1), 3.0), (2, D(2021, 6, 1), 2.0)]


def _std(rows):
    return pl.DataFrame(rows, schema=["sec_id", "date", "days", "cp_flag", "impl_volatility"], orient="row")


def test_iv_fields_tenor_map_flat_fill_interpolation_and_mean():
    d = D(2022, 3, 1)
    rows = [(1, d, float(days), cp, iv) for cp, base in (("C", 0.2), ("P", 0.3))
            for days, iv in ((10, base), (30, base + 0.1), (60, base + 0.2), (91, base + 0.3), (122, base + 0.4),
                             (152, base + 0.5), (182, base + 0.6))]  # no LEAPS: 273+ missing
    out = iv_fields(_std(rows))
    assert set(IV_FIELDS) <= set(out.columns)
    r = out.row(0, named=True)
    assert r["implied_volatility_call_90"] == pytest.approx(0.5)
    assert r["implied_volatility_call_270"] == pytest.approx(0.8)  # flat from 182
    assert r["implied_volatility_call_1080"] == pytest.approx(0.8)
    assert r["implied_volatility_call_20"] == pytest.approx(np.sqrt((0.2 ** 2 * 10 + 0.3 ** 2 * 30) / 40))
    assert r["implied_volatility_mean_30"] == pytest.approx((0.3 + 0.4) / 2)


def test_iv_mean_needs_both_sides():
    d = D(2022, 3, 1)
    out = iv_fields(_std([(1, d, 30.0, "C", 0.25)]))
    r = out.row(0, named=True)
    assert r["implied_volatility_call_30"] == pytest.approx(0.25)
    assert r["implied_volatility_put_30"] is None and r["implied_volatility_mean_30"] is None


def test_pcr_null_without_calls_zero_without_puts():
    d = D(2022, 3, 1)
    opv = pl.DataFrame({
        "sec_id": [1, 1, 2, 3, 3], "date": [d] * 5, "cp_flag": ["C", "P", "C", "C", "P"],
        "volume": [10.0, 5.0, 4.0, 0.0, 3.0], "open_interest": [100.0, 50.0, 40.0, 20.0, 10.0],
    })
    out = {r["sec_id"]: r for r in pcr_fields(opv).iter_rows(named=True)}
    assert out[1]["pcr_oi_all"] == pytest.approx(0.5) and out[1]["pcr_vol_all"] == pytest.approx(0.5)
    assert out[2]["pcr_oi_all"] == 0.0 and out[2]["pcr_vol_all"] == 0.0  # calls, no puts
    assert out[3]["pcr_vol_all"] is None and out[3]["pcr_oi_all"] == pytest.approx(0.5)  # zero call volume


def test_hv_fields_calendar_window_matches_direct_std_and_parkinson():
    dates = [D(2022, 1, 3) + dt.timedelta(days=i) for i in range(60)]
    rng = np.random.default_rng(0)
    ret = rng.normal(0, 0.02, (60, 2))
    high, low = np.full((60, 2), 11.0), np.full((60, 2), 10.0)
    rows = np.arange(40, 60)
    out = hv_fields(dates, ret, high, low, rows, windows=(10,))
    i = 50  # window (d - 10 days, d] = rows 41..50 (one row per calendar day here)
    want = np.std(np.log1p(ret[41:51, 0]), ddof=1) * np.sqrt(252)
    assert out["historical_volatility_10"][i - 40, 0] == pytest.approx(want)
    assert out["parkinson_volatility_10"][i - 40, 0] == pytest.approx(np.sqrt(np.log(1.1) ** 2 / (4 * np.log(2)) * 252))
    assert set(f"historical_volatility_{w}" for w in HV_WINDOWS) >= {"historical_volatility_10"}


def test_hv_null_while_window_reaches_before_history_or_too_few_sessions():
    dates = [D(2022, 1, 3) + dt.timedelta(days=i) for i in range(30)]
    ret = np.full((30, 1), 0.01)
    ret[20:29, 0] = np.nan  # 9 of the 10 sessions of the last window missing
    out = hv_fields(dates, ret, np.full((30, 1), 2.0), np.full((30, 1), 1.0), np.arange(30), windows=(10,))
    hv = out["historical_volatility_10"][:, 0]
    assert np.isnan(hv[:10]).all()  # (d - 10, d] starts before the first row
    assert np.isnan(hv[28])  # 1 valid session < 5 needed
    assert hv[15] == pytest.approx(0.0, abs=1e-6)  # constant returns (cumulative-sum rounding only)


def test_optionable_window_and_carry_after_last_opvold_date():
    dates = [D(2022, 1, 1) + dt.timedelta(days=i) for i in range(100)]
    seen = pl.DataFrame({"sec_id": [1, 2], "date": [D(2022, 1, 10), D(2022, 2, 20)]})
    m = optionable(dates, [1, 2], seen)
    i = {d: k for k, d in enumerate(dates)}
    assert m[i[D(2022, 1, 10)], 0] and m[i[D(2022, 2, 8)], 0] and not m[i[D(2022, 2, 9)], 0]
    assert not m[i[D(2022, 2, 19)], 1] and m[i[D(2022, 2, 20)], 1]
    assert m[i[D(2022, 4, 10)], 1]  # after the last opvold date (2022-02-20): carried
    assert not m[i[D(2022, 4, 10)], 0]


def _opt(rows):
    """rows: (secid, date, exdate, cp, strike, iv[, ss_flag]) -> an ``opprcd_slim`` slice (strikes x 1000)."""
    rows = [r if len(r) == 7 else (*r, "0") for r in rows]
    return pl.DataFrame([(float(s), d, e, cp, k * 1000.0, iv, ss) for s, d, e, cp, k, iv, ss in rows],
                        schema=["secid", "date", "exdate", "cp_flag", "strike_price", "impl_volatility", "ss_flag"],
                        orient="row")


def _spot(rows):
    return pl.DataFrame(rows, schema=["secid", "date", "spot"], orient="row")


def _chain(d, e, cp, smile, secid=1):
    return [(secid, d, e, cp, k, iv) for k, iv in smile]


def test_skew_brackets_and_strike_interpolation_with_edge_and_filters():
    d, e = D(2021, 3, 1), D(2021, 3, 31)  # dte 30
    rows = (_chain(d, e, "C", [(85, 0.40), (95, 0.30), (105, 0.26), (115, 0.24)])
            + [(1, d, e, "C", 95, 0.34)]  # a second quote at 95: averaged with 0.30
            + [(1, d, e, "C", 90, 9.0, "1"), (1, d, e, "C", 110, None)]  # non-standard settlement / no IV: dropped
            + _chain(d, e, "P", [(70, 0.50), (80, 0.45)])  # puts: all strikes below both targets
            + _chain(d, d, "C", [(90, 9.0), (110, 9.0)]))  # expiring today (dte 0): dropped
    spot = _spot([(1, d, 100.0)])
    b = skew_brackets(_opt(rows), spot)
    got = {(r["cp_flag"], r["m"], r["side"]): (r["strike"], r["iv"]) for r in b.iter_rows(named=True)}
    assert got[("C", 0.9, "lo")] == (85.0, pytest.approx(0.40)) and got[("C", 0.9, "hi")] == (95.0, pytest.approx(0.32))
    assert got[("C", 1.1, "lo")] == (105.0, pytest.approx(0.26)) and got[("C", 1.1, "hi")] == (115.0, pytest.approx(0.24))
    assert ("P", 0.9, "hi") not in got and got[("P", 1.1, "lo")] == (80.0, pytest.approx(0.45))
    assert set(b["exdate"].to_list()) == {e}
    out = skew_fields(b, spot, tenors=(30,)).row(0, named=True)
    call90, call110 = 0.40 + (0.32 - 0.40) * (90 - 85) / 10, 0.26 + (0.24 - 0.26) * (110 - 105) / 10
    put90 = put110 = 0.45  # nearest strike when every strike lies on one side
    assert out["iv_0.9_30"] == pytest.approx((call90 + put90) / 2)
    assert out["implied_volatility_mean_skew_30"] == pytest.approx((call90 + put90) / 2 - (call110 + put110) / 2)


def test_skew_tenor_interpolation_is_linear_in_days_with_nearest_expiry_at_the_edges():
    d = D(2021, 3, 1)
    e1, e2, e3 = d + dt.timedelta(days=20), d + dt.timedelta(days=50), d + dt.timedelta(days=400)
    rows = []
    for e, lvl in ((e1, 0.2), (e2, 0.3), (e3, 0.5)):
        for cp in ("C", "P"):  # flat smiles: IV(90%) = lvl + 0.1, IV(110%) = lvl
            rows += _chain(d, e, cp, [(90, lvl + 0.1), (110, lvl)])
    spot = _spot([(1, d, 100.0)])
    out = skew_fields(skew_brackets(_opt(rows), spot), spot, tenors=(10, 30, 360, 1080)).row(0, named=True)
    assert out["iv_0.9_10"] == pytest.approx(0.3)  # below the first expiry: the nearest (20 days)
    assert out["iv_0.9_30"] == pytest.approx(0.3 + (0.4 - 0.3) * (30 - 20) / 30)
    assert out["iv_1.1_360"] == pytest.approx(0.3 + (0.5 - 0.3) * (360 - 50) / 350)
    assert out["iv_1.1_1080"] == pytest.approx(0.5)  # beyond the last expiry: the nearest (400 days)
    for n in (10, 30, 360, 1080):
        assert out[f"implied_volatility_mean_skew_{n}"] == pytest.approx(0.1)


def test_skew_mean_needs_both_sides_and_ignores_other_dates():
    d, d2, e = D(2021, 3, 1), D(2021, 3, 2), D(2021, 4, 1)
    rows = (_chain(d, e, "C", [(90, 0.3), (110, 0.2)]) + _chain(d, e, "P", [(90, 0.35), (110, 0.25)])
            + _chain(d, e, "C", [(90, 0.3), (110, 0.2)], secid=2))  # secid 2: calls only
    spot = _spot([(1, d, 100.0), (2, d, 100.0), (1, d2, 100.0)])
    one = skew_fields(skew_brackets(_opt(rows), spot), spot, tenors=(30,))
    later = _chain(d2, e, "C", [(90, 0.9), (110, 0.1)]) + _chain(d2, e, "P", [(90, 0.9), (110, 0.1)])
    two = skew_fields(skew_brackets(_opt(rows + later), spot), spot, tenors=(30,))
    r = {(x["secid"], x["date"]): x["implied_volatility_mean_skew_30"] for x in two.iter_rows(named=True)}
    assert r[(1, d)] == pytest.approx(0.1) and r[(2, d)] is None and r[(1, d2)] == pytest.approx(0.8)
    assert two.filter(pl.col("date") == d).equals(one)  # point in time: a later day's quotes change nothing before it


def test_combined_brackets_of_split_slices_equal_the_whole():
    d, e1, e2 = D(2021, 3, 1), D(2021, 3, 19), D(2021, 4, 16)
    rng = np.random.default_rng(1)
    rows = [(s, d, e, cp, float(k), float(rng.uniform(0.2, 0.6)))
            for s in (1, 2) for e in (e1, e2) for cp in ("C", "P") for k in range(70, 135, 5)]
    rows += [(1, d, e1, "C", 90.0, 0.9), (1, d, e1, "C", 90.0, 0.1)]  # a strike quoted several times
    order = rng.permutation(len(rows))
    spot = _spot([(1, d, 101.0), (2, d, 97.5)])
    whole = skew_brackets(_opt(rows), spot)
    parts = [skew_brackets(_opt([rows[i] for i in idx]), spot) for idx in np.array_split(order, 3)]
    split = combine_brackets(pl.concat(parts))
    key = ["secid", "date", "exdate", "cp_flag", "m", "side"]
    assert_frame_equal(split.sort(key), whole.sort(key))
    a = skew_fields(split, spot).sort("secid")
    assert a.height == 2 and a["implied_volatility_mean_skew_30"].null_count() == 0


def test_combined_brackets_average_a_strike_quoted_in_several_slices_by_quote_count():
    d, e = D(2021, 3, 1), D(2021, 3, 31)
    spot = _spot([(1, d, 100.0)])
    s1 = [(1, d, e, "C", 95, 0.30), (1, d, e, "C", 95, 0.30), (1, d, e, "C", 85, 0.50)]
    s2 = [(1, d, e, "C", 95, 0.60)]  # the same winning strike, in another part of the archive
    whole = skew_brackets(_opt(s1 + s2), spot)
    split = combine_brackets(pl.concat([skew_brackets(_opt(s1), spot), skew_brackets(_opt(s2), spot)]))
    key = ["secid", "date", "exdate", "cp_flag", "m", "side"]
    assert_frame_equal(split.sort(key), whole.sort(key))
    got = {(r["m"], r["side"]): (r["strike"], r["iv"], r["n"]) for r in split.iter_rows(named=True)}
    assert got[(0.9, "hi")] == (95.0, pytest.approx(0.40), 3)  # all three quotes, not the winning slice's two
    assert got[(0.9, "lo")] == (85.0, pytest.approx(0.50), 1)


def test_non_finite_implied_volatility_strike_and_close_are_dropped():
    d, e = D(2021, 3, 1), D(2021, 3, 31)
    nan, inf = float("nan"), float("inf")
    closes = pl.DataFrame([(1.0, d, -7.5), (2.0, d, nan), (3.0, d, inf), (4.0, d, 0.0)],
                          schema=["secid", "date", "close"], orient="row")
    assert spot_prices(closes).rows() == [(1, d, 7.5)]  # |close|; NaN, inf and 0 are not prices
    e2 = D(2021, 4, 30)
    rows = (_chain(d, e, "C", [(85, 0.40), (95, nan), (105, inf), (115, 0.24)])
            + [(1, d, e, "C", inf, 0.30)]  # a non-finite strike
            + _chain(d, e, "P", [(85, 0.45), (115, 0.30)])
            + _chain(d, e2, "C", [(0, 0.90), (-5, 0.80), (120, 0.30)]))  # strikes 0 and -5 are not strikes
    b = skew_brackets(_opt(rows), _spot([(1, d, 100.0)]))
    got = {(r["exdate"], r["cp_flag"], r["m"], r["side"]): r["strike"] for r in b.iter_rows(named=True)}
    assert got[(e, "C", 0.9, "hi")] == 115.0 and got[(e, "C", 1.1, "lo")] == 85.0  # 95, 105 and inf are gone
    assert (e2, "C", 0.9, "lo") not in got and got[(e2, "C", 0.9, "hi")] == 120.0  # no strike at or below 90 left
    assert b["iv"].is_finite().all() and (b["strike"] > 0).all()


def test_a_part_cut_into_row_slices_gives_the_whole_part_brackets():
    d, e1, e2 = D(2021, 3, 1), D(2021, 3, 19), D(2021, 4, 16)
    rng = np.random.default_rng(3)
    # every strike quoted twice, in adjacent rows, so odd slice sizes cut a strike's quotes across slices
    rows = [(s, d, e, cp, float(k), float(rng.uniform(0.2, 0.6)))
            for s in (1, 2, 3) for e in (e1, e2) for cp in ("C", "P") for k in range(70, 135, 5) for _ in range(2)]
    opt, spot = _opt(rows), _spot([(1, d, 101.0), (2, d, 97.5), (3, d, 100.0)])
    whole = skew_brackets(opt, spot).sort(_BKEYS)
    for chunk in (1, 3, 7, 50, opt.height - 1, opt.height):
        slices = [skew_brackets(opt.slice(r0, chunk), spot) for r0 in range(0, opt.height, chunk)]
        assert_frame_equal(combine_brackets(pl.concat(slices)).sort(_BKEYS), whole)


class _Key:
    def __init__(self, key: str, size: int, etag: str):
        self.key, self.size, self.etag = key, size, etag


class _BytesLake:
    """In-memory lake: ``list_keys`` / ``get_bytes`` / ``get_range`` over parquet blobs (ranged reads are logged)."""

    def __init__(self, frames: dict[str, pl.DataFrame], row_group_size: int | None = None):
        self.blobs = {}
        self.ranges: list[tuple[str, int, int]] = []
        for k, df in frames.items():
            buf = io.BytesIO()
            df.write_parquet(buf, row_group_size=row_group_size)
            self.blobs[k] = buf.getvalue()

    def list_keys(self, prefix: str) -> list[_Key]:
        return [_Key(k, len(self.blobs[k]), f"v-{k}") for k in sorted(self.blobs) if k.startswith(prefix)]

    def get_bytes(self, key: str) -> bytes:
        return self.blobs[key]

    def get_range(self, key: str, start: int, end: int, etag: str) -> bytes:
        assert etag == f"v-{key}"  # every ranged read is pinned to the listed version
        self.ranges.append((key, start, end))
        return self.blobs[key][start:end]


def _year_lake():
    """A 2021 archive in two parts sharing a basename, a close repeated across ``secprd`` parts, its id_map, and the
    skew fields computed from all rows at once."""
    d, e1, e2 = D(2021, 3, 1), D(2021, 3, 19), D(2021, 4, 16)
    rng = np.random.default_rng(7)
    rows = [(s, d, e, cp, float(k), float(rng.uniform(0.2, 0.6)))
            for s in (1, 2) for e in (e1, e2) for cp in ("C", "P") for k in range(70, 135, 5)]
    half = len(rows) // 2
    closes = pl.DataFrame([(1.0, d, 101.0), (2.0, d, -97.5)], schema=["secid", "date", "close"], orient="row")
    slim = f"{OM_PREFIX}opprcd_slim2021/"
    lake = _BytesLake({
        slim + "a/part-0000.parquet": _opt(rows[:half]),  # two parts with one basename
        slim + "b/part-0000.parquet": _opt(rows[half:]),
        f"{OM_PREFIX}secprd2021/part-0000.parquet": closes,
        f"{OM_PREFIX}secprd2021/part-0001.parquet": closes.head(1),  # secid 1's close again, in another part
    })
    id_map = pl.DataFrame({"sec_id": [10, 20], "id_type": ["om_secid"] * 2, "id_value": ["1", "2"],
                           "valid_from": [D(2000, 1, 1)] * 2, "valid_to": [None, None]},
                          schema_overrides={"valid_to": pl.Date})
    spot = _spot([(1, d, 101.0), (2, d, 97.5)])
    want = map_secid(skew_fields(skew_brackets(_opt(rows), spot), spot), id_map).sort("date", "sec_id")
    return lake, id_map, want


def test_skew_year_streams_parts_sharing_a_basename_and_a_close_repeated_across_parts():
    lake, id_map, want = _year_lake()
    got = skew_year(lake, 2021, id_map, workers=2)
    assert got.height == 2 and got[SKEW_FIELDS[0]].null_count() == 0
    assert_frame_equal(got.select(want.columns), want)
    assert skew_year(lake, 2022, id_map) is None  # no archive for the year


@pytest.mark.parametrize("workers,chunk_rows,buckets", [(1, 1, 1), (2, 7, 3), (3, 40, 16), (1, 10 ** 6, 5)])
def test_skew_year_memory_settings_do_not_change_values(workers, chunk_rows, buckets):
    lake, id_map, want = _year_lake()
    got = skew_year(lake, 2021, id_map, workers=workers, chunk_rows=chunk_rows, buckets=buckets)
    assert_frame_equal(got.select(want.columns), want)


def test_skew_year_rejects_a_non_positive_memory_setting():
    lake, id_map, _ = _year_lake()
    with pytest.raises(ValueError, match="must be >= 1"):
        skew_year(lake, 2021, id_map, chunk_rows=0)


def test_cli_passes_the_skew_memory_settings_to_option8_only():
    from alphalab import cli

    with mock.patch("alphalab.build.features_option8.build_features_option8", return_value=[]) as build,          mock.patch("alphalab.lake.client.LakeClient.from_env", return_value="client"),          mock.patch.object(cli, "_tidy_cache"):
        cli._run_subcommand(["build", "features", "--dataset", "option8", "--years", "2021",
                             "--workers", "1", "--skew-buckets", "32", "--skew-chunk-rows", "500000"])
        build.assert_called_once_with("client", range(2021, 2022), None, workers=1, skew_buckets=32,
                                      skew_chunk_rows=500000)
        build.reset_mock()
        cli._run_subcommand(["build", "features", "--dataset", "option8", "--years", "2021"])
        build.assert_called_once_with("client", range(2021, 2022), None)  # the module defaults apply
    with pytest.raises(SystemExit):
        cli._run_subcommand(["build", "features", "--dataset", "pv1", "--workers", "1"])


@pytest.mark.parametrize("bad", [{"workers": 0}, {"skew_buckets": 0}, {"skew_chunk_rows": 0}])
def test_build_rejects_a_non_positive_memory_setting_before_reading_anything(bad):
    client = mock.Mock()
    with pytest.raises(ValueError, match="must be >= 1"):  # even when no skew field is asked for
        build_features_option8(client, range(2021, 2022), {IV_FIELDS[0]}, **bad)
    client.mirror.assert_not_called()


@pytest.mark.parametrize("shell,dotenv,want", [
    (None, None, None),  # the CLI default
    (None, "background_thread:false", "background_thread:false"),  # .env can set it
    ("dirty_decay_ms:5", "background_thread:false", "dirty_decay_ms:5"),  # a shell or systemd value beats .env
])
def test_cli_sets_the_allocator_option_before_polars_loads(tmp_path, shell, dotenv, want):
    # jemalloc reads _RJEM_MALLOC_CONF once, when polars loads: the CLI module must set it without importing polars.
    # Under ``python -c`` load_dotenv looks for .env from the working directory, so tmp_path stands in for the repo.
    env = {k: v for k, v in os.environ.items() if k != "_RJEM_MALLOC_CONF"}
    if shell is not None:
        env["_RJEM_MALLOC_CONF"] = shell
    if dotenv is not None:
        (tmp_path / ".env").write_text(f"_RJEM_MALLOC_CONF={dotenv}\n")
    code = "import os, sys; import alphalab.cli; print('polars' in sys.modules, os.environ['_RJEM_MALLOC_CONF'])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env,
                         cwd=tmp_path).stdout.split()
    assert out[0] == "False"
    if want is None:  # muzzy_decay_ms:0 turns off polars' default of keeping freed memory forever; a short dirty
        # decay lets freed pages be reused for about a second instead of faulting in fresh ones (ENG-516)
        assert {"dirty_decay_ms:1000", "muzzy_decay_ms:0"} <= set(out[1].split(","))
    else:
        assert out[1] == want


def test_build_features_option8_uploads_via_put_files_with_valid_etags(tmp_path, monkeypatch):
    import hashlib
    import threading
    from unittest.mock import MagicMock

    from alphalab.build import features_option8 as o8
    from alphalab.lake.client import KeyInfo, LakeClient, mirror_etag

    s3 = MagicMock()
    uploaded: dict[str, bytes] = {}
    lock = threading.Lock()

    def put_object(*, Bucket, Key, Body):
        data = Body.read() if hasattr(Body, "read") else Body
        etag = hashlib.md5(data).hexdigest()
        with lock:
            uploaded[Key] = data
        return {"ETag": f'"{etag}"'}

    s3.put_object.side_effect = put_object
    s3.get_paginator.return_value.paginate.return_value = [{"Contents": []}]
    monkeypatch.setattr("alphalab.lake.client.boto3.Session", MagicMock(return_value=MagicMock(client=MagicMock(return_value=s3))))

    client = LakeClient(bucket="b", profile="p", endpoint="http://e", mirror_root=tmp_path)
    id_map_path = client.local_path(o8.ID_MAP_KEY)
    id_map_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({
        "sec_id": [1],
        "id_type": ["om_secid"],
        "id_value": ["100"],
        "valid_from": [dt.date(2000, 1, 1)],
        "valid_to": [None],
    }, schema={"sec_id": pl.Int64, "id_type": pl.String, "id_value": pl.String,
               "valid_from": pl.Date, "valid_to": pl.Date}).write_parquet(id_map_path)

    std_key = f"{o8.OM_PREFIX}stdopd2021/part-0.parquet"
    std_path = client.local_path(std_key)
    std_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({
        "secid": [100, 100],
        "date": [dt.date(2021, 1, 4), dt.date(2021, 1, 4)],
        "days": [30, 30],
        "cp_flag": ["C", "P"],
        "impl_volatility": [0.25, 0.27],
    }).write_parquet(std_path)

    monkeypatch.setattr(client, "list_keys", lambda prefix: [KeyInfo(std_key, std_path.stat().st_size, "e1")] if prefix == f"{o8.OM_PREFIX}stdopd2021/" else [])
    monkeypatch.setattr(client, "mirror", lambda prefix, **kw: client.local_path(prefix))

    want_fields = {"implied_volatility_call_30", "implied_volatility_put_30"}
    names = build_features_option8(client, range(2021, 2022), want_fields)
    assert set(names) == want_fields
    expected_keys = {
        f"{o8.UPLOAD_PREFIX}{fld}/year=2021.{suf}"
        for fld in want_fields
        for suf in ("parquet", "meta.json")
    }
    assert set(uploaded) == expected_keys
    s3.head_object.assert_not_called()
    for key, payload in uploaded.items():
        local = client.local_path(key)
        assert local.read_bytes() == payload
        assert mirror_etag(local) == hashlib.md5(payload).hexdigest()


def _legacy_arr(w: pl.DataFrame, dates: list[dt.date], cols: list[str]) -> np.ndarray:
    aligned = w.join(pl.DataFrame({"date": dates}), on="date", how="right").sort("date")
    return np.column_stack([
        aligned[c].cast(pl.Float64).fill_null(np.nan).to_numpy() if c in aligned.columns
        else np.full(len(dates), np.nan)
        for c in cols
    ])


def _legacy_optionable(dates: list[dt.date], names: list[int], seen: pl.DataFrame) -> np.ndarray:
    d64 = np.array(dates, dtype="datetime64[D]")
    col = {n: j for j, n in enumerate(names)}
    hit = np.zeros((len(dates), len(names)), dtype=np.float64)
    pos = {d: i for i, d in enumerate(dates)}
    s = seen.filter(pl.col("sec_id").is_in(names))
    ii = np.array([pos.get(d, -1) for d in s["date"].to_list()], dtype=np.int64)
    jj = np.array([col[n] for n in s["sec_id"].to_list()], dtype=np.int64)
    ok = ii >= 0
    hit[ii[ok], jj[ok]] = 1.0
    cum = np.vstack([np.zeros((1, len(names))), np.cumsum(hit, axis=0)])
    rows = np.arange(len(dates))
    lo, _ = _window_rows(d64, rows, OPTIONABLE_DAYS)
    mask = (cum[rows + 1] - cum[lo]) > 0
    if not seen.is_empty():
        last = np.datetime64(max(seen["date"].to_list()), "D")
        after = np.where(d64 > last)[0]
        if after.size and after[0] > 0:
            mask[after] = mask[after[0] - 1]
    return mask


def test_date_index_map_and_extract_chunk_handle_missing_dates_columns_and_empty_frames():
    dates = [D(2022, 1, 3) + dt.timedelta(days=i) for i in range(6)]
    d64 = np.array(dates, dtype="datetime64[D]")

    # Missing dates at start, middle, and end; plus an extra date not in target dates; plus missing column "3"
    hi_w = pl.DataFrame({
        "date": [D(2022, 1, 4), D(2022, 1, 6), D(2022, 1, 20)],
        "1": [10.0, None, 30.0],
        "2": [20.0, 22.0, 25.0],
    })
    dmap = _date_index_map(d64, hi_w)
    assert dmap.tolist() == [-1, 0, -1, 1, -1, -1]

    cols = ["1", "3", "2"]
    got = _extract_chunk(hi_w, cols, set(hi_w.columns), dmap, len(dates))
    want = _legacy_arr(hi_w, dates, cols)
    np.testing.assert_array_equal(got, want)

    # Empty wide frame -> all -1 map and all-NaN chunk without out-of-bounds searchsorted indexing
    empty_w = pl.DataFrame(schema={"date": pl.Date, "1": pl.Float64})
    empty_map = _date_index_map(d64, empty_w)
    assert empty_map.tolist() == [-1] * len(dates)
    empty_chunk = _extract_chunk(empty_w, cols, set(empty_w.columns), empty_map, len(dates))
    assert empty_chunk.shape == (len(dates), len(cols)) and np.isnan(empty_chunk).all()

    # Empty target dates or empty cols
    assert _date_index_map(np.empty(0, dtype="datetime64[D]"), hi_w).shape == (0,)
    assert _extract_chunk(hi_w, [], set(hi_w.columns), dmap, len(dates)).shape == (len(dates), 0)
    assert _extract_chunk(hi_w, cols, set(hi_w.columns), np.empty(0, dtype=np.int64), 0).shape == (0, len(cols))

    # All columns missing from frame
    all_missing = _extract_chunk(hi_w, ["99", "100"], set(hi_w.columns), dmap, len(dates))
    assert all_missing.shape == (len(dates), 2) and np.isnan(all_missing).all()


def test_extract_chunk_matches_legacy_right_join_across_random_frames():
    rng = np.random.default_rng(123)
    dates = [D(2021, 1, 4) + dt.timedelta(days=i) for i in range(40)]
    d64 = np.array(dates, dtype="datetime64[D]")
    all_cols = [str(i) for i in range(1, 25)]

    # Build ret (all dates), hi_w (subset of dates + extra dates + subset of cols), lo_w (disjoint dates)
    ret_data: dict[str, object] = {"date": dates}
    hi_dates = sorted(set([dates[i] for i in rng.choice(len(dates), 28, replace=False)] + [D(2020, 12, 1), D(2022, 6, 1)]))
    hi_data: dict[str, object] = {"date": hi_dates}
    lo_dates = [D(2020, 1, 1), D(2020, 1, 2)]
    lo_data: dict[str, object] = {"date": lo_dates}
    for i, c in enumerate(all_cols):
        vals = rng.normal(0, 0.02, len(dates))
        ret_data[c] = [None if rng.random() < 0.1 else float(v) for v in vals]
        if i % 4 != 0:
            hi_vals = rng.uniform(10.0, 20.0, len(hi_dates))
            hi_data[c] = [None if rng.random() < 0.15 else float(v) for v in hi_vals]
        lo_data[c] = [5.0, 6.0]

    ret = pl.DataFrame(ret_data)
    hi_w = pl.DataFrame(hi_data)
    lo_w = pl.DataFrame(lo_data)

    hi_map = _date_index_map(d64, hi_w)
    lo_map = _date_index_map(d64, lo_w)
    for start in range(0, len(all_cols), 7):
        cols = all_cols[start:start + 7]
        np.testing.assert_array_equal(
            _extract_chunk(ret, cols, set(ret.columns), None, len(dates)),
            _legacy_arr(ret, dates, cols),
        )
        np.testing.assert_array_equal(
            _extract_chunk(hi_w, cols, set(hi_w.columns), hi_map, len(dates)),
            _legacy_arr(hi_w, dates, cols),
        )
        np.testing.assert_array_equal(
            _extract_chunk(lo_w, cols, set(lo_w.columns), lo_map, len(dates)),
            _legacy_arr(lo_w, dates, cols),
        )


def test_optionable_edge_cases_and_equivalence_with_legacy():
    dates = [D(2022, 1, 1) + dt.timedelta(days=i) for i in range(90)]
    seen = pl.DataFrame({
        "sec_id": [30, 10, 20, 999, 10],
        "date": [D(2022, 1, 5), D(2022, 1, 10), D(2022, 2, 15), D(2022, 2, 20), D(2021, 12, 15)],
    })

    # Unsorted names + extra sec_ids/dates in seen + carry-forward after last seen date (2022-02-20, from sec_id 999)
    unsorted_names = [30, 10, 20, 40]
    got = optionable(dates, unsorted_names, seen)
    want = _legacy_optionable(dates, unsorted_names, seen)
    np.testing.assert_array_equal(got, want)

    # All dates strictly after last_seen (after[0] == 0): must NOT carry forward, stays all False
    late_dates = [D(2022, 3, 1) + dt.timedelta(days=i) for i in range(10)]
    got_late = optionable(late_dates, unsorted_names, seen)
    want_late = _legacy_optionable(late_dates, unsorted_names, seen)
    np.testing.assert_array_equal(got_late, want_late)
    assert not got_late.any()

    # Empty seen (both schema-ed and schema-less)
    empty_seen_typed = pl.DataFrame(schema={"sec_id": pl.Int64, "date": pl.Date})
    for empty_seen in (empty_seen_typed, pl.DataFrame()):
        m = optionable(dates, unsorted_names, empty_seen)
        assert m.shape == (len(dates), len(unsorted_names)) and m.dtype == bool and not m.any()

    # Empty names or empty dates
    assert optionable(dates, [], seen).shape == (len(dates), 0)
    assert optionable([], unsorted_names, seen).shape == (0, len(unsorted_names))
    assert _optionable_from_arrays(
        np.empty(0, dtype="datetime64[D]"), unsorted_names,
        np.array([10], dtype=np.int64), np.array(["2022-01-10"], dtype="datetime64[D]"),
        np.datetime64("2022-01-10", "D"),
    ).shape == (0, len(unsorted_names))


def test_build_features_option8_hv_aligns_missing_dates_and_masks_optionable(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    from alphalab.build import features_option8 as o8
    from alphalab.lake.client import LakeClient

    s3 = MagicMock()
    s3.put_object.side_effect = lambda *, Bucket, Key, Body: {"ETag": '"etag"'}
    s3.get_paginator.return_value.paginate.return_value = [{"Contents": []}]
    monkeypatch.setattr("alphalab.lake.client.boto3.Session", MagicMock(return_value=MagicMock(client=MagicMock(return_value=s3))))

    client = LakeClient(bucket="b", profile="p", endpoint="http://e", mirror_root=tmp_path)
    monkeypatch.setattr(client, "mirror", lambda prefix, **kw: client.local_path(prefix))
    monkeypatch.setattr(client, "put_files", lambda files: None)

    # Security 10 -> om_secid 100 (optionable), Security 20 -> unmapped (never optionable), Security 30 -> missing high/low
    id_map_path = client.local_path(o8.ID_MAP_KEY)
    id_map_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({
        "sec_id": [10, 30],
        "id_type": ["om_secid", "om_secid"],
        "id_value": ["100", "300"],
        "valid_from": [D(2000, 1, 1), D(2000, 1, 1)],
        "valid_to": [None, None],
    }, schema={"sec_id": pl.Int64, "id_type": pl.String, "id_value": pl.String,
               "valid_from": pl.Date, "valid_to": pl.Date}).write_parquet(id_map_path)

    dates_2020 = [D(2020, 12, 1) + dt.timedelta(days=i) for i in range(31)]
    dates_2021 = [D(2021, 1, 1) + dt.timedelta(days=i) for i in range(40)]
    all_dates = dates_2020 + dates_2021
    rng = np.random.default_rng(7)
    ret_all = rng.normal(0, 0.02, (len(all_dates), 3))

    for year, ds, sl in ((2020, dates_2020, slice(0, len(dates_2020))), (2021, dates_2021, slice(len(dates_2020), None))):
        ret_df = pl.DataFrame({"date": ds, "10": ret_all[sl, 0], "20": ret_all[sl, 1], "30": ret_all[sl, 2]})
        # high drops the first date of 2021 and omits security "30"; low omits security "30"
        hi_df = pl.DataFrame({"date": ds[1:] if year == 2021 else ds,
                              "10": [11.0] * (len(ds) - (1 if year == 2021 else 0)),
                              "20": [11.0] * (len(ds) - (1 if year == 2021 else 0))})
        lo_df = pl.DataFrame({"date": ds, "10": [10.0] * len(ds), "20": [10.0] * len(ds)})
        for field, df in (("returns", ret_df), ("high", hi_df), ("low", lo_df)):
            p = client.local_path(f"{o8.UPLOAD_PREFIX}{field}/year={year}.parquet")
            p.parent.mkdir(parents=True, exist_ok=True)
            df.write_parquet(p)

    # opvold: secid 100 seen on 2021-01-15 (last opvold date -> carried forward), secid 300 seen on 2020-12-01 (expired)
    opv_path = client.local_path(f"{o8.OM_PREFIX}opvold/part-0.parquet")
    opv_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({
        "secid": [100, 300],
        "date": [D(2021, 1, 15), D(2020, 12, 1)],
        "cp_flag": ["C", "C"],
        "volume": [10.0, 10.0],
        "open_interest": [100.0, 100.0],
    }).write_parquet(opv_path)

    want_fields = {"historical_volatility_10", "parkinson_volatility_10"}
    written = build_features_option8(client, range(2021, 2022), want_fields)
    assert set(written) == want_fields

    hv_out = pl.read_parquet(client.local_path(f"{o8.UPLOAD_PREFIX}historical_volatility_10/year=2021.parquet"))
    pk_out = pl.read_parquet(client.local_path(f"{o8.UPLOAD_PREFIX}parkinson_volatility_10/year=2021.parquet"))

    # Security 20 is never optionable -> all null; security 30 expired before 2021-01-01 -> all null
    assert hv_out["20"].null_count() == len(dates_2021)
    assert hv_out["30"].null_count() == len(dates_2021)
    assert pk_out["30"].null_count() == len(dates_2021)
    # Security 10 becomes optionable on 2021-01-15 (index 14) and carries forward through end of window
    assert hv_out["10"][:14].null_count() == 14
    assert hv_out["10"][14:].null_count() == 0
    assert pk_out["10"][14:].null_count() == 0


def test_optionable_ignores_null_seen_rows_and_preserves_carry_forward():
    dates = [D(2022, 1, 1) + dt.timedelta(days=i) for i in range(45)]
    clean_seen = pl.DataFrame({"sec_id": [10], "date": [D(2022, 1, 5)]})
    dirty_seen = pl.DataFrame({
        "sec_id": [10, None, 20],
        "date": [D(2022, 1, 5), D(2022, 1, 10), None],
    })
    got = optionable(dates, [10, 20], dirty_seen)
    want = optionable(dates, [10, 20], clean_seen)
    np.testing.assert_array_equal(got, want)
    # Security 10 must carry forward after last valid seen date (2022-01-05) instead of turning off via NaT
    assert got[4:, 0].all()


def test_date_index_map_rejects_unsorted_or_duplicate_and_extract_chunk_checks_height():
    dates = [D(2022, 1, 3), D(2022, 1, 4), D(2022, 1, 5)]
    d64 = np.array(dates, dtype="datetime64[D]")

    unsorted = pl.DataFrame({"date": [D(2022, 1, 5), D(2022, 1, 3)], "1": [1.0, 2.0]})
    with pytest.raises(ValueError, match="strictly ascending"):
        _date_index_map(d64, unsorted)

    duplicate = pl.DataFrame({"date": [D(2022, 1, 3), D(2022, 1, 3)], "1": [1.0, 2.0]})
    with pytest.raises(ValueError, match="strictly ascending"):
        _date_index_map(d64, duplicate)

    short = pl.DataFrame({"date": dates[:2], "1": [1.0, 2.0]})
    with pytest.raises(ValueError, match="frame height"):
        _extract_chunk(short, ["1"], set(short.columns), None, len(dates))



