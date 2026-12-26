"""simulate() on a 4-stock × 6-session synthetic store; expected numbers are computed by hand in the comments."""

from dataclasses import replace
from datetime import date
from math import isfinite

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings as hp_settings, strategies as st

from alphalab.dsl import AlphaParseError, compute
from alphalab.sim.engine import (
    CAP_TOL,
    DECAY_STAGES,
    MAX_TRUNCATION_ITER,
    NEUTRALIZATIONS,
    TRUNCATION_MODES,
    SimResult,
    _decay,
    _group_codes,
    _neutralize,
    _position_targets,
    _scale,
    _truncate,
    _weight_stats,
    simulate,
)
from alphalab.sim.metrics import metrics, yearly
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore
from tests.unit.sim.conftest import put_matrix, put_universe, write_calendar

D = [date(2021, 1, 4), date(2021, 1, 5), date(2021, 1, 6), date(2021, 1, 7), date(2021, 1, 8), date(2021, 1, 11)]
SECS = (1, 2, 3, 4)
B = 100.0
CONV = Conventions(booksize=B, excluded_windows=())
N = None
ALT = [[1, -1, N, N], [1, 1, N, N]] * 3  # sec2 alternates sign -> weights [50,-50] on even days, [50,50] on odd
ALT_RET = [[0.01, 0.02, 0.5, N]] * 3 + [[0.01, N, 0.5, N]] + [[0.01, 0.02, 0.5, N]] * 2  # sec2 return null on D[3]
RAMP = [[k + 1, 1, N, N] for k in range(6)]  # sec1 = 1..6, sec2 = 1


def S(**kw) -> SimSettings:
    base = dict(startDate="2021-01-04", endDate="2021-01-11", delay=0, truncation=1.0, neutralization="NONE")
    return SimSettings(**{**base, **kw})


@pytest.fixture
def make(tmp_path):
    def build(fields: dict, universe=None, dtypes=None) -> FeatureStore:
        write_calendar(tmp_path, D)
        fields = {"returns": [[0.0] * 4] * 6, **fields}
        for name, mat in fields.items():
            put_matrix(tmp_path, name, D, mat, SECS, (dtypes or {}).get(name, pl.Float64))
        for name, rows in {"top3000": [(d, s) for d in D for s in SECS], **(universe or {})}.items():
            put_universe(tmp_path, name, rows)
        return FeatureStore(tmp_path)

    return build


def W(res: SimResult, i: int) -> list[float]:
    return list(res.weights.row(i)[1:])


def approx(x, tol=1e-9):
    return pytest.approx(x, abs=tol)


def test_market_neutral_sums_zero(make):
    store = make({"sig": [[1, 2, 3, 4], [1, N, 3, 5], [4, 3, 2, 1]] + [[1, 2, 3, 4]] * 3})
    res = simulate("sig", S(neutralization="MARKET"), store, CONV)
    assert res.dates == D and res.weights.columns == ["date", "1", "2", "3", "4"]
    assert res.weights["date"].to_list() == D and res.settings.neutralization == "MARKET" and res.conventions == CONV
    assert W(res, 0) == approx([-37.5, -12.5, 12.5, 37.5])  # x - 2.5 = [-1.5,-.5,.5,1.5], Σ|.| = 4
    assert W(res, 1) == approx([-50, 0, 0, 50])  # mean of non-null (1,3,5) = 3 -> [-2, null, 0, 2]
    assert W(res, 2) == approx([37.5, 12.5, -12.5, -37.5])
    assert res.weights.drop("date").sum_horizontal().to_list() == approx([0.0] * 6)
    assert res.long_count.to_list()[:2] == [2, 1] and res.short_count.to_list()[:2] == [2, 1]


def test_scale_to_booksize(make):
    store = make({"sig": [[1, -3, 2, N], [N] * 4, [0, 0, 0, 0]] + [[1, 1, 1, 1]] * 3})
    res = simulate("sig", S(), store, Conventions(excluded_windows=()))  # default book $20M
    assert W(res, 0) == approx([20e6 / 6, -10e6, 20e6 / 3, 0.0], 1e-6)
    assert W(res, 1) == [0.0] * 4  # all null -> 0
    assert W(res, 2) == [0.0] * 4  # all zero -> 0
    assert W(res, 3) == approx([5e6] * 4, 1e-6)
    gross = res.weights.drop("date").select(pl.all().abs()).sum_horizontal().to_list()
    assert gross == approx([20e6, 0, 0, 20e6, 20e6, 20e6], 1e-6)


def test_truncation_caps_weights(make):
    store = make({"sig": [[1, 1, 1, 7]] * 6})  # scaled [10,10,10,70]
    res = simulate("sig", S(truncation=0.4), store, CONV)  # cap 40: clip+rescale converges to 3a + 40 = 100
    w = res.weights.drop("date").to_numpy()
    assert W(res, 0) == approx([20, 20, 20, 40], 1e-6)
    assert np.abs(w).max() <= 40 + 1e-9 and np.abs(w).sum(1) == approx([B] * 6)
    once = simulate("sig", S(truncation=0.4), store, replace(CONV, truncation_mode="clip_once"))
    assert W(once, 0) == approx([10, 10, 10, 40])  # clipped, not rescaled
    off = simulate("sig", S(truncation=0.0), store, CONV)
    assert W(off, 0) == approx([10, 10, 10, 70])  # truncation 0 = off


def test_clip_before_neutralize_preserves_nulls_and_final_book(make):
    store = make({"sig": [[1, 2, 7, N]] * 6, "sector": [[10, 10, 10, 10]] * 6})
    conv = replace(CONV, truncation_mode="clip_before_neutralize")
    for neutralization in ("MARKET", "SECTOR"):
        res = simulate("sig", S(neutralization=neutralization, truncation=0.3), store, conv)
        # Scale [1,2,7] to [10,20,70], clip to [10,20,30], subtract 20, then rescale to the book.
        assert W(res, 0) == approx([-50, 0, 50, 0])


def test_clip_before_neutralize_uses_decayed_signal(make):
    store = make({"sig": [[1, 2, 7, N], [7, 2, 1, N]] * 3})
    conv = replace(CONV, truncation_mode="clip_before_neutralize")
    res = simulate("sig", S(decay=2, neutralization="MARKET", truncation=0.3), store, conv)
    # Decay gives [5,2,3], scale and clip to [30,20,30], then neutralize and scale to the book.
    assert W(res, 1) == approx([25, -50, 25, 0])


PRE = replace(CONV, truncation_mode="clip_once_pre_neutralize")


def test_pre_neutralize_truncation_clips_once_then_rescales(make):
    store = make({"sig": [[1, 1, 1, 7]] * 5 + [[5, N, N, N]]})
    res = simulate("sig", S(truncation=0.4), store, PRE)
    # scaled [10,10,10,70] -> clipped at 40 -> [10,10,10,40], Σ 70 -> rescaled to the book: the cap is not kept
    assert W(res, 0) == approx([100 / 7, 100 / 7, 100 / 7, 400 / 7])
    assert W(res, 5) == approx([100, 0, 0, 0])  # a lone name takes the whole book (BRAIN)


def test_pre_neutralize_truncation_clips_before_market_neutralizing(make):
    store = make({"sig": [[1, 2, 3, 10]] * 5 + [[2, N, 1, 1]]})
    res = simulate("sig", S(truncation=0.4, neutralization="MARKET"), store, PRE)
    # scaled [6.25,12.5,18.75,62.5] -> clipped [6.25,12.5,18.75,40] -> minus mean 19.375 ->
    # [-13.125,-6.875,-0.625,20.625], Σ|.| 41.25 -> × 100/41.25
    assert W(res, 0) == approx([-1312.5 / 41.25, -687.5 / 41.25, -62.5 / 41.25, 50.0])
    assert W(res, 5) == approx([50, 0, -25, -25])  # a null stays unpositioned and out of the mean
    assert res.weights.drop("date").sum_horizontal().to_list() == approx([0.0] * 6)


def test_pre_neutralize_truncation_needs_decay_before_neutralize(make):
    store = make({"sig": RAMP})
    with pytest.raises(ValueError, match="decay_stage"):
        simulate("sig", S(decay=2), store, replace(PRE, decay_stage="after_neutralize"))


def test_vwap_execution_marks_todays_trades_to_close(make):
    # weights [50,50] on day 0, [25,75] from day 1 on; returns 0, so only the execution term moves the PnL
    store = make({"sig": [[1, 1, N, N]] + [[1, 3, N, N]] * 5, "close": [[10, 10, N, N]] * 6,
                  "vwap": [[N] * 4] + [[8, 12.5, N, N]] * 5})
    s = S()
    assert simulate("sig", s, store, replace(CONV, pnl_lag=1)).pnl["pnl"].to_list() == approx([0.0] * 6)
    res = simulate("sig", s, store, replace(CONV, pnl_lag=1, execution="vwap"))
    # day 1 trades -25 of sec1 at 8 and +25 of sec2 at 12.5, marked to close 10: -25*(10/8-1) + 25*(10/12.5-1)
    assert res.pnl["pnl"].to_list() == approx([0.0, -11.25, 0.0, 0.0, 0.0, 0.0])  # day 0: null vwap -> at close


def test_vwap_execution_adds_to_held_pnl(make):
    store = make({"sig": [[1, 1, N, N]] + [[1, 3, N, N]] * 5, "close": [[10, 10, N, N]] * 6,
                  "vwap": [[N] * 4] + [[8, 12.5, N, N]] * 5, "returns": [[0.1, 0.0, N, N]] * 6})
    res = simulate("sig", S(), store, replace(CONV, pnl_lag=1, execution="vwap"))
    # day 1: held [50,50] earns 50*0.1 = 5, plus the -11.25 execution term; day 2: held [25,75] earns 2.5
    assert res.pnl["pnl"].to_list()[:3] == approx([0.0, 5 - 11.25, 2.5])


def test_target_day_vwap_invalid_prices_keep_total_returns(make):
    close = [[10, 9, N, N]] * 6
    close[2] = [10, 0, N, N]
    close[3] = [10, -9, N, N]
    vwap = [[10, 10, N, N]] * 6
    vwap[1] = [10, np.inf, N, N]
    vwap[4] = [10, -10, N, N]
    returns = [[0.02, 0.01, N, N]] * 6
    store = make({"sig": ALT, "close": close, "vwap": vwap, "returns": returns})
    res = simulate("sig", S(), store, replace(CONV, execution="vwap"))
    # Invalid prices on D[1:5] leave only the previous day's holdings' total returns.
    assert res.pnl["pnl"].to_list() == approx([5.0, 0.5, 1.5, 0.5, 1.5, -9.5])


def test_target_day_vwap_extension_earns_held_return_only(make):
    store = make({"sig": ALT, "close": [[10, 9, N, N]] * 6, "vwap": [[10, 9, N, N]] * 6,
                  "_vwap_all": [[10, 10, N, N]] * 6, "returns": [[0.02, 0.01, N, N]] * 6})
    conv = replace(CONV, execution="vwap", vwap_source="all")
    s = S(startDate=D[1].isoformat(), endDate=D[2].isoformat())
    result = simulate("sig", s, store, conv)
    # Held returns on D[1:4] are $0.50, $1.50, $0.50. Sec2 trades +$100 and -$100 at VWAP 10 with close 9.
    assert result.pnl["pnl"].to_list() == approx([0.50 - 10, 1.50 + 10])
    assert result.pnl_extended["pnl"].to_list() == approx([0.50 - 10, 1.50 + 10, 0.50])
    assert result.traded.to_list() == approx([100, 100])


def test_vwap_execution_modes_cannot_both_be_enabled(make):
    store = make({"sig": ALT})
    with pytest.raises(ValueError, match="execution and execution_price cannot both be 'vwap'"):
        simulate("sig", S(), store, replace(CONV, execution="vwap", execution_price="vwap"))


def test_vwap_execution_needs_pnl_lag_1(make):
    store = make({"sig": RAMP})
    with pytest.raises(ValueError, match="execution"):
        simulate("sig", S(), store, replace(CONV, pnl_lag=0, execution="vwap"))


def test_unknown_field_raises_before_scalar_broadcast(make):
    store = make({"close": [[1, 2, 3, 4]] * 6})
    with pytest.raises(AlphaParseError, match="Unknown variable: operating_income"):
        simulate("rank(operating_income / close)", S(), store, CONV)
    with pytest.raises(AlphaParseError, match="Unknown variable: assets"):
        simulate("rank(assets)", S(), store, CONV)


def test_constant_expression_weights_every_member(make):
    store = make({"close": [[1, N, 3, 4]] * 6}, universe={"top3000": [(d, s) for d in D for s in (1, 2, 3)]})
    res = simulate("1", S(), store, CONV)
    assert res.weights.columns == ["date", "1", "2", "3"]  # window columns are the universe's
    assert W(res, 0) == approx([100 / 3] * 3)  # every member gets the constant, also sec 2 with no close


def test_truncation_unreachable_cap_stays_clipped(make):
    # 4 names < 1/0.1: cap 10 can never sum to 100 -> stop after 50 iterations, leave clipped (Σ|w| = 40 < book)
    store = make({"sig": [[1, 2, 3, 4]] * 6})
    res = simulate("sig", S(truncation=0.1), store, CONV)
    assert W(res, 0) == approx([10, 10, 10, 10])
    assert np.abs(res.weights.drop("date").to_numpy()).max() <= 10.0


def test_decay_weights_3_2_1(make):
    store = make({"sig": RAMP})
    res = simulate("sig", S(decay=3), store, CONV)
    # sec2 decays to 1; sec1 on day t = (3x_t + 2x_{t-1} + x_{t-2}) / 6, renormalised over the values available
    assert W(res, 0) == approx([50, 50, 0, 0])  # only today
    assert W(res, 1) == approx([100 * 1.6 / 2.6, 100 / 2.6, 0, 0])  # (3*2 + 2*1) / 5 = 1.6
    assert W(res, 2) == approx([70, 30, 0, 0])  # (9 + 4 + 1) / 6 = 14/6 -> 14/20
    assert W(res, 3) == approx([100 * 20 / 26, 100 * 6 / 26, 0, 0])  # (12 + 6 + 2) / 6 = 20/6
    assert W(res, 5) == approx([100 * 32 / 38, 100 * 6 / 38, 0, 0])  # (18 + 10 + 4) / 6 = 32/6


def test_decay_null_today_is_flat(make):
    store = make({"sig": [r if k != 4 else [5, N, N, N] for k, r in enumerate(RAMP)]})
    res = simulate("sig", S(decay=3), store, CONV)
    assert W(res, 4) == approx([100, 0, 0, 0])  # sec2 null today -> no carried position
    assert W(res, 5) == approx([100 * 32 / 38, 100 * 6 / 38, 0, 0])  # sec2 (3*1 + 1*1) / (3 + 1) = 1


def test_decay_stage_switch(make):
    store = make({"sig": RAMP})
    after_scale = simulate("sig", S(decay=2), store, replace(CONV, decay_stage="after_scale"))
    # scaled day1 = [200/3, 100/3], day2 = [75, 25]; (2*day2 + day1) / 3 = [650/9, 250/9]
    assert W(after_scale, 2) == approx([650 / 9, 250 / 9, 0, 0])
    before = simulate("sig", S(decay=2), store, CONV)
    assert W(before, 2) == approx([100 * 8 / 11, 100 * 3 / 11, 0, 0])  # (2*3 + 2) / 3 = 8/3 vs 1


def test_decay_after_neutralize(make):
    store = make({"sig": [[2, 0, N, N]] + [[2, 0, 4, N]] * 5})
    s = S(decay=2, neutralization="MARKET")
    before = simulate("sig", s, store, CONV)
    assert W(before, 1) == approx([0, -50, 50, 0])  # decayed raw [2, 0, 4] -> demeaned [0, -2, 2]
    after = simulate("sig", s, store, replace(CONV, decay_stage="after_neutralize"))
    # neutralised day0 [1, -1, null], day1 [0, -2, 2] -> decayed [1/3, -5/3, 2], Σ|.| = 4
    assert W(after, 1) == approx([25 / 3, -125 / 3, 50, 0])


def test_delay_shift(make):
    store = make({"sig": RAMP, "returns": [[0.01 * (k + 1), 0, 0, 0] for k in range(6)]})
    d1 = simulate("sig", S(delay=1), store, replace(CONV, pnl_lag=0))
    assert W(d1, 0) == [0.0] * 4  # no data before the first session
    assert W(d1, 1) == approx([50, 50, 0, 0])  # uses day0's [1, 1]
    assert W(d1, 2) == approx([200 / 3, 100 / 3, 0, 0])  # uses day1's [2, 1]
    assert W(d1, 5) == approx([500 / 6, 100 / 6, 0, 0])
    assert d1.pnl["pnl"][2] == approx(2.0)  # returns are not shifted: 200/3 * 0.03
    d0 = simulate("sig", S(delay=0), store, CONV)
    assert W(d0, 1) == approx([200 / 3, 100 / 3, 0, 0])


def test_pnl_lag(make):
    store = make({"sig": ALT, "returns": ALT_RET})
    lag0 = simulate("sig", S(), store, replace(CONV, pnl_lag=0))
    assert lag0.pnl.columns == ["date", "pnl"] and lag0.pnl["date"].to_list() == D
    assert lag0.pnl["pnl"].to_list() == approx([-0.5, 1.5, -0.5, 0.5, -0.5, 1.5])  # w_t · r_t, null r = 0
    lag1 = simulate("sig", S(), store, CONV)
    assert lag1.pnl["pnl"].to_list() == approx([0.0, -0.5, 1.5, 0.5, 1.5, -0.5])  # w_{t-1} · r_t
    assert lag1.traded.to_list() == approx([100.0] * 6)  # turnover is on target dates
    assert lag0.traded.to_list() == approx([100.0] * 6)


def test_target_day_vwap_turnover_counts_initial_held_book_after_warmup(make):
    store = make({"sig": [[1, 1, 1, 1]] * 6, "close": [[10] * 4] * 6, "vwap": [[10] * 4] * 6})
    conv = replace(CONV, execution="vwap")
    whole = simulate("sig", S(), store, conv)
    assert whole.traded.to_list() == approx([0, 100, 0, 0, 0, 0])
    res = simulate("sig", S(startDate="2021-01-06"), store, conv)
    assert res.dates == D[2:]
    assert res.traded.to_list() == approx([100, 0, 0, 0])


def test_turnover_charges_initial_build_after_warmup(make):
    store = make({"sig": [[1, -1, N, N]] * 6, "returns": ALT_RET})
    whole = simulate("sig", S(delay=1), store, CONV)
    subset = simulate("sig", S(delay=1, startDate=D[2].isoformat()), store, CONV)
    assert subset.weights.equals(whole.weights.tail(4))
    assert subset.pnl.equals(whole.pnl.tail(4))
    assert subset.traded.to_list() == approx([B, 0, 0, 0])


def test_excluded_window_dropped(make):
    store = make({"sig": ALT, "returns": ALT_RET})
    res = simulate("sig", S(), store, replace(CONV, excluded_windows=(("2021-01-06", "2021-01-07"),)))
    keep = [D[0], D[1], D[4], D[5]]
    assert res.dates == keep and res.weights["date"].to_list() == keep and res.pnl["date"].to_list() == keep
    assert res.pnl["pnl"].to_list() == approx([0.0, -0.5, 1.5, -0.5])  # 01-08 is one day's PnL, not accumulated
    assert res.traded.len() == res.long_count.len() == res.short_count.len() == 4
    assert res.long_count.to_list() == [1, 2, 1, 2] and res.short_count.to_list() == [1, 0, 1, 0]


def test_pnl_extended_adds_next_session(make):
    store = make({"sig": ALT, "returns": ALT_RET})
    full = simulate("sig", S(), store, CONV)  # endDate 01-11 is the calendar's last session: nothing to add
    assert full.pnl_extended.equals(full.pnl)
    res = simulate("sig", S(endDate="2021-01-08"), store, CONV)
    assert res.dates == D[:5] and res.pnl["date"].to_list() == D[:5]
    assert res.pnl_extended["date"].to_list() == D and res.pnl_extended.head(5).equals(res.pnl)
    assert res.pnl_extended["pnl"][5] == approx(-0.5)  # w(01-08) = [50, -50] earns r(01-11) = [.01, .02]
    assert res.weights.equals(full.weights.head(5)) and res.traded.equals(full.traded.head(5))
    assert res.long_count.equals(full.long_count.head(5)) and res.short_count.equals(full.short_count.head(5))
    no_next = replace(CONV, excluded_windows=(("2021-01-11", "2021-01-11"),))
    skip = simulate("sig", S(endDate="2021-01-08"), store, no_next)
    assert skip.pnl_extended.equals(skip.pnl)  # the next session is excluded: nothing to add


def test_pnl_extended_lag0_uses_next_session_weights(make):
    store = make({"sig": ALT, "returns": ALT_RET})
    lag0 = replace(CONV, pnl_lag=0)
    res = simulate("sig", S(endDate="2021-01-08"), store, lag0)
    assert res.pnl_extended["pnl"][5] == approx(1.5)  # w(01-11) = [50, 50] earns r(01-11) = [.01, .02]
    assert res.pnl_extended["pnl"][5] == approx(simulate("sig", S(), store, lag0).pnl["pnl"][5])


def test_split_on_next_session_leaves_window_unchanged(make):
    # sec1 2-for-1 split on 01-11 (after endDate). Back-adjustment is anchored at the store's last calendar session
    # (01-11), not at the window end, so the in-window rows are the same whether the window ends on 01-08 or 01-11
    close, adj = [[100, 100, N, N]] * 5 + [[50, 100, N, N]], [[2, 1, N, N]] * 5 + [[1, 1, N, N]]
    store = make({"close": close, "adjfactor": adj})
    res = simulate("close", S(endDate="2021-01-08"), store, CONV)
    assert all(W(res, i) == approx([100 / 3, 200 / 3, 0, 0]) for i in range(5))  # sec1 adjusted close 50, sec2 100
    assert res.weights.equals(simulate("close", S(), store, CONV).weights.head(5))
    assert res.pnl_extended.height == 6

    bounded = simulate("close", S(endDate="2021-01-08"), store, CONV, read_until=D[4])
    assert all(W(bounded, i) == approx([50, 50, 0, 0]) for i in range(5))
    assert bounded.pnl_extended.equals(bounded.pnl)
    with pytest.raises(ValueError, match="after read_until"):
        simulate("close", S(), store, CONV, read_until=D[4])


def test_next_session_joiner_stays_out_of_window(make):
    # sec4 joins TOP3000 only on 01-11, the session after endDate: it must not enter the unpasteurized rank
    uni = [(d, s) for d in D[:5] for s in (1, 2, 3)] + [(D[5], s) for s in SECS]
    store = make({"sig": [[1, 2, 3, 0]] * 6}, universe={"top3000": uni})
    res = simulate("rank(sig)", S(endDate="2021-01-08", pasteurization="OFF"), store, CONV)
    assert res.weights.columns == ["date", "1", "2", "3"] and res.pnl_extended.height == res.pnl.height + 1
    assert W(res, 0) == approx([0, 100 / 3, 200 / 3])  # rank over (1, 2, 3); with sec4's 0: [1/3, 2/3, 1] -> 50 max


def test_trim_uses_warmup_history(make):
    store = make({"sig": ALT, "returns": ALT_RET})
    s = S(startDate="2021-01-05", endDate="2021-01-08")
    res = simulate("sig", s, store, CONV)
    assert res.dates == D[1:5]
    assert res.pnl["pnl"].to_list() == approx([-0.5, 1.5, 0.5, 1.5])  # day 01-05 earns on 01-04's weights
    delta = simulate("ts_delta(sig, 1)", s, store, CONV)
    assert W(delta, 0) == approx([0, 100, 0, 0])  # delta on 01-05 needs 01-04 from the warm-up


def test_pasteurize_masks_non_members(make):
    uni = {"top3000": [(d, s) for d in D for s in (1, 2, 3)] + [(d, 4) for d in D[3:]]}
    store = make({"sig": [[1, 2, 3, 4]] * 6}, universe=uni)
    on = simulate("sig", S(neutralization="MARKET"), store, CONV)
    assert W(on, 0) == approx([-50, 0, 50, 0])  # sec4 not a member -> null -> mean of (1,2,3)
    assert W(on, 3) == approx([-37.5, -12.5, 12.5, 37.5])
    off = simulate("sig", S(neutralization="MARKET", pasteurization="OFF"), store, CONV)
    assert W(off, 0) == approx([-50, 0, 50, 0])  # the universe mask on positions applies whatever pasteurization says


def test_pasteurize_inputs_rank_sees_members_only(make):
    uni = {"top3000": [(d, s) for d in D for s in (1, 3, 4)] + [(D[5], 2)]}  # sec2 joins on the last day
    store = make({"sig": [[1, 2, 3, 4]] * 6}, universe=uni)
    on = simulate("rank(sig)", S(), store, CONV)
    assert CONV.pasteurize_inputs is True
    assert W(on, 0) == approx([0, 0, 100 / 3, 200 / 3])  # rank over (1, 3, 4) = [0, .5, 1]
    off = simulate("rank(sig)", S(), store, replace(CONV, pasteurize_inputs=False))
    assert W(off, 0) == approx([0, 0, 40, 60])  # rank over all four = [0, 1/3, 2/3, 1], sec2 masked after
    unpasteurized = simulate("rank(sig)", S(pasteurization="OFF"), store, CONV)
    assert W(unpasteurized, 0) == approx([0, 0, 40, 60])  # OFF: inputs unmasked, positions still members only


def test_pasteurize_inputs_never_masks_group_fields(make):
    uni = {"top3000": [(d, s) for d in D for s in (1, 2, 3)] + [(d, 4) for d in D[1:]]}  # sec4 joins on day 1
    store = make({"sig": [[1, 1, 1, 1]] * 6, "sector": [[10, 10, 20, 20]] * 6}, universe=uni,
                 dtypes={"sector": pl.Int64})
    # day 1 reads day 0's inputs: sec4's sig was masked (non-member), its sector was not
    assert W(simulate("ts_delay(sig, 1)", S(), store, CONV), 1) == approx([100 / 3] * 3 + [0])
    off = replace(CONV, pasteurize_inputs=False)
    assert W(simulate("ts_delay(sig, 1)", S(), store, off), 1) == approx([25] * 4)
    assert W(simulate("ts_delay(sector, 1)", S(), store, CONV), 1) == approx([50 / 3, 50 / 3, 100 / 3, 100 / 3])


OPS = replace(CONV, pasteurize_scope="operators")


def test_pasteurize_operators_ts_ops_read_unmasked_history(make):
    uni = {"top3000": [(d, s) for d in D for s in (1, 2, 3)] + [(d, 4) for d in D[1:]]}  # sec4 joins on day 1
    store = make({"sig": [[1, 1, 1, 1]] * 6}, universe=uni)
    # BRAIN (calibration batch 4, D02): a time-series operator reads the history from before the stock joined
    assert W(simulate("ts_delay(sig, 1)", S(), store, OPS), 1) == approx([25] * 4)
    assert W(simulate("ts_delay(sig, 1)", S(), store, CONV), 1) == approx([100 / 3] * 3 + [0])


def test_pasteurize_operators_rank_masks_each_row_to_its_members(make):
    uni = {"top3000": [(d, s) for d in D for s in (1, 3, 4)] + [(D[5], 2)]}  # sec2 joins on the last day
    store = make({"sig": [[1, 2, 3, 4]] * 6}, universe=uni)
    for expr in ("rank(sig)", "ops.rank(x=sig)"):
        assert W(simulate(expr, S(), store, OPS), 0) == approx([0, 0, 100 / 3, 200 / 3])  # rank over (1, 3, 4)
    d02 = "if_else(abs(ts_delay(rank(sig), 1) - rank(ts_delay(sig, 1))) > 0.0000001, 1, 0)"
    # last day: yesterday's rank was among (1, 3, 4); today's rank of yesterday's values is among (1, 2, 3, 4)
    assert W(simulate(d02, S(), store, OPS), 5) == approx([0, 0, 100, 0])  # sec3: 0.5 vs 2/3
    assert W(simulate(d02, S(), store, CONV), 5) == approx([0, 0, 0, 0])  # masked inputs: one set both times


def test_pasteurize_operators_group_ops_mask_each_row(make):
    uni = {"top3000": [(d, s) for d in D for s in (1, 3, 4)] + [(D[5], 2)]}
    store = make({"sig": [[1, 2, 3, 4]] * 6, "sector": [[10, 10, 10, 10]] * 6}, universe=uni,
                 dtypes={"sector": pl.Int64})
    for conv in (CONV, OPS):  # group_rank within the sector over the members (1, 3, 4) only
        assert W(simulate("group_rank(sig, sector)", S(), store, conv), 0) == approx([0, 0, 100 / 3, 200 / 3])


def test_pasteurize_scope_validated(make):
    store = make({"sig": [[1, 2, 3, 4]] * 6})
    with pytest.raises(ValueError, match="pasteurize_scope"):
        simulate("sig", S(), store, replace(CONV, pasteurize_scope="everything"))


def test_universe_override_applies_without_pasteurization(make):
    store = make({"sig": [[1, 2, 3, 4]] * 6}, universe={"top1000": [(d, s) for d in D for s in (1, 2)]})
    s_off = S(neutralization="MARKET", pasteurization="OFF")
    sub = simulate("sig", s_off, store, CONV, universe_override="TOP1000")
    assert all(W(sub, i) == approx([-50, 50, 0, 0]) for i in range(6))  # positions only in TOP1000 members
    full = simulate("sig", s_off, store, CONV)
    assert W(full, 0) == approx([-37.5, -12.5, 12.5, 37.5])


def test_non_member_never_weighted_without_pasteurization(make):
    uni = {"top3000": [(d, s) for d in D for s in (1, 2, 3)] + [(d, 4) for d in D[3:]]}  # sec4 joins on day 3
    store = make({"sig": [[1, 2, 3, 4]] * 6}, universe=uni)
    for expr in ("sig", "rank(sig)", "ts_mean(sig, 3)"):
        res = simulate(expr, S(pasteurization="OFF"), store, CONV)
        assert res.weights["4"].to_list()[:3] == [0.0] * 3, expr
        assert all(x > 0 for x in res.weights["4"].to_list()[3:]), expr


def test_rank_ties_flat_book_under_market(make):
    store = make({"sig": [[7, 7, 7, 7]] * 3 + [[1, 2, 2, 3]] * 3})
    res = simulate("rank(sig)", S(neutralization="MARKET"), store, CONV)
    assert all(W(res, i) == [0.0] * 4 for i in range(3))  # rank(constant) = 0.5 everywhere -> no book
    assert W(res, 3) == approx([-50, 0, 0, 50])  # ranks [0, .5, .5, 1]: the tied pair sits at the mean


@pytest.mark.parametrize("delay", [0, 1])
def test_rank_positions_match_pairwise_oracle_across_pasteurization_modes(make, delay):
    signal = [[1, 1, 2, 3], [4, N, -np.inf, 4], [0, 2, 2, np.inf],
              [2, 0, 2, N], [N, 1, N, -np.inf], [0, 0, 0, 0]]
    members = [{1, 2, 4}, {2, 3, 4}, {1, 3}, {2, 4}, {1, 2, 3, 4}, {1, 2, 3}]
    store = make({"sig": signal}, universe={"top1000": [(d, s) for d, row in zip(D, members) for s in row]})
    for pasteurization in ("ON", "OFF"):
        for pasteurize_inputs in (True, False):
            settings = S(delay=delay, pasteurization=pasteurization)
            mask_inputs = pasteurization == "ON" and pasteurize_inputs
            conv = replace(CONV, pasteurize_inputs=pasteurize_inputs)
            result = simulate("rank(sig)", settings, store, conv, universe_override="TOP1000")
            for i, current in enumerate(members):
                src = signal[i - delay] if i >= delay else [N] * len(SECS)
                pool = {s: v for s, v in zip(SECS, src, strict=True)
                        if v is not None and isfinite(v) and (not mask_inputs or s in current)}
                ranks = []
                for sec in SECS:
                    rank = 0.0
                    if sec in current and sec in pool:
                        v = pool[sec]
                        # The common rank denominator cancels when position weights scale to gross exposure.
                        rank = sum((p < v) + 0.5 * (p == v) for s, p in pool.items() if s != sec)
                    ranks.append(rank)
                gross = sum(ranks)
                expected = [B * rank / gross for rank in ranks] if gross else [0.0] * len(SECS)
                assert W(result, i) == approx(expected), (i, delay, pasteurization, pasteurize_inputs)


def test_universe_override(make):
    store = make({"sig": [[1, 2, 3, 4]] * 6}, universe={"top1000": [(d, s) for d in D for s in (1, 2)]})
    res = simulate("sig", S(neutralization="MARKET"), store, CONV, universe_override="TOP1000")
    assert res.weights.columns == ["date", "1", "2", "3", "4"]
    assert all(W(res, i) == approx([-50, 50, 0, 0]) for i in range(6))
    full = simulate("sig", S(neutralization="MARKET"), store, CONV)
    assert W(full, 0) == approx([-37.5, -12.5, 12.5, 37.5])
    assert simulate("sig", S(neutralization="MARKET"), store, CONV,
                    universe_override="TOP1000").weights.equals(res.weights)


def test_nan_day_zero_weight(make):
    store = make({"close": [[1, 1, 1, 1]] * 2 + [[N, 1, 1, 1]] + [[1, 1, 1, 1]] * 3})  # sec1 halted on day 2
    res = simulate("close", S(), store, CONV)
    assert W(res, 1) == approx([25] * 4)
    assert W(res, 2) == approx([0, 100 / 3, 100 / 3, 100 / 3])
    assert W(res, 3) == approx([25] * 4)
    assert res.traded.to_list() == approx([100, 0, 50, 50, 0, 0])  # entry, exit, re-entry


def test_inf_treated_as_nan(make):
    store = make({"a": [[1, -1, 1, 1]] * 6, "b": [[1, 1, 1, 1], [0, 0, 1, 2]] + [[1, 1, 1, 1]] * 4})
    res = simulate("a / b", S(neutralization="MARKET"), store, CONV)
    # day1: a/b = [inf, -inf, 1, 0.5] -> [null, null, 1, 0.5] -> mean 0.75 -> [0, 0, .25, -.25]
    assert W(res, 1) == approx([0, 0, 50, -50])
    assert W(res, 0) == approx([50 / 3, -50, 50 / 3, 50 / 3])  # [1,-1,1,1] - 0.5, Σ|.| = 3
    assert np.isfinite(res.weights.drop("date").to_numpy()).all()


@pytest.mark.parametrize("op", ["rank({})", "zscore({})", "scale({})", "group_neutralize({}, sector)"])
def test_zero_denominator_is_missing_only_for_that_stock(make, op):
    # sec3's denominator is 0 on every day: a / b = +inf there. The operator must treat it as missing, exactly as a
    # null b: sec3 gets no position and the other stocks' statistics ignore it
    store = make({"a": [[1, 2, 3, 4]] * 6, "b": [[1, 1, 0, 1]] * 6, "b_null": [[1, 1, N, 1]] * 6,
                  "sector": [[10, 10, 10, 20]] * 6}, dtypes={"sector": pl.Int64})
    inf = simulate(op.format("a / b"), S(), store, CONV)
    null = simulate(op.format("a / b_null"), S(), store, CONV)
    assert inf.weights.equals(null.weights)
    assert inf.weights["3"].to_list() == [0.0] * 6
    assert all(np.abs(np.array(W(inf, i))).sum() == approx(B) for i in range(6))
    if op.startswith("rank"):
        assert W(inf, 0) == approx([0, 100 / 3, 0, 200 / 3])  # rank over (1, 2, 4) = [0, .5, 1]
    if op.startswith("group"):
        assert W(inf, 0) == approx([-50, 50, 0, 0])  # sector 10 mean over (1, 2) = 1.5; sec4 alone -> 0


@pytest.mark.parametrize("lag", [0, 1])
def test_inf_returns_earn_nothing(make, lag):
    # a non-finite return earns 0 (like a null one), not +-1.8e308; also on the extended session (lag 0: 2nd pass)
    ret = [[0.01, 0.02, N, N]] * 6
    bad = [r if k not in (2, 5) else [np.inf, 0.02, N, N] for k, r in enumerate(ret)]
    bad[4] = [-np.inf, 0.02, N, N]
    zero = [r if k not in (2, 4, 5) else [0.0, 0.02, N, N] for k, r in enumerate(ret)]
    conv = replace(CONV, pnl_lag=lag)
    s = S(endDate="2021-01-08")
    got = simulate("sig", s, make({"sig": ALT, "returns": bad}), conv)
    want = simulate("sig", s, make({"sig": ALT, "returns": zero}), conv)
    assert np.isfinite(got.pnl_extended["pnl"].to_numpy()).all()
    assert got.pnl_extended["pnl"].to_list() == approx(want.pnl_extended["pnl"].to_list())


@pytest.mark.parametrize("lag", [0, 1, 3, 7])
def test_lagged_pnl_and_turnover_match_scalar_oracles_with_missing_returns(make, lag):
    # Sec 4 joins TOP3000 on the preview day, so lag zero has to realign the preview returns.
    signal = [[1, -1, 0, 2], [1, 1, 0, 2], [2, -1, 0, 2],
              [-1, -1, 0, 2], [1, 0, 0, 2], [0, 1, 0, 1]]
    ret = [[0.02, 0.01, 1.0, -0.01], [np.inf, 0.01, 1.0, 1.0], [0.02, -np.inf, 1.0, 1.0],
           [0.02, 0.01, 1.0, 1.0], [0.01, np.nan, 1.0, 1.0], [0.02, None, 1.0, 0.09]]
    members = [(d, s) for d in D for s in SECS if s != 4 or d == D[-1]]
    store = make({"sig": signal, "returns": ret}, universe={"top3000": members})
    settings = S(startDate=D[1].isoformat(), endDate=D[4].isoformat())
    conv = replace(CONV, pnl_lag=lag, excluded_windows=((D[3].isoformat(), D[3].isoformat()),))
    result = simulate("sig", settings, store, conv)

    targets = []
    for i, row in enumerate(signal):
        member_scores = row if i == len(D) - 1 else [*row[:-1], 0]
        gross = sum(map(abs, member_scores))
        targets.append([B * value / gross for value in member_scores])
    pnl = []
    for i, row in enumerate(ret):
        held = targets[i - lag] if i >= lag else [0.0] * len(SECS)
        pnl.append(sum(w * r for w, r in zip(held, row, strict=True) if r is not None and isfinite(r)))

    assert result.dates == [D[1], D[2], D[4]]
    assert result.pnl_extended["date"].to_list() == [*result.dates, D[5]]
    assert result.pnl["pnl"].to_list() == approx([pnl[i] for i in (1, 2, 4)])
    assert result.pnl_extended["pnl"].to_list() == approx([pnl[i] for i in (1, 2, 4, 5)])
    # Warm-up targets may earn returns, but trading starts from zero on D[1]. Excluded D[3] still precedes D[4].
    expected_traded = [sum(abs(x - y) for x, y in zip(targets[i], previous, strict=True))
                       for i, previous in ((1, [0.0] * len(SECS)), (2, targets[1]), (4, targets[3]))]
    assert result.traded.to_list() == approx(expected_traded)
    in_window = simulate("sig", settings, store, conv, include_next_session=False)
    assert metrics(result, extended=False) == metrics(in_window)
    assert yearly(result).equals(yearly(in_window))


def test_delisted_position_goes_flat(make):
    sig = [[1, 1, 1, 1]] * 3 + [[1, 1, 1, N]] * 3  # sec4's last data on day 2; still a universe member after
    ret = [[0.01] * 4, [0.01] * 4, [0.01, 0.01, 0.01, -0.5]] + [[0.01, 0.01, 0.01, N]] * 3
    res = simulate("sig", S(), make({"sig": sig, "returns": ret}), CONV)
    assert res.weights["4"].to_list() == approx([25, 25, 25, 0, 0, 0])
    assert res.weights.null_count().sum_horizontal().item() == 0
    assert W(res, 3) == approx([100 / 3] * 3 + [0])
    # delisting return -0.5 earned on day 2 by day-1 weights; day 3 earns w_2 · r_3 with sec4's null return = 0
    assert res.pnl["pnl"].to_list() == approx([0.0, 1.0, 0.75 - 12.5, 0.75, 1.0, 1.0])
    assert res.traded[3] == approx(50.0)


def test_group_neutralize_by_sector(make):
    sector = [[10, 10, 20, 20], [10, 10, 20, N]] + [[10, 10, 20, 20]] * 4
    industry = [[101010, 201010, 101010, 201010]] * 6
    store = make({"sig": [[1, 3, 10, 20]] * 6, "sector": sector, "industry": industry},
                 dtypes={"sector": pl.Int64, "industry": pl.Int64})
    res = simulate("sig", S(neutralization="SECTOR"), store, CONV)
    assert W(res, 0) == approx([-25 / 3, 25 / 3, -125 / 3, 125 / 3])  # means 2, 15 -> [-1, 1, -5, 5]
    assert W(res, 1) == approx([-50, 50, 0, 0])  # sec4 has no sector -> 0; sec3 alone in its group -> 0
    ind = simulate("sig", S(neutralization="INDUSTRY"), store, CONV)
    assert W(ind, 0) == approx([-450 / 26, -850 / 26, 450 / 26, 850 / 26])  # means 5.5, 11.5


def test_vwap_source_all(make):
    store = make({"vwap": [[1, 2, 3, 4]] * 6, "_vwap_all": [[4, 3, 2, 1]] * 6})
    assert W(simulate("vwap", S(), store, CONV), 0) == approx([10, 20, 30, 40])
    assert W(simulate("vwap", S(), store, replace(CONV, vwap_source="all")), 0) == approx([40, 30, 20, 10])


@pytest.mark.parametrize(("expr", "value", "weights"), [
    ("x = -2; x / 2", -1.0, [-50, 0, -50, 0]),
    ("true", 1.0, [50, 0, 50, 0]),
    ("false", 0.0, [0, 0, 0, 0]),
])
def test_scalar_result_uses_member_mask_and_preview(make, expr, value, weights):
    store = make({}, universe={"top3000": [(d, s) for d in D for s in (1, 3)] + [(D[5], 2), (D[5], 4)]})
    preview = []
    actual = simulate(expr, S(delay=1, pasteurization="OFF"), store, CONV,
                      inspect_output=lambda name, frame, member: preview.append((name, frame)))
    ordinary = simulate(expr, S(delay=1, pasteurization="OFF"), store, CONV)
    assert ordinary.weights.equals(actual.weights)
    assert W(actual, 0) == approx(weights)
    assert len(preview) == 1 and preview[0][0] == "Expression output"
    assert preview[0][1].row(0)[1:] == (value, None, value, None)
    with pytest.raises(AlphaParseError, match="did not return Alpha/DataFrame"):
        compute(str(value))


@pytest.mark.parametrize(("lag", "expected"), [(0, [10, -9, -23, 1, 13, -9]), (1, [0, 10, 27, 3, -9, 13])])
def test_vwap_execution_uses_incoming_total_return_and_same_session_fills(make, lag, expected):
    close = [[110, 90, N, N]] * 6
    close[2] = [110, N, N, N]  # return-only delisting observation
    vwap = [[100, 100, N, N]] * 6
    vwap[3] = [100, 0, N, N]  # genuine missing execution price with a valid close
    returns = [[0.04, 0.02, N, N]] * 6
    returns[2] = [0.04, -0.5, N, N]
    store = make({"sig": ALT, "close": close, "vwap": vwap, "returns": returns})
    conv = replace(CONV, pnl_lag=lag, execution_price="vwap")
    full = simulate("sig", S(), store, conv)
    # Reversing sec2 trades $100 at a -10% fill-to-close return on valid-price sessions.
    # On D[2] the incoming sec2 holding is +$50 at lag 0 and -$50 at lag 1, earning its -50% total return.
    assert full.pnl["pnl"].to_list() == approx(expected)
    for end_idx in (1, 2, 3):
        settings = S(endDate=D[end_idx].isoformat())
        short = simulate("sig", settings, store, conv)
        no_extra = simulate("sig", settings, store, conv, include_next_session=False)
        assert short.pnl.equals(no_extra.pnl)
        assert short.pnl["pnl"].to_list() == approx(expected[: end_idx + 1])
        assert short.pnl_extended["pnl"].to_list() == approx(expected[: end_idx + 2])


def test_vwap_execution_selects_configured_feed(make):
    store = make({"sig": ALT, "close": [[110, 90, N, N]] * 6, "vwap": [[100, 100, N, N]] * 6,
                  "_vwap_all": [[110, 100, N, N]] * 6})
    conv = replace(CONV, pnl_lag=0, execution_price="vwap", vwap_source="all")
    assert simulate("sig", S(), store, conv).pnl["pnl"][0] == approx(5.0)
    assert simulate("sig", S(), store, replace(conv, vwap_source="rth")).pnl["pnl"][0] == approx(10.0)


def test_vwap_execution_rejects_nonpositive_feed(make):
    conv = replace(CONV, execution_price="vwap")
    store = make({"sig": ALT, "close": [[110, 90, N, N]] * 6, "vwap": [[0.0] * 4] * 6})
    with pytest.raises(ValueError, match="requires positive finite 'vwap' data"):
        simulate("sig", S(), store, conv)


def test_price_adjustment_switch(make):
    # sec1 2-for-1 split on day 2: raw close 100 -> 50, adjfactor 2 -> 1; sec2 +1 on day 2
    close = [[100, 10, N, N]] * 2 + [[50, 11, N, N]] * 4
    adj = [[2, 1, N, N]] * 2 + [[1, 1, N, N]] * 4
    store = make({"close": close, "adjfactor": adj})
    raw = simulate("ts_delta(close, 1)", S(), store, replace(CONV, price_adjustment="raw"))
    assert W(raw, 2) == approx([-100 * 50 / 51, 100 / 51, 0, 0])
    back = simulate("ts_delta(close, 1)", S(), store, CONV)
    assert W(back, 2) == approx([0, 100, 0, 0])  # back-adjusted close is flat across the split


def test_store_frames_not_mutated(make):
    store = make({"close": [[1, N, 3, 4]] * 6, "sector": [[1, 1, 2, 2]] * 6}, dtypes={"sector": pl.Int64},
                 universe={"top3000": [(d, s) for d in D for s in (1, 2, 3)] + [(D[5], 4)]})
    lo, hi = D[0], D[5]
    frames = [store.load("close", lo, hi, adjust="backadjusted"), store.load("returns", lo, hi),
              store.load("sector", lo, hi), store.universe("TOP3000", lo, hi)]
    before = [f.clone() for f in frames]
    first = simulate("close", S(neutralization="SECTOR"), store, CONV)  # delay 0: the DSL returns the cached frame
    again = simulate("close", S(neutralization="SECTOR"), store, CONV)
    assert all(f.equals(b) for f, b in zip(frames, before, strict=True))
    assert first.weights.equals(again.weights) and first.pnl.equals(again.pnl)


def test_invalid_settings_raise(make):
    store = make({"sig": [[1, 2, 3, 4]] * 6})
    with pytest.raises(ValueError, match="neutralization"):
        simulate("sig", S(neutralization="COUNTRY"), store, CONV)
    with pytest.raises(ValueError, match="decay_stage"):
        simulate("sig", S(), store, replace(CONV, decay_stage="later"))
    with pytest.raises(ValueError, match="truncation_mode"):
        simulate("sig", S(), store, replace(CONV, truncation_mode="clip"))
    with pytest.raises(ValueError, match="vwap_source"):
        simulate("sig", S(), store, replace(CONV, vwap_source="ext"))
    with pytest.raises(NotImplementedError, match="nanHandling"):
        simulate("sig", S(nanHandling="ON"), store, CONV)
    with pytest.raises(ValueError, match="no sessions"):
        simulate("sig", S(startDate="2022-01-03", endDate="2022-01-31"), store, CONV)


def test_universe_built_under_other_rule_raises(make):
    from alphalab.build.universe import UniverseRule

    store = make({"sig": [[1, 2, 3, 4]] * 6})  # universe files record the default (monthly) rule
    assert simulate("sig", S(), store, CONV).weights.height == 6
    quarterly = replace(CONV, universe_rule=UniverseRule(rebalance="quarterly"))
    with pytest.raises(ValueError, match=r"TOP3000.*quarterly"):
        simulate("sig", S(), store, quarterly)


def _decay_reference(a: np.ndarray, n: int) -> np.ndarray:
    if n <= 0:
        return a
    ok = ~np.isnan(a)
    v = np.where(ok, a, 0.0)
    num, den = n * v, n * ok.astype(np.float64)
    for k in range(1, n):
        num[k:] += (n - k) * v[:-k]
        den[k:] += (n - k) * ok[:-k]
    return np.divide(num, den, out=np.full_like(a, np.nan, dtype=np.float64), where=ok)


@pytest.mark.parametrize("n", [0, 1, 5, 20, 60])
def test_decay_matches_reference_across_windows(n):
    rng = np.random.default_rng(42)
    a = rng.standard_normal((140, 135))
    # Inject NaN gaps of varying lengths, leading/trailing NaNs, and all-NaN columns
    a[rng.random(a.shape) < 0.2] = np.nan
    a[30:55, 5:20] = np.nan
    a[:10, 0] = np.nan
    a[-10:, 1] = np.nan
    a[:, 2] = np.nan
    a[:, 64] = np.nan  # tile boundary column
    a.setflags(write=False)
    snapshot = a.copy()

    got = _decay(a, n)
    want = _decay_reference(a, n)

    if n == 0:
        assert got is a
    else:
        assert got is not a
        assert got.flags.writeable
    assert np.array_equal(a, snapshot, equal_nan=True)
    assert np.array_equal(np.isnan(got), np.isnan(want))
    valid = ~np.isnan(want)
    assert np.allclose(got[valid], want[valid], rtol=1e-12, atol=1e-12)


def test_decay_edge_cases():
    rng = np.random.default_rng(7)
    # n > T
    short = rng.standard_normal((5, 70))
    short[2, ::3] = np.nan
    got_short = _decay(short, 20)
    want_short = _decay_reference(short, 20)
    assert np.array_equal(np.isnan(got_short), np.isnan(want_short))
    assert np.allclose(got_short[~np.isnan(want_short)], want_short[~np.isnan(want_short)], atol=1e-12)

    # Empty matrices (including read-only)
    for shape in ((0, 4), (4, 0), (0, 0)):
        empty = np.empty(shape, dtype=np.float64)
        empty.setflags(write=False)
        res = _decay(empty, 5)
        assert res.shape == shape and res.dtype == np.float64 and res.flags.writeable

    # Non-contiguous (Fortran-order and column-strided slice)
    base = rng.standard_normal((40, 140))
    base[rng.random(base.shape) < 0.15] = np.nan
    for view in (np.asfortranarray(base), base[:, ::2]):
        got = _decay(view, 10)
        want = _decay_reference(view, 10)
        assert np.array_equal(np.isnan(got), np.isnan(want))
        assert np.allclose(got[~np.isnan(want)], want[~np.isnan(want)], atol=1e-12)

    # Reset across NaN gaps prevents floating-point drift from earlier large values
    gap = np.array([
        [1e15, 1e15],
        [np.nan, -1e15],
        [np.nan, np.nan],
        [1.0, np.nan],
        [2.0, np.nan],
        [3.0, 1.0],
    ], dtype=np.float64)
    got_gap = _decay(gap, 3)
    assert got_gap[3, 0] == 1.0
    assert got_gap[5, 1] == 1.0


@hp_settings(max_examples=40, deadline=None)
@given(
    rows=st.integers(min_value=0, max_value=30),
    cols=st.integers(min_value=0, max_value=70),
    n=st.integers(min_value=0, max_value=35),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_decay_property_matches_reference(rows, cols, n, seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((rows, cols))
    if a.size:
        a[rng.random(a.shape) < 0.3] = np.nan
    got = _decay(a, n)
    want = _decay_reference(a, n)
    assert got.shape == want.shape
    assert np.array_equal(np.isnan(got), np.isnan(want))
    valid = ~np.isnan(want)
    if valid.any():
        assert np.allclose(got[valid], want[valid], rtol=1e-11, atol=1e-11)


def test_decay_continuous_spike_and_inf_recovery():
    """_decay must not drift linearly after a large spike without NaN gaps or poison on inf."""
    a = np.ones((200, 2), dtype=np.float64)
    a[5, 0] = 1e16
    a[5, 1] = -1e16
    got = _decay(a, 10)
    np.testing.assert_allclose(got[15:], 1.0, rtol=1e-12, atol=1e-12)

    with_inf = np.array([[1.0], [np.inf], [1.0], [2.0], [3.0], [4.0]], dtype=np.float64)
    got_inf = _decay(with_inf, 2)
    want_inf = _decay_reference(with_inf, 2)
    assert np.isinf(got_inf[1, 0]) and np.isinf(got_inf[2, 0])
    np.testing.assert_allclose(got_inf[3:], want_inf[3:], rtol=1e-12, atol=1e-12)

    with pytest.raises(ValueError, match="too large"):
        _decay(a[:4], 10**20)


@pytest.mark.parametrize("execution", ["close", "vwap"])
def test_simulate_keep_weights_false_matches_true_with_excluded_window(make, execution):
    """Non-contiguous keep mask (excluded_windows) must preserve exact counts and max_abs_weight when keep_weights=False."""
    fields = {"sig": ALT, "returns": ALT_RET}
    if execution == "vwap":
        fields["close"] = [[10.0, 20.0, 30.0, N]] * 6
        fields["vwap"] = [[9.8, 20.2, 30.0, N]] * 6
    store = make(fields)
    conv = replace(CONV, execution=execution, pnl_lag=1, excluded_windows=((D[2], D[3]),))
    full = simulate("sig", S(), store, conv, include_next_session=False, keep_weights=True)
    slim = simulate("sig", S(), store, conv, include_next_session=False, keep_weights=False)
    assert slim.weights.columns == ["date"]
    assert slim.dates == full.dates
    assert slim.long_count.to_list() == full.long_count.to_list()
    assert slim.short_count.to_list() == full.short_count.to_list()
    assert slim.max_abs_weight == full.max_abs_weight
    np.testing.assert_array_equal(slim.pnl["pnl"].to_numpy(), full.pnl["pnl"].to_numpy())
    np.testing.assert_array_equal(slim.traded.to_numpy(), full.traded.to_numpy())


def test_weight_stats_edge_cases_and_parity():
    """_weight_stats handles empty idx, zero rows/cols, signed zeros, non-contiguous idx, and Fortran-order inputs."""
    for shape, idx in (
        ((0, 4), np.zeros(0, dtype=np.int64)),
        ((5, 0), np.array([0, 2, 4], dtype=np.int64)),
        ((5, 0), np.zeros(0, dtype=np.int64)),
        ((0, 0), np.zeros(0, dtype=np.int64)),
    ):
        w0 = np.empty(shape, dtype=np.float64)
        lc, sc, maw = _weight_stats(w0, idx)
        assert lc.shape == (idx.size,) and sc.shape == (idx.size,)
        assert np.all(lc == 0) and np.all(sc == 0) and maw == 0.0

    rng = np.random.default_rng(2026)
    n, k = 12, 8
    w = rng.standard_normal((n, k)) * (rng.random((n, k)) < 0.7)
    w[0] = -0.0  # all negative zeros must produce 0 counts and +0.0 max_abs_weight
    w[1] = -np.abs(w[1]) - 0.5  # all negative row

    # Empty idx on non-empty matrix
    lc_e, sc_e, maw_e = _weight_stats(w, np.zeros(0, dtype=np.int64))
    assert lc_e.shape == (0,) and sc_e.shape == (0,) and maw_e == 0.0

    # All-signed-zero slice
    lc_z, sc_z, maw_z = _weight_stats(w, np.array([0], dtype=np.int64))
    np.testing.assert_array_equal(lc_z, np.array([0], dtype=np.int64))
    np.testing.assert_array_equal(sc_z, np.array([0], dtype=np.int64))
    assert maw_z == 0.0 and not np.signbit(maw_z)

    # Contiguous and non-contiguous slices, C-order and Fortran-order, int32 idx
    for idx in (
        np.arange(2, 9, dtype=np.int64),
        np.array([0, 1, 2, 5, 6, 7, 9, 10], dtype=np.int64),
        np.array([1, 4, 11], dtype=np.int32),
    ):
        expected_lc = (w[idx] > 0).sum(axis=1)
        expected_sc = (w[idx] < 0).sum(axis=1)
        expected_maw = float(np.abs(w[idx]).max())
        for mat in (w, np.asfortranarray(w)):
            lc, sc, maw = _weight_stats(mat, idx)
            np.testing.assert_array_equal(lc, expected_lc)
            np.testing.assert_array_equal(sc, expected_sc)
            assert maw == expected_maw


def _neutralize_reference(a: np.ndarray, groups: tuple[np.ndarray, int] | None) -> np.ndarray:
    ok = ~np.isnan(a)
    if groups is None:
        cnt = ok.sum(axis=1)
        mean = np.divide(np.where(ok, a, 0.0).sum(axis=1), cnt, out=np.full(len(a), np.nan), where=cnt > 0)
        return a - mean[:, None]
    codes, n_groups = groups
    ok &= codes >= 0
    vals = a[ok]
    key = np.repeat(np.arange(len(a), dtype=np.intp) * n_groups, ok.sum(axis=1)) + codes[ok]
    size = len(a) * n_groups
    mean = np.bincount(key, weights=vals, minlength=size) / np.maximum(np.bincount(key, minlength=size), 1)
    out = np.full_like(a, np.nan, dtype=np.float64)
    out[ok] = vals - mean[key]
    return out


def _scale_reference(a: np.ndarray, booksize: float, *, zero_nan: bool = False) -> np.ndarray:
    gross = np.nansum(np.abs(a), axis=1)
    out = a * np.divide(booksize, gross, out=np.zeros_like(gross), where=gross > 0)[:, None]
    if zero_nan:
        out = np.nan_to_num(out, copy=False, nan=0.0)
    return out


def _truncate_reference(w: np.ndarray, cap: float, booksize: float, mode: str) -> np.ndarray:
    w = np.array(w, dtype=np.float64, copy=True)
    if cap <= 0:
        return w
    if mode == "clip_once":
        return np.clip(w, -cap, cap, out=w)
    idx = np.flatnonzero(np.abs(w).max(axis=1, initial=0.0) > cap + CAP_TOL)
    for _ in range(MAX_TRUNCATION_ITER):
        if idx.size == 0:
            return w
        sub = np.clip(w[idx], -cap, cap)
        sub *= (booksize / np.abs(sub).sum(axis=1))[:, None]
        w[idx] = sub
        idx = idx[np.abs(sub).max(axis=1) > cap + CAP_TOL]
    w[idx] = np.clip(w[idx], -cap, cap)
    return w


def test_neutralize_kernel_matches_reference_market_and_groups():
    rng = np.random.default_rng(123)
    a = rng.standard_normal((150, 80))
    a[rng.random(a.shape) < 0.2] = np.nan
    a[0, :] = np.nan  # all-NaN row
    a[64, :] = np.nan  # chunk boundary all-NaN row
    a.setflags(write=False)
    snapshot = a.copy()

    # MARKET neutralization
    got_mkt = _neutralize(a, None)
    want_mkt = _neutralize_reference(a, None)
    assert got_mkt.flags.writeable and got_mkt.flags.c_contiguous and got_mkt.dtype == np.float64
    assert np.array_equal(a, snapshot, equal_nan=True)
    assert np.array_equal(np.isnan(got_mkt), np.isnan(want_mkt))
    valid = ~np.isnan(want_mkt)
    np.testing.assert_allclose(got_mkt[valid], want_mkt[valid], rtol=1e-12, atol=1e-12)

    # Group neutralization (both n_groups <= n_cols and n_groups > n_cols)
    for n_groups in (12, 120):
        codes = rng.integers(0, n_groups, size=a.shape, dtype=np.int32)
        codes[rng.random(a.shape) < 0.1] = -1
        codes[5, :] = -1  # all negative codes row
        codes.setflags(write=False)
        got_grp = _neutralize(a, (codes, n_groups))
        want_grp = _neutralize_reference(a, (codes, n_groups))
        assert got_grp.flags.writeable and got_grp.flags.c_contiguous and got_grp.dtype == np.float64
        assert np.array_equal(np.isnan(got_grp), np.isnan(want_grp))
        valid_g = ~np.isnan(want_grp)
        np.testing.assert_allclose(got_grp[valid_g], want_grp[valid_g], rtol=1e-12, atol=1e-12)


def test_neutralize_edge_cases():
    rng = np.random.default_rng(11)
    # n_groups == 0 -> all NaN
    a = rng.standard_normal((5, 6))
    codes_empty = np.full(a.shape, -1, dtype=np.int32)
    got_zero = _neutralize(a, (codes_empty, 0))
    assert got_zero.shape == a.shape and got_zero.flags.writeable and np.isnan(got_zero).all()

    # Empty arrays (read-only)
    for shape in ((0, 4), (4, 0), (0, 0)):
        empty = np.empty(shape, dtype=np.float64)
        empty.setflags(write=False)
        codes = np.empty(shape, dtype=np.int32)
        for groups in (None, (codes, 0), (codes, 5)):
            out = _neutralize(empty, groups)
            assert out.shape == shape and out.dtype == np.float64 and out.flags.writeable and out.flags.c_contiguous

    # Non-contiguous inputs (Fortran-order and strided slice)
    base = rng.standard_normal((20, 16))
    base[rng.random(base.shape) < 0.2] = np.nan
    codes_base = rng.integers(-1, 5, size=base.shape, dtype=np.int32)
    for view, cview in ((np.asfortranarray(base), np.asfortranarray(codes_base)), (base[:, ::2], codes_base[:, ::2])):
        for groups in (None, (cview, 5)):
            got = _neutralize(view, groups)
            want = _neutralize_reference(view, groups)
            assert got.flags.c_contiguous and got.flags.writeable
            assert np.array_equal(np.isnan(got), np.isnan(want))
            valid = ~np.isnan(want)
            np.testing.assert_allclose(got[valid], want[valid], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("zero_nan", [False, True])
def test_scale_kernel_matches_reference(zero_nan):
    rng = np.random.default_rng(456)
    a = rng.standard_normal((80, 50))
    a[rng.random(a.shape) < 0.2] = np.nan
    a[0, :] = np.nan  # all-NaN row
    a[1, :] = 0.0  # all-zero row
    a[2, :25] = 0.0
    a[2, 25:] = np.nan  # mixed zero and NaN row
    a.setflags(write=False)
    snapshot = a.copy()

    got = _scale(a, 20_000_000.0, zero_nan=zero_nan)
    want = _scale_reference(a, 20_000_000.0, zero_nan=zero_nan)
    assert got.flags.writeable and got.flags.c_contiguous and got.dtype == np.float64
    assert np.array_equal(a, snapshot, equal_nan=True)
    assert np.array_equal(np.isnan(got), np.isnan(want))
    valid = ~np.isnan(want)
    np.testing.assert_allclose(got[valid], want[valid], rtol=1e-12, atol=1e-12)

    # Empty and non-contiguous inputs
    for shape in ((0, 4), (4, 0), (0, 0)):
        empty = np.empty(shape, dtype=np.float64)
        empty.setflags(write=False)
        out = _scale(empty, 100.0, zero_nan=zero_nan)
        assert out.shape == shape and out.dtype == np.float64 and out.flags.writeable
    for view in (np.asfortranarray(a), a[:, ::2]):
        got_v = _scale(view, 100.0, zero_nan=zero_nan)
        want_v = _scale_reference(view, 100.0, zero_nan=zero_nan)
        assert got_v.flags.c_contiguous and got_v.flags.writeable
        assert np.array_equal(np.isnan(got_v), np.isnan(want_v))
        valid_v = ~np.isnan(want_v)
        np.testing.assert_allclose(got_v[valid_v], want_v[valid_v], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("mode", ["clip_once", "clip_rescale_iter"])
def test_truncate_kernel_matches_reference(mode):
    rng = np.random.default_rng(789)
    booksize = 100.0
    # Mix of normal rows, heavy-tailed rows requiring multiple iterations, and rows with unreachable caps
    raw = rng.standard_cauchy((60, 20))
    raw[:10] = rng.standard_normal((10, 20)) * 0.1  # already within cap after scaling
    raw[50:55] = 0.0
    raw[50:55, :4] = [1.0, -2.0, 3.0, -4.0]  # 4 active names with cap=10 -> unreachable cap (sum|w| = 40 < 100)
    raw[55:] = 0.0  # all-zero rows
    w = _scale(raw, booksize, zero_nan=True)

    for cap in (0.0, -5.0, 10.0, 25.0):
        w_in = w.copy()
        got = _truncate(w_in, cap, booksize, mode)
        want = _truncate_reference(w, cap, booksize, mode)
        assert got is w_in  # in-place for C-contiguous float64
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)

    # Empty arrays
    for shape in ((0, 4), (4, 0), (0, 0)):
        empty = np.empty(shape, dtype=np.float64)
        out = _truncate(empty, 10.0, booksize, mode)
        assert out.shape == shape and out.dtype == np.float64

    # Non-contiguous input returns C-contiguous float64 matching reference
    f_arr = np.asfortranarray(w[:10])
    got_f = _truncate(f_arr, 10.0, booksize, mode)
    want_f = _truncate_reference(w[:10], 10.0, booksize, mode)
    assert got_f.flags.c_contiguous and got_f.dtype == np.float64
    np.testing.assert_allclose(got_f, want_f, rtol=1e-12, atol=1e-12)


def test_truncate_clip_once_preserves_nan():
    a = np.array([[50.0, np.nan, -50.0, 5.0]], dtype=np.float64)
    got = _truncate(a, 20.0, 100.0, "clip_once")
    assert np.isnan(got[0, 1])
    np.testing.assert_allclose(got[0, [0, 2, 3]], [20.0, -20.0, 5.0])


def test_position_targets_preserves_readonly_input_and_early_truncation_nans(make):
    store = make({"sig": [[1, 2, 7, N], [7, 2, 1, N], [N, N, N, N], [0, 0, 0, 0], [3, -1, 5, N], [2, 2, -4, N]],
                  "sector": [[1, 1, 2, 2]] * 6, "industry": [[10, 10, 10, 20]] * 6,
                  "subindustry": [[100, 100, 100, 100]] * 6})
    cols = ["1", "2", "3", "4"]
    raw = np.array([[1, 2, 7, np.nan], [7, 2, 1, np.nan], [np.nan] * 4, [0, 0, 0, 0], [3, -1, 5, np.nan],
                    [2, 2, -4, np.nan]], dtype=np.float64)
    raw.setflags(write=False)
    snapshot = raw.copy()

    for neut in NEUTRALIZATIONS:
        for stage in DECAY_STAGES:
            for mode in TRUNCATION_MODES:
                if mode == "clip_once_pre_neutralize" and stage != "before_neutralize":
                    continue
                s = S(decay=2, neutralization=neut, truncation=0.3)
                c = replace(CONV, decay_stage=stage, truncation_mode=mode)
                w = _position_targets(raw, s, store, c, D[0], D[-1], cols)
                assert w.flags.writeable and w.flags.c_contiguous and w.dtype == np.float64
                assert not np.isnan(w).any()
                assert np.array_equal(raw, snapshot, equal_nan=True)
                # Column 3 is NaN in every row of raw -> must remain 0.0 even under early truncation + neutralization
                np.testing.assert_array_equal(w[:, 3], 0.0)


def test_neutralize_rejects_mismatched_group_codes_shape():
    from alphalab.sim.engine import _neutralize

    arr = np.ones((4, 3), dtype=np.float64)
    bad_codes = np.zeros((4, 2), dtype=np.int32)
    with pytest.raises(ValueError, match="group codes shape"):
        _neutralize(arr, (bad_codes, 1))


class _MatrixStoreStub:
    """Minimal FeatureStore stub for testing _group_codes on arbitrary matrices."""

    def __init__(self, mat: np.ndarray) -> None:
        self._mat = mat
        self._derived: dict = {}

    def matrix(self, group: str, lo: date, hi: date, cols: list[str]) -> np.ndarray:
        return self._mat

    def derived(self, key: tuple, compute_fn):
        if key not in self._derived:
            self._derived[key] = compute_fn()
        return self._derived[key]


def _group_codes_np_unique_reference(raw: np.ndarray, delay: int) -> tuple[np.ndarray, int]:
    codes = np.full(raw.shape, -1, dtype=np.int32)
    n_groups = 0
    if delay < raw.shape[0]:
        src = raw if delay == 0 else raw[:-delay]
        valid = ~np.isnan(src)
        if valid.any():
            uniq, inv = np.unique(src[valid], return_inverse=True)
            target = codes if delay == 0 else codes[delay:]
            target[valid] = inv.astype(np.int32, copy=False)
            n_groups = len(uniq)
    return codes, n_groups


@pytest.mark.parametrize("shape", [(20, 15), (256, 300)])
@pytest.mark.parametrize("delay", [0, 1, 2])
def test_group_codes_matches_np_unique_neutralization(shape, delay):
    rng = np.random.default_rng(2025)
    gics = np.array([10101010.0, 15101010.0, 20101010.0, 25101010.0, 30101010.0, 45102010.0, 50101010.0, 60101010.0])
    raw = rng.choice(gics, size=shape).astype(np.float64)
    raw[rng.random(shape) < 0.12] = np.nan
    sig = rng.standard_normal(shape)
    sig[rng.random(shape) < 0.15] = np.nan

    store = _MatrixStoreStub(raw)
    codes, n_groups = _group_codes(store, "subindustry", delay, D[0], D[-1], [])
    ref_codes, ref_n_groups = _group_codes_np_unique_reference(raw, delay)

    assert codes.dtype == np.int32
    assert codes.flags.writeable is False
    assert codes.flags.c_contiguous is True
    assert codes.shape == shape
    assert n_groups == ref_n_groups
    assert np.array_equal(codes < 0, ref_codes < 0)
    if delay > 0:
        assert (codes[:delay] == -1).all()

    got = _neutralize(sig, (codes, n_groups))
    want = _neutralize(sig, (ref_codes, ref_n_groups))
    assert np.array_equal(got, want, equal_nan=True)


def test_group_codes_edge_cases():
    # delay >= n_rows
    raw = np.array([[10.0, 20.0], [20.0, 10.0], [10.0, np.nan]], dtype=np.float64)
    for delay in (3, 5):
        codes, n_groups = _group_codes(_MatrixStoreStub(raw), "sector", delay, D[0], D[-1], [])
        assert codes.shape == raw.shape
        assert codes.dtype == np.int32
        assert codes.flags.writeable is False
        assert (codes == -1).all()
        assert n_groups == 0

    # Empty matrices
    for shape in ((0, 4), (4, 0), (0, 0)):
        empty = np.empty(shape, dtype=np.float64)
        for delay in (0, 1):
            codes, n_groups = _group_codes(_MatrixStoreStub(empty), "sector", delay, D[0], D[-1], [])
            assert codes.shape == shape
            assert codes.dtype == np.int32
            assert codes.flags.writeable is False
            assert n_groups == 0

    # All-NaN matrices (both serial and parallel thresholds)
    for shape in ((5, 4), (256, 300)):
        all_nan = np.full(shape, np.nan, dtype=np.float64)
        for delay in (0, 1):
            codes, n_groups = _group_codes(_MatrixStoreStub(all_nan), "sector", delay, D[0], D[-1], [])
            assert codes.shape == shape
            assert codes.dtype == np.int32
            assert codes.flags.writeable is False
            assert (codes == -1).all()
            assert n_groups == 0

    # -0.0 and +0.0 normalize to the same group code; +-inf map to -1
    signed_zero = np.array(
        [[-0.0, +0.0, np.inf, -np.inf], [1.0, -0.0, np.nan, +0.0]],
        dtype=np.float64,
    )
    codes, n_groups = _group_codes(_MatrixStoreStub(signed_zero), "sector", 0, D[0], D[-1], [])
    assert codes.dtype == np.int32
    assert codes.flags.writeable is False
    assert n_groups == 2
    assert codes[0, 0] == codes[0, 1] == codes[1, 1] == codes[1, 3] == 0
    assert codes[1, 0] == 1
    assert codes[0, 2] == -1 and codes[0, 3] == -1 and codes[1, 2] == -1

    # Only -0.0 and +0.0 -> single group
    only_zeros = np.array([[-0.0, +0.0], [+0.0, -0.0]], dtype=np.float64)
    codes_z, n_groups_z = _group_codes(_MatrixStoreStub(only_zeros), "sector", 0, D[0], D[-1], [])
    assert n_groups_z == 1
    assert (codes_z == 0).all()



def test_inspected_runs_share_prepared_inputs_and_match_plain_runs(make):
    """Dashboard previews (``inspect_output``) reuse the prepared-input cache instead of reloading every field."""
    uni = {"top3000": [(d, s) for d in D for s in (1, 2, 3, 4)]}
    store = make({"sig": [[1, 2, 3, 4]] * 6}, universe=uni)
    loads: list[str] = []
    real_load = store.load
    store.load = lambda name, *a, **k: (loads.append(name), real_load(name, *a, **k))[1]
    seen: list[str] = []
    first = simulate("rank(sig)", S(), store, CONV, inspect_output=lambda name, frame, member: seen.append(name))
    assert seen and loads.count("sig") == 1
    second = simulate("-rank(sig)", S(), store, CONV, inspect_output=lambda name, frame, member: None)
    assert loads.count("sig") == 1  # prepared (shifted/masked) input came from the cache
    plain = simulate("rank(sig)", S(), store, CONV)
    assert first.pnl.equals(plain.pnl)
    assert second.dates == first.dates


def test_operators_scope_fused_masking_avoids_mask_rebuilds_and_matches_reference(make, monkeypatch):
    """Under pasteurize_scope='operators', every operator in MASKED_OPERATORS produces bit-identical output
    to explicit _mask() preprocessing while performing zero _mask() DataFrame rebuilds and zero
    member[cols].to_numpy() conversions in _signal."""
    import alphalab.sim.engine as eng
    from alphalab.dsl import operators
    from alphalab.dsl.parser import _evaluate

    uni = {
        "top3000": [(d, s) for d in D for s in (1, 2, 3, 4)],
        "top1000": [
            (D[0], 1), (D[0], 2), (D[0], 3),
            (D[1], 1), (D[1], 3), (D[1], 4),
            (D[2], 2), (D[2], 3), (D[2], 4),
            (D[3], 1), (D[3], 2), (D[3], 4),
            (D[4], 1), (D[4], 2), (D[4], 3),
            (D[5], 2), (D[5], 3), (D[5], 4),
        ],
    }
    store = make(
        {
            "close": [
                [10.0, 20.0, 30.0, 400.0],
                [15.0, 999.0, 25.0, 35.0],
                [888.0, 12.0, 22.0, 32.0],
                [18.0, 28.0, 777.0, 38.0],
                [14.0, 24.0, 34.0, 666.0],
                [555.0, 16.0, 26.0, 36.0],
            ],
            "vol": [
                [1.0, 2.0, 3.0, 50.0],
                [2.0, 80.0, 1.0, 4.0],
                [90.0, 3.0, 2.0, 1.0],
                [4.0, 1.0, 70.0, 2.0],
                [1.0, 5.0, 2.0, 60.0],
                [40.0, 2.0, 3.0, 1.0],
            ],
            "sector": [[1, 1, 2, 2]] * 6,
        },
        universe=uni,
    )

    member_df = store.universe("TOP1000", D[0], D[5])
    member_mask = store.universe_mask("TOP1000", D[0], D[5])
    close_df = store.load("close", D[0], D[5])
    vol_df = store.load("vol", D[0], D[5])
    sector_df = store.load("sector", D[0], D[5])
    masked_close = eng._mask(close_df, member_df)

    expressions = [
        "rank(close)",
        "zscore(close)",
        "scale(close)",
        "normalize(close)",
        "quantile(close)",
        "winsorize(close, 1.5)",
        'bucket(rank(close), "0,1,0.5")',
        "group_neutralize(close, sector)",
        "group_zscore(close, sector)",
        "group_scale(close, sector)",
        "group_rank(close, sector)",
        "group_mean(close, vol, sector)",
        "group_mean(close, close, sector)",
        "group_backfill(close, sector, 2)",
        "rank(zscore(close))",
        "group_neutralize(rank(close), sector)",
    ]

    # Reference namespace using explicit _mask() on first argument
    def ref_masked(f):
        def g(x, *args, **kwargs):
            if isinstance(x, pl.DataFrame) and x.height == member_df.height:
                x = eng._mask(x, member_df)
            return f(x, *args, **kwargs)
        return g

    ref_ns = {n: getattr(operators, n) for n in operators.__all__}
    from types import SimpleNamespace
    ref_ops = SimpleNamespace(**{n: ref_masked(f) if n in eng.MASKED_OPERATORS else f for n, f in ref_ns.items()})

    fused_ops = eng._member_ops(member_mask)
    variables = {"close": close_df, "vol": vol_df, "sector": sector_df}

    for expr in expressions:
        want = _evaluate(expr, variables, ops=ref_ops).data
        got = _evaluate(expr, variables, ops=fused_ops).data
        assert got.columns == want.columns
        assert np.array_equal(got.drop("date").to_numpy(), want.drop("date").to_numpy(), equal_nan=True), expr

    # Verify group_mean(close, vol, sector) did NOT mask vol (secondary argument)
    # and group_mean(close, close, sector) did NOT mask weight even when weight is x
    gm_fused = fused_ops.group_mean(close_df, vol_df, sector_df)
    gm_ref = operators.group_mean(masked_close, vol_df, sector_df)
    assert np.array_equal(gm_fused.drop("date").to_numpy(), gm_ref.drop("date").to_numpy(), equal_nan=True)
    gm_same_fused = fused_ops.group_mean(close_df, close_df, sector_df)
    gm_same_ref = operators.group_mean(masked_close, close_df, sector_df)
    assert np.array_equal(gm_same_fused.drop("date").to_numpy(), gm_same_ref.drop("date").to_numpy(), equal_nan=True)

    # Verify zero _mask() calls during simulate() under pasteurize_scope="operators"
    def fail_mask(*args, **kwargs):
        raise AssertionError("_mask must not be called under pasteurize_scope='operators'")

    monkeypatch.setattr(eng, "_mask", fail_mask)
    conv_ops = replace(CONV, pasteurize_scope="operators")
    sim_settings = S(universe="TOP1000", delay=0)
    for expr in ("rank(zscore(close))", "group_mean(close, vol, sector)", "group_neutralize(rank(close), sector)"):
        res = simulate(expr, sim_settings, store, conv_ops)
        assert res.pnl.height > 0

    # Verify zero member[cols].to_numpy() calls inside _signal
    orig_universe = store.universe

    class _NoToNumpyFrame:
        def __init__(self, inner: pl.DataFrame):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def __getitem__(self, key):
            sub = self._inner[key]
            if isinstance(sub, pl.DataFrame):
                return _NoToNumpyFrame(sub)
            return sub

        def to_numpy(self, *args, **kwargs):
            raise AssertionError("_signal must not call member[cols].to_numpy()")

    monkeypatch.setattr(store, "universe", lambda *a, **k: _NoToNumpyFrame(orig_universe(*a, **k)))
    cols, sig = eng._signal("rank(zscore(close))", sim_settings, store, conv_ops, "TOP1000", D[0], D[5])
    assert cols == ["1", "2", "3", "4"]
    assert np.isnan(sig[~member_mask]).all()


def test_vector_inputs_preserved_under_pasteurize_scope_inputs_with_shift(tmp_path):
    """pasteurize_scope='inputs' preserves _mask behavior for pl.List VECTOR fields and delay shifts."""
    from alphalab.sim.engine import _signal
    from tests.unit.sim.conftest import put_universe

    write_calendar(tmp_path, D)
    put_universe(tmp_path, "top3000", [(d, s) for d in D for s in (1, 2)])
    put_universe(
        tmp_path,
        "top1000",
        [(D[0], 1), (D[1], 1), (D[2], 1), (D[2], 2), (D[3], 1), (D[4], 1), (D[5], 1)],
    )
    put_matrix(tmp_path, "returns", D, [[0.01, -0.01]] * 6, (1, 2))
    # VECTOR field with pl.List(pl.Float64)
    vec_df = pl.DataFrame({
        "date": D,
        "1": pl.Series([[10.0, 20.0], [20.0, 40.0], [30.0, 60.0], [40.0, 80.0], [50.0, 100.0], [60.0, 120.0]],
                       dtype=pl.List(pl.Float64)),
        "2": pl.Series([[100.0], [200.0], [300.0], [400.0], [500.0], [600.0]], dtype=pl.List(pl.Float64)),
    })
    d = tmp_path / "features" / "vfeat"
    d.mkdir(parents=True)
    vec_df.filter(pl.col("date") < date(2021, 1, 1)).write_parquet(d / "year=2020.parquet")
    vec_df.filter(pl.col("date") >= date(2021, 1, 1)).write_parquet(d / "year=2021.parquet")

    store = FeatureStore(tmp_path)
    conv_in = replace(CONV, pasteurize_scope="inputs")
    cols, sig = _signal("vec_avg(vfeat)", S(universe="TOP1000", delay=1), store, conv_in, "TOP1000", D[0], D[5])
    assert cols == ["1", "2"]
    # Delay=1 shifts row t-1 -> t, then masks to TOP1000 on destination row t.
    # Row 0: shifted null -> NaN. Row 2: sec 2 is member of TOP1000, gets row 1's [200.0] -> 200.0.
    # Row 3: sec 2 is NOT member of TOP1000 -> NaN.
    assert np.isnan(sig[0, 0]) and np.isnan(sig[0, 1])
    assert sig[1, 0] == pytest.approx(15.0) and np.isnan(sig[1, 1])
    assert sig[2, 0] == pytest.approx(30.0) and sig[2, 1] == pytest.approx(200.0)
    assert sig[3, 0] == pytest.approx(45.0) and np.isnan(sig[3, 1])


def test_member_mask_scope_is_thread_safe_and_reentrant_after_errors(make):
    """Concurrent threads evaluating masked operators with different universe masks stay isolated,
    and exceptions inside a masked operator do not leak an active mask to subsequent standalone calls."""
    from concurrent.futures import ThreadPoolExecutor
    from alphalab.dsl import operators
    from alphalab.dsl.operators.cross_sectional import _ACTIVE_MEMBER_MASK
    from alphalab.sim.engine import _member_ops

    uni = {
        "top3000": [(d, s) for d in D for s in (1, 2, 3, 4)],
        "top1000": [(d, s) for d in D for s in (1, 2)],
        "top500": [(d, s) for d in D for s in (3, 4)],
    }
    store = make(
        {"close": [[1.0, 2.0, 100.0, 200.0]] * 6},
        universe=uni,
    )
    close_df = store.load("close", D[0], D[5])
    mask_a = store.universe_mask("TOP1000", D[0], D[5])
    mask_b = store.universe_mask("TOP500", D[0], D[5])

    ops_a = _member_ops(mask_a)
    ops_b = _member_ops(mask_b)

    # Trigger an error inside a masked operator and ensure scope cleans up
    with pytest.raises(ValueError, match="Unknown driver"):
        ops_a.quantile(close_df, driver="invalid")
    assert _ACTIVE_MEMBER_MASK.get() is None

    # Standalone direct call remains completely unmasked
    standalone = operators.rank(close_df).drop("date").to_numpy()
    assert not np.isnan(standalone).any()

    # Run concurrent masked rank calls with opposing masks
    def run_masked(ops_ns, expected_mask):
        for _ in range(20):
            out = ops_ns.rank(close_df).drop("date").to_numpy()
            assert np.isnan(out[~expected_mask]).all()
            assert np.isfinite(out[expected_mask]).all()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(run_masked, ops_a, mask_a),
            pool.submit(run_masked, ops_b, mask_b),
            pool.submit(run_masked, ops_a, mask_a),
            pool.submit(run_masked, ops_b, mask_b),
        ]
        for fut in futs:
            fut.result()
    assert _ACTIVE_MEMBER_MASK.get() is None



def test_clean_inf_and_mask_large_parallel_kernel_and_guards(make):
    """Exercise the >= 16,384-cell Numba kernel, lazy member frame, width mismatch, and scope consumption guard."""
    from alphalab.dsl.operators.cross_sectional import _clean_inf_and_mask, _member_mask_scope, rank
    from alphalab.sim.engine import _member_ops

    rng = np.random.default_rng(123)
    n_rows, n_cols = 200, 100  # 20,000 >= 16,384 triggers clean_inf_and_mask_f64
    vals = np.ascontiguousarray(rng.normal(size=(n_rows, n_cols)), dtype=np.float64)
    vals[0, 0] = np.inf
    vals[5, 7] = -np.inf
    vals[9, 9] = np.nan
    mask = np.ascontiguousarray(rng.random((n_rows, n_cols)) > 0.3, dtype=bool)

    expected = vals.copy()
    expected[np.isinf(expected)] = np.nan
    expected[~mask] = np.nan

    actual = vals.copy()
    _clean_inf_and_mask(actual, mask)
    np.testing.assert_array_equal(actual, expected)

    # Also exercise through rank() + _member_mask_scope at >= 16,384 cells
    df = pl.DataFrame(
        {"date": list(range(n_rows)), **{f"c{j}": vals[:, j] for j in range(n_cols)}}
    )
    expected_df = pl.DataFrame(
        {"date": list(range(n_rows)), **{f"c{j}": expected[:, j] for j in range(n_cols)}}
    )
    with _member_mask_scope(df, mask):
        got_rank = rank(df)
    ref_rank = rank(expected_df)
    assert got_rank.equals(ref_rank)

    # Width mismatch in _member_ops raises ValueError instead of silently skipping masking
    ops = _member_ops(mask)
    narrow = df.select("date", "c0")
    with pytest.raises(ValueError, match="does not match universe mask width"):
        ops.rank(narrow)

    # Exiting _member_mask_scope without consuming the mask raises RuntimeError
    with pytest.raises(RuntimeError, match="without consuming the universe mask"):
        with _member_mask_scope(df, mask):
            pass

    # Operator-scope pasteurization does not materialize store._masks Polars DataFrame
    uni = {"top3000": [(d, s) for d in D for s in (1, 3, 4)] + [(D[5], 2)]}
    store = make({"sig": [[1, 2, 3, 4]] * 6}, universe=uni)
    conv_op = replace(CONV, pasteurize_scope="operators")
    _ = simulate("rank(sig)", S(), store, conv_op)
    assert len(store._mask_arrays) == 1
    assert len(store._masks) == 0
