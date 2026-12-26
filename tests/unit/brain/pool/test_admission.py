from __future__ import annotations

from datetime import date, timedelta
from itertools import product

import numpy as np
import pytest
import polars as pl

from alphalab.brain.checks import CheckLine, CheckReport, CorrResult
from alphalab.brain.pool.admission import MIN_OVERLAP, PoolCorrIndex, _beats, _window_start, admit, correlation_check, pool_pnls
from alphalab.brain.pool.registry import Pool, PoolStateError
from alphalab.sim.metrics import Metrics
from alphalab.sim.settings import SimSettings


def _days(n: int, start: date = date(2020, 1, 1)) -> list[date]:
    return [start + timedelta(days=i) for i in range(n)]


def _series(vals, start: date = date(2020, 1, 1)) -> pl.DataFrame:
    return pl.DataFrame({"date": _days(len(vals), start), "pnl": [float(v) for v in vals]})


def _rand(seed: int, n: int = 300) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=n)


def test_uncorrelated_passes():
    a, b = _rand(1), _rand(2)
    r = correlation_check(_series(a), 2.0, {"P000001": (_series(b), 2.0)})
    assert r.passed and r.blocking == []
    assert r.max_corr_id == "P000001"
    assert abs(r.max_corr - np.corrcoef(a, b)[0, 1]) < 1e-12 and r.max_corr < 0.7


def test_correlated_blocks():
    a = _rand(1)
    noise = _rand(3)
    near = a + 0.5 * noise  # corr = 1/sqrt(1.25) ~ 0.89
    others = {"P000002": (_series(near), 2.0), "P000001": (_series(a), 2.0), "P000003": (_series(_rand(9)), 2.0)}
    r = correlation_check(_series(a), 2.0, others)
    assert not r.passed
    assert r.blocking == ["P000001", "P000002"]
    assert r.max_corr_id == "P000001" and abs(r.max_corr - 1.0) < 1e-12


def test_improvement_exception():
    a = _rand(1)
    others = {"P000001": (_series(a), 2.0)}
    assert correlation_check(_series(a), 2.2, others).passed  # 1.10x
    r = correlation_check(_series(a), 2.18, others)  # 1.09x
    assert not r.passed and r.blocking == ["P000001"]
    assert abs(r.max_corr - 1.0) < 1e-12  # max_corr reported even when beaten
    r2 = correlation_check(_series(a), 2.3, others)
    assert r2.passed and r2.blocking == [] and r2.max_corr_id == "P000001"


def test_date_alignment_not_positional():
    a = _rand(1, 400)
    new = _series(a)
    keep = [i for i in range(400) if i % 7 != 3]  # other misses days; positional alignment would misalign
    other = pl.DataFrame({"date": [_days(400)[i] for i in keep], "pnl": [float(a[i]) for i in keep]})
    r = correlation_check(new, 2.0, {"P000001": (other, 2.0)})
    assert abs(r.max_corr - 1.0) < 1e-12 and not r.passed


def test_short_overlap_skipped():
    a = _rand(1, 400)
    short = _series(a[:249], date(2020, 1, 1))  # 249 overlapping days
    r = correlation_check(_series(a), 2.0, {"P000001": (short, 1.0)})
    assert r.passed and r.max_corr is None and r.max_corr_id is None and r.blocking == []
    ok = _series(a[:250], date(2020, 1, 1))  # exactly 250 -> counted
    r = correlation_check(_series(a), 2.0, {"P000001": (ok, 2.0)})
    assert r.max_corr_id == "P000001" and not r.passed


def test_window_is_last_years_of_new_series():
    n = 1500
    a = _rand(1, n)
    start = date(2020, 1, 1)
    last = _days(n, start)[-1]
    cut = date(last.year - 4, last.month, last.day) + timedelta(days=1)
    b = a.copy()
    old = [i for i, d in enumerate(_days(n, start)) if d < cut]
    b[old] = _rand(5, len(old))  # differs only before the window
    r = correlation_check(_series(a, start), 2.0, {"P000001": (_series(b, start), 2.0)})
    assert abs(r.max_corr - 1.0) < 1e-12
    r2 = correlation_check(_series(a, start), 2.0, {"P000001": (_series(b, start), 2.0)}, window_years=10)
    assert r2.max_corr < 0.99


def _m(sharpe: float) -> Metrics:
    return Metrics(sharpe=sharpe, returns=0.1, turnover=0.3, fitness=1.5, drawdown=0.05, margin_bps=12.0,
                   long_count=900.0, short_count=880.0, days=2500)


def _checks(corr_passed: bool = True, other_passed: bool = True) -> CheckReport:
    lines = [CheckLine("sharpe", other_passed, 2.0, 1.58, "s"), CheckLine("correlation", corr_passed, None, 0.7, "c")]
    return CheckReport(lines, corr_passed and other_passed, "")


def _add(pool: Pool, expr: str, pnl: np.ndarray, sharpe: float = 2.0, checks: CheckReport | None = None) -> str:
    p = _series(pnl)
    return pool.add_candidate(expr, SimSettings(), "r", ["close"], None, p, p.head(3), _m(sharpe), _m(1.0),
                              checks or _checks(), 1)


def test_admit_pooled_and_stores_corr(tmp_path):
    pool = Pool(tmp_path)
    a = _rand(1)
    m = _add(pool, "a", a)
    pool.set_status(m, "pooled")
    new = _add(pool, "b", _rand(2))
    r = admit(pool, new)
    e = pool.get(new)
    assert r.passed and e.status == "pooled"
    assert e.max_corr_id == m and abs(e.max_corr - r.max_corr) < 1e-12


def test_admit_rejects_on_correlation_and_ignores_stored_corr_line(tmp_path):
    pool = Pool(tmp_path)
    a = _rand(1)
    m = _add(pool, "a", a)
    pool.set_status(m, "pooled")
    new = _add(pool, "b", a, checks=_checks(corr_passed=True))
    r = admit(pool, new)
    e = pool.get(new)
    assert not r.passed and r.blocking == [m] and e.status == "rejected" and e.max_corr_id == m


def test_admit_stored_correlation_line_failure_ignored_when_fresh_passes(tmp_path):
    pool = Pool(tmp_path)
    new = _add(pool, "b", _rand(2), checks=_checks(corr_passed=False))
    r = admit(pool, new)  # empty pool
    assert r.passed and r.max_corr is None and pool.get(new).status == "pooled"


def test_admit_rejects_on_other_failed_check_but_stores_corr(tmp_path):
    pool = Pool(tmp_path)
    m = _add(pool, "a", _rand(1))
    pool.set_status(m, "pooled")
    new = _add(pool, "b", _rand(2), checks=_checks(other_passed=False))
    r = admit(pool, new)
    e = pool.get(new)
    assert r.passed and e.status == "rejected" and e.max_corr_id == m


def test_admit_against_excludes_self_and_unlisted_statuses(tmp_path):
    pool = Pool(tmp_path)
    a = _rand(1)
    cand = _add(pool, "a", a)  # stays candidate: not in default `against`
    new = _add(pool, "b", a)
    assert admit(pool, new).passed
    assert pool.get(new).status == "pooled"
    # self in against must be excluded
    new2 = _add(pool, "c", _rand(4))
    r = admit(pool, new2, against={"candidate", "pooled"})
    assert r.max_corr_id in {cand, new}
    assert new2 not in r.blocking and r.max_corr_id != new2


def test_admit_improvement_uses_stored_sharpes(tmp_path):
    pool = Pool(tmp_path)
    a = _rand(1)
    m = _add(pool, "a", a, sharpe=2.0)
    pool.set_status(m, "pooled")
    new = _add(pool, "b", a, sharpe=2.3)
    assert admit(pool, new).passed


def test_improvement_negative_other_sharpe():
    a = _rand(1)
    others = {"P000001": (_series(a), -1.0)}
    assert not correlation_check(_series(a), -1.05, others).passed  # weaker than other: blocked
    assert not correlation_check(_series(a), -1.1, others).passed
    assert correlation_check(_series(a), -0.9, others).passed  # needs >= -1.0 + 0.1 = -0.9
    assert correlation_check(_series(a), -0.89, others).passed
    zero = {"P000001": (_series(a), 0.0)}
    assert correlation_check(_series(a), 0.0, zero).passed
    assert not correlation_check(_series(a), -0.01, zero).passed


@pytest.mark.parametrize(("incumbent", "cutoff"), [(-2.0, -1.8), (0.0, 0.0), (2.0, 2.2)])
def test_improvement_cutoff_for_each_sharpe_sign(incumbent, cutoff):
    pnl = _series([-1, 1] * 125)
    others = {"P000001": (pnl, incumbent)}
    for delta, passes in [(-0.01, False), (0.0, True), (0.01, True)]:
        outcome = correlation_check(pnl, cutoff + delta, others)
        assert outcome.passed is passes
        assert outcome.blocking == ([] if passes else ["P000001"])
        assert outcome.max_corr == pytest.approx(1.0)


def test_nonfinite_sharpe_never_earns_the_correlation_exception():
    pnl = _series([-1, 1] * 125)
    sharpes = (2.0, float("nan"), float("inf"), -float("inf"))
    for new, other in product(sharpes, repeat=2):
        if new == other == 2.0:
            continue
        outcome = correlation_check(pnl, new, {"P000001": (pnl, other)})
        assert not outcome.passed and outcome.blocking == ["P000001"], (new, other)


@pytest.mark.parametrize("path", [
    ("pooled",), ("pooled", "handed_off"), ("pooled", "handed_off", "brain_checked"),
    ("pooled", "handed_off", "brain_checked", "submitted"), ("rejected",),
])
def test_admit_non_candidate_raises_without_writing(tmp_path, path):
    pool = Pool(tmp_path)
    member = _add(pool, "a", _rand(1))
    for status in path:
        pool.set_status(member, status)
    pool.set_correlation(member, 0.33, "P000099")
    other = _add(pool, "b", _rand(2))
    pool.set_status(other, "pooled")
    before = pool.get(member)
    with pytest.raises(PoolStateError, match=f"requires status candidate, got {path[-1]}"):
        admit(pool, member)
    assert pool.get(member) == before


def test_pool_pnls_lists_members_by_status_less_the_excluded(tmp_path):
    pool = Pool(tmp_path)
    a, b, c = _rand(1), _rand(2), _rand(3)
    pa, pb = _add(pool, "a", a, sharpe=2.0), _add(pool, "b", b, sharpe=2.5)
    pc = _add(pool, "c", c)  # stays candidate
    pool.set_status(pa, "pooled")
    pool.set_status(pb, "pooled")
    pool.set_status(pb, "handed_off")
    got = pool_pnls(pool, {"pooled", "handed_off"})
    assert sorted(got) == [pa, pb]
    assert got[pb][1] == 2.5 and got[pb][0].equals(pool.pnl(pb, "IS"))
    assert sorted(pool_pnls(pool, iter(["pooled", "candidate"]), exclude=pc)) == [pa]  # any iterable of statuses
    assert pool_pnls(pool, set()) == {}


def test_admit_reuses_preloaded_others_and_excludes_self(tmp_path, monkeypatch):
    pool = Pool(tmp_path)
    p1 = _add(pool, "a", _rand(1), sharpe=2.0)
    p2 = _add(pool, "b", _rand(2), sharpe=2.0)
    pool.set_status(p1, "pooled")
    pool.set_status(p2, "pooled")
    new = _add(pool, "c", _rand(3), sharpe=2.0)

    others = pool_pnls(pool, {"pooled", "candidate"})  # intentionally includes `new` to verify self-exclusion
    assert new in others

    pnl_calls = []
    orig_pnl = Pool.pnl
    monkeypatch.setattr(Pool, "pnl", lambda self, pid, w: pnl_calls.append((pid, w)) or orig_pnl(self, pid, w))
    r = admit(pool, new, others=others)
    assert pnl_calls == [(new, "IS")]
    assert r.passed and r.max_corr_id in {p1, p2} and r.max_corr_id != new
    assert pool.get(new).status == "pooled"

    with pytest.raises(PoolStateError, match="requires status candidate, got pooled"):
        admit(pool, new, others=others)


def _reference_correlation_check(
    new_pnl: pl.DataFrame, new_sharpe: float, others: dict[str, tuple[pl.DataFrame, float]],
    window_years: int = 4, threshold: float = 0.7, improvement: float = 0.10,
) -> CorrResult:
    """Exact Polars inner-join reference implementation of ``correlation_check``."""
    new = new_pnl.select("date", pl.col("pnl").cast(pl.Float64).alias("new")).sort("date")
    if new.height:
        new = new.filter(pl.col("date") >= _window_start(new["date"].max(), window_years))
    best: tuple[float, str] | None = None
    blocking: list[str] = []
    for oid, (o_pnl, o_sharpe) in others.items():
        j = new.join(o_pnl.select("date", pl.col("pnl").cast(pl.Float64).alias("other")), on="date", how="inner")
        j = j.drop_nulls().filter(pl.col("new").is_finite() & pl.col("other").is_finite())
        if j.height < MIN_OVERLAP:
            continue
        x, y = j["new"].to_numpy(), j["other"].to_numpy()
        c = 0.0 if x.std() == 0 or y.std() == 0 else float(np.corrcoef(x, y)[0, 1])
        if best is None or c > best[0]:
            best = (c, oid)
        if c >= threshold and not _beats(new_sharpe, o_sharpe, improvement):
            blocking.append(oid)
    blocking.sort()
    return CorrResult(passed=not blocking, max_corr=best[0] if best else None,
                      max_corr_id=best[1] if best else None, blocking=blocking)


def test_pool_corr_index_missing_dates_and_nonfinite_values():
    days = _days(350)
    a = _rand(10, 350)
    b = a * 0.8 + 0.2 * _rand(11, 350)
    c = _rand(12, 350)

    cand_vals: list[float | None] = [float(v) for v in a]
    cand_vals[5] = float("nan")
    cand_vals[15] = float("inf")
    cand_vals[25] = -float("inf")
    cand_vals[35] = None
    cand = pl.DataFrame({"date": days, "pnl": cand_vals})

    # Member 1: missing some dates and has NaN/inf/None
    m1_idx = [i for i in range(350) if i % 9 != 0]
    m1_vals: list[float | None] = [float(b[i]) for i in m1_idx]
    m1_vals[10] = float("nan")
    m1_vals[20] = float("inf")
    m1_vals[30] = None
    m1 = pl.DataFrame({"date": [days[i] for i in m1_idx], "pnl": m1_vals})

    # Member 2: shifted dates with > MIN_OVERLAP overlap
    m2_idx = list(range(30, 350))
    m2 = pl.DataFrame({"date": [days[i] for i in m2_idx], "pnl": [float(c[i]) for i in m2_idx]})

    # Member 3: 251 shared dates, but 2 NaNs reduce finite overlap to 249 (< MIN_OVERLAP)
    m3_vals: list[float | None] = [float(a[i]) for i in range(40, 291)]
    m3_vals[0] = float("nan")
    m3_vals[1] = float("inf")
    m3 = pl.DataFrame({"date": days[40:291], "pnl": m3_vals})

    others = {"P000001": (m1, 2.0), "P000002": (m2, 2.0), "P000003": (m3, 1.0)}
    expected = _reference_correlation_check(cand, 2.0, others)
    idx = PoolCorrIndex(others)
    got_idx = correlation_check(cand, 2.0, idx)
    got_dict = correlation_check(cand, 2.0, others)

    assert got_idx.passed == expected.passed and got_idx.blocking == expected.blocking
    assert got_idx.max_corr_id == expected.max_corr_id == "P000001"
    assert got_idx.max_corr == pytest.approx(expected.max_corr, abs=1e-12)
    assert got_dict == got_idx
    assert "P000003" not in idx.corrs(cand)


def test_window_anchor_uses_max_date_before_dropping_nonfinite_tail():
    # Build 5 years of daily dates; put NaN/None on the last 30 days of new_pnl
    start = date(2018, 1, 1)
    n = 1800
    days = _days(n, start)
    a = _rand(20, n)
    b = a.copy()
    # Diverge only in the 30 days that fall OUTSIDE the 4y window anchored at days[-1],
    # but WOULD fall INSIDE if the window were wrongly anchored at the last finite date.
    cut_from_max = _window_start(days[-1], 4)
    cut_from_finite = _window_start(days[-31], 4)
    for i, d in enumerate(days):
        if cut_from_finite <= d < cut_from_max:
            b[i] = -a[i]

    cand_vals: list[float | None] = [float(v) for v in a]
    for i in range(n - 30, n):
        cand_vals[i] = float("nan") if i % 2 == 0 else None
    cand = pl.DataFrame({"date": days, "pnl": cand_vals})
    others = {"P000001": (pl.DataFrame({"date": days, "pnl": b}), 2.0)}

    expected = _reference_correlation_check(cand, 2.0, others)
    got = correlation_check(cand, 2.0, PoolCorrIndex(others))
    assert got.max_corr == pytest.approx(1.0, abs=1e-12)
    assert got.max_corr == pytest.approx(expected.max_corr, abs=1e-12)


def test_zero_variance_and_first_member_tie_breaking():
    a = _rand(30, 300)
    const = np.full(300, 1.0)
    # Candidate constant -> 0.0 against both members, first member wins tie
    others = {"P000002": (_series(a), 2.0), "P000001": (_series(_rand(31, 300)), 2.0)}
    r_const_cand = correlation_check(_series(const), 2.0, PoolCorrIndex(others))
    assert r_const_cand.passed and r_const_cand.max_corr == 0.0 and r_const_cand.max_corr_id == "P000002"

    # Identical members -> exact tie at 1.0, first member in insertion order wins
    tied = {"P000009": (_series(a), 2.0), "P000001": (_series(a), 2.0)}
    r_tie = correlation_check(_series(a), 2.0, PoolCorrIndex(tied))
    assert r_tie.max_corr == pytest.approx(1.0, abs=1e-12)
    assert r_tie.max_corr_id == "P000009"
    assert r_tie.blocking == ["P000001", "P000009"]

    # Member constant -> 0.0 correlation contributes to max_corr/max_corr_id
    r_const_mem = correlation_check(_series(a), 2.0, PoolCorrIndex({"P000001": (_series(const), 2.0)}))
    assert r_const_mem.passed and r_const_mem.max_corr == 0.0 and r_const_mem.max_corr_id == "P000001"


def test_duplicate_dates_fallback_preserves_join_multiplicity():
    days = _days(260)
    a = _rand(40, 260)
    b = a * 0.5 + 0.5 * _rand(41, 260)
    # Duplicate the first 20 rows in member (changes correlation weight via join multiplicity)
    dup_member = pl.concat([_series(b), _series(b[:20])])
    others = {"P000001": (dup_member, 2.0), "P000002": (_series(b), 2.0)}
    cand = _series(a)

    expected = _reference_correlation_check(cand, 2.0, others)
    got = correlation_check(cand, 2.0, PoolCorrIndex(others))
    assert got.passed == expected.passed and got.blocking == expected.blocking
    assert got.max_corr_id == expected.max_corr_id
    assert got.max_corr == pytest.approx(expected.max_corr, abs=1e-12)

    # Duplicate dates in candidate as well
    dup_cand = pl.concat([cand, _series(a[:15])])
    expected_dup_cand = _reference_correlation_check(dup_cand, 2.0, others)
    got_dup_cand = correlation_check(dup_cand, 2.0, PoolCorrIndex(others))
    assert got_dup_cand.passed == expected_dup_cand.passed
    assert got_dup_cand.max_corr_id == expected_dup_cand.max_corr_id
    assert got_dup_cand.max_corr == pytest.approx(expected_dup_cand.max_corr, abs=1e-12)


def test_pool_corr_index_summarize_subset_ids():
    a = _rand(50, 300)
    b = _rand(51, 300)
    idx = PoolCorrIndex({"P000001": (_series(b), 2.0), "P000002": (_series(a), 2.0)})
    corrs = idx.corrs(_series(a))
    sub_res = idx.summarize(corrs, 2.0, ids=("P000001",))
    assert sub_res.passed and sub_res.max_corr_id == "P000001" and sub_res.max_corr < 0.7
    full_res = idx.summarize(corrs, 2.0)
    assert not full_res.passed and full_res.max_corr_id == "P000002" and full_res.blocking == ["P000002"]


def test_pool_corr_index_exclude_matches_raw_mapping_bit_for_bit(tmp_path, monkeypatch):
    days = _days(350)
    a = _rand(60, 350)
    b = a * 0.8 + 0.2 * _rand(61, 350)
    c = _rand(62, 350)
    # P000001 has extra dates not present in P000002; P000003 has duplicate dates (fallback)
    p1 = pl.DataFrame({"date": _days(370), "pnl": [float(v) for v in _rand(63, 370)]})
    p2 = pl.DataFrame({"date": days, "pnl": [float(v) for v in b]})
    p3 = pl.concat([_series(c[:260]), _series(c[:15])])
    others = {"P000001": (p1, 2.0), "P000002": (p2, 2.0), "P000003": (p3, 2.0)}

    idx = PoolCorrIndex(others)
    init_calls = [0]
    orig_init = PoolCorrIndex.__init__
    monkeypatch.setattr(PoolCorrIndex, "__init__", lambda self, o: init_calls.__setitem__(0, init_calls[0] + 1) or orig_init(self, o))

    for target in ("P000001", "P000002", "P000003"):
        cand = others[target][0]
        raw_without = {k: v for k, v in others.items() if k != target}
        init_calls[0] = 0
        got = correlation_check(cand, 2.0, idx, exclude=target)
        assert init_calls[0] == 0  # no rebuild
        expected = PoolCorrIndex(raw_without).check(cand, 2.0)
        assert got == expected  # bit-for-bit identical CorrResult

        # Candidate with duplicate dates also excludes target identically
        dup_cand = pl.concat([_series(a[:260]), _series(a[:10])])
        init_calls[0] = 0
        got_dup = correlation_check(dup_cand, 2.0, idx, exclude=target)
        assert init_calls[0] == 0
        assert got_dup == PoolCorrIndex(raw_without).check(dup_cand, 2.0)

    # Sole member excluded returns empty CorrResult
    solo = PoolCorrIndex({"P000001": (_series(a), 2.0)})
    init_calls[0] = 0
    res_solo = correlation_check(_series(a), 2.0, solo, exclude="P000001")
    assert init_calls[0] == 0
    assert res_solo == CorrResult(passed=True, max_corr=None, max_corr_id=None, blocking=[])

    # admit with prebuilt PoolCorrIndex excludes self without rebuilding
    pool = Pool(tmp_path)
    m1 = _add(pool, "a", _rand(70), sharpe=2.0)
    pool.set_status(m1, "pooled")
    new = _add(pool, "b", _rand(71), sharpe=2.0)
    admit_idx = PoolCorrIndex(pool_pnls(pool, {"pooled", "candidate"}))
    assert new in admit_idx
    init_calls[0] = 0
    admit_res = admit(pool, new, others=admit_idx)
    assert init_calls[0] == 0
    assert admit_res.passed and admit_res.max_corr_id == m1 and pool.get(new).status == "pooled"


def test_pool_corr_index_incremental_add_matches_full_rebuild():
    days = _days(350, date(2020, 1, 1))
    a = _rand(80, 350)
    b = a * 0.75 + 0.25 * _rand(81, 350)
    c = _rand(82, 350)
    d_vals = _rand(83, 400)

    # Subset grid with non-finite values
    sub_idx = [i for i in range(350) if i % 11 != 0]
    sub_vals: list[float | None] = [float(c[i]) for i in sub_idx]
    sub_vals[3] = float("nan")
    sub_vals[7] = float("inf")
    sub_vals[11] = None
    sub_df = pl.DataFrame({"date": [days[i] for i in sub_idx], "pnl": sub_vals})

    # Expanded date grid (starts earlier, ends later)
    exp_days = _days(400, date(2019, 12, 1))
    exp_df = pl.DataFrame({"date": exp_days, "pnl": [float(v) for v in d_vals]})

    # Short (< MIN_OVERLAP) series
    short_df = _series(_rand(84, 100), date(2020, 1, 1))

    # Duplicate-date fallback series
    dup_df = pl.concat([_series(b[:260]), _series(b[:15])])

    members = [
        ("P000001", _series(a), 2.0),          # first dense member
        ("P000002", _series(b), 2.1),          # identical date grid
        ("P000003", sub_df, 1.9),              # subset grid + non-finite values
        ("P000004", exp_df, 2.2),              # expanded date grid
        ("P000005", short_df, 1.5),            # < MIN_OVERLAP
        ("P000006", dup_df, 2.0),              # duplicate-date fallback
        ("P000007", exp_df, 2.3),              # identical to expanded grid
    ]

    cand = _series(a * 0.6 + 0.4 * _rand(85, 350))
    cand_dup = pl.concat([cand.head(260), cand.head(10)])

    inc = PoolCorrIndex({})
    raw: dict[str, tuple[pl.DataFrame, float]] = {}
    for pid, pnl, sharpe in members:
        inc.add(pid, pnl, sharpe)
        raw[pid] = (pnl, sharpe)
        rebuilt = PoolCorrIndex(raw)
        assert inc.corrs(cand) == rebuilt.corrs(cand)
        assert inc.check(cand, 2.0) == rebuilt.check(cand, 2.0)
        assert inc.check(cand_dup, 2.0) == rebuilt.check(cand_dup, 2.0)

    # remove() matches full rebuild without that member
    inc.remove("P000002")
    del raw["P000002"]
    assert inc.check(cand, 2.0) == PoolCorrIndex(raw).check(cand, 2.0)


def test_pool_corr_index_slice_cache_hits_and_eviction(monkeypatch):
    import alphalab.brain.pool.admission as admission_mod

    n = 1500
    days = _days(n, date(2019, 1, 1))
    others = {f"P{i:06d}": (pl.DataFrame({"date": days, "pnl": [float(v) for v in _rand(100 + i, n)]}), 2.0) for i in range(6)}
    idx = PoolCorrIndex(others)
    assert idx._all_finite is True
    assert idx._slice_cache == {}

    center_calls = [0]
    orig_center = admission_mod._unit_center_rows

    def spy_center(Y):
        center_calls[0] += 1
        return orig_center(Y)

    monkeypatch.setattr(admission_mod, "_unit_center_rows", spy_center)

    cands = [pl.DataFrame({"date": days, "pnl": [float(v) for v in _rand(200 + i, n)]}) for i in range(5)]
    first = idx.corrs(cands[0])
    assert center_calls[0] == 1
    assert len(idx._slice_cache) == 1

    # Repeated candidates over the same contiguous window hit the slice cache
    for cand in cands[1:]:
        got = idx.corrs(cand)
        expected = _reference_correlation_check(cand, 2.0, others)
        assert max(got.values()) == pytest.approx(expected.max_corr, abs=1e-12)
    assert center_calls[0] == 1

    # A different window_years populates a second cache entry and also hits on repeat
    idx.corrs(cands[0], window_years=2)
    assert center_calls[0] == 2
    assert len(idx._slice_cache) == 2
    idx.corrs(cands[1], window_years=2)
    assert center_calls[0] == 2

    # Non-contiguous candidate dates bypass the slice cache and stay accurate
    gap_idx = [i for i in range(n) if i % 13 != 0]
    gap_cand = pl.DataFrame({"date": [days[i] for i in gap_idx], "pnl": [float(v) for v in _rand(300, len(gap_idx))]})
    got_gap = idx.check(gap_cand, 2.0)
    exp_gap = _reference_correlation_check(gap_cand, 2.0, others)
    assert got_gap.max_corr_id == exp_gap.max_corr_id
    assert got_gap.max_corr == pytest.approx(exp_gap.max_corr, abs=1e-12)
    assert len(idx._slice_cache) == 2

    # Cache size stays bounded by _SLICE_CACHE_MAX
    for shift in range(admission_mod._SLICE_CACHE_MAX + 3):
        sub_days = days[shift:shift + 400]
        sub_cand = pl.DataFrame({"date": sub_days, "pnl": [float(v) for v in _rand(400 + shift, 400)]})
        idx.corrs(sub_cand, window_years=10)
    assert len(idx._slice_cache) <= admission_mod._SLICE_CACHE_MAX


def test_pool_corr_index_slice_cache_invalidation_on_add_and_remove():
    days = _days(350, date(2020, 1, 1))
    a, b, c = _rand(110, 350), _rand(111, 350), _rand(112, 350)
    cand = _series(a * 0.5 + 0.5 * _rand(113, 350))

    raw: dict[str, tuple[pl.DataFrame, float]] = {
        "P000001": (_series(a), 2.0),
        "P000002": (_series(b), 2.0),
    }
    idx = PoolCorrIndex(raw)
    assert idx._all_finite is True
    assert idx.corrs(cand) == PoolCorrIndex(raw).corrs(cand)
    assert len(idx._slice_cache) == 1

    # Adding a short (< MIN_OVERLAP) or duplicate-date fallback member does not alter _matrix
    short_df = _series(_rand(114, 100))
    idx.add("P000003", short_df, 1.5)
    raw["P000003"] = (short_df, 1.5)
    assert idx._all_finite is True
    assert len(idx._slice_cache) == 1
    assert idx.corrs(cand) == PoolCorrIndex(raw).corrs(cand)

    # Adding an identical-grid member keeps _all_finite=True and invalidates stale cached slices
    idx.add("P000004", _series(c), 2.1)
    raw["P000004"] = (_series(c), 2.1)
    assert idx._all_finite is True
    assert idx._slice_cache == {}
    assert idx.corrs(cand) == PoolCorrIndex(raw).corrs(cand)
    assert len(idx._slice_cache) == 1

    # Adding a subset-grid member flips _all_finite to False and clears the cache
    sub_df = pl.DataFrame({"date": days[:300], "pnl": [float(v) for v in _rand(115, 300)]})
    idx.add("P000005", sub_df, 1.8)
    raw["P000005"] = (sub_df, 1.8)
    assert idx._all_finite is False
    assert idx._slice_cache == {}
    assert idx.corrs(cand) == PoolCorrIndex(raw).corrs(cand)
    assert idx._slice_cache == {}

    # Removing the ragged member restores _all_finite=True and re-enables slice caching
    idx.remove("P000005")
    del raw["P000005"]
    assert idx._all_finite is True
    assert idx._slice_cache == {}
    assert idx.corrs(cand) == PoolCorrIndex(raw).corrs(cand)
    assert len(idx._slice_cache) == 1

    # Adding an expanded-grid member flips _all_finite to False and clears the cache
    exp_days = _days(380, date(2019, 12, 1))
    exp_df = pl.DataFrame({"date": exp_days, "pnl": [float(v) for v in _rand(116, 380)]})
    idx.add("P000006", exp_df, 2.2)
    raw["P000006"] = (exp_df, 2.2)
    assert idx._all_finite is False
    assert idx._slice_cache == {}
    assert idx.corrs(cand) == PoolCorrIndex(raw).corrs(cand)

    # Overwriting an existing member clears the cache and reflects updated PnL
    idx.remove("P000006")
    del raw["P000006"]
    idx.corrs(cand)
    assert len(idx._slice_cache) == 1
    replacement = _series(_rand(117, 350))
    idx.add("P000001", replacement, 2.5)
    raw["P000001"] = (replacement, 2.5)
    assert idx._slice_cache == {}
    assert idx.corrs(cand) == PoolCorrIndex(raw).corrs(cand)


def test_pool_corr_index_cached_exclude_and_zero_variance_parity():
    a, b = _rand(120, 300), _rand(121, 300)
    const = np.full(300, 7.0)
    others = {
        "P000001": (_series(a), 2.0),
        "P000002": (_series(b), 2.0),
        "P000003": (_series(const), 2.0),
    }
    idx = PoolCorrIndex(others)
    assert idx._all_finite is True

    cand = _series(a * 0.7 + 0.3 * b)
    corrs_all = idx.corrs(cand)
    assert corrs_all["P000003"] == 0.0
    assert len(idx._slice_cache) == 1

    # Constant candidate returns 0.0 for all members on cached path
    corrs_const_cand = idx.corrs(_series(const))
    assert corrs_const_cand == {"P000001": 0.0, "P000002": 0.0, "P000003": 0.0}

    # Exclude parity on cached path matches full rebuild bit-for-bit
    for target in ("P000001", "P000002", "P000003"):
        raw_without = {k: v for k, v in others.items() if k != target}
        assert idx.corrs(cand, exclude=target) == PoolCorrIndex(raw_without).corrs(cand)
        assert idx.check(cand, 2.0, exclude=target) == PoolCorrIndex(raw_without).check(cand, 2.0)

    # Excluding the sole indexed member when a fallback member also exists returns only the fallback member
    dup_df = pl.concat([_series(b[:260]), _series(b[:10])])
    mixed = {"P000001": (_series(a), 2.0), "P000002": (dup_df, 2.0)}
    mixed_idx = PoolCorrIndex(mixed)
    assert mixed_idx._all_finite is True
    assert mixed_idx.corrs(cand, exclude="P000001") == PoolCorrIndex({"P000002": (dup_df, 2.0)}).corrs(cand)


def test_pool_corr_index_cached_skips_recentering_and_matches_uncached(monkeypatch):
    from alphalab.brain.pool import admission as adm_mod

    n_days, n_members, n_cands = 600, 100, 15
    days = _days(n_days, date(2020, 1, 1))
    rng = np.random.default_rng(777)
    others = {f"P{i:06d}": (pl.DataFrame({"date": days, "pnl": rng.normal(size=n_days)}), 2.0) for i in range(n_members)}
    cands = [pl.DataFrame({"date": days, "pnl": rng.normal(size=n_days)}) for _ in range(n_cands)]

    calls = 0
    real_center = adm_mod._unit_center_rows

    def counting_center(arr):
        nonlocal calls
        calls += 1
        return real_center(arr)

    monkeypatch.setattr(adm_mod, "_unit_center_rows", counting_center)

    idx = PoolCorrIndex(others)
    warm = idx.corrs(cands[0])
    assert calls == 1

    calls = 0
    cached_results = [idx.corrs(c) for c in cands]
    assert calls == 0

    idx._all_finite = False
    uncached_results = [idx.corrs(c) for c in cands]
    assert calls == n_cands

    assert cached_results[0] == warm
    for got, ref in zip(cached_results, uncached_results):
        assert got == ref


def test_pool_corr_index_exclude_matches_rebuild_bit_exact():
    from hypothesis import given, settings, strategies as st

    days = _days(300, date(2020, 1, 1))

    @settings(max_examples=25, deadline=None)
    @given(
        n_members=st.integers(min_value=2, max_value=12),
        excl_ratio=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        seed=st.integers(min_value=0, max_value=10_000),
    )
    def _check(n_members: int, excl_ratio: float, seed: int) -> None:
        rng = np.random.default_rng(seed)
        others = {
            f"P{i:06d}": (pl.DataFrame({"date": days, "pnl": rng.normal(size=300)}), 2.0)
            for i in range(n_members)
        }
        cand = pl.DataFrame({"date": days, "pnl": rng.normal(size=300)})
        excl_idx = min(n_members - 1, int(excl_ratio * n_members))
        target = f"P{excl_idx:06d}"
        without = {k: v for k, v in others.items() if k != target}

        idx = PoolCorrIndex(others)
        rebuilt = PoolCorrIndex(without)
        assert idx.corrs(cand, exclude=target) == rebuilt.corrs(cand)
        assert idx.check(cand, 2.0, exclude=target) == rebuilt.check(cand, 2.0)

    _check()


