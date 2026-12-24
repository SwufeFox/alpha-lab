from __future__ import annotations

import math
import re
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from hypothesis import example, given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from alphalab.brain.checks import CheckLine, CheckReport
from alphalab.brain.pool import export
from alphalab.brain.pool.registry import Pool, PoolEntry
from alphalab.brain.repair.journal import RepairJournal
from alphalab.sim.metrics import Metrics
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore
from tests.unit.sim.conftest import put_matrix, put_universe, write_calendar

_PATH = {"candidate": [], "pooled": ["pooled"],
         "submitted": ["pooled", "handed_off", "brain_checked", "submitted"]}


def _m(sharpe=2.0, fitness=1.5, returns=0.1, turnover=0.3, drawdown=0.05) -> Metrics:
    return Metrics(sharpe=sharpe, returns=returns, turnover=turnover, fitness=fitness, drawdown=drawdown,
                   margin_bps=12.0, long_count=900.0, short_count=880.0, days=2500)


def _pnl(seed: int, n: int = 300) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    return pl.DataFrame({"date": [date(2022, 1, 1) + timedelta(days=i) for i in range(n)],
                         "pnl": rng.normal(size=n).tolist()})


def _add(pool: Pool, expr: str, sharpe=2.0, fitness=1.5, trials=1, status="pooled", seed=1, card_id=None) -> str:
    rep = CheckReport([CheckLine("sharpe", True, sharpe, 1.58, "ok")], True, "")
    pid = pool.add_candidate(expr, SimSettings(), "why", ["close"], card_id, _pnl(seed), _pnl(seed + 100),
                             _m(sharpe, fitness), _m(1.0), rep, trials)
    for s in _PATH[status]:
        pool.set_status(pid, s)
    return pid


def test_score_formula(tmp_path):
    pool = Pool(tmp_path)
    e = pool.get(_add(pool, "a", sharpe=2.0, fitness=1.5, trials=3))
    base = (2.0 - 1.58) / 1.58 + 0.5 - 0.05 * math.log(4)
    assert export.score(e, None) == pytest.approx(base)
    assert export.score(e, 0.2) == pytest.approx(base)  # below 0.3: no penalty
    assert export.score(e, 0.5) == pytest.approx(base - 0.2)


def test_today_ranks_ties_and_filters(tmp_path):
    pool = Pool(tmp_path)
    lo = _add(pool, "lo", sharpe=1.7, seed=1)
    hi = _add(pool, "hi", sharpe=2.5, seed=2)
    tie1 = _add(pool, "tie1", sharpe=2.0, seed=3)
    tie2 = _add(pool, "tie2", sharpe=2.0, seed=4)
    _add(pool, "cand", sharpe=9.0, status="candidate", seed=5)
    assert [e.pool_id for e in export.today(pool, 10)] == [hi, tie1, tie2, lo]
    assert [e.pool_id for e in export.today(pool, 2)] == [hi, tie1]
    assert all(e.status == "pooled" for e in export.today(pool))  # today() itself does not mark; the CLI does


def test_today_penalizes_recent_repairs_on_existing_pool_entries(tmp_path):
    pool = Pool(tmp_path / "pool")
    repaired = _add(pool, "close", sharpe=2.04, card_id="card")
    other = _add(pool, "open", sharpe=2.0)
    previous = _add(pool, "high", sharpe=1.8, card_id="old", trials=5)
    same_card = _add(pool, "low", sharpe=1.7, card_id="card", trials=2)
    assert [entry.pool_id for entry in export.today(pool)] == [repaired, other, previous, same_card]
    journal = RepairJournal(tmp_path)
    journal.record_evaluation("card", "base", budget=4)
    journal.record_evaluation("old", "base", budget=1)
    for i in range(3):
        journal.begin_repair("card", str(i), budget=4, max_repairs=3, calibration_id="test",
                             context_key="state", rule_id="increase_decay", details={})
    ranked = export.today(pool)
    assert [(entry.pool_id, entry.trial_count) for entry in ranked] == [
        (other, 1), (repaired, 4), (previous, 5), (same_card, 4),
    ]
    assert pool.get(repaired).trial_count == 1 and pool.get(same_card).trial_count == 2


def test_today_penalizes_correlation_with_submitted(tmp_path):
    pool = Pool(tmp_path)
    sub = _add(pool, "sub", seed=1, status="submitted")
    twin = _add(pool, "twin", sharpe=2.5, seed=1)  # identical PnL to the submitted alpha: corr 1.0
    other = _add(pool, "other", sharpe=2.2, seed=2)
    assert export.max_corr_to_submitted(pool, pool.get(twin)) == pytest.approx(1.0)
    assert [e.pool_id for e in export.today(pool)] == [other, twin]
    assert sub not in [e.pool_id for e in export.today(pool)]


def test_format_entry_exact(tmp_path):
    pool = Pool(tmp_path)
    rep = CheckReport([], True, "")
    pid = pool.add_candidate("rank(close)", SimSettings(decay=4), "reversal", ["close"], None, _pnl(1), _pnl(2),
                             _m(2.0, 1.5, returns=0.123, turnover=0.456, drawdown=0.0789),
                             _m(1.0, returns=0.05), rep, 1)
    pool.set_correlation(pid, 0.42, "P000007")
    head = [
        "P000001  score 0.73",
        "Expression:",
        "rank(close)",
        "Settings:",
        "Region: USA",
        "Universe: TOP3000",
        "Delay: 1",
        "Decay: 4",
        "Neutralization: Market",
        "Truncation: 0.08",
        "Pasteurization: On",
        "NaN Handling: Off",
        "Unit Handling: Verify",
        "Why: reversal",
    ]
    is_line = "Local IS 2014–2023: Sharpe 2.00 | Fitness 1.50 | Turnover 45.6% | Returns 12.3% | Drawdown 7.9% | "
    os_line = "Local OS 2024–: Sharpe 1.00 | Turnover 30.0% | Returns 5.0%"
    assert export.format_entry(pool.get(pid)) == "\n".join(head + [is_line + "Max corr 0.42 (P000007)", os_line])
    pool.set_correlation(pid, None, None)
    assert export.format_entry(pool.get(pid)) == "\n".join(head + [is_line + "Max corr n/a", os_line])


# -- numbers that are not finite (ENG-259) --------------------------------------------------------------------------
# A shortlist entry whose held-out run did not run (``search.holdout.measure``) is pooled with NaN OS metrics and no
# OS sessions; ``format_entry`` printed "Sharpe nan | Returns nan%" for it. The property covers the whole class: no
# metric, score or correlation, finite or not, ever prints as nan or inf, and an OS without sessions says so.

ANY = st.floats(allow_nan=True, allow_infinity=True)
NAN = Metrics(*([math.nan] * 8), days=0)  # what measure pools for an entry without a held-out run


def _entry(is_m: Metrics, os_m: Metrics, trials: int = 1, corr: float | None = None) -> PoolEntry:
    return PoolEntry("P000001", "rank(close)", SimSettings(), "why", ["close"], None, "pooled", trials, is_m, os_m,
                     CheckReport([], True, ""), corr, None if corr is None else "P000002", None,
                     "2026-12-08T00:00:00+00:00")


@st.composite
def entries(draw) -> PoolEntry:
    def m(days):
        return Metrics(*(draw(ANY) for _ in range(8)), days=draw(days))

    return _entry(m(st.integers(1, 5000)), m(st.integers(0, 5000)), draw(st.integers(0, 10 ** 6)),
                  draw(st.one_of(st.none(), ANY)))


@example(e=_entry(_m(), NAN), to_submitted=None)
@given(e=entries(), to_submitted=st.one_of(st.none(), ANY))
@hyp_settings(max_examples=200, deadline=None)
def test_format_entry_never_prints_a_number_that_is_not_finite(e, to_submitted):
    head, *_, is_line, os_line = export.format_entry(e, to_submitted).splitlines()
    numbers = " ".join((head, is_line, os_line)).lower()  # the settings block says "NaN Handling"
    assert not set(re.findall(r"[a-z]+", numbers)) & {"nan", "inf", "infinity"}
    o, i = e.os_metrics, e.is_metrics
    if o.days == 0:
        assert os_line == "Local OS 2024–: no held-out run"
    else:
        assert os_line.startswith("Local OS 2024–: Sharpe ") and " | Turnover " in os_line
        assert ("Sharpe n/a" in os_line) == (not math.isfinite(o.sharpe))
        assert ("Turnover n/a" in os_line) == (not math.isfinite(100 * o.turnover))
    assert ("Sharpe n/a" in is_line) == (not math.isfinite(i.sharpe))
    if math.isfinite(i.sharpe):
        assert f"Sharpe {i.sharpe:.2f} |" in is_line


@pytest.fixture
def store(tmp_path):
    d = [x for x in pl.date_range(date(2013, 1, 1), date(2024, 6, 28), "1d", eager=True).to_list()
         if x.weekday() < 5]
    secs = tuple(range(1, 7))
    rng = np.random.default_rng(0)
    root = tmp_path / "lake"
    write_calendar(root, d)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(d), 6)), axis=0))
    for name, mat in {"close": px, "open": px * (1 + rng.normal(0, 0.003, px.shape)),
                      "returns": rng.normal(0, 0.01, px.shape)}.items():
        put_matrix(root, name, d, mat.tolist(), secs)
    put_matrix(root, "adjfactor", d, [[1.0 if day.year < 2024 else 1.0 + sid / 10 for sid in secs]
                                     for day in d], secs)
    for u in ("top3000", "top1000", "top500"):
        put_universe(root, u, [(x, s) for x in d for s in secs])
    return FeatureStore(root)


def test_evaluate_and_add_end_to_end(store, tmp_path):
    pool = Pool(tmp_path / "pool")
    conv = Conventions(booksize=1e6, excluded_windows=())
    pid, report, corr = export.evaluate_and_add("rank(close - open)", SimSettings(), "smoke", store, conv, pool,
                                                trial_count=4)
    e = pool.get(pid)
    assert e.settings == SimSettings() and e.trial_count == 4 and e.fields == ["close", "open"]
    assert e.checks == report and e.status in ("pooled", "rejected")
    assert {ln.name for ln in report.lines} >= {"sub_TOP1000", "sub_TOP500", "correlation", "ladder"}
    is_pnl, os_pnl = pool.pnl(pid, "IS"), pool.pnl(pid, "OS")
    assert (is_pnl["date"].min(), is_pnl["date"].max()) == (date(2014, 1, 1), date(2023, 12, 29))
    assert os_pnl["date"].min() == date(2024, 1, 1) and os_pnl["date"].max() == date(2024, 6, 28)
    assert e.is_metrics.days == is_pnl.height and e.os_metrics.days == os_pnl.height
    assert corr.max_corr is None and e.max_corr is None  # empty pool
    # IS metrics ignore the next session and use only corporate actions through 2023.
    from alphalab.sim.engine import simulate
    from alphalab.sim.metrics import metrics

    with_future = simulate("rank(close - open)", SimSettings(), store, conv)
    assert with_future.pnl_extended.height == with_future.pnl.height + 1
    is_store = store.as_of(date(2023, 12, 31))
    is_res = simulate("rank(close - open)", SimSettings(), is_store, conv, include_next_session=False)
    assert e.is_metrics == metrics(is_res) != metrics(with_future, extended=False)
    sub = next(ln for ln in report.lines if ln.name == "sub_TOP1000")
    assert sub.value == metrics(simulate("rank(close - open)", SimSettings(), is_store, conv,
                                         universe_override="TOP1000"), extended=False).sharpe
    # re-adding the same expression+settings returns the existing id without re-admitting
    again, _, _ = export.evaluate_and_add("rank(close - open)", SimSettings(), "again", store, conv, pool)
    assert again == pid and pool.get(pid).status == e.status
    # the dates given are not part of the identity: the stored settings are the IS settings simulated
    other, _, _ = export.evaluate_and_add("rank(close - open)", SimSettings(startDate="2019-01-01",
                                          endDate="2020-06-30"), "dates", store, conv, pool)
    assert other == pid


def test_evaluate_and_add_stores_is_settings(store, tmp_path):
    pool = Pool(tmp_path / "pool")
    conv = Conventions(booksize=1e6, excluded_windows=())
    given = SimSettings(decay=2, startDate="2019-01-01", endDate="2020-06-30")
    pid, _, _ = export.evaluate_and_add("rank(close - open)", given, "why", store, conv, pool)
    assert pool.get(pid).settings == SimSettings(decay=2, startDate="2014-01-01", endDate="2023-12-31")


@pytest.mark.parametrize(("os_adjfactor", "os_returns", "expected_os_pnl"), [
    ([1.0, 1.0], [0.16, 0.04], [8.0, 2.0]),
    ([4.0, 1.0], [0.20, -0.10], [-10.0, 5.0]),
])
def test_pool_is_metrics_are_invariant_to_holdout_pnl_and_split(tmp_path, os_adjfactor, os_returns, expected_os_pnl):
    days = [date(2023, 12, d) for d in (22, 26, 27, 28, 29)] + [date(2024, 1, d) for d in (2, 3)]
    ids = (1, 2)
    write_calendar(tmp_path, days)
    put_matrix(tmp_path, "close", days, [[10.0, 20.0]] * len(days), ids)
    put_matrix(tmp_path, "adjfactor", days, [[1.0, 1.0]] * 5 + [os_adjfactor] * 2, ids)
    put_matrix(tmp_path, "returns", days, [[0.0, value] for value in (0.0, 0.0, 0.02, -0.04, 0.08, *os_returns)], ids)
    for universe in ("TOP3000", "TOP1000", "TOP500"):
        put_universe(tmp_path, universe, [(day, sid) for day in days for sid in ids])

    pool = Pool(tmp_path / "pool")
    settings = SimSettings(truncation=0.0, startDate="2019-01-01", endDate="2020-12-31")
    conv = Conventions(booksize=100, annualization=4, excluded_windows=())
    pid, report, _ = export.evaluate_and_add("close", settings, "why", FeatureStore(tmp_path), conv, pool)
    entry = pool.get(pid)
    # The delayed market-neutralized IS portfolio holds -$50 and +$50 once established.
    # Five PnLs sum to $3 with sample variance 4.8, against $100 traded and a $50 side of the book.
    sharpe = 1.2 / math.sqrt(4.8)
    assert entry.settings == SimSettings(truncation=0.0)
    assert pool.pnl(pid, "IS").rows() == list(zip(days[:5], [0.0, 0.0, 1.0, -2.0, 4.0], strict=True))
    for field, expected in {"sharpe": sharpe, "returns": 0.048, "turnover": 0.2,
                            "fitness": sharpe * math.sqrt(0.24), "drawdown": 0.04, "margin_bps": 300,
                            "long_count": 0.8, "short_count": 0.8, "days": 5}.items():
        assert getattr(entry.is_metrics, field) == pytest.approx(expected), field
    sub_sharpes = {line.name: line.value for line in report.lines if line.name.startswith("sub_")}
    assert sub_sharpes == pytest.approx({"sub_TOP1000": sharpe, "sub_TOP500": sharpe})
    assert pool.pnl(pid, "OS").rows() == list(zip(days[5:], expected_os_pnl, strict=True))
    assert entry.os_metrics.returns == pytest.approx(sum(expected_os_pnl) / 25)


def test_today_preloads_submitted_pnls_once(tmp_path, monkeypatch):
    pool = Pool(tmp_path)
    pooled_ids = [_add(pool, f"pooled_{i}", sharpe=1.8 + 0.1 * i, seed=i + 1) for i in range(6)]
    submitted_ids = [_add(pool, f"sub_{i}", sharpe=2.0 + 0.1 * i, seed=50 + i, status="submitted") for i in range(4)]

    pnl_calls = []
    conn_calls = [0]
    orig_pnl, orig_conn = Pool.pnl, Pool._conn
    monkeypatch.setattr(Pool, "pnl", lambda self, pid, w: pnl_calls.append((pid, w)) or orig_pnl(self, pid, w))
    monkeypatch.setattr(Pool, "_conn", lambda self, *a, **kw: conn_calls.__setitem__(0, conn_calls[0] + 1) or orig_conn(self, *a, **kw))

    scored = export.today_scored(pool, n=3)
    assert len(scored) == 3
    assert len(pnl_calls) <= len(pooled_ids) + len(submitted_ids)
    assert len(set(pnl_calls)) == len(pnl_calls)  # each member read at most once
    assert conn_calls[0] <= 2  # pooled members + submitted members

    # Verify equivalence with uncached max_corr_to_submitted
    for entry, corr in scored:
        assert corr == pytest.approx(export.max_corr_to_submitted(pool, entry))

    # Verify preloaded submitted mapping excludes self and does not re-read self PnL
    pnl_calls.clear()
    preloaded = export.pool_pnls(pool, {"submitted"})
    pnl_calls.clear()
    sub_entry = pool.get(submitted_ids[0])
    corr_preloaded = export.max_corr_to_submitted(pool, sub_entry, submitted=preloaded)
    assert pnl_calls == []
    assert corr_preloaded == pytest.approx(export.max_corr_to_submitted(pool, sub_entry))


def test_evaluate_and_add_loads_pool_pnls_once(store, tmp_path, monkeypatch):
    pool = Pool(tmp_path / "pool")
    existing = [_add(pool, f"existing_{i}", sharpe=2.0, seed=i + 1) for i in range(3)]
    conv = Conventions(booksize=1e6, excluded_windows=())

    pool_pnls_calls = [0]
    pnl_calls = []
    orig_pool_pnls = export.pool_pnls
    orig_pnl = Pool.pnl

    def count_pool_pnls(*args, **kwargs):
        pool_pnls_calls[0] += 1
        return orig_pool_pnls(*args, **kwargs)

    monkeypatch.setattr(export, "pool_pnls", count_pool_pnls)
    monkeypatch.setattr("alphalab.brain.pool.admission.pool_pnls", count_pool_pnls)
    monkeypatch.setattr(Pool, "pnl", lambda self, pid, w: pnl_calls.append((pid, w)) or orig_pnl(self, pid, w))

    pid, _, _ = export.evaluate_and_add("rank(close - open)", SimSettings(), "smoke", store, conv, pool)
    assert pool_pnls_calls[0] == 1
    existing_reads = [p for p, w in pnl_calls if p in existing]
    assert len(existing_reads) == len(existing)
    assert set(existing_reads) == set(existing)
    assert pool.get(pid).status in ("pooled", "rejected")


def test_evaluate_and_add_skips_weights_and_preserves_checks(store, tmp_path, monkeypatch):
    conv = Conventions(booksize=1e6, excluded_windows=())
    orig_sim = export.simulate
    seen: list[tuple[bool, list[str]]] = []

    def spy_sim(*args, **kwargs):
        res = orig_sim(*args, **kwargs)
        seen.append((kwargs.get("keep_weights", True), res.weights.columns))
        return res

    monkeypatch.setattr(export, "simulate", spy_sim)
    _, report_fast, _ = export.evaluate_and_add("rank(close - open)", SimSettings(), "fast", store, conv,
                                                Pool(tmp_path / "p_fast"))
    assert seen and all(kw is False and cols == ["date"] for kw, cols in seen)

    monkeypatch.setattr(export, "simulate", lambda *a, **kw: orig_sim(*a, **{**kw, "keep_weights": True}))
    _, report_wide, _ = export.evaluate_and_add("rank(close - open)", SimSettings(), "wide", store, conv,
                                                Pool(tmp_path / "p_wide"))
    assert report_fast == report_wide


def test_today_scored_and_evaluate_and_add_build_corr_index_once(store, tmp_path, monkeypatch):
    from alphalab.brain.pool.admission import PoolCorrIndex

    pool = Pool(tmp_path / "pool")
    pooled_ids = [_add(pool, f"pooled_{i}", sharpe=1.8 + 0.1 * i, seed=i + 1) for i in range(6)]
    submitted_ids = [_add(pool, f"sub_{i}", sharpe=2.0 + 0.1 * i, seed=50 + i, status="submitted") for i in range(4)]

    init_calls = [0]
    pnl_calls = []
    orig_init, orig_pnl = PoolCorrIndex.__init__, Pool.pnl
    monkeypatch.setattr(PoolCorrIndex, "__init__", lambda self, o: init_calls.__setitem__(0, init_calls[0] + 1) or orig_init(self, o))
    monkeypatch.setattr(Pool, "pnl", lambda self, pid, w: pnl_calls.append((pid, w)) or orig_pnl(self, pid, w))

    # today_scored builds PoolCorrIndex once across all pooled entries
    scored = export.today_scored(pool, n=6)
    assert len(scored) == 6
    assert init_calls[0] == 1
    assert len(set(pnl_calls)) == len(pnl_calls)

    # max_corr_to_submitted with PoolCorrIndex excludes self without rebuilding or re-reading self PnL
    sub_idx = PoolCorrIndex(export.pool_pnls(pool, {"submitted"}))
    init_calls[0] = 0
    pnl_calls.clear()
    sub_entry = pool.get(submitted_ids[0])
    corr_idx = export.max_corr_to_submitted(pool, sub_entry, submitted=sub_idx)
    assert init_calls[0] == 0
    assert pnl_calls == []
    assert corr_idx == export.max_corr_to_submitted(pool, sub_entry)

    # evaluate_and_add builds PoolCorrIndex once (shared between correlation_check and admit)
    conv = Conventions(booksize=1e6, excluded_windows=())
    init_calls[0] = 0
    pnl_calls.clear()
    pid, _, _ = export.evaluate_and_add("rank(close - open)", SimSettings(), "smoke", store, conv, pool)
    assert init_calls[0] == 1
    existing = set(pooled_ids) | set(submitted_ids)
    existing_reads = [p for p, _ in pnl_calls if p in existing]
    assert len(existing_reads) == len(existing) and set(existing_reads) == existing
    assert pool.get(pid).status in ("pooled", "rejected")


