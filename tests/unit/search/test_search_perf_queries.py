"""Tests for SQLite secondary indexes, projected RunState queries, incremental run_inputs, and scoped rank_step.

Synthetic fixtures only."""
from __future__ import annotations

import json
import sqlite3
from collections import Counter
from dataclasses import replace
from datetime import date
from unittest.mock import patch

import pytest

from alphalab.brain.checks import CheckLine, CorrResult, load_config
from alphalab.search import holdout as ho
from alphalab.search import run as search_run
from alphalab.search import screening
from alphalab.search.generation import Candidate, Generation, VariantGrid
from alphalab.search.providers import SubscriptionRouter
from alphalab.search.run import (
    REFUSALS,
    SearchPlan,
    _Search,
    _failure,
    revision_feedback,
    run_search,
)
from alphalab.search.run_state import (
    SCHEMA_VERSION,
    Hypothesis,
    IncompatibleCheckpoint,
    RunConfig,
    RunState,
    SnapshotRef,
    trial_key,
)
from alphalab.search.screening import (
    Gate,
    PoolView,
    ScreenResult,
    _InputsTracker,
    _check_run_inputs,
    config_key,
    rank,
    rank_step,
    run_inputs,
)
from alphalab.search.snapshot import SearchSnapshot
from alphalab.sim.metrics import Metrics
from alphalab.sim.settings import SimSettings
from tests.unit.search.test_run import (
    ANSWERS,
    BAD,
    BAD_2,
    BAD_3,
    CARDS,
    GOOD,
    GOOD_2,
    INVALID,
    SMALL,
    FakeProvider,
    Sim,
    answer,
    card,
    router,
)
from tests.unit.search.test_snapshot import build, load

BASE = SimSettings(decay=0, neutralization="MARKET", startDate="2014-01-01", endDate="2023-12-31")


def _snap_ref() -> SnapshotRef:
    return SnapshotRef("syn-perf-snap", {"returns": "etag-r1", "close": "etag-c1"})


def _cfg(run_id: str = "perf-run", hyps: tuple[Hypothesis, ...] | None = None, budget: int = 100) -> RunConfig:
    if hyps is None:
        hyps = (card("H1"), card("H2", fields=("close",)), card("H3", fields=("returns", "close")))
    return RunConfig(run_id=run_id, snapshot=_snap_ref(), hypotheses=hyps, settings=BASE, budget=budget)


def _screen_result(ck: str, pv: PoolView | None = None, sharpe: float = 1.6, passed: bool = True) -> dict:
    m = Metrics(sharpe=sharpe, fitness=1.3 if passed else 0.5, turnover=0.15, returns=0.08, drawdown=0.10,
                margin_bps=12.0, long_count=500.0, short_count=500.0, days=2500)
    lines = (
        CheckLine("max_weight", True, 0.02, 0.10, "ok"),
        CheckLine("weight_count", True, 1000.0, 100.0, "ok"),
        CheckLine("correlation", True, 0.20, 0.70, "ok"),
        CheckLine("sharpe", passed, sharpe, 1.25, "ok" if passed else "low sharpe"),
        CheckLine("ladder", passed, sharpe, 1.25, "ok" if passed else "below ladder"),
        CheckLine("fitness", passed, m.fitness, 1.0, "ok" if passed else "low fitness"),
        CheckLine("turnover", True, 0.15, 0.70, "ok"),
        CheckLine("sub_TOP1000", passed, sharpe, 0.5, "ok" if passed else "weak sub"),
    )
    sr = ScreenResult(
        metrics=m,
        sub_metrics={"TOP1000": m},
        lines=lines,
        status="" if passed else "low sharpe",
        correlation=None if pv is None else CorrResult(True, 0.20, pv.against[0], []),
        max_corr_submitted=None if pv is None else 0.15,
        plateau=CheckLine("ladder", passed, sharpe, 1.06, "ok" if passed else "below plateau"),
        yearly_sharpe=((2019, 1.2), (2020, 1.3), (2021, 1.1), (2022, 1.0), (2023, 1.4)),
        years=Gate("years", True, "0 weak years"),
        first_day=date(2014, 1, 2),
        last_day=date(2023, 12, 29),
        pool_view=pv,
        config_key=ck,
    )
    return sr.to_dict()


@pytest.fixture(scope="module")
def snap(tmp_path_factory):
    root = tmp_path_factory.mktemp("lake-perf")
    build(root)
    return load(root)


# -- secondary indexes & EXPLAIN QUERY PLAN ----------------------------------------------------------------------


def test_secondary_indexes_created_on_new_and_legacy_db(tmp_path):
    expected = {
        "idx_trials_hypothesis_id",
        "idx_trials_status_seq",
        "idx_provider_calls_hyp_attempt_seq",
    }
    cfg = _cfg("idx-new")
    state = RunState.open(cfg, tmp_path)
    assert SCHEMA_VERSION == 1
    with sqlite3.connect(state.path) as c:
        indexes = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        version = c.execute("SELECT schema_version FROM run").fetchone()[0]
    assert expected <= indexes
    assert version == 1

    # Simulate an existing pre-index run.db by dropping the secondary indexes, then reopening.
    with sqlite3.connect(state.path) as c:
        for name in expected:
            c.execute(f"DROP INDEX {name}")
        remaining = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert not (expected & remaining)

    reopened = RunState.open(cfg, tmp_path)
    with sqlite3.connect(reopened.path) as c:
        indexes_after = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert expected <= indexes_after


def test_explain_query_plan_uses_indexes(tmp_path):
    state = RunState.open(_cfg("eqp-run"), tmp_path)
    ck = config_key(load_config())
    state.run_trial("H1", "rank(returns)", BASE, lambda: _screen_result(ck))
    state.record_provider_call("H1", 0, "fake", "invalid_response", {"error": "bad"})
    state.save_generation("H1", 0, "fake", {"template": "rank(returns)", "candidates": []})

    def plan(sql: str, params: tuple = ()) -> str:
        with sqlite3.connect(state.path) as c:
            rows = c.execute(f"EXPLAIN QUERY PLAN {sql}", params).fetchall()
        return " | ".join(str(r[3]) for r in rows)

    p_count = plan("SELECT COUNT(*) FROM trials WHERE hypothesis_id=?", ("H1",))
    assert "idx_trials_hypothesis_id" in p_count

    p_call = plan(
        "SELECT * FROM provider_calls WHERE hypothesis_id=? AND attempt=? AND outcome IN (?,?) ORDER BY seq LIMIT 1",
        ("H1", 0, *REFUSALS),
    )
    assert "idx_provider_calls_hyp_attempt_seq" in p_call
    assert "USE TEMP B-TREE" not in p_call

    p_done = plan(
        "SELECT json_extract(result, '$.pool_view') AS pv, json_extract(result, '$.config_key') AS ck, "
        "MAX(seq) AS max_seq FROM trials WHERE status='done' AND seq > ? GROUP BY pv, ck",
        (0,),
    )
    assert "idx_trials_status_seq" in p_done

    p_running = plan("SELECT MIN(seq) FROM trials WHERE status='running'")
    assert "idx_trials_status_seq" in p_running

    p_gen = plan("SELECT 1 FROM generations WHERE hypothesis_id=? AND attempt=?", ("H1", 0))
    assert "USING COVERING INDEX" in p_gen or "USING INDEX" in p_gen

    p_keys = plan("SELECT * FROM trials WHERE trial_key IN (?,?)", ("k1", "k2"))
    assert "USING INDEX" in p_keys


# -- projected RunState helpers & incremental run_inputs ---------------------------------------------------------


def test_projected_run_state_helpers_and_edge_cases(tmp_path):
    cfg = _cfg("proj-run", budget=600)
    state = RunState.open(cfg, tmp_path)
    ck = config_key(load_config())

    # trial_count counts running, done, and failed per hypothesis
    t1 = state.run_trial("H1", "rank(returns)", BASE, lambda: _screen_result(ck))
    t2 = state.claim("H1", "rank(close)", BASE)
    state.fail(t2.key, "boom")
    t3 = state.claim("H1", "rank(returns + close)", BASE)  # running
    t4 = state.run_trial("H2", "rank(ts_mean(close, 5))", BASE, lambda: _screen_result(ck))
    assert state.trial_count("H1") == 3
    assert state.trial_count("H2") == 1
    assert state.trial_count("H3") == 0

    # trials_by_keys: empty, duplicates, missing keys, seq ordering
    assert state.trials_by_keys([]) == []
    fetched = state.trials_by_keys([t4.key, "missing-key", t1.key, t4.key])
    assert [t.key for t in fetched] == [t1.key, t4.key]

    # trials_by_keys chunking (>500 keys)
    many_keys = [f"nonexistent-{i}" for i in range(520)] + [t2.key, t1.key]
    chunked = state.trials_by_keys(many_keys)
    assert [t.key for t in chunked] == [t1.key, t2.key]

    # has_generation & generation_templates
    assert not state.has_generation("H1", 0)
    state.save_generation("H1", 0, "fake", {"template": "tpl_0", "candidates": []})
    state.save_generation("H1", 1, "fake", {"template": "tpl_1", "candidates": []})
    state.save_generation("H2", 0, "fake", {"template": "other_0", "candidates": []})
    assert state.has_generation("H1", 0)
    assert state.has_generation("H1", 1)
    assert not state.has_generation("H1", 2)
    assert state.generation_templates("H1") == ["tpl_0", "tpl_1"]
    assert state.generation_templates("H1", upto=0) == ["tpl_0"]
    assert state.generation_templates("H1", upto=1) == ["tpl_0", "tpl_1"]
    assert state.generation_templates("H2", upto=1) == ["other_0"]

    # find_provider_call
    assert state.find_provider_call("H1", 0) is None
    assert state.find_provider_call("H1", 0, ()) is None
    state.record_provider_call("H1", 0, "p1", "limit", {"n": 1})
    state.record_provider_call("H1", 0, "p2", "invalid_candidate", {"error": "bad expr"})
    state.record_provider_call("H1", 0, "p3", "invalid_response", {"error": "bad json"})
    first_any = state.find_provider_call("H1", 0)
    assert first_any is not None and first_any["provider"] == "p1" and first_any["outcome"] == "limit"
    first_refusal = state.find_provider_call("H1", 0, REFUSALS)
    assert first_refusal is not None and first_refusal["provider"] == "p2"
    assert first_refusal["outcome"] == "invalid_candidate"
    assert first_refusal["detail"] == {"error": "bad expr"}
    assert state.find_provider_call("H1", 1, REFUSALS) is None


def test_incremental_run_inputs_respects_running_trials_and_catches_mismatch(tmp_path):
    state = RunState.open(_cfg("inc-run"), tmp_path)
    ck1 = config_key(load_config())
    ck2 = "different-config-key"
    tracker = _InputsTracker()

    assert _check_run_inputs(state, tracker) is None
    assert tracker.seq == 0

    t1 = state.run_trial("H1", "rank(returns)", BASE, lambda: _screen_result(ck1))
    assert _check_run_inputs(state, tracker) == (None, ck1)
    assert tracker.seq == t1.seq

    # Claim t2 (leaves it running) and complete t3 (seq > t2.seq).
    t2 = state.claim("H1", "rank(close)", BASE)
    t3 = state.run_trial("H2", "rank(ts_mean(close, 5))", BASE, lambda: _screen_result(ck1))
    assert t2.seq < t3.seq

    # safe_seq must NOT advance past t2.seq - 1 while t2 is still running.
    assert _check_run_inputs(state, tracker) == (None, ck1)
    assert tracker.seq < t2.seq

    # Now complete t2 with a conflicting config_key: incremental check must catch it.
    state.complete(t2.key, _screen_result(ck2))
    with pytest.raises(IncompatibleCheckpoint, match="different pool views or check configs"):
        _check_run_inputs(state, tracker)
    with pytest.raises(IncompatibleCheckpoint, match="different pool views or check configs"):
        run_inputs(state)


# -- zero full-table scans in _Search.step -----------------------------------------------------------------------


def test_search_step_makes_zero_full_table_scans(tmp_path, snap, monkeypatch):
    cfg = RunConfig(
        run_id="no-full-scan",
        snapshot=snap.ref(),
        hypotheses=CARDS,
        settings=BASE,
        budget=60,
    )
    state = RunState.open(cfg, tmp_path)
    plan = SearchPlan(order=tuple(h.hypothesis_id for h in CARDS), revisions=2, variants=4, grid=SMALL)
    answers = {
        "H1": [INVALID, GOOD],
        "H2": [BAD, GOOD_2],
        "H3": [BAD_2, BAD_3, BAD],
    }
    sim = Sim()
    monkeypatch.setattr(SearchSnapshot, "simulate", lambda self, *a, **k: sim(self, *a, **k))

    full_calls = {"trials": 0, "generations_all": 0, "provider_calls": 0, "rank": 0}
    in_step = False
    in_router = False
    orig_step = _Search.step
    orig_generate = SubscriptionRouter.generate_for_run
    orig_trials = RunState.trials
    orig_generations = RunState.generations
    orig_provider_calls = RunState.provider_calls
    orig_rank = screening.rank

    def wrapped_step(self, c):
        nonlocal in_step
        in_step = True
        try:
            return orig_step(self, c)
        finally:
            in_step = False

    def wrapped_generate(self, *args, **kwargs):
        nonlocal in_router
        in_router = True
        try:
            return orig_generate(self, *args, **kwargs)
        finally:
            in_router = False

    def spy_trials(self, hypothesis_id=None):
        if in_step:
            full_calls["trials"] += 1
        return orig_trials(self, hypothesis_id)

    def spy_generations(self, hypothesis_id=None):
        if in_step and hypothesis_id is None:
            full_calls["generations_all"] += 1
        return orig_generations(self, hypothesis_id)

    def spy_provider_calls(self, provider=None):
        if in_step and not in_router:
            full_calls["provider_calls"] += 1
        return orig_provider_calls(self, provider)

    def spy_rank(*args, **kwargs):
        if in_step:
            full_calls["rank"] += 1
        return orig_rank(*args, **kwargs)

    with (
        patch.object(_Search, "step", wrapped_step),
        patch.object(SubscriptionRouter, "generate_for_run", wrapped_generate),
        patch.object(RunState, "trials", spy_trials),
        patch.object(RunState, "generations", spy_generations),
        patch.object(RunState, "provider_calls", spy_provider_calls),
        patch.object(screening, "rank", spy_rank),
    ):
        outcome = run_search(state, snap, router(FakeProvider(answers)), plan)

    assert outcome.status == "finished"
    assert full_calls == {"trials": 0, "generations_all": 0, "provider_calls": 0, "rank": 0}
    assert [s["hypothesis_id"] for s in outcome.shortlist] == ["H1", "H2"]


# -- regression: scoped rank_step matches full-run rank including shared trial_keys ------------------------------


def test_rank_step_matches_full_rank_with_shared_trials(tmp_path, snap, monkeypatch):
    """Two hypotheses share expressions/trial_keys (including with opposite expected_sign and revisions).
    Verify rank_step produces identical mine, eligible, first_failures, revision_feedback, and final shortlist."""
    hyps = (
        card("H1", fields=("returns", "close"), expected_sign=1, trial_cap=12),
        card("H2", fields=("returns", "close"), expected_sign=-1, trial_cap=12),
        card("H3", fields=("returns", "close"), expected_sign=1, trial_cap=12),
    )
    # H1 claims BAD on round 0 then GOOD on round 1.
    # H2 proposes the exact same BAD on round 0 (shared with H1!), then GOOD on round 1 (also shared with H1!),
    # then GOOD_2 on round 2 (claimed by H2, opposite expected_sign -> fails sign gate).
    # H3 proposes GOOD_2 on round 0 (claimed by H3!) so H2's round 2 shares with H3 too.
    answers = {
        "H1": [BAD, GOOD],
        "H2": [BAD, GOOD, GOOD_2],
        "H3": [BAD_2, GOOD_2],
    }
    cfg = RunConfig(run_id="shared-parity", snapshot=snap.ref(), hypotheses=hyps, settings=BASE, budget=60)
    state = RunState.open(cfg, tmp_path)
    plan = SearchPlan(order=("H1", "H2", "H3"), revisions=2, variants=4, grid=SMALL)
    sim = Sim()
    monkeypatch.setattr(SearchSnapshot, "simulate", lambda self, *a, **k: sim(self, *a, **k))

    comparisons = 0
    saw_shared = False
    orig_rank_step = search_run.rank_step

    def checking_rank_step(st: RunState, hid: str, gen: Generation):
        nonlocal comparisons, saw_shared
        mine_scoped, elig_scoped = orig_rank_step(st, hid, gen)

        all_gens = [Generation.from_dict(g["record"]) for g in st.generations()]
        full_rows = rank(all_gens, st.trials())
        keys = {c.trial_key for c in gen.candidates}
        mine_full = [r for r in full_rows if r.candidate.trial_key in keys]
        elig_full = [r for r in full_rows if r.eligible and r.candidate.hypothesis_id == hid]

        def strip_rank(rows):
            return [replace(r, rank=None) for r in rows]

        assert strip_rank(mine_scoped) == strip_rank(mine_full)
        assert strip_rank(elig_scoped) == strip_rank(elig_full)

        failures_scoped = dict(sorted(Counter(f for f in (_failure(r) for r in mine_scoped) if f).items()))
        failures_full = dict(sorted(Counter(f for f in (_failure(r) for r in mine_full) if f).items()))
        assert failures_scoped == failures_full

        tried = st.generation_templates(hid, gen.attempt)
        fb_scoped = revision_feedback(gen.attempt + 1, plan.revisions, tried, gen, mine_scoped)
        fb_full = revision_feedback(gen.attempt + 1, plan.revisions, tried, gen, mine_full)
        assert fb_scoped == fb_full

        if any(r.candidate.hypothesis_id != hid for r in mine_scoped):
            saw_shared = True
        comparisons += 1
        return mine_scoped, elig_scoped

    with patch.object(search_run, "rank_step", checking_rank_step):
        outcome = run_search(state, snap, router(FakeProvider(answers)), plan)

    assert outcome.status == "finished"
    assert comparisons >= 6
    assert saw_shared, "expected at least one step with cross-hypothesis shared trial_key"

    # Final shortlist matches full-run holdout.ranked + select
    expected_selected = [r.candidate.trial_key for r in ho.select(ho.ranked(state))]
    assert [s["trial_key"] for s in outcome.shortlist] == expected_selected


def test_rank_step_matches_full_rank_on_unscreened_shared_key(tmp_path, snap):
    """When screening stops mid-generation leaving a shared key unscreened, rank_step picks the earliest declaring
    hypothesis (matching global rank) rather than the later hypothesis."""
    from alphalab.search.generation import build_request, generate
    from alphalab.search.screening import rank_step

    hyps = (
        card("H1", fields=("returns", "close"), expected_sign=1, trial_cap=4),
        card("H2", fields=("returns", "close"), expected_sign=-1, trial_cap=4),
    )
    cfg = RunConfig(run_id="unscreened-shared", snapshot=snap.ref(), hypotheses=hyps, settings=BASE, budget=1)
    state = RunState.open(cfg, tmp_path)

    prov = FakeProvider({"H1": [BAD], "H2": [BAD]})
    g1 = generate(build_request(hyps[0], snap.fields, grid=SMALL), prov, BASE, snap.ref(), limit=4)
    g2 = generate(build_request(hyps[1], snap.fields, grid=SMALL), prov, BASE, snap.ref(), limit=4)
    state.save_generation("H1", 0, "fake", g1.to_dict())
    state.save_generation("H2", 0, "fake", g2.to_dict())

    # No trials claimed yet (e.g. budget stopped before reaching these keys)
    mine_scoped, elig_scoped = rank_step(state, "H2", g2)
    full_rows = rank([g1, g2], state.trials())
    keys = {c.trial_key for c in g2.candidates}
    mine_full = [r for r in full_rows if r.candidate.trial_key in keys]
    elig_full = [r for r in full_rows if r.eligible and r.candidate.hypothesis_id == "H2"]

    assert [replace(r, rank=None) for r in mine_scoped] == [replace(r, rank=None) for r in mine_full]
    assert [replace(r, rank=None) for r in elig_scoped] == [replace(r, rank=None) for r in elig_full]
    assert all(r.candidate.hypothesis_id == "H1" for r in mine_scoped)
