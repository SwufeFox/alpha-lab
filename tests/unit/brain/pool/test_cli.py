from __future__ import annotations

import json
import sys
from datetime import date, timedelta

import numpy as np
import polars as pl

from alphalab import cli
from alphalab.brain.checks import CheckLine, CheckReport
from alphalab.brain.pool.registry import Pool
from alphalab.brain.repair.journal import RepairJournal
from alphalab.brain.repair.report import disagreements
from alphalab.sim.alpha101 import load_library
from alphalab.sim.metrics import Metrics
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore
from tests.unit.sim.conftest import put_matrix, put_universe, write_calendar


def _m(sharpe=2.0) -> Metrics:
    return Metrics(sharpe=sharpe, returns=0.1, turnover=0.3, fitness=1.5, drawdown=0.05, margin_bps=12.0,
                   long_count=900.0, short_count=880.0, days=2500)


def _pnl(seed: int, n: int = 300) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    return pl.DataFrame({"date": [date(2022, 1, 1) + timedelta(days=i) for i in range(n)],
                         "pnl": rng.normal(size=n).tolist()})


def _pooled(pool: Pool, expr: str, sharpe: float, seed: int) -> str:
    rep = CheckReport([CheckLine("sharpe", True, sharpe, 1.58, "ok")], True, "")
    pid = pool.add_candidate(expr, SimSettings(), "why", ["close"], None, _pnl(seed), _pnl(seed + 50), _m(sharpe),
                             _m(1.0), rep, 1)
    pool.set_status(pid, "pooled")
    return pid


def run(monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", ["alab", "pool", *argv])
    return cli.main()


def test_pool_commands_registered():
    assert set(cli.SUBCOMMANDS["pool"]) == {"add", "today", "show", "record"}


def test_today_prints_blocks_and_marks_handed_off(tmp_path, monkeypatch, capsys):
    pool = Pool(tmp_path)
    lo = _pooled(pool, "lo", 1.7, 1)
    hi = _pooled(pool, "hi", 2.5, 2)
    third = _pooled(pool, "third", 2.0, 3)
    assert run(monkeypatch, "today", "--pool-root", str(tmp_path), "--n", "2") == 0
    out = capsys.readouterr().out
    blocks = out.strip().split("\n" + "-" * 60 + "\n")
    assert len(blocks) == 2 and blocks[0].startswith(hi) and blocks[1].startswith(third)
    assert [pool.get(p).status for p in (lo, hi, third)] == ["pooled", "handed_off", "handed_off"]
    assert run(monkeypatch, "today", "--pool-root", str(tmp_path)) == 0  # only lo is left
    assert capsys.readouterr().out.startswith(lo)
    assert run(monkeypatch, "today", "--pool-root", str(tmp_path)) == 0
    assert "No pooled alphas" in capsys.readouterr().out


def test_show(tmp_path, monkeypatch, capsys):
    pool = Pool(tmp_path)
    pid = _pooled(pool, "rank(close)", 2.0, 1)
    assert run(monkeypatch, "show", pid, "--pool-root", str(tmp_path)) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"{pid}  score ") and "Status: pooled" in out and "[PASS] sharpe: ok" in out
    assert run(monkeypatch, "show", "P999999", "--pool-root", str(tmp_path)) == 1


def test_record_feedback_cli(tmp_path, monkeypatch, capsys):
    pool = Pool(tmp_path)
    pid = _pooled(pool, "rank(close)", 2.0, 1)
    pool.set_status(pid, "handed_off")
    assert run(monkeypatch, "record", pid, "--pool-root", str(tmp_path), "--brain-alpha-id", "abc123",
               "--sharpe", "1.7", "--fitness", "1.2", "--turnover", "0.25", "--prod-corr", "pass",
               "--status", "brain_checked") == 0
    e = pool.get(pid)
    assert e.status == "brain_checked"
    assert e.feedback["brain_alpha_id"] == "abc123" and e.feedback["sharpe"] == 1.7
    assert e.feedback["fitness"] == 1.2 and e.feedback["turnover"] == 0.25
    assert e.feedback["prod_corr_passed"] is True and e.feedback["source"] == "manual"
    # handed_off -> submitted passes through brain_checked automatically
    p2 = _pooled(pool, "rank(open)", 2.0, 2)
    pool.set_status(p2, "handed_off")
    assert run(monkeypatch, "record", p2, "--pool-root", str(tmp_path), "--prod-corr", "fail",
               "--status", "submitted") == 0
    assert pool.get(p2).status == "submitted" and pool.get(p2).feedback["prod_corr_passed"] is False
    capsys.readouterr()


def test_repair_disagreement_matches_the_card_expression_and_settings(tmp_path, monkeypatch):
    pool = Pool(tmp_path / "pool")
    checks = CheckReport([CheckLine("sharpe", True, 2.0, 1.58, "ok")], True, "")
    pid = pool.add_candidate("rank(close)", SimSettings(), "why", ["close"], "card", _pnl(1), _pnl(2), _m(),
                             _m(), checks, 1)
    pool.set_status(pid, "pooled")
    pool.set_status(pid, "handed_off")
    feedback = tmp_path / "checks.json"
    observed = {"sharpe": False, "turnover": True, "correlation": False}
    feedback.write_text(json.dumps(observed), encoding="utf-8")
    assert run(monkeypatch, "record", pid, "--pool-root", str(pool.root), "--brain-alpha-id", "abc123",
               "--checks-json", str(feedback), "--status", "brain_checked") == 0
    assert pool.get(pid).feedback["checks"] == observed
    assert run(monkeypatch, "record", pid, "--pool-root", str(pool.root), "--status", "submitted") == 0
    assert pool.get(pid).feedback["checks"] == observed
    journal = RepairJournal(tmp_path)
    attempts = [
        # rule, expression, calibration, decay, local check, verdict, successful repair
        ("match", "rank ( close );", "current", 0, "sharpe", True, True),
        ("match", "rank(close)", "current", 0, "sharpe", False, True),
        ("agree", "rank(close)", "current", 0, "turnover", True, True),
        ("wrong-expr", "rank(open)", "current", 0, "sharpe", True, True),
        ("wrong-settings", "rank(close)", "current", 4, "sharpe", True, True),
        ("wrong-calibration", "rank(close)", "old", 0, "sharpe", True, True),
        ("corr-only", "rank(close)", "current", 0, "correlation", True, True),
        ("failed-repair", "rank(close)", "current", 0, "sharpe", True, False),
    ]
    for i, (rule, expr, calibration, decay, check, passed, success) in enumerate(attempts):
        attempt = str(i)
        journal.begin_repair("card", attempt, budget=len(attempts), max_repairs=len(attempts),
                             calibration_id=calibration, context_key="key", rule_id=rule, details={})
        child = {"expression": expr, "settings": SimSettings(decay=decay).to_brain(),
                 "checks": {"lines": [{"name": check, "passed": passed}]}}
        journal.finish_repair("card", attempt, outcome={"child": child}, success=success)
    assert disagreements(journal, pool, "current") == [("agree", 0, 1), ("match", 1, 1)]
    assert run(monkeypatch, "record", pid, "--pool-root", str(pool.root), "--status", "submitted",
               "--brain-alpha-id", "another-id") == 0
    assert pool.get(pid).feedback["checks"] is None
    assert disagreements(journal, pool, "current") == []


def test_invalid_feedback_file_leaves_handoff_unchanged(tmp_path, monkeypatch, capsys):
    pool = Pool(tmp_path)
    pid = _pooled(pool, "rank(close)", 2.0, 1)
    pool.set_status(pid, "handed_off")
    before = pool.get(pid)
    source = tmp_path / "checks.json"
    for payload in (None, "{bad", "[]", "{}", '{"sharpe": 1}', '{"sharpe": "false"}'):
        if payload is not None:
            source.write_text(payload, encoding="utf-8")
        assert run(monkeypatch, "record", pid, "--pool-root", str(tmp_path), "--status", "submitted",
                   "--brain-alpha-id", "abc", "--checks-json", str(source)) == 1, payload
        assert capsys.readouterr().out.startswith("error: ")
        assert pool.get(pid) == before


def test_record_rejects_illegal_transition_without_writing(tmp_path, monkeypatch, capsys):
    pool = Pool(tmp_path)
    pid = _pooled(pool, "rank(close)", 2.0, 1)  # pooled: cannot be brain_checked before hand-off
    assert run(monkeypatch, "record", pid, "--pool-root", str(tmp_path), "--sharpe", "1.0",
               "--status", "brain_checked") == 1
    assert "cannot move pooled -> brain_checked" in capsys.readouterr().out
    e = pool.get(pid)
    assert e.status == "pooled" and e.feedback is None
    assert run(monkeypatch, "record", pid, "--pool-root", str(tmp_path), "--status", "rejected") == 0
    assert pool.get(pid).status == "rejected"


def test_add_invalid_settings_json(tmp_path, monkeypatch, capsys):
    assert run(monkeypatch, "add", "--pool-root", str(tmp_path), "--expr", "rank(close)", "--settings", "{bad",
               "--rationale", "r") == 1
    assert capsys.readouterr().out.startswith("error: ")
    assert Pool(tmp_path).members({"candidate", "pooled", "rejected"}) == []


def test_add_invalid_expression_or_simulation_settings(tmp_path, monkeypatch, capsys):
    root = tmp_path / "lake"
    days = [date(2023, 12, 29), date(2024, 1, 2)]
    write_calendar(root, days)
    put_matrix(root, "close", days, [[1.0], [2.0]], (1,))
    put_universe(root, "TOP3000", [(day, 1) for day in days], rule=Conventions.load().universe_rule)
    monkeypatch.setattr(FeatureStore, "from_env", lambda: FeatureStore(root))
    cases = [
        ("rank((", "{}", "Invalid expression syntax"),
        ("ops.not_an_operator(close)", "{}", "Unknown operator: ops.not_an_operator"),
        ("rank(missing_field)", "{}", "Unknown variable: missing_field"),
        ("rank(close)", '{"delay": -1}', "delay, decay and pnl_lag must be >= 0"),
    ]
    for expression, settings, diagnostic in cases:
        assert run(monkeypatch, "add", "--pool-root", str(tmp_path), "--expr", expression,
                   "--settings", settings, "--rationale", "r") == 1, (expression, settings)
        assert capsys.readouterr().out.startswith(f"error: {diagnostic}")
        assert Pool(tmp_path).members({"candidate", "pooled", "rejected"}) == []


def test_calibration_alpha_pool_lifecycle_without_s3(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LOCAL_STORAGE_PATH", str(tmp_path))
    monkeypatch.setenv("ALPHALAB_S3_PROFILE", "no-s3-profile-for-local-pool")
    root = tmp_path / "lake" / "alphalab"
    dates = [date(year, month, 4) for year in range(2013, 2025) for month in range(1, 13)]
    ids = tuple(range(1, 129))
    ranks = (np.arange(len(ids)) + 10 * np.arange(len(dates))[:, None]) % len(ids)
    amount = 0.002 + (np.arange(len(dates)) % 3 - 1) * 0.0006
    returns = np.where(np.roll(ranks, 2, axis=0) < 64, amount[:, None], -amount[:, None])
    write_calendar(root, dates)
    for field, array in {"open": 99.0 + ranks / 100.0, "close": np.full_like(ranks, 101.0),
                         "vwap": np.full_like(ranks, 100.0), "returns": returns}.items():
        put_matrix(root, field, dates, array.tolist(), ids)
    members = [(day, sid) for day in dates for sid in ids]
    rule = Conventions.load().universe_rule
    for universe in ("TOP3000", "TOP1000", "TOP500"):
        put_universe(root, universe, members, rule=rule)
    expr = load_library()["A005"]
    assert run(monkeypatch, "add", "--expr", expr, "--rationale", "Calibration acceptance fixture") == 0
    out = capsys.readouterr().out
    pid = out.splitlines()[0]
    assert "Checks: PASS" in out and "Status: pooled" in out
    assert run(monkeypatch, "today") == 0
    assert f"\n{expr}\n" in capsys.readouterr().out
    assert run(monkeypatch, "record", pid, "--status", "brain_checked", "--sharpe", "2") == 0
    entry = Pool(root / "pool").get(pid)
    assert entry.status == "brain_checked" and entry.feedback["sharpe"] == 2.0


def test_cmd_today_preloads_submitted_pnls_once(tmp_path, monkeypatch, capsys):
    pool = Pool(tmp_path)
    pooled_ids = [_pooled(pool, f"p_{i}", 1.8 + 0.1 * i, i + 1) for i in range(5)]
    sub_ids = [_pooled(pool, f"s_{i}", 2.0 + 0.1 * i, 50 + i) for i in range(3)]
    for sid in sub_ids:
        for st in ("handed_off", "brain_checked", "submitted"):
            pool.set_status(sid, st)

    pnl_calls = []
    conn_calls = [0]
    orig_pnl, orig_conn = Pool.pnl, Pool._conn
    monkeypatch.setattr(Pool, "pnl", lambda self, pid, w: pnl_calls.append((pid, w)) or orig_pnl(self, pid, w))
    monkeypatch.setattr(Pool, "_conn", lambda self, *a, **kw: conn_calls.__setitem__(0, conn_calls[0] + 1) or orig_conn(self, *a, **kw))

    assert run(monkeypatch, "today", "--pool-root", str(tmp_path), "--n", "3") == 0
    out = capsys.readouterr().out
    assert len(out.strip().split("\n" + "-" * 60 + "\n")) == 3
    assert len(pnl_calls) <= len(pooled_ids) + len(sub_ids)
    assert len(set(pnl_calls)) == len(pnl_calls)
    # 1 init + 2 members + 3 * (get + update) for handed_off
    assert conn_calls[0] <= 10
