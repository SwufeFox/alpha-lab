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
from alphalab.sim.settings import SimSettings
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
    feedback.write_text(json.dumps({"sharpe": False}), encoding="utf-8")
    assert run(monkeypatch, "record", pid, "--pool-root", str(pool.root), "--brain-alpha-id", "abc123",
               "--checks-json", str(feedback), "--status", "brain_checked") == 0
    assert pool.get(pid).feedback["checks"] == {"sharpe": False}
    assert run(monkeypatch, "record", pid, "--pool-root", str(pool.root), "--status", "submitted") == 0
    assert pool.get(pid).feedback["checks"] == {"sharpe": False}
    journal = RepairJournal(tmp_path)
    for i, (expr, conv) in enumerate((("rank ( close );", "current"), ("rank(open)", "current"),
                                      ("rank(close)", "old"))):
        attempt = str(i)
        journal.begin_repair("card", attempt, budget=3, max_repairs=3, calibration_id=conv,
                             context_key="key", rule_id=attempt, details={})
        child = {"expression": expr, "settings": SimSettings().to_brain(),
                 "checks": {"lines": [{"name": "sharpe", "passed": True}]}}
        journal.finish_repair("card", attempt, outcome={"child": child}, success=True)
    assert disagreements(journal, pool, "current") == [("0", 1, 1)]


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


def test_add_invalid_expression(tmp_path, monkeypatch, capsys):
    from unittest import mock

    from alphalab.dsl import AlphaParseError

    class Stub:
        def sessions(self, a, b):
            return np.array(["2024-06-28"], dtype="datetime64[D]")

        def as_of(self, end):
            return self

    with mock.patch("alphalab.sim.store.FeatureStore.from_env", return_value=Stub()),          mock.patch("alphalab.sim.settings.Conventions.load", return_value=object()),          mock.patch("alphalab.brain.pool.export.simulate", side_effect=AlphaParseError("Invalid expression syntax")):
        assert run(monkeypatch, "add", "--pool-root", str(tmp_path), "--expr", "rank((", "--rationale", "r") == 1
    assert capsys.readouterr().out.startswith("error: Invalid expression syntax")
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
    for universe in ("TOP3000", "TOP1000", "TOP500"):
        put_universe(root, universe, members)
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
