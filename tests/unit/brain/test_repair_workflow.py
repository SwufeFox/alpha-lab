import hashlib
from dataclasses import replace
from datetime import date
from random import Random

import polars as pl
import pytest

from alphalab.brain.repair import RepairCapabilities, RepairContext, RepairJournal, RepairWorkflow, RobustnessEvidence
from alphalab.brain.repair import workflow as repair
from alphalab.cli import _run_subcommand
from alphalab.sim.calibration_evidence import CalibrationEvidenceError, write_calibration_receipt
from alphalab.sim.engine import SimResult
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore
from tests.unit.sim.conftest import put_matrix, put_universe, write_calendar


class _PosteriorMean(Random):
    def betavariate(self, alpha, beta):
        return alpha / (alpha + beta)


def _receipt(root, conventions, *, accepted=True):
    report = root / "reports" / "calibration" / "test.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_bytes(b"Synthetic calibration fixture")
    digest = hashlib.sha256(report.read_bytes()).hexdigest()
    write_calibration_receipt(report, digest, conventions, accepted=accepted)
    return digest


@pytest.mark.parametrize("sign_matches", [True, False, None], ids=["same-sign", "wrong-sign", "missing-evidence"])
def test_revision_learns_only_from_the_check_vector_and_robustness(tmp_path, monkeypatch, sign_matches):
    conventions = Conventions()
    dates = [date(year, month, 4) for year in range(2014, 2024) for month in range(1, 13)]
    write_calendar(tmp_path, [*dates, date(2024, 1, 4)])
    _receipt(tmp_path, conventions)
    broken = False

    def simulate(expr, settings, store, conv, *, universe_override=None, include_next_session=True,
                 keep_weights=True):
        assert keep_weights is False
        if broken:
            raise RuntimeError("simulator interrupted")
        weights = pl.DataFrame({"date": dates, **{str(i): [200_000.0] * len(dates) for i in range(100)}})
        if settings.decay == 4:
            # Turnover improves, but the edit introduces a single-stock weight violation.
            weights = weights.with_columns(pl.lit(2_000_000.0).alias("0"))
        pnl = pl.DataFrame({"date": dates, "pnl": [20_000.0 + (-1) ** i * 15_000.0 for i in range(len(dates))]})
        turnover = 0.80 if expr == parent_expr and settings.decay == 0 else 0.50
        if include_next_session:
            extra = pl.DataFrame({"date": [date(2024, 1, 4)], "pnl": [-20_000_000.0]})
            pnl_extended = pl.concat([pnl, extra])
        else:
            pnl_extended = pnl
        counts = pl.Series([50] * len(dates))
        return SimResult(dates, weights, pnl, pnl_extended, pl.Series([turnover * conv.booksize] * len(dates)),
                         counts, counts, settings, conv)

    parent_expr = "ts_mean(returns, 20)"
    monkeypatch.setattr(repair, "simulate", simulate)
    workflow = RepairWorkflow(FeatureStore(tmp_path), conventions, rng=_PosteriorMean())
    budget = 8
    parent = workflow.evaluate("card", "parent", parent_expr, SimSettings(endDate="2024-01-04"), budget=budget)
    assert parent.settings.endDate == "2023-12-31"
    assert parent.metrics.days == len(dates)
    assert parent.stable_years and parent.metrics.drawdown == 0.0
    assert workflow.evaluate("card", "parent", parent_expr, SimSettings(), budget=budget) is None
    panel = {"returns": pl.DataFrame({"date": dates[:22], "1": [0.01] * 22, "2": [-0.01] * 22})}
    capabilities = RepairCapabilities(operators=frozenset({"ts_mean", "ts_decay_linear"}),
                                      settings=frozenset({("decay", 4)}))
    context = RepairContext(frozenset())
    decay, linear = workflow.plan(parent, context, panel, capabilities=capabilities, budget=budget)
    assert (decay.proposal.rule_id, linear.proposal.rule_id) == ("increase_decay", "linear_decay")

    def robustness(child):
        if sign_matches is None:
            return None
        window = workflow.evaluate("card", "window", "ts_decay_linear(ts_mean(returns, 60), 5)",
                                   child.settings, budget=budget)
        neutral = workflow.evaluate("card", "neutral", child.expression,
                                    replace(child.settings, neutralization="INDUSTRY"), budget=budget)
        return RobustnessEvidence(sign_matches, window, neutral)

    result = workflow.revise(decay, "weight-regression", budget=budget, robustness=robustness)
    assert result.child.metrics.turnover == 0.50
    assert not result.success
    assert workflow.journal.usage("card") == (2, 1)
    result = workflow.revise(linear, "repaired", budget=budget, robustness=robustness)
    assert result.success is (sign_matches is True)
    expected_trials = 3 if sign_matches is None else 5
    assert workflow.journal.usage("card") == (expected_trials, 2)
    expected_order = (linear, decay) if sign_matches else (decay, linear)
    assert workflow.plan(parent, context, panel, capabilities=capabilities, budget=budget) == expected_order
    assert workflow.revise(linear, "repaired", budget=budget, robustness=robustness) is None
    broken = True
    with pytest.raises(RuntimeError, match="simulator interrupted"):
        workflow.revise(linear, "interrupted", budget=budget, robustness=robustness)
    assert workflow.journal.usage("card") == (expected_trials + 1, 3)
    assert workflow.plan(parent, context, panel, capabilities=capabilities, budget=budget) == ()
    assert workflow.rule_counts() == {"increase_decay": (0, 1), "linear_decay": (int(sign_matches is True), 1)}
    _receipt(tmp_path, conventions, accepted=False)
    with pytest.raises(CalibrationEvidenceError, match="failed acceptance"):
        workflow.rule_counts()


def test_post_is_corporate_actions_do_not_change_repair_inputs(tmp_path):
    conventions = Conventions()
    days = [date(2023, 12, 28), date(2023, 12, 29), date(2024, 1, 2)]
    write_calendar(tmp_path, days)
    put_matrix(tmp_path, "close", days, [[10.0], [11.0], [5.5]], (1,))
    put_matrix(tmp_path, "adjfactor", days, [[1.0], [1.0], [0.5]], (1,))
    put_universe(tmp_path, "TOP3000", [(d, 1) for d in days])
    _receipt(tmp_path, conventions)
    store = FeatureStore(tmp_path)
    workflow = RepairWorkflow(store, conventions)
    assert workflow.store.load("close", days[0], days[1], adjust="backadjusted")["1"].to_list() == [10.0, 11.0]
    assert store.load("close", days[0], days[1], adjust="backadjusted")["1"].to_list() == [5.0, 5.5]


def test_report_uses_only_the_accepted_calibration(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LOCAL_STORAGE_PATH", str(tmp_path))
    args = ["sim", "repair-report"]
    assert _run_subcommand(args) == 1
    assert "Calibration receipt is missing" in capsys.readouterr().err
    root = tmp_path / "lake" / "alphalab"
    digest = _receipt(root, Conventions.load())
    journal = RepairJournal(root)
    for attempt, calibration, success in [("ok", digest, True), ("failed", digest, False), ("old", "old", True)]:
        journal.begin_repair("card", attempt, budget=3, max_repairs=3, calibration_id=calibration,
                             context_key="state", rule_id="increase_decay", details={})
        journal.finish_repair("card", attempt, outcome={}, success=success)
    assert _run_subcommand(args) == 0
    assert "increase_decay\t1\t2\t50.0%" in capsys.readouterr().out
