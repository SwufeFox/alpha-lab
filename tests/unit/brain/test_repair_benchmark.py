import hashlib
from datetime import date

import polars as pl
import pytest

from alphalab.brain.repair import RepairCapabilities, RepairJournal, workflow
from alphalab.brain.repair import benchmark
from alphalab.sim.calibration_evidence import CalibrationEvidenceError, write_calibration_receipt
from alphalab.sim.engine import SimResult
from alphalab.sim.settings import Conventions
from alphalab.sim.store import FeatureStore
from tests.unit.sim.conftest import put_matrix, put_universe, write_calendar


@pytest.mark.parametrize("holdout_sign", [-1, 1])
def test_repair_benchmark_freezes_selection_and_uses_equal_caps(tmp_path, monkeypatch, holdout_sign):
    root = tmp_path / "lake" / "alphalab"
    dates = [date(year, month, 4) for year in range(2014, 2024) for month in range(1, 13)]
    holdout = [date(2024, 1, 4), date(2024, 2, 4)]
    write_calendar(root, dates + holdout)
    put_universe(root, "TOP3000", [(day, sid) for day in dates for sid in (1, 2)])
    put_matrix(root, "returns", dates, [[0.01, -0.01]] * len(dates), (1, 2))
    put_matrix(root, "industry", dates, [[1, 2]] * len(dates), (1, 2), pl.Int64)
    conventions = Conventions()
    store = FeatureStore(root)
    bad_expr, good_expr = "ts_mean(returns, 5)", "ts_mean(returns, 20)"
    monkeypatch.setattr(benchmark, "load_library", lambda: {"A001": bad_expr, "A002": good_expr})
    caps = RepairCapabilities(frozenset({"ts_mean", "ts_decay_linear"}),
                             frozenset({("decay", 4), ("neutralization", "INDUSTRY")}))
    with pytest.raises(CalibrationEvidenceError, match="missing"):
        benchmark.run_benchmark(store, conventions, caps)
    report_path = root / "reports" / "calibration" / "test.md"
    report_path.parent.mkdir(parents=True)
    report_path.write_bytes(b"Synthetic acceptance fixture")
    write_calibration_receipt(report_path, hashlib.sha256(report_path.read_bytes()).hexdigest(),
                              conventions, accepted=True)
    phases = []

    def simulate(expr, settings, store, conv, *, universe_override=None, include_next_session=True,
                 keep_weights=True):
        assert keep_weights is False
        in_sample = settings.endDate == "2023-12-31"
        phases.append(in_sample)
        days = dates if in_sample else holdout
        weights = pl.DataFrame({"date": days, **{str(i): [200_000.0] * len(days) for i in range(100)}})
        if "ts_decay_linear" in expr:
            weights = weights.with_columns(pl.lit(2_000_000.0).alias("0"))
        level = 20_000.0 * (holdout_sign if not in_sample and settings.decay else 1)
        pnl = pl.DataFrame({"date": days, "pnl": [level + (-1)**i * 15_000.0 for i in range(len(days))]})
        turnover = 0.80 if expr == bad_expr and not settings.decay else 0.40
        counts = pl.Series([50] * len(days))
        return SimResult(days, weights, pnl, pnl, pl.Series([turnover * conv.booksize] * len(days)),
                         counts, counts, settings, conv)

    monkeypatch.setattr(workflow, "simulate", simulate)
    monkeypatch.setattr(benchmark, "simulate", simulate)
    result = benchmark.run_benchmark(store, conventions, caps, seed=0)
    fixed = result["arms"]["playbook"]["A001"]
    shuffled = result["arms"]["random"]["A001"]
    assert result["per_arm_additional_budget"] == 9
    assert (fixed["added_evaluations"], shuffled["added_evaluations"]) == (3, 4)
    assert fixed["selected_rule"] == "increase_decay"
    assert shuffled["selected_rule"] == "longer_horizon"
    assert result["summary"]["random"]["rules"]["linear_decay"]["successes"] == 0
    assert result["acceptance"]["beats_random"] is True
    assert fixed["holdout"]["survived"] is (holdout_sign > 0)
    assert result["acceptance"]["holdout_survival_at_least_control"] is (holdout_sign > 0)
    assert result["arms"]["no_repair"]["A002"]["holdout"]["survived"]
    assert all(phases[:-3]) and phases[-3:] == [False] * 3
    assert not (root / RepairJournal.RELATIVE_PATH).exists()
    saved = benchmark.write_report(root, result)
    assert saved.parent == root / "reports" / "repair" and saved.is_file()
