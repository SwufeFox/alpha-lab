import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import permutations
from threading import Barrier

import pytest

from alphalab.brain.repair.journal import RepairJournal, TrialBudgetError


@pytest.fixture
def plan():
    return {
        "budget": 4,
        "max_repairs": 2,
        "calibration_id": "cal-a",
        "context_key": "high-turnover",
        "rule_id": "decay",
        "details": {"parent": "rank(close)", "child": "rank(close)", "settings": {"decay": 4}},
    }


def test_evaluations_and_repairs_share_a_persistent_card_budget(tmp_path, plan):
    journal = RepairJournal(tmp_path)
    assert journal.usage("card") == (0, 0)
    assert journal.record_evaluation("card", "base", budget=4)
    assert journal.begin_repair("card", "repair-a", **plan)

    journal = RepairJournal(tmp_path)
    assert journal.usage("card") == (2, 1)
    assert not journal.record_evaluation("card", "base", budget=4)
    reordered = plan | {"details": dict(reversed(tuple(plan["details"].items())))}
    assert not journal.begin_repair("card", "repair-a", **reordered)
    with pytest.raises(ValueError, match="different plan"):
        journal.begin_repair("card", "repair-a", **(plan | {"details": {"settings": {"decay": 8}}}))
    with pytest.raises(ValueError, match="different plan"):
        journal.begin_repair("card", "base", **plan)
    with pytest.raises(ValueError, match="different plan"):
        journal.record_evaluation("card", "repair-a", budget=4)
    with pytest.raises(ValueError, match="conflicting trial budget"):
        journal.record_evaluation("card", "variant", budget=5)
    with pytest.raises(ValueError, match="conflicting repair budget"):
        journal.begin_repair("card", "repair-b", **(plan | {"max_repairs": 3}))

    assert journal.begin_repair("card", "repair-b", **plan)
    with pytest.raises(TrialBudgetError, match="repair budget exhausted"):
        journal.begin_repair("card", "repair-c", **plan)
    assert journal.record_evaluation("card", "variant", budget=4)
    with pytest.raises(TrialBudgetError, match="trial budget exhausted"):
        journal.record_evaluation("card", "other-variant", budget=4)
    assert not journal.begin_repair("card", "repair-a", **plan)
    assert journal.usage("card") == (4, 2)
    assert journal.record_evaluation("another-card", "base", budget=1)
    assert journal.usage("another-card") == (1, 0)


def test_repair_completion_is_immutable_and_persists_private_details(tmp_path, plan):
    journal = RepairJournal(tmp_path)
    assert journal.record_evaluation("card", "base", budget=4)
    with pytest.raises(KeyError):
        journal.finish_repair("card", "base", outcome={}, success=True)
    assert journal.begin_repair("card", "repair", **plan)
    assert journal.rule_counts("cal-a") == {}

    outcome = {"checks": ["TURNOVER"], "is_metrics": {"sharpe": 1.3}}
    journal.finish_repair("card", "repair", outcome=outcome, success=True)
    journal = RepairJournal(tmp_path)
    journal.finish_repair("card", "repair", outcome=outcome, success=True)
    with pytest.raises(ValueError, match="different outcome"):
        journal.finish_repair("card", "repair", outcome={"checks": []}, success=False)
    assert journal.usage("card") == (2, 1)
    assert journal.rule_counts("cal-a") == {"decay": (1, 1)}

    db_path = tmp_path / "search" / "trials" / "repairs.db"
    assert db_path == tmp_path / RepairJournal.RELATIVE_PATH
    with closing(sqlite3.connect(db_path)) as conn:
        details, recorded_outcome = conn.execute(
            "SELECT details, outcome FROM attempts WHERE card_id = ? AND attempt_id = ?",
            ("card", "repair"),
        ).fetchone()
    assert json.loads(details) == plan["details"]
    assert json.loads(recorded_outcome) == outcome


def test_rule_counts_filter_by_calibration_and_context_excluding_unmeasured(tmp_path, plan):
    journal = RepairJournal(tmp_path)
    trials = (
        ("a", "cal-a", "high-turnover", "decay", True),
        ("b", "cal-a", "high-turnover", "decay", False),
        ("c", "cal-a", "low-fitness", "decay", False),
        ("d", "cal-b", "high-turnover", "decay", True),
        ("e", "cal-a", "high-turnover", "hump", False),
        ("f", "cal-a", "high-turnover", "errored", None),
    )
    for card, calibration, context, rule, success in trials:
        trial_plan = plan | {"calibration_id": calibration, "context_key": context, "rule_id": rule}
        assert journal.begin_repair(card, "repair", **trial_plan)
        journal.finish_repair(card, "repair", outcome={}, success=success)
    with pytest.raises(ValueError, match="different outcome"):
        journal.finish_repair("f", "repair", outcome={}, success=False)
    assert journal.begin_repair("g", "repair", **(plan | {"rule_id": "pending"}))
    assert journal.usage("f") == journal.usage("g") == (1, 1)
    assert journal.rule_counts("cal-a") == {"decay": (1, 3), "hump": (0, 1)}
    assert journal.rule_counts("cal-a", context_key="high-turnover") == {"decay": (1, 2), "hump": (0, 1)}
    assert journal.rule_counts("cal-a", context_key="low-fitness") == {"decay": (0, 1)}
    assert journal.rule_counts("cal-b") == {"decay": (1, 1)}
    assert journal.rule_counts("cal-c") == {}


@pytest.mark.parametrize(("budget", "max_repairs", "exhausted"), [(3, 4, "trial"), (5, 2, "repair")])
def test_concurrent_unique_reservations_respect_both_card_limits(tmp_path, plan, budget, max_repairs, exhausted):
    journal = RepairJournal(tmp_path)
    assert journal.record_evaluation("card", "base", budget=budget)
    plan |= {"budget": budget, "max_repairs": max_repairs}
    barrier = Barrier(4)

    def reserve(attempt):
        contender = RepairJournal(tmp_path)
        barrier.wait(timeout=5)
        try:
            return contender.begin_repair("card", str(attempt), **plan)
        except TrialBudgetError as exc:
            assert f"{exhausted} budget exhausted" in str(exc)
            return False

    with ThreadPoolExecutor(max_workers=4) as executor:
        assert sum(executor.map(reserve, range(4))) == 2
    assert journal.usage("card") == (3, 2)


def test_concurrent_reservations_grant_one_executor_per_attempt(tmp_path, plan):
    journal = RepairJournal(tmp_path)
    plan |= {"budget": 1, "max_repairs": 1}
    barrier = Barrier(2)

    def reserve():
        contender = RepairJournal(tmp_path)
        barrier.wait(timeout=5)
        return contender.begin_repair("card", "repair", **plan)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(reserve)
        second = executor.submit(reserve)
        assert sorted([first.result(), second.result()]) == [False, True]
    assert journal.usage("card") == (1, 1)


def test_reservation_order_and_replay_match_a_finite_budget_model(tmp_path, plan):
    journal = RepairJournal(tmp_path)
    repairs = {"repair-a", "repair-b"}
    plan |= {"budget": 2, "max_repairs": 1}
    for index, order in enumerate(permutations(("base", "repair-a", "repair-b"))):
        card = f"card-{index}"
        accepted = set()
        # Exhaust all six initial schedules and replay each once against the persisted state.
        for attempt in order + order:
            reserve = journal.begin_repair if attempt in repairs else journal.record_evaluation
            limits = plan if attempt in repairs else {"budget": 2}
            if attempt in accepted:
                assert not reserve(card, attempt, **limits), (order, attempt)
            elif len(accepted) == 2 or (attempt in repairs and accepted & repairs):
                exhausted = "trial" if len(accepted) == 2 else "repair"
                with pytest.raises(TrialBudgetError, match=f"{exhausted} budget exhausted"):
                    reserve(card, attempt, **limits)
            else:
                assert reserve(card, attempt, **limits), (order, attempt)
                accepted.add(attempt)
            assert journal.usage(card) == (len(accepted), len(accepted & repairs)), (order, attempt)
