"""Private, local accounting for hypothesis-card evaluations and repair outcomes."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from alphalab.utils.private import refuse_inside_git, sqlite_write_paths


_SCHEMA = """
CREATE TABLE IF NOT EXISTS attempts (
    card_id TEXT NOT NULL,
    attempt_id TEXT NOT NULL,
    budget INTEGER NOT NULL,
    max_repairs INTEGER,
    calibration_id TEXT,
    context_key TEXT,
    rule_id TEXT,
    details TEXT,
    outcome TEXT,
    success INTEGER CHECK (success IN (0, 1)),
    PRIMARY KEY (card_id, attempt_id)
)
"""


class TrialBudgetError(ValueError):
    """The card has exhausted its total evaluation or repair budget."""


class RepairJournal:
    """Reserve work before evaluation and retain its charge across restarts."""

    RELATIVE_PATH = Path("search/trials/repairs.db")

    def __init__(self, lake_root: Path):
        self.db_path = lake_root / self.RELATIVE_PATH
        with closing(self._connect(create=True)) as conn, conn:
            conn.execute(_SCHEMA)

    def _connect(self, *, create: bool = False) -> sqlite3.Connection:
        refuse_inside_git(sqlite_write_paths(self.db_path), "the repair journal")
        if create:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(self.db_path)

    def usage(self, card_id: str) -> tuple[int, int]:
        """Return total evaluation starts and repair starts for the card."""
        with closing(self._connect()) as conn:
            total, repairs = conn.execute(
                "SELECT COUNT(*), COUNT(calibration_id) FROM attempts WHERE card_id = ?",
                (card_id,),
            ).fetchone()
        return total, repairs

    def record_evaluation(self, card_id: str, attempt_id: str, *, budget: int) -> bool:
        """Reserve a base or variant evaluation. Return false if it was reserved before."""
        return self._reserve(card_id, attempt_id, budget=budget)

    def begin_repair(
        self,
        card_id: str,
        attempt_id: str,
        *,
        budget: int,
        max_repairs: int,
        calibration_id: str,
        context_key: str,
        rule_id: str,
        details: dict,
    ) -> bool:
        """Reserve a repair and preserve its plan. Return false for an identical reservation."""
        return self._reserve(
            card_id,
            attempt_id,
            budget=budget,
            max_repairs=max_repairs,
            calibration_id=calibration_id,
            context_key=context_key,
            rule_id=rule_id,
            details=json.dumps(details, sort_keys=True),
        )

    def _reserve(
        self,
        card_id: str,
        attempt_id: str,
        *,
        budget: int,
        max_repairs: int | None = None,
        calibration_id: str | None = None,
        context_key: str | None = None,
        rule_id: str | None = None,
        details: str | None = None,
    ) -> bool:
        plan = (calibration_id, context_key, rule_id, details)
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            # Each reservation retains its limits. Evaluations leave the repair limit unset.
            total, repairs, saved_budget, saved_max_repairs = conn.execute(
                """SELECT COUNT(*), COUNT(calibration_id), MIN(budget), MAX(max_repairs)
                   FROM attempts WHERE card_id = ?""",
                (card_id,),
            ).fetchone()
            if saved_budget is not None and saved_budget != budget:
                raise ValueError(f"{card_id}: conflicting trial budget")
            if saved_max_repairs is not None and max_repairs is not None and saved_max_repairs != max_repairs:
                raise ValueError(f"{card_id}: conflicting repair budget")

            existing = conn.execute(
                """SELECT calibration_id, context_key, rule_id, details FROM attempts
                   WHERE card_id = ? AND attempt_id = ?""",
                (card_id, attempt_id),
            ).fetchone()
            if existing is not None:
                if existing != plan:
                    raise ValueError(f"{card_id}/{attempt_id}: attempt already reserved with a different plan")
                return False
            if total >= budget:
                raise TrialBudgetError(f"{card_id}: trial budget exhausted ({total}/{budget})")
            if max_repairs is not None and repairs >= max_repairs:
                raise TrialBudgetError(f"{card_id}: repair budget exhausted ({repairs}/{max_repairs})")

            conn.execute(
                """INSERT INTO attempts (
                       card_id, attempt_id, budget, max_repairs, calibration_id, context_key, rule_id, details
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (card_id, attempt_id, budget, max_repairs, *plan),
            )
        return True

    def finish_repair(self, card_id: str, attempt_id: str, *, outcome: dict, success: bool | None) -> None:
        """Complete an existing repair once. An identical repeat is harmless."""
        result = (json.dumps(outcome, sort_keys=True), success)
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                """SELECT outcome, success FROM attempts
                   WHERE card_id = ? AND attempt_id = ? AND calibration_id IS NOT NULL""",
                (card_id, attempt_id),
            ).fetchone()
            if existing is None:
                raise KeyError((card_id, attempt_id))
            if existing[0] is not None:
                if existing != result:
                    raise ValueError(f"{card_id}/{attempt_id}: repair already completed with a different outcome")
                return
            conn.execute(
                "UPDATE attempts SET outcome = ?, success = ? WHERE card_id = ? AND attempt_id = ?",
                (*result, card_id, attempt_id),
            )

    def rule_counts(self, calibration_id: str, *, context_key: str | None = None) -> dict[str, tuple[int, int]]:
        """Return successes and measured trials by rule for the calibration and optional context."""
        context_filter = "" if context_key is None else "AND context_key = ?"
        params = (calibration_id,) if context_key is None else (calibration_id, context_key)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"""SELECT rule_id, SUM(success), COUNT(*) FROM attempts
                    WHERE calibration_id = ? AND success IS NOT NULL {context_filter}
                    GROUP BY rule_id""",
                params,
            )
            return {rule: (successes, trials) for rule, successes, trials in rows}

    def successful_repairs(self, calibration_id: str, card_id: str) -> list[tuple[str, dict]]:
        """Return successful child outcomes for comparison with later BRAIN feedback."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """SELECT rule_id, outcome FROM attempts WHERE card_id = ? AND calibration_id = ? AND success = 1
                   ORDER BY attempt_id""", (card_id, calibration_id),
            )
            return [(rule, json.loads(outcome)) for rule, outcome in rows]
