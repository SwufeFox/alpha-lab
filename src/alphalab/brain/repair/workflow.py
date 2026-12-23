"""In-sample revision of existing hypothesis cards after simulator acceptance."""
from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import date
from random import Random

import polars as pl

from alphalab.brain.checks import CheckReport, is_ladder, load_config, run_checks
from alphalab.brain.pool.admission import DEFAULT_AGAINST, PoolCorrIndex, correlation_check
from alphalab.brain.pool.export import IS_END, IS_START
from alphalab.brain.pool.registry import Pool
from alphalab.sim.calibration_evidence import CalibrationEvidenceError, require_accepted_calibration
from alphalab.sim.engine import GROUP_INPUTS, simulate
from alphalab.sim.expr import referenced_fields
from alphalab.sim.metrics import Metrics, metrics, yearly
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import PRICE_FIELDS, VOLUME_FIELDS, FeatureStore

from .journal import RepairJournal
from .playbook import RepairCapabilities, RepairContext, RepairPlaybook, RepairProposal, load_playbook

_LAST_IS_YEARS = range(date.fromisoformat(IS_END).year - 4, date.fromisoformat(IS_END).year + 1)
_MAX_DRAWDOWN = 0.25
_FIELD_TYPES = {**dict.fromkeys(PRICE_FIELDS, "price"), **dict.fromkeys(VOLUME_FIELDS, "volume"),
                **dict.fromkeys(GROUP_INPUTS, "group"), "returns": "returns", "cap": "size"}


@dataclass(frozen=True)
class RepairEvaluation:
    card_id: str
    attempt_id: str
    calibration_id: str
    expression: str
    settings: SimSettings
    metrics: Metrics
    checks: CheckReport
    last_five_sharpes: tuple[float | None, ...]
    ladder_85_passed: bool

    @property
    def stable_years(self) -> bool:
        return (all(s is not None and math.isfinite(s) for s in self.last_five_sharpes)
                and sum(s is not None and s > 0 for s in self.last_five_sharpes) >= 4)


@dataclass(frozen=True)
class RobustnessEvidence:
    """The card's sign verdict and the observed adjacent variants for a repaired expression.

    Evaluate the adjacent window and neutralization through ``RepairWorkflow.evaluate`` so those
    simulations also count toward the card's budget. The caller chooses the adjacent window from
    the hypothesis card's variant grid.
    """

    sign_matches: bool
    window_neighbor: RepairEvaluation
    neutralization_neighbor: RepairEvaluation


@dataclass(frozen=True)
class RepairChoice:
    parent: RepairEvaluation
    proposal: RepairProposal
    context_key: str


@dataclass(frozen=True)
class RepairResult:
    child: RepairEvaluation
    success: bool


class RepairWorkflow:
    """Measure existing cards on 2014–2023 and learn from the observed local check outcomes."""

    def __init__(self, store: FeatureStore, conventions: Conventions, *, pool: Pool | None = None,
                 playbook: RepairPlaybook | None = None, rng: Random | None = None,
                 journal: RepairJournal | None = None):
        self.conventions = conventions
        self.calibration_id = require_accepted_calibration(store.root, conventions)
        self.store = store.as_of(date.fromisoformat(IS_END))
        self.journal = RepairJournal(store.root) if journal is None else journal
        self.playbook = load_playbook() if playbook is None else playbook
        self._rng = Random() if rng is None else rng
        self._config = load_config()
        self._against = {} if pool is None else {
            e.pool_id: (pool.pnl(e.pool_id, "IS"), e.is_metrics.sharpe)
            for e in pool.members(set(DEFAULT_AGAINST))
        }
        self._corr_index = PoolCorrIndex(self._against)

    def _require_current_calibration(self) -> None:
        current = require_accepted_calibration(self.store.root, self.conventions)
        if current != self.calibration_id:
            raise CalibrationEvidenceError("Calibration changed during the repair workflow. Start a new workflow.")

    def _assess(self, card_id: str, attempt_id: str, expression: str, settings: SimSettings) -> RepairEvaluation:
        result = simulate(expression, settings, self.store, self.conventions, include_next_session=False,
                          keep_weights=False)
        overall = metrics(result, extended=False)
        sub = {
            u: metrics(simulate(expression, settings, self.store, self.conventions, universe_override=u,
                                include_next_session=False, keep_weights=False), extended=False)
            for u in self._config["sub_universes"]
        }
        cc = self._config["correlation"]
        corr = correlation_check(result.pnl, overall.sharpe, self._corr_index, threshold=cc["max_corr"],
                                 improvement=cc["sharpe_margin"] - 1)
        checks = run_checks(result, overall, sub, corr, self._config)
        year_sharpes = dict(yearly(result).select("year", "sharpe").iter_rows())
        ladder_85 = is_ladder(result.pnl, date.fromisoformat(IS_END), overall.turnover, settings.delay,
                              scale=0.85, cfg=self._config, annualization=self.conventions.annualization)
        return RepairEvaluation(card_id, attempt_id, self.calibration_id, expression, settings, overall, checks,
                                tuple(year_sharpes.get(y) for y in _LAST_IS_YEARS), ladder_85.passed)

    def evaluate(self, card_id: str, attempt_id: str, expression: str, settings: SimSettings, *,
                 budget: int) -> RepairEvaluation | None:
        """Reserve and run a base expression or variant. An already-reserved attempt returns None."""
        self._require_current_calibration()
        if (settings.region, settings.universe, settings.delay) != ("USA", "TOP3000", 1):
            raise ValueError("Measured repairs require USA TOP3000 with delay 1.")
        if not self.journal.record_evaluation(card_id, attempt_id, budget=budget):
            return None
        settings = replace(settings, startDate=IS_START, endDate=IS_END)
        return self._assess(card_id, attempt_id, expression, settings)

    def _observations(self, evaluated: RepairEvaluation) -> RepairContext:
        extra = set()
        if not evaluated.stable_years:
            extra.add("UNSTABLE_IS_YEARS")
        if evaluated.metrics.drawdown >= _MAX_DRAWDOWN:
            extra.add("HIGH_DRAWDOWN")
        return RepairContext.from_report(evaluated.checks, additional_failures=frozenset(extra),
                                         turnover_min=self._config["turnover"]["min"])

    def plan(self, parent: RepairEvaluation, context: RepairContext, validation_panel: dict[str, pl.DataFrame], *,
             capabilities: RepairCapabilities, budget: int, use_posterior: bool = True) -> tuple[RepairChoice, ...]:
        """Order eligible revisions by contextual Thompson sampling or by the playbook's fixed priority."""
        self._require_current_calibration()
        if parent.calibration_id != self.calibration_id:
            raise ValueError("Evaluate the parent with the current calibration before planning a revision.")
        total, repairs = self.journal.usage(parent.card_id)
        observed = self._observations(parent)
        context = replace(context, failures=observed.failures, turnover=observed.turnover,
                          coverage_passed=observed.coverage_passed, repairs_tried=repairs,
                          card_trials_remaining=max(0, budget - total))
        plan = self.playbook.propose(parent.expression, parent.settings, context, validation_panel,
                                     capabilities=capabilities, limit_to_budget=False)
        if not plan.proposals:
            return ()
        fields = referenced_fields(parent.expression, set(validation_panel))
        turnover = parent.metrics.turnover
        t = self._config["turnover"]
        band = ("low" if turnover <= t["min"] else "high" if turnover >= t["max"] else
                "moderate" if turnover <= self.playbook.fitness_turnover_split else "elevated")
        key = json.dumps([self.playbook.version, sorted(context.failures), band,
                          sorted({_FIELD_TYPES.get(f, "other") for f in fields}), parent.settings.neutralization])
        eligible = [p for p in plan.proposals if p.account_verified]
        if not use_posterior:
            return tuple(RepairChoice(parent, p, key) for p in eligible)
        counts = self.journal.rule_counts(self.calibration_id, context_key=key)

        def sample(proposal: RepairProposal) -> float:
            successes, trials = counts.get(proposal.rule_id, (0, 0))
            return self._rng.betavariate(1 + successes, 1 + trials - successes)

        return tuple(RepairChoice(parent, p, key) for p in sorted(eligible, key=sample, reverse=True))

    def _robustness(self, child: RepairEvaluation, evidence: RobustnessEvidence) -> dict[str, bool]:
        w, n = evidence.window_neighbor, evidence.neutralization_neighbor
        if any((v.card_id, v.calibration_id) != (child.card_id, self.calibration_id) for v in (w, n)):
            raise ValueError("Both robustness neighbours must be evaluated on this card and calibration.")
        if (w.settings != child.settings or w.expression == child.expression
                or n.expression != child.expression or n.settings.neutralization == child.settings.neutralization
                or replace(n.settings, neutralization=child.settings.neutralization) != child.settings
                or len({w.attempt_id, n.attempt_id, child.attempt_id}) != 3):
            raise ValueError("Supply distinct adjacent window and neutralization variants for the repaired expression.")
        return {"hypothesis_sign": evidence.sign_matches, "window_ladder_85": w.ladder_85_passed,
                "neutralization_ladder_85": n.ladder_85_passed, "stable_years": child.stable_years}

    def revise(self, choice: RepairChoice, attempt_id: str, *, budget: int,
               robustness: Callable[[RepairEvaluation], RobustnessEvidence | None]) -> RepairResult | None:
        """Run a planned revision once. Compute a reward only from its in-sample check vector and gates."""
        self._require_current_calibration()
        parent, proposal = choice.parent, choice.proposal
        before = self._observations(parent).failures
        if (parent.calibration_id != self.calibration_id or not proposal.account_verified
                or proposal.settings.startDate != IS_START or proposal.settings.endDate != IS_END
                or not proposal.targets or proposal.targets - before or self.playbook.reject_on in before):
            raise ValueError("This revision requires an eligible, account-verified choice from the current workflow.")
        reserved = self.journal.begin_repair(
            parent.card_id, attempt_id, budget=budget, max_repairs=self.playbook.max_repair_trials_per_card,
            calibration_id=self.calibration_id, context_key=choice.context_key, rule_id=proposal.rule_id,
            details={"parent": asdict(parent), "targets": sorted(proposal.targets),
                     "expression": proposal.expression, "settings": proposal.settings.to_brain()},
        )
        if not reserved:
            return None
        outcome = {}
        try:
            child = self._assess(parent.card_id, attempt_id, proposal.expression, proposal.settings)
            outcome["child"] = asdict(child)
            after = self._observations(child).failures
            failed_before = {line.name for line in parent.checks.lines if not line.passed}
            failed_after = {line.name for line in child.checks.lines if not line.passed}
            success = not (proposal.targets & after or after - before or failed_after - failed_before)
            if success:
                evidence = robustness(child)
                gates = None if evidence is None else self._robustness(child, evidence)
                outcome["robustness"] = gates
                success = gates is not None and all(gates.values())
            self._require_current_calibration()
        except Exception as exc:
            outcome["error"] = f"{type(exc).__name__}: {exc}"
            self.journal.finish_repair(parent.card_id, attempt_id, outcome=outcome, success=None)
            raise
        self.journal.finish_repair(parent.card_id, attempt_id, outcome=outcome, success=success)
        return RepairResult(child, success)

    def rule_counts(self) -> dict[str, tuple[int, int]]:
        """Local success and measured-trial totals by rule for the currently accepted calibration."""
        self._require_current_calibration()
        return self.journal.rule_counts(self.calibration_id)
