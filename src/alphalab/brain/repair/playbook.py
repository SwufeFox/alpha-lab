"""Static repair proposals for an existing hypothesis card."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

import polars as pl
import yaml

from alphalab.brain.checks import CheckReport, load_config
from alphalab.dsl import AlphaError, AlphaParseError, compute, operators
from alphalab.sim.engine import GROUP_FIELDS, NEUTRALIZATIONS, _validate
from alphalab.sim.expr import BRAIN_TO_LOCAL, prepare
from alphalab.sim.settings import Conventions, SimSettings, bundled_config

from .expression import EXPRESSION_ACTIONS, Inapplicable, inspect, parse_program, render, rewrite

DEFAULT_PLAYBOOK = bundled_config("repair_playbook.yaml")
_FAILURES = frozenset({
    "HIGH_TURNOVER", "LOW_TURNOVER", "LOW_FITNESS", "LOW_SHARPE", "CONCENTRATED_WEIGHT",
    "LOW_SUB_UNIVERSE_SHARPE", "SELF_CORRELATION", "POOL_CORRELATION", "LOW_COVERAGE", "HIGH_DRAWDOWN",
    "UNSTABLE_IS_YEARS",
})
_ACCOUNT_OPERATORS = frozenset({"hump", "trade_when", "ts_backfill", "group_backfill", "vector_neut", "regression_neut"})
_SETTING_ACTIONS = frozenset({
    "increase_decay", "decrease_decay", "lower_truncation", "industry_setting", "subindustry_setting", "nan_handling",
})
_DSL_ERRORS = (AlphaError, AlphaParseError, ArithmeticError, TypeError, ValueError, pl.exceptions.PolarsError)
SettingValue = str | int | float


@dataclass(frozen=True)
class RepairCapabilities:
    """Optional complete BRAIN snapshots for the account, region, universe and delay being repaired.

    Operators use BRAIN names. Settings are exact (JSON key, value) pairs. None means unknown.
    Publicly documented base syntax can be proposed provisionally with no snapshot. The account-sensitive operators
    require a snapshot listing them. Nothing in an account snapshot overrides the local DSL or simulator.
    """

    operators: frozenset[str] | None = None
    settings: frozenset[tuple[str, SettingValue]] | None = None


@dataclass(frozen=True)
class RepairContext:
    """Observed check failures and the revisions allowed by the original hypothesis card."""

    failures: frozenset[str]
    turnover: float | None = None
    repairs_tried: int = 0
    card_trials_remaining: int | None = None
    coverage_passed: bool = False
    sparse_signal: bool = False
    adjust_horizon: bool = False
    relative_price: bool = False
    remove_size_overlay: bool = False
    liquidity_dependent: bool = False
    peer_comparison: bool = False
    trade_entry: str | None = None
    trade_exit: str | None = None
    field_swap: tuple[str, str] | None = None
    low_volatility_signal: str | None = None
    correlated_signal: str | None = None

    def __post_init__(self) -> None:
        if self.failures - _FAILURES:
            raise ValueError(f"Unknown repair failures: {', '.join(sorted(self.failures - _FAILURES))}")
        for name, count in (("repairs_tried", self.repairs_tried), ("card_trials_remaining", self.card_trials_remaining)):
            if count is not None and (type(count) is not int or count < 0):
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.turnover is not None and (not math.isfinite(self.turnover) or self.turnover < 0):
            raise ValueError("Turnover must be a finite nonnegative fraction")

    @classmethod
    def from_report(cls, report: CheckReport, *, additional_failures: frozenset[str] = frozenset(),
                    turnover_min: float | None = None, **card_context) -> RepairContext:
        """Adapt local checks. Supply yearly robustness and drawdown failures separately when observed."""
        direct = {"max_weight": "CONCENTRATED_WEIGHT", "weight_count": "LOW_COVERAGE",
                  "sharpe": "LOW_SHARPE", "ladder": "LOW_SHARPE", "fitness": "LOW_FITNESS",
                  "correlation": "POOL_CORRELATION"}
        failures = set(additional_failures)
        turnover, coverage_passed = None, False
        for line in report.lines:
            if line.name == "weight_count":
                coverage_passed = line.passed
            if line.name == "turnover":
                turnover = line.value
                if not line.passed and turnover is not None:
                    minimum = load_config()["turnover"]["min"] if turnover_min is None else turnover_min
                    if turnover <= minimum:
                        failures.add("LOW_TURNOVER")
                    elif line.cutoff is not None and turnover >= line.cutoff:
                        failures.add("HIGH_TURNOVER")
            elif not line.passed:
                if line.name in direct:
                    failures.add(direct[line.name])
                elif line.name.startswith("sub_"):
                    failures.add("LOW_SUB_UNIVERSE_SHARPE")
        return cls(frozenset(failures), turnover=turnover, coverage_passed=coverage_passed, **card_context)


@dataclass(frozen=True)
class RepairRule:
    id: str
    checks: frozenset[str]
    action: str
    rationale: str
    sources: tuple[str, ...]

    @property
    def account_requirement(self) -> str | None:
        """Operator name or exact setting that requires an account snapshot before use."""
        if self.action in _ACCOUNT_OPERATORS:
            return self.action
        if self.action == "nan_handling":
            return "nanHandling=ON"
        return None


@dataclass(frozen=True)
class RepairProposal:
    rule_id: str
    targets: frozenset[str]
    expression: str  # BRAIN spelling, pass through sim.expr.prepare for the local DSL
    settings: SimSettings
    account_verified: bool  # all call spellings and any setting change covered by supplied snapshots


@dataclass(frozen=True)
class RepairSkip:
    rule_id: str
    reason: str


@dataclass(frozen=True)
class RepairPlan:
    proposals: tuple[RepairProposal, ...]
    skipped: tuple[RepairSkip, ...]
    remaining_trials: int
    rejection: str | None = None


@dataclass(frozen=True)
class RepairPlaybook:
    version: int
    rules: tuple[RepairRule, ...]
    forbidden_moves: tuple[str, ...]
    max_repair_trials_per_card: int
    fitness_turnover_split: float
    reject_on: str

    def propose(self, expression: str, settings: SimSettings, context: RepairContext,
                validation_panel: dict[str, pl.DataFrame], *,
                capabilities: RepairCapabilities = RepairCapabilities(), limit_to_budget: bool = True) -> RepairPlan:
        """Propose one-edit children, each independently based on the same parent.

        The panel supplies the available fields and a small aligned example for actual DSL execution.
        Proposals consume no simulations. Charge every repair attempted against both budgets before a run.
        Disable the proposal limit to rank all eligible edits before spending the remaining budget.
        """
        remaining = max(0, self.max_repair_trials_per_card - context.repairs_tried)
        if context.card_trials_remaining is not None:
            remaining = min(remaining, context.card_trials_remaining)
        if self.reject_on in context.failures:
            return RepairPlan((), (), remaining, "Unstable in-sample years: reject the candidate under the robustness gates")
        if remaining == 0:
            return RepairPlan((), (), 0)
        targets = set(context.failures)
        fitness_target = None
        if "LOW_FITNESS" in targets and context.turnover is not None:
            fitness_target = "HIGH_TURNOVER" if context.turnover > self.fitness_turnover_split else "LOW_SHARPE"
            targets.add(fitness_target)
        matching = [(rule, rule.checks & targets) for rule in self.rules if rule.checks & targets]
        if not matching:
            return RepairPlan((), (), remaining)

        fields = set(validation_panel)
        parent = parse_program(expression)
        parent_calls = inspect(parent, fields)
        try:
            _check_account_operators(parent_calls, capabilities)
        except Inapplicable as exc:
            return RepairPlan((), tuple(RepairSkip(rule.id, str(exc)) for rule, _ in matching), remaining)
        parent_expression = render(parent)
        compute(prepare(parent_expression), **validation_panel)
        proposals, skipped = [], []
        seen = {(parent_expression, settings)}
        for rule, matched in matching:
            try:
                candidate, changed_settings = parent_expression, settings
                changed_setting = None
                _check_operator_availability(rule.action, capabilities)
                if rule.action in _SETTING_ACTIONS:
                    changed_setting = _setting_edit(rule.action, settings, context, fields, capabilities)
                    changed_settings = replace(settings, **{changed_setting[0]: changed_setting[1]})
                else:
                    if rule.action in {"linear_decay", "hump", "liquidity_decay"} and settings.decay > 0:
                        raise Inapplicable("The simulation already applies decay")
                    if rule.action in {"rank", "group_rank", "blend_low_volatility"} and settings.neutralization == "NONE":
                        raise Inapplicable("Rank-based repairs need neutralization to preserve two-sided weights")
                    child = rewrite(parent, rule.action, context, fields)
                    candidate = render(child)
                    # Reparse the emitted spelling with the same preparation used by the simulator.
                    calls = inspect(parse_program(candidate), fields)
                    _check_account_operators(calls, capabilities)
                _validate(changed_settings, Conventions())
                if (candidate, changed_settings) in seen:
                    raise Inapplicable("The edit is unchanged or duplicates a higher-priority repair")
                if limit_to_budget and len(proposals) == remaining:
                    raise Inapplicable("The remaining trial budget is filled by higher-priority proposals")
                if candidate != parent_expression:
                    compute(prepare(candidate), **validation_panel)
            except (Inapplicable, NotImplementedError) as exc:
                skipped.append(RepairSkip(rule.id, str(exc)))
                continue
            except _DSL_ERRORS as exc:
                skipped.append(RepairSkip(rule.id, f"Local validation failed: {exc}"))
                continue
            seen.add((candidate, changed_settings))
            if fitness_target in matched and fitness_target not in context.failures:
                matched = matched - {fitness_target} | {"LOW_FITNESS"}
            elif fitness_target in matched:
                matched = matched | {"LOW_FITNESS"}
            verified = capabilities.operators is not None and (changed_setting is None or capabilities.settings is not None)
            proposals.append(RepairProposal(rule.id, frozenset(matched), candidate, changed_settings, verified))
        return RepairPlan(tuple(proposals), tuple(skipped), remaining)


def _check_account_operators(calls: set[str], capabilities: RepairCapabilities) -> None:
    missing = calls & _ACCOUNT_OPERATORS if capabilities.operators is None else calls - capabilities.operators
    if missing:
        raise Inapplicable(f"BRAIN operator availability unverified: {', '.join(sorted(missing))}")


def _check_operator_availability(action: str, capabilities: RepairCapabilities) -> None:
    if action in _ACCOUNT_OPERATORS:
        missing = BRAIN_TO_LOCAL.get(action, action) not in operators.__all__
        if capabilities.operators is None or action not in capabilities.operators:
            details = f"; {action} is also unavailable in the local DSL" if missing else ""
            raise Inapplicable(f"BRAIN operator availability unverified: {action}{details}")
        if missing:
            raise Inapplicable(f"Operator unavailable in the local DSL: {action}")


def _setting_edit(action: str, settings: SimSettings, context: RepairContext, fields: set[str],
                  capabilities: RepairCapabilities) -> tuple[str, SettingValue]:
    match action:
        case "increase_decay":
            if settings.decay >= 8:
                raise Inapplicable("No greater approved decay step")
            change = ("decay", 4 if settings.decay < 4 else 8)
        case "decrease_decay":
            if settings.decay <= 0:
                raise Inapplicable("No active decay setting to reduce")
            change = ("decay", 4 if settings.decay > 4 else 0)
        case "lower_truncation":
            if not context.coverage_passed or "LOW_COVERAGE" in context.failures:
                raise Inapplicable("Needs a passing instrument-count check")
            if settings.truncation <= 0.05:
                raise Inapplicable("Needs an active truncation setting above 5%")
            change = ("truncation", 0.05)
        case "industry_setting" | "subindustry_setting":
            neutralization = "INDUSTRY" if action == "industry_setting" else "SUBINDUSTRY"
            if NEUTRALIZATIONS.index(settings.neutralization) >= NEUTRALIZATIONS.index(neutralization):
                raise Inapplicable("The simulation already uses equal or finer settings neutralization")
            if GROUP_FIELDS[neutralization] not in fields:
                raise Inapplicable(f"Needs fields: {GROUP_FIELDS[neutralization]}")
            change = ("neutralization", neutralization)
        case "nan_handling":
            if not context.sparse_signal:
                raise Inapplicable("Needs evidence that the signal is sparse")
            change = ("nanHandling", "ON")
        case _:
            raise ValueError(f"Unexpected simulation setting repair action: {action}")
    if (capabilities.settings is not None or action == "nan_handling") and change not in (capabilities.settings or ()):
        raise Inapplicable(f"BRAIN setting availability unverified: {change[0]}={change[1]}")
    return change


def _keys(mapping: dict, required: frozenset[str], label: str) -> None:
    if not isinstance(mapping, dict) or mapping.keys() != required:
        raise ValueError(f"{label} requires exactly these keys: {', '.join(sorted(required))}")


def _texts(values: list, label: str) -> tuple[str, ...]:
    if not isinstance(values, list) or not values or not all(isinstance(x, str) and x.strip() for x in values):
        raise ValueError(f"{label} requires nonempty strings")
    if len(set(values)) != len(values):
        raise ValueError(f"{label} contains duplicates")
    return tuple(values)


def load_playbook(path: str | Path = DEFAULT_PLAYBOOK) -> RepairPlaybook:
    """Load v0 rules, rejecting unknown checks, actions, source IDs and schema keys."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    _keys(data, frozenset({"version", "max_repair_trials_per_card", "fitness_turnover_split", "reject_on", "sources",
                           "forbidden_moves", "rules"}), "Repair playbook")
    if type(data["version"]) is not int or data["version"] != 0:
        raise ValueError("Only repair playbook version 0 is supported")
    budget, split = data["max_repair_trials_per_card"], data["fitness_turnover_split"]
    if type(budget) is not int or not 1 <= budget <= 3:
        raise ValueError("Repair trials per card must be between 1 and 3")
    if type(split) not in (int, float) or not 0.125 < split < 0.7:
        raise ValueError("Fitness turnover split must be above the fitness floor and below the high-turnover limit")
    if data["reject_on"] != "UNSTABLE_IS_YEARS":
        raise ValueError("The playbook must reject unstable in-sample years")
    sources = data["sources"]
    if not isinstance(sources, dict) or not sources or any(
        not isinstance(key, str) or not isinstance(url, str) or urlsplit(url).scheme != "https" or not urlsplit(url).netloc
        for key, url in sources.items()
    ):
        raise ValueError("Repair sources must map IDs to public HTTPS URLs")
    rules = []
    seen = set()
    if not isinstance(data["rules"], list) or not data["rules"]:
        raise ValueError("Repair rules must be a nonempty list")
    for item in data["rules"]:
        _keys(item, frozenset({"id", "checks", "action", "rationale", "sources"}), "Repair rule")
        rule_id, action, rationale = item["id"], item["action"], item["rationale"]
        if not all(isinstance(value, str) and value.strip() for value in (rule_id, action, rationale)):
            raise ValueError("Repair rule ID, action and rationale must be nonempty strings")
        if rule_id in seen or not rule_id.isidentifier():
            raise ValueError(f"Duplicate or invalid repair rule ID: {rule_id}")
        seen.add(rule_id)
        checks = frozenset(_texts(item["checks"], f"{rule_id} checks"))
        if checks - (_FAILURES - {"LOW_FITNESS", data["reject_on"]}):
            raise ValueError(f"{rule_id} has unknown or unroutable checks")
        if action not in EXPRESSION_ACTIONS | _SETTING_ACTIONS:
            raise ValueError(f"{rule_id} has unknown repair action: {action}")
        citations = _texts(item["sources"], f"{rule_id} sources")
        if set(citations) - sources.keys():
            raise ValueError(f"{rule_id} has unknown source IDs")
        rules.append(RepairRule(rule_id, checks, action, rationale, tuple(sources[key] for key in citations)))
    return RepairPlaybook(data["version"], tuple(rules), _texts(data["forbidden_moves"], "Forbidden moves"), budget,
                          float(split), data["reject_on"])
