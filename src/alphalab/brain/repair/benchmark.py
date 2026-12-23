"""Compare fixed-priority repairs, shuffled eligible repairs, and no repair on Alpha101."""
from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import date, datetime, timezone
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

import polars as pl

from alphalab.brain.pool.export import IS_END, IS_START, OS_START
from alphalab.dsl import AlphaError, AlphaParseError
from alphalab.sim.alpha101 import load_library
from alphalab.sim.calibration_evidence import CalibrationEvidenceError
from alphalab.sim.engine import GROUP_FIELDS, simulate
from alphalab.sim.expr import referenced_fields
from alphalab.sim.metrics import metrics
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore
from alphalab.utils.private import private_temp_base, refuse_inside_git

from .expression import adjacent_window
from .journal import RepairJournal
from .playbook import RepairCapabilities, RepairContext
from .workflow import RepairChoice, RepairEvaluation, RepairWorkflow, RobustnessEvidence, _MAX_DRAWDOWN

_TRIAL_ERRORS = (OSError, ArithmeticError, ValueError, KeyError, TypeError, AlphaError, AlphaParseError,
                 pl.exceptions.PolarsError)
_NEUTRAL_NEIGHBOR = {"MARKET": "INDUSTRY", "INDUSTRY": "MARKET", "SUBINDUSTRY": "INDUSTRY"}


def load_capabilities(path: Path) -> RepairCapabilities:
    """Read a private account snapshot of BRAIN call names and supported setting values."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"operators", "settings"}:
        raise ValueError("Capability JSON requires operators and settings.")
    ops, settings = data["operators"], data["settings"]
    if not isinstance(ops, list) or not ops or any(not isinstance(op, str) or not op for op in ops):
        raise ValueError("Capability operators must be a nonempty list of BRAIN call names.")
    if not isinstance(settings, dict) or any(
        not isinstance(values, list) or any(type(value) not in (str, int, float) for value in values)
        for values in settings.values()
    ):
        raise ValueError("Capability settings must map setting names to lists of allowed values.")
    return RepairCapabilities(frozenset(ops), frozenset((k, v) for k, values in settings.items() for v in values))


def _validation_panel(store: FeatureStore, expressions: Iterable[str]) -> dict[str, pl.DataFrame]:
    known = store.fields()
    fields = set(GROUP_FIELDS.values()) & known
    for expression in expressions:
        fields.update(referenced_fields(expression, known))
    sessions = store.sessions(date.fromisoformat(IS_START), date.fromisoformat(IS_END))
    if not len(sessions):
        raise ValueError("The lake has no in-sample sessions for the repair benchmark.")
    start, end = sessions[max(0, len(sessions) - 260)].item(), sessions[-1].item()
    ids = store.columns(start, end)[:24]
    if not len(ids):
        raise ValueError("The in-sample TOP3000 has no members for repair validation.")
    return {f: store.load(f, start, end).select("date", *ids) for f in sorted(fields)}


def _qualifies(evaluation: RepairEvaluation) -> bool:
    return evaluation.checks.passed and evaluation.stable_years and evaluation.metrics.drawdown < _MAX_DRAWDOWN


def _arm(workflow: RepairWorkflow, parent: RepairEvaluation, choices: Sequence[RepairChoice], policy: str,
         capabilities: RepairCapabilities, panel: dict[str, pl.DataFrame],
         budget: int) -> tuple[dict, RepairEvaluation | None]:
    parent = replace(parent, card_id=f"{parent.card_id}/{policy}")
    attempts = []
    selected = None

    def robustness(child: RepairEvaluation) -> RobustnessEvidence | None:
        shifted = adjacent_window(child.expression)
        neutralization = _NEUTRAL_NEIGHBOR.get(child.settings.neutralization)
        group = GROUP_FIELDS.get(neutralization)
        if (shifted is None or ("neutralization", neutralization) not in (capabilities.settings or ())
                or (group is not None and group not in panel)):
            return None
        window = workflow.evaluate(child.card_id, f"{child.attempt_id}/window", shifted, child.settings, budget=budget)
        neutral = workflow.evaluate(child.card_id, f"{child.attempt_id}/neutralization", child.expression,
                                    replace(child.settings, neutralization=neutralization), budget=budget)
        if window is None or neutral is None:
            return None
        # Alpha101 uses the published directional expression. The benchmark only enables
        # the playbook's setting and directional-signal edits, with no alternate card signals.
        return RobustnessEvidence(True, window, neutral)

    for choice in choices[:workflow.playbook.max_repair_trials_per_card]:
        rule = choice.proposal.rule_id
        try:
            result = workflow.revise(replace(choice, parent=parent), rule, budget=budget, robustness=robustness)
        except CalibrationEvidenceError:
            raise
        except _TRIAL_ERRORS as exc:
            attempts.append({"rule": rule, "error": f"{type(exc).__name__}: {exc}"})
            continue
        child = result.child
        attempts.append({"rule": rule, "success": result.success, "metrics": asdict(child.metrics),
                         "checks": asdict(child.checks), "sharpe_delta": child.metrics.sharpe - parent.metrics.sharpe})
        if result.success and _qualifies(child):
            selected = child
            break
    return {"added_evaluations": workflow.journal.usage(parent.card_id)[0], "attempts": attempts,
            "selected_rule": None if selected is None else selected.attempt_id}, selected


def _summarize(rows: dict[str, dict]) -> dict:
    count = sum(row["added_evaluations"] for row in rows.values())
    selected = [row for row in rows.values() if "holdout" in row]
    holdout = [row["holdout"] for row in selected if "metrics" in row["holdout"]]
    by_rule = defaultdict(list)
    for row in rows.values():
        for trial in row["attempts"]:
            by_rule[trial["rule"]].append(trial)
    rules = {}
    for rule, trials in sorted(by_rule.items()):
        measured = [trial for trial in trials if "success" in trial]
        wins = sum(trial["success"] for trial in measured)
        rules[rule] = {"attempts": len(trials), "measured": len(measured), "successes": wins,
                       "success_rate": wins / len(measured) if measured else None,
                       "mean_sharpe_delta": mean(t["sharpe_delta"] for t in measured) if measured else None}
    return {
        "added_evaluations": count,
        "qualifying_alphas": len(selected),
        "evaluations_per_qualifying_alpha": count / len(selected) if count and selected else None,
        "qualifying_alphas_per_evaluation": len(selected) / count if count else None,
        "holdout_evaluable": len(holdout),
        "holdout_survival": (sum(h["survived"] for h in holdout) / len(holdout)
                             if holdout and len(holdout) == len(selected) else None),
        "rules": rules,
    }


def run_benchmark(store: FeatureStore, conventions: Conventions, capabilities: RepairCapabilities, *,
                  seed: int = 0, ids: tuple[str, ...] | None = None) -> dict:
    """Evaluate the same eligible repairs under two orders and freeze choices before opening 2024 onward."""
    library = load_library()
    ids = tuple(library) if ids is None else ids
    rng = Random(seed)
    bases, held = {}, {}
    if len(set(ids)) != len(ids) or not set(ids) <= library.keys():
        raise ValueError("Benchmark IDs must be unique Alpha101 library IDs.")
    arms = {policy: {} for policy in ("playbook", "random", "no_repair")}
    if capabilities.operators is None or capabilities.settings is None:
        raise ValueError("The repair benchmark requires the account's operator and settings snapshot.")
    with TemporaryDirectory(prefix="alab-repair-benchmark-", dir=private_temp_base("the repair benchmark")) as tmp:
        workflow = RepairWorkflow(store, conventions, journal=RepairJournal(Path(tmp)))
        panel = _validation_panel(workflow.store, (library[aid] for aid in ids))
        budget = 3 * workflow.playbook.max_repair_trials_per_card  # repair and up to two neighbors per revision
        for aid in ids:
            try:
                parent = workflow.evaluate(aid, "base", library[aid], SimSettings(), budget=1)
            except CalibrationEvidenceError:
                raise
            except _TRIAL_ERRORS as exc:
                bases[aid] = {"error": f"{type(exc).__name__}: {exc}"}
                continue
            bases[aid] = {"metrics": asdict(parent.metrics), "checks": asdict(parent.checks),
                          "stable_years": parent.stable_years}
            arms["no_repair"][aid] = {"added_evaluations": 0, "attempts": [], "selected_rule": None}
            if _qualifies(parent):
                held["no_repair", aid] = parent
                continue
            if parent.checks.passed:
                continue
            context = RepairContext(frozenset(), adjust_horizon=True)
            try:
                options = workflow.plan(parent, context, panel, capabilities=capabilities, budget=budget + 1,
                                        use_posterior=False)
            except CalibrationEvidenceError:
                raise
            except _TRIAL_ERRORS as exc:
                bases[aid]["proposal_error"] = f"{type(exc).__name__}: {exc}"
                continue
            for policy, choices in (("playbook", options), ("random", rng.sample(options, len(options)))):
                row, selected = _arm(workflow, parent, choices, policy, capabilities, panel, budget)
                arms[policy][aid] = row
                if selected is not None:
                    held[policy, aid] = selected
        workflow._require_current_calibration()
        os_days = store.sessions(date.fromisoformat(OS_START), date.max)
        if not len(os_days):
            raise ValueError("The lake has no out-of-sample sessions from 2024 onward.")
        end = os_days[-1].item().isoformat()
        for (policy, aid), evaluation in held.items():
            settings = replace(evaluation.settings, startDate=OS_START, endDate=end)
            try:
                os_result = simulate(evaluation.expression, settings, store, conventions, include_next_session=False,
                                     keep_weights=False)
                m = metrics(os_result, extended=False)
                holdout = {"metrics": asdict(m), "survived": m.sharpe > 0 and m.turnover > 0}
            except _TRIAL_ERRORS as exc:
                holdout = {"error": f"{type(exc).__name__}: {exc}"}
            arms[policy][aid]["holdout"] = holdout
        workflow._require_current_calibration()
    summary = {policy: _summarize(rows) for policy, rows in arms.items()}
    l0, random, control = (summary[p] for p in ("playbook", "random", "no_repair"))
    efficiency = [r["qualifying_alphas_per_evaluation"] for r in (l0, random)]
    survival = [r["holdout_survival"] for r in (l0, control)]
    beats_random = None if None in efficiency else efficiency[0] > efficiency[1]
    holds_up = None if None in survival else survival[0] >= survival[1]
    full_baseline = set(ids) == set(library) and all("metrics" in b and "proposal_error" not in b for b in bases.values())
    return {"calibration": workflow.calibration_id, "playbook_version": workflow.playbook.version, "seed": seed,
            "is_start": IS_START, "is_end": IS_END, "os_start": OS_START, "os_end": end,
            "per_arm_additional_budget": budget, "baseline": bases, "arms": arms, "summary": summary,
            "acceptance": {"full_baseline": full_baseline, "beats_random": beats_random,
                           "holdout_survival_at_least_control": holds_up,
                           "passed": full_baseline and bool(beats_random and holds_up)}}


def write_report(lake_root: Path, report: dict) -> Path:
    directory = lake_root / "reports" / "repair"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = directory / f"alpha101-{timestamp}.json"
    temp = path.with_suffix(".tmp")
    refuse_inside_git([path, temp], "the repair benchmark report")
    directory.mkdir(parents=True, exist_ok=True)
    try:
        temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path
