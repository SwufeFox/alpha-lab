"""Static proposals and calibrated revisions for existing hypothesis cards.

Call ``load_playbook().propose(expression, settings, context, validation_panel)``
with a ``RepairContext`` built from the card and observed failures. The validation
panel is a small, aligned mapping of field names to wide Polars DataFrames. The
DSL executes the original and proposed expressions against this panel to check
operator contracts. Returned expressions use BRAIN spellings. Pass them through
``alphalab.sim.expr.prepare`` to evaluate them with the standalone local DSL.

Pass ``RepairCapabilities`` for account-sensitive operators and settings using
capabilities from the relevant account and simulation settings. An operator list
alone cannot validate a simulation setting.

After full calibration passes, use ``RepairWorkflow.evaluate`` for the parent
and other variants on the card. Use ``plan`` to rank eligible proposals and
``revise`` to evaluate a selected proposal. Use a distinct attempt ID for each
trial and the same total budget for the card throughout. The robustness callback
supplies the card's sign verdict and adjacent window and neutralization results.
Each parent, variant and repair evaluation counts once against the card's
budget. Each repair also counts toward the three-revision limit. ``rule_counts``
provides successes and measured trials per rule for the current calibration.
Trial records stay in the private lake mirror. Evaluate out-of-sample policy performance separately.
"""

from .journal import RepairJournal, TrialBudgetError
from .playbook import (
    RepairCapabilities,
    RepairContext,
    RepairPlan,
    RepairPlaybook,
    RepairProposal,
    RepairRule,
    RepairSkip,
    load_playbook,
)
from .workflow import RepairChoice, RepairEvaluation, RepairResult, RepairWorkflow, RobustnessEvidence

__all__ = [
    "RepairCapabilities", "RepairChoice", "RepairContext", "RepairEvaluation", "RepairJournal", "RepairPlan",
    "RepairPlaybook", "RepairProposal", "RepairResult", "RepairRule", "RepairSkip", "RepairWorkflow",
    "RobustnessEvidence", "TrialBudgetError", "load_playbook",
]
