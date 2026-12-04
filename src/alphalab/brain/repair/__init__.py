"""Curated alpha repair proposals for an existing hypothesis card.

Call ``load_playbook().propose(expression, settings, context, validation_panel)``
with a ``RepairContext`` built from the card and observed failures. The validation
panel is a small, aligned mapping of field names to wide Polars DataFrames. The
DSL executes the original and proposed expressions against this panel to check
operator contracts. Returned expressions use BRAIN spellings. Pass them through
``alphalab.sim.expr.prepare`` to evaluate them with the standalone local DSL.

Pass ``RepairCapabilities`` for account-sensitive operators and settings using
capabilities from the relevant account and simulation settings. An operator list
alone cannot validate a simulation setting. Run the calibration acceptance in
issue #54 before measuring repairs. An actual repair run counts toward both the
card's trial count and the three-revision limit, even when a simulation fails.
Reserve measured rewards for calibrated checks, the full check vector and
robustness gates on in-sample data. Keep out-of-sample data for evaluating the
policy and keep trial records and BRAIN results private.
"""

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

__all__ = [
    "RepairCapabilities", "RepairContext", "RepairPlan", "RepairPlaybook", "RepairProposal", "RepairRule",
    "RepairSkip", "load_playbook",
]
