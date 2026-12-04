"""Read recorded BRAIN checks for successful repairs and report local disagreements."""
import re
from collections import defaultdict

from alphalab.brain.pool.registry import Pool

from .journal import RepairJournal


def disagreements(journal: RepairJournal, pool: Pool, calibration_id: str) -> list[tuple[str, int, int]]:
    """Return rule, disagreeing handoffs, and comparable handoffs for this calibration."""
    counts = defaultdict(dict)
    for entry in pool.members({"handed_off", "brain_checked", "submitted", "rejected"}):
        feedback = entry.feedback or {}
        observed = feedback.get("checks")
        if not entry.card_id or not feedback.get("brain_alpha_id") or not isinstance(observed, dict):
            continue
        settings = entry.settings.to_brain()
        expression = re.sub(r"\s+", "", entry.expression).rstrip(";")
        for rule, outcome in journal.successful_repairs(calibration_id, entry.card_id):
            child = outcome.get("child")
            if (child is None or child["settings"] != settings
                    or re.sub(r"\s+", "", child["expression"]).rstrip(";") != expression):
                continue
            comparable = [line for line in child["checks"]["lines"]
                          if line["name"] != "correlation" and type(observed.get(line["name"])) is bool]
            if comparable:
                drift = any(line["passed"] != observed[line["name"]] for line in comparable)
                counts[rule][entry.pool_id] = counts[rule].get(entry.pool_id, False) or drift
    return [(rule, sum(flags.values()), len(flags)) for rule, flags in sorted(counts.items())]
