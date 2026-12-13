"""Local evidence of the latest completed full simulator calibration."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from dataclasses import asdict
from pathlib import Path

from alphalab.sim.settings import Conventions
from alphalab.utils.private import refuse_inside_git

_RECEIPT = "acceptance.json"
_VERSION = 3  # Includes batch-two execution and universe conventions.
_REPORT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.md")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class CalibrationEvidenceError(ValueError):
    """A measured simulation requires a valid, matching calibration receipt."""


def conventions_json(conventions: Conventions) -> bytes:
    """Stable serialization shared by the receipt and calibration checkpoints."""
    data = asdict(conventions)
    data["universe_rule"]["eligible_subtypes"] = sorted(conventions.universe_rule.eligible_subtypes)
    return json.dumps(data, sort_keys=True).encode("utf-8")


def write_calibration_receipt(report: Path, report_sha256: str, conventions: Conventions, *, accepted: bool) -> None:
    """Atomically publish a full run's verdict beside its local report."""
    receipt = {
        "version": _VERSION,
        "accepted": accepted,
        "report": report.name,
        "report_sha256": report_sha256,
        "conventions_sha256": hashlib.sha256(conventions_json(conventions)).hexdigest(),
    }
    path = report.with_name(_RECEIPT)
    refuse_inside_git([path], "the calibration receipt")
    temp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with temp:
            json.dump(receipt, temp, sort_keys=True, indent=2)
            temp.write("\n")
        Path(temp.name).replace(path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def require_accepted_calibration(lake_root: Path, conventions: Conventions) -> str:
    """Return the accepted report's SHA-256 or raise ``CalibrationEvidenceError``."""
    path = lake_root / "reports" / "calibration" / _RECEIPT
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CalibrationEvidenceError("Calibration receipt is missing. Run a full calibration.") from None
    except (OSError, ValueError):
        raise CalibrationEvidenceError("Calibration receipt is invalid. Run a full calibration.") from None

    if (not isinstance(receipt, dict) or type(receipt.get("version")) is not int
            or receipt["version"] != _VERSION or type(receipt.get("accepted")) is not bool):
        raise CalibrationEvidenceError("Calibration receipt is invalid. Run a full calibration.")
    report = receipt.get("report")
    report_sha256 = receipt.get("report_sha256")
    conventions_sha256 = receipt.get("conventions_sha256")
    if (not isinstance(report, str) or not _REPORT_NAME.fullmatch(report)
            or not isinstance(report_sha256, str) or not _SHA256.fullmatch(report_sha256)
            or not isinstance(conventions_sha256, str) or not _SHA256.fullmatch(conventions_sha256)):
        raise CalibrationEvidenceError("Calibration receipt is invalid. Run a full calibration.")
    if not receipt["accepted"]:
        raise CalibrationEvidenceError("The latest full calibration failed acceptance.")
    if conventions_sha256 != hashlib.sha256(conventions_json(conventions)).hexdigest():
        raise CalibrationEvidenceError("Calibration receipt uses different simulation conventions.")
    try:
        with path.with_name(report).open("rb") as data:
            actual = hashlib.file_digest(data, "sha256").hexdigest()
    except OSError:
        raise CalibrationEvidenceError("Calibration receipt is stale. Its report is unavailable.") from None
    if actual != report_sha256:
        raise CalibrationEvidenceError("Calibration receipt is stale. Its report has changed.")
    return report_sha256
