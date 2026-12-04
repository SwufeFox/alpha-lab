"""Correlation check logic."""
from __future__ import annotations

from datetime import date
from math import isfinite

import polars as pl

from alphalab.brain.journal.models import CheckResult, Correlation, Version

CORR_THRESHOLD = 0.7
IMPROVEMENT_THRESHOLD = 10.0  # percent


def check_correlation(
    new_pnl: pl.Series,
    new_sharpe: float,
    existing: list[Version],
    *,
    dates: list[date] | None = None,
) -> CheckResult:
    """
    Check new alpha against all submitted alphas.

    Pass criteria (per existing alpha):
        corr < 0.7  OR  (corr >= 0.7 AND improvement >= 10%)

    Overall pass: ALL individual checks pass

    Args:
        new_pnl: Daily returns of the new alpha
        new_sharpe: Sharpe ratio of the new alpha
        existing: List of submitted alpha versions with pnl_data
        dates: Session dates of the new series. When supplied, only shared dates are compared.

    Returns:
        CheckResult with passed flag, full details, and blocking alphas
    """
    dated = None if dates is None else dict(zip((d.isoformat() for d in dates), new_pnl, strict=True))

    results = []
    for version in existing:
        if not version.pnl_data or version.sharpe is None or not isfinite(version.sharpe):
            continue

        if dated is None:
            exist_pnl = pl.Series([d["ret"] for d in version.pnl_data])
            size = min(len(new_pnl), len(exist_pnl))
            df = pl.DataFrame({"new": new_pnl[:size], "exist": exist_pnl[:size]})
        else:
            existing_by_date = {point["date"]: point["ret"] for point in version.pnl_data}
            common = sorted(dated.keys() & existing_by_date.keys())
            df = pl.DataFrame({"new": [dated[d] for d in common], "exist": [existing_by_date[d] for d in common]})
        if df.height < 2:
            continue
        corr = df.select(pl.corr("new", "exist")).item()

        if corr is None or not isfinite(corr):
            continue

        if version.sharpe == 0:
            improv = float('inf') if new_sharpe > 0 else 0.0
        else:
            improv = (new_sharpe - version.sharpe) / abs(version.sharpe) * 100
        passed = corr < CORR_THRESHOLD or improv >= IMPROVEMENT_THRESHOLD

        results.append(
            Correlation(
                new_alpha_id="",  # filled by caller
                exist_alpha_id=version.id,
                corr=corr,
                new_sharpe=new_sharpe,
                exist_sharpe=version.sharpe,
                improvement=improv,
                passed=passed,
            )
        )

    return CheckResult(details=results)
