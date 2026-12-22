"""Correlation check logic."""
from __future__ import annotations

from datetime import date
from math import isfinite, sqrt

import numpy as np
import polars as pl

from alphalab.brain.journal.models import CheckResult, Correlation, Version

CORR_THRESHOLD = 0.7
IMPROVEMENT_THRESHOLD = 10.0  # percent


def _pearson_finite(x: np.ndarray, y: np.ndarray) -> float | None:
    """Pearson correlation over finite overlapping pairs; returns None if <2 finite pairs or zero variance."""
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 2:
        return None
    xm = x[mask]
    ym = y[mask]
    dx = xm - xm.mean()
    dy = ym - ym.mean()
    x_ss = float(np.dot(dx, dx))
    y_ss = float(np.dot(dy, dy))
    if x_ss == 0.0 or y_ss == 0.0:
        return None
    denom = sqrt(x_ss) * sqrt(y_ss)
    if denom == 0.0 or not isfinite(denom):
        return None
    corr = float(np.clip(np.dot(dx, dy) / denom, -1.0, 1.0))
    return corr if isfinite(corr) else None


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
    new_arr = new_pnl.cast(pl.Float64).fill_null(float("nan")).to_numpy()
    if dates is None:
        date_to_idx: dict[str, int] | None = None
    else:
        if len(dates) != len(new_arr):
            raise ValueError(f"dates length ({len(dates)}) must match new_pnl length ({len(new_arr)})")
        date_to_idx = {d.isoformat(): i for i, d in enumerate(dates)}

    results = []
    for version in existing:
        if not version.pnl_data or version.sharpe is None or not isfinite(version.sharpe):
            continue

        if date_to_idx is None:
            size = min(len(new_arr), len(version.pnl_data))
            if size < 2:
                continue
            x = new_arr[:size]
            y = np.fromiter(
                (float("nan") if d["ret"] is None else float(d["ret"]) for d in version.pnl_data[:size]),
                dtype=np.float64,
                count=size,
            )
        else:
            existing_by_date = {
                point["date"]: point["ret"]
                for point in version.pnl_data
                if point["date"] in date_to_idx
            }
            n_common = len(existing_by_date)
            if n_common < 2:
                continue
            x_idx = np.fromiter((date_to_idx[d] for d in existing_by_date), dtype=np.intp, count=n_common)
            x = new_arr[x_idx]
            y = np.fromiter(
                (float("nan") if r is None else float(r) for r in existing_by_date.values()),
                dtype=np.float64,
                count=n_common,
            )

        corr = _pearson_finite(x, y)
        if corr is None:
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
