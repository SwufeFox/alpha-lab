"""Correlation check logic."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from math import isfinite, sqrt

import numpy as np
import polars as pl

from alphalab.brain.journal.models import CheckResult, Correlation, SubmittedPnl, Version

CORR_THRESHOLD = 0.7
IMPROVEMENT_THRESHOLD = 10.0  # percent


def _pearson_finite(x: np.ndarray, y: np.ndarray) -> float | None:
    """Pearson correlation over finite overlapping pairs; returns None if <2 finite pairs or zero variance."""
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 2:
        return None
    xm = x[mask]
    ym = y[mask]
    if xm.min() == xm.max() or ym.min() == ym.max():
        return None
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


def _improvement_and_pass(new_sharpe: float, exist_sharpe: float, corr: float) -> tuple[float, bool]:
    """Compute Sharpe improvement percentage and pass decision matching check_correlation."""
    if exist_sharpe == 0:
        improv = float("inf") if new_sharpe > 0 else 0.0
    else:
        improv = (new_sharpe - exist_sharpe) / abs(exist_sharpe) * 100
    passed = corr < CORR_THRESHOLD or improv >= IMPROVEMENT_THRESHOLD
    return improv, passed


class SubmittedCorrelationIndex:
    """Pre-aligned 2D NumPy matrix of submitted PnL histories for vectorized correlation checks."""

    def __init__(
        self,
        version_ids: tuple[str, ...],
        alpha_ids: tuple[str, ...],
        sharpes: np.ndarray,
        dates: tuple[str, ...],
        matrix: np.ndarray,
    ) -> None:
        self._version_ids = version_ids
        self._alpha_ids = alpha_ids
        self._sharpes = sharpes
        self._dates = dates
        self._date_to_col = {d: i for i, d in enumerate(dates)}
        self._matrix = matrix
        self._all_finite = matrix.size > 0 and bool(np.isfinite(matrix).all())
        if self._all_finite:
            self._full_dy: np.ndarray | None = matrix - matrix.mean(axis=1, keepdims=True)
            self._full_y_ss: np.ndarray | None = np.einsum("ij,ij->i", self._full_dy, self._full_dy)
            self._full_nonconst: np.ndarray | None = matrix.min(axis=1) != matrix.max(axis=1)
        else:
            self._full_dy = None
            self._full_y_ss = None
            self._full_nonconst = None
        self.version_to_alpha: dict[str, str] = dict(zip(version_ids, alpha_ids, strict=True))

    @classmethod
    def from_versions(cls, versions: Sequence[Version | SubmittedPnl]) -> SubmittedCorrelationIndex:
        """Align submitted versions onto a shared sorted date axis inside a float64 matrix."""
        kept: list[Version | SubmittedPnl] = []
        date_set: set[str] = set()
        for version in versions:
            if not version.pnl_data or version.sharpe is None or not isfinite(version.sharpe):
                continue
            kept.append(version)
            for point in version.pnl_data:
                date_set.add(point["date"])

        if not kept:
            return cls(
                version_ids=(),
                alpha_ids=(),
                sharpes=np.empty(0, dtype=np.float64),
                dates=(),
                matrix=np.empty((0, 0), dtype=np.float64),
            )

        sorted_dates = tuple(sorted(date_set))
        date_to_col = {d: i for i, d in enumerate(sorted_dates)}
        matrix = np.full((len(kept), len(sorted_dates)), np.nan, dtype=np.float64)

        version_ids: list[str] = []
        alpha_ids: list[str] = []
        sharpes = np.empty(len(kept), dtype=np.float64)

        for row_idx, version in enumerate(kept):
            version_ids.append(version.id)
            alpha_ids.append(version.alpha_id)
            sharpes[row_idx] = float(version.sharpe)
            row = matrix[row_idx]
            # Iterate in order so duplicate date strings preserve last-entry-wins semantics.
            for point in version.pnl_data:
                col = date_to_col[point["date"]]
                raw_ret = point["ret"]
                if raw_ret is None:
                    row[col] = np.nan
                else:
                    val = float(raw_ret)
                    row[col] = val if isfinite(val) else np.nan

        return cls(
            version_ids=tuple(version_ids),
            alpha_ids=tuple(alpha_ids),
            sharpes=sharpes,
            dates=sorted_dates,
            matrix=matrix,
        )

    def without_alpha(self, alpha_id: str) -> SubmittedCorrelationIndex:
        """Return a new index with all rows for alpha_id removed."""
        if alpha_id not in self._alpha_ids:
            return self

        keep_indices = [i for i, aid in enumerate(self._alpha_ids) if aid != alpha_id]
        if not keep_indices:
            return type(self)(
                version_ids=(),
                alpha_ids=(),
                sharpes=np.empty(0, dtype=np.float64),
                dates=(),
                matrix=np.empty((0, 0), dtype=np.float64),
            )

        new_version_ids = tuple(self._version_ids[i] for i in keep_indices)
        new_alpha_ids = tuple(self._alpha_ids[i] for i in keep_indices)
        new_sharpes = self._sharpes[keep_indices].copy()
        sub_matrix = self._matrix[keep_indices]

        if self._all_finite:
            new_dates = self._dates
            new_matrix = sub_matrix.copy()
        else:
            col_mask = np.isfinite(sub_matrix).any(axis=0)
            if bool(col_mask.all()):
                new_dates = self._dates
                new_matrix = sub_matrix.copy()
            else:
                new_dates = tuple(d for d, keep in zip(self._dates, col_mask) if keep)
                new_matrix = sub_matrix[:, col_mask].copy()

        return type(self)(
            version_ids=new_version_ids,
            alpha_ids=new_alpha_ids,
            sharpes=new_sharpes,
            dates=new_dates,
            matrix=new_matrix,
        )

    def with_version(self, version: Version | SubmittedPnl) -> SubmittedCorrelationIndex:
        """Return a new index with version inserted or replacing any prior rows for version.alpha_id."""
        if not version.pnl_data or version.sharpe is None or not isfinite(version.sharpe):
            return self.without_alpha(version.alpha_id)

        base = self.without_alpha(version.alpha_id)
        if not base._version_ids:
            return type(self).from_versions([version])

        # Iterate in order so duplicate date strings preserve last-entry-wins semantics.
        new_points: dict[str, float] = {}
        for point in version.pnl_data:
            raw_ret = point["ret"]
            if raw_ret is None:
                new_points[point["date"]] = float("nan")
            else:
                val = float(raw_ret)
                new_points[point["date"]] = val if isfinite(val) else float("nan")

        n_rows = len(base._version_ids)
        base_date_to_col = base._date_to_col

        if new_points.keys() <= base_date_to_col.keys():
            new_dates = base._dates
            n_cols = len(new_dates)
            matrix = np.empty((n_rows + 1, n_cols), dtype=np.float64)
            matrix[:n_rows] = base._matrix
            new_row = matrix[n_rows]
            new_row.fill(np.nan)
            for d, val in new_points.items():
                new_row[base_date_to_col[d]] = val
        else:
            new_dates = tuple(sorted(base_date_to_col.keys() | new_points.keys()))
            new_date_to_col = {d: i for i, d in enumerate(new_dates)}
            n_cols = len(new_dates)
            matrix = np.full((n_rows + 1, n_cols), np.nan, dtype=np.float64)
            if base._dates:
                old_cols = np.fromiter(
                    (new_date_to_col[d] for d in base._dates),
                    dtype=np.intp,
                    count=len(base._dates),
                )
                matrix[:n_rows, old_cols] = base._matrix
            new_row = matrix[n_rows]
            for d, val in new_points.items():
                new_row[new_date_to_col[d]] = val

        new_version_ids = (*base._version_ids, version.id)
        new_alpha_ids = (*base._alpha_ids, version.alpha_id)
        new_sharpes = np.empty(n_rows + 1, dtype=np.float64)
        new_sharpes[:n_rows] = base._sharpes
        new_sharpes[n_rows] = float(version.sharpe)

        return type(self)(
            version_ids=new_version_ids,
            alpha_ids=new_alpha_ids,
            sharpes=new_sharpes,
            dates=new_dates,
            matrix=matrix,
        )

    def check(
        self,
        new_pnl: pl.Series,
        new_sharpe: float,
        dates: list[date],
        *,
        exclude_alpha_id: str | None = None,
    ) -> CheckResult:
        """Compute vectorized Pearson correlations against all non-self submitted rows."""
        new_arr = new_pnl.cast(pl.Float64).fill_null(float("nan")).to_numpy()
        if len(dates) != len(new_arr):
            raise ValueError(f"dates length ({len(dates)}) must match new_pnl length ({len(new_arr)})")

        n_rows = len(self._version_ids)
        if n_rows == 0 or len(new_arr) < 2:
            return CheckResult(details=[])

        # Align candidate dates to index columns (preserving last-entry-wins on duplicate candidate dates).
        date_to_col = self._date_to_col
        cand_by_col: dict[int, float] = {}
        for day, val in zip(dates, new_arr):
            col = date_to_col.get(day.isoformat())
            if col is not None:
                cand_by_col[col] = float(val)

        if len(cand_by_col) < 2:
            return CheckResult(details=[])

        finite_pairs = [(col, val) for col, val in cand_by_col.items() if isfinite(val)]
        if len(finite_pairs) < 2:
            return CheckResult(details=[])

        cols = np.fromiter((col for col, _ in finite_pairs), dtype=np.intp, count=len(finite_pairs))
        x = np.fromiter((val for _, val in finite_pairs), dtype=np.float64, count=len(finite_pairs))

        if exclude_alpha_id is None:
            row_indices: np.ndarray | None = None
        else:
            row_indices = np.fromiter(
                (i for i, aid in enumerate(self._alpha_ids) if aid != exclude_alpha_id),
                dtype=np.intp,
            )
            if len(row_indices) == 0:
                return CheckResult(details=[])

        n_dates = len(self._dates)
        full_axis = (
            len(cols) == n_dates
            and int(cols[0]) == 0
            and int(cols[-1]) == n_dates - 1
            and bool(np.all(cols[1:] == cols[:-1] + 1))
        )

        if self._all_finite:
            if x.min() == x.max():
                return CheckResult(details=[])
            dx = x - x.mean()
            x_ss = float(np.dot(dx, dx))
            if x_ss == 0.0:
                return CheckResult(details=[])
            active_indices = np.arange(n_rows, dtype=np.intp) if row_indices is None else row_indices
            if (
                full_axis
                and self._full_dy is not None
                and self._full_y_ss is not None
                and self._full_nonconst is not None
            ):
                dy = self._full_dy if row_indices is None else self._full_dy[row_indices]
                y_ss = self._full_y_ss if row_indices is None else self._full_y_ss[row_indices]
                y_nonconst = self._full_nonconst if row_indices is None else self._full_nonconst[row_indices]
                xy = dy @ dx
            else:
                Y_act = self._matrix[:, cols] if row_indices is None else self._matrix[row_indices][:, cols]
                y_nonconst = Y_act.min(axis=1) != Y_act.max(axis=1)
                dy = Y_act - Y_act.mean(axis=1, keepdims=True)
                y_ss = np.einsum("ij,ij->i", dy, dy)
                xy = dy @ dx
            denom = sqrt(x_ss) * np.sqrt(y_ss)
            good = y_nonconst & (y_ss > 0.0) & (denom > 0.0) & np.isfinite(denom)
        else:
            if full_axis:
                Y = self._matrix if row_indices is None else self._matrix[row_indices]
            elif row_indices is None:
                Y = self._matrix[:, cols]
            else:
                Y = self._matrix[row_indices][:, cols]
            valid = np.isfinite(Y)
            counts = valid.sum(axis=1)
            has_pairs = counts >= 2
            if not np.any(has_pairs):
                return CheckResult(details=[])

            base_indices = np.arange(n_rows, dtype=np.intp) if row_indices is None else row_indices
            active_indices = base_indices[has_pairs]
            Y_act = Y[has_pairs]
            V_act = valid[has_pairs]

            if bool(V_act.all()):
                if x.min() == x.max():
                    return CheckResult(details=[])
                dx = x - x.mean()
                x_ss = float(np.dot(dx, dx))
                if x_ss == 0.0:
                    return CheckResult(details=[])
                y_nonconst = Y_act.min(axis=1) != Y_act.max(axis=1)
                dy = Y_act - Y_act.mean(axis=1, keepdims=True)
                y_ss = np.einsum("ij,ij->i", dy, dy)
                xy = dy @ dx
                denom = sqrt(x_ss) * np.sqrt(y_ss)
                good = y_nonconst & (y_ss > 0.0) & (denom > 0.0) & np.isfinite(denom)
            else:
                n_act = counts[has_pairs].astype(np.float64)
                Y_zero = np.where(V_act, Y_act, 0.0)
                x_min = np.where(V_act, x, np.inf).min(axis=1)
                x_max = np.where(V_act, x, -np.inf).max(axis=1)
                y_min = np.where(V_act, Y_act, np.inf).min(axis=1)
                y_max = np.where(V_act, Y_act, -np.inf).max(axis=1)
                nonconst = (x_min != x_max) & (y_min != y_max)
                x_mean = (V_act.astype(np.float64) @ x) / n_act
                y_mean = Y_zero.sum(axis=1) / n_act
                dx = np.where(V_act, x - x_mean[:, None], 0.0)
                dy = np.where(V_act, Y_zero - y_mean[:, None], 0.0)
                x_ss_arr = np.einsum("ij,ij->i", dx, dx)
                y_ss = np.einsum("ij,ij->i", dy, dy)
                xy = np.einsum("ij,ij->i", dx, dy)
                denom = np.sqrt(x_ss_arr) * np.sqrt(y_ss)
                good = nonconst & (x_ss_arr > 0.0) & (y_ss > 0.0) & (denom > 0.0) & np.isfinite(denom)

        corrs = np.full(len(active_indices), np.nan, dtype=np.float64)
        np.divide(xy, denom, out=corrs, where=good)
        corrs = np.clip(corrs, -1.0, 1.0)

        details: list[Correlation] = []
        for pos, row_idx in enumerate(active_indices):
            corr = float(corrs[pos])
            if not isfinite(corr):
                continue
            exist_sharpe = float(self._sharpes[row_idx])
            improv, passed = _improvement_and_pass(new_sharpe, exist_sharpe, corr)
            details.append(
                Correlation(
                    new_alpha_id="",
                    exist_alpha_id=self._version_ids[row_idx],
                    corr=corr,
                    new_sharpe=new_sharpe,
                    exist_sharpe=exist_sharpe,
                    improvement=improv,
                    passed=passed,
                )
            )

        return CheckResult(details=details)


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

        improv, passed = _improvement_and_pass(new_sharpe, version.sharpe, corr)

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
