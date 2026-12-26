"""Pool admission: WorldQuant BRAIN's self-correlation rule applied to the local factor pool.

A candidate enters the pool when its stored consultant checks (other than the correlation line) passed and its daily
PnL is not too correlated with the pool: per other member, corr < ``threshold`` or the new Sharpe >= (1 + improvement)
x the other's. PnL is aligned by date (inner join), over the last ``window_years`` calendar years of the new alpha's
series; others with fewer than ``MIN_OVERLAP`` overlapping days are skipped.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from datetime import date, timedelta

import numpy as np
import polars as pl

from alphalab.brain.checks import CorrResult
from alphalab.brain.pool.registry import Pool, PoolStateError

MIN_OVERLAP = 250
DEFAULT_AGAINST = frozenset({"pooled", "handed_off", "brain_checked", "submitted"})
CORR_LINE = "correlation"
_EPOCH = date(1970, 1, 1)
_SLICE_CACHE_MAX = 8


def _unit_center_rows(Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center each row of ``Y`` and normalize to unit L2 norm; return ``(unit_rows, zero_var)``."""
    dY = Y - Y.mean(axis=1, keepdims=True)
    y_ss = np.einsum("ij,ij->i", dY, dY)
    y_norm = np.sqrt(y_ss)
    zero_var = (y_ss == 0.0) | (y_norm == 0.0) | (~np.isfinite(y_norm))
    safe_norm = np.where(zero_var, 1.0, y_norm)
    dY /= safe_norm[:, None]
    if bool(zero_var.any()):
        dY[zero_var] = 0.0
    return dY, zero_var


def _corrs_against_unit(unit_rows: np.ndarray, zero_var: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Compute Pearson correlations of vector ``x`` against pre-centered unit-norm rows."""
    dx = x - x.mean()
    x_ss = float(np.dot(dx, dx))
    if x_ss == 0.0:
        return np.zeros(unit_rows.shape[0], dtype=np.float64)
    x_norm = math.sqrt(x_ss)
    if x_norm == 0.0 or not math.isfinite(x_norm):
        return np.zeros(unit_rows.shape[0], dtype=np.float64)
    corrs_arr = np.clip(unit_rows @ (dx / x_norm), -1.0, 1.0)
    if bool(zero_var.any()):
        corrs_arr[zero_var] = 0.0
    return corrs_arr


def _window_start(last, years: int):
    try:
        anchor = last.replace(year=last.year - years)
    except ValueError:  # Feb 29
        anchor = last.replace(year=last.year - years, day=28)
    return anchor + timedelta(days=1)


def _beats(new: float, other: float, improvement: float) -> bool:
    """Improvement rule: new >= other + improvement * |other| (1.1x for other >= 0; strictly higher when negative).
    Non-finite Sharpes never satisfy it."""
    if not (math.isfinite(new) and math.isfinite(other)):
        return False
    return new >= other + improvement * abs(other) - 1e-12


def _exact_pair_corr(new: pl.DataFrame, other_pnl: pl.DataFrame) -> float | None:
    """Exact Polars inner-join Pearson correlation for a single pair (used as fallback on duplicate dates)."""
    j = new.join(other_pnl.select("date", pl.col("pnl").cast(pl.Float64).alias("other")), on="date", how="inner")
    j = j.drop_nulls().filter(pl.col("new").is_finite() & pl.col("other").is_finite())
    if j.height < MIN_OVERLAP:
        return None
    x, y = j["new"].to_numpy(), j["other"].to_numpy()
    return 0.0 if x.std() == 0 or y.std() == 0 else float(np.corrcoef(x, y)[0, 1])


def _extract_finite_date_pnl(
    df: pl.DataFrame, start_int: int | None = None,
) -> tuple[np.ndarray, np.ndarray, bool] | None:
    """Extract sorted physical int32 dates, finite float64 PnL values, and duplicate-date flag.
    Returns None if the ``date`` column is not ``pl.Date`` (caller falls back to exact join)."""
    if df.height == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64), False
    if df.schema.get("date") != pl.Date:
        return None
    d_ser = df["date"]
    p_ser = df["pnl"]
    if d_ser.null_count() == 0 and p_ser.null_count() == 0:
        dates = d_ser.to_physical().to_numpy()
        vals = p_ser.to_numpy() if p_ser.dtype == pl.Float64 else p_ser.cast(pl.Float64).to_numpy()
        mask = np.isfinite(vals) if start_int is None else (dates >= start_int) & np.isfinite(vals)
        if not bool(mask.all()):
            dates = dates[mask]
            vals = vals[mask]
    else:
        d_null = d_ser.is_null().to_numpy()
        dates = d_ser.to_physical().fill_null(0).to_numpy()
        vals = p_ser.cast(pl.Float64).fill_null(float("nan")).to_numpy()
        mask = (~d_null) & np.isfinite(vals)
        if start_int is not None:
            mask &= dates >= start_int
        dates = dates[mask]
        vals = vals[mask]
    if dates.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64), False
    if dates.size > 1 and bool(np.any(dates[1:] < dates[:-1])):
        order = np.argsort(dates, kind="stable")
        dates = dates[order]
        vals = vals[order]
    has_dups = dates.size > 1 and bool(np.any(dates[1:] == dates[:-1]))
    return dates, vals, has_dups


class PoolCorrIndex:
    """Pre-aligned NumPy correlation index over a fixed or incrementally updated set of pool members.

    Aligns member ``date`` and ``pnl`` series once into a dense ``float64`` matrix (``np.nan`` for missing or
    non-finite entries) so repeated candidate evaluations avoid per-member Polars joins. Members or candidates
    with duplicate dates fall back to the exact inner-join path to preserve join multiplicity.
    """

    def __init__(self, others: Mapping[str, tuple[pl.DataFrame, float]]):
        self._build(others)

    def _build(self, others: Mapping[str, tuple[pl.DataFrame, float]]) -> None:
        self._ids: list[str] = list(others.keys())
        self._sharpes: dict[str, float] = {oid: sharpe for oid, (_, sharpe) in others.items()}
        self._raw: dict[str, tuple[pl.DataFrame, float]] = dict(others)
        self._fallback: list[tuple[str, pl.DataFrame]] = []

        entries: list[tuple[str, np.ndarray, np.ndarray]] = []
        for oid, (o_pnl, _) in others.items():
            extracted = _extract_finite_date_pnl(o_pnl)
            if extracted is None or extracted[2]:
                self._fallback.append((oid, o_pnl))
                continue
            dates, vals, _ = extracted
            if dates.size >= MIN_OVERLAP:
                entries.append((oid, dates, vals))

        if entries:
            first_dates = entries[0][1]
            if all(d.shape == first_dates.shape and np.array_equal(d, first_dates) for _, d, _ in entries[1:]):
                self._dates = first_dates.copy()
                self._matrix = np.vstack([v for _, _, v in entries])
                self._all_finite = True
            else:
                self._dates = np.unique(np.concatenate([d for _, d, _ in entries]))
                mat = np.full((len(entries), self._dates.size), np.nan, dtype=np.float64)
                for row, (_, d, v) in enumerate(entries):
                    pos = np.searchsorted(self._dates, d)
                    mat[row, pos] = v
                self._matrix = mat
                self._all_finite = False
            self._indexed_ids: list[str] = [oid for oid, _, _ in entries]
        else:
            self._dates = np.empty(0, dtype=np.int32)
            self._matrix = np.empty((0, 0), dtype=np.float64)
            self._indexed_ids = []
            self._all_finite = False
        self._buf = self._matrix
        self._n_rows = self._matrix.shape[0]
        self._row_of: dict[str, int] = {oid: i for i, oid in enumerate(self._indexed_ids)}
        self._slice_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self._ids)

    def __contains__(self, pool_id: object) -> bool:
        return pool_id in self._raw

    def raw_pnl(self, pool_id: str) -> pl.DataFrame:
        return self._raw[pool_id][0]

    def _ensure_row_capacity(self) -> None:
        if self._n_rows < self._buf.shape[0]:
            return
        new_cap = max(self._n_rows * 2, self._n_rows + 16)
        new_buf = np.empty((new_cap, self._dates.size), dtype=np.float64)
        if self._n_rows:
            new_buf[:self._n_rows] = self._matrix
        self._buf = new_buf

    def add(self, pool_id: str, pnl: pl.DataFrame, sharpe: float) -> None:
        """Incrementally append a new member ``(pool_id, pnl, sharpe)`` to the index.

        Handles identical date grids, subset date grids, expanded date grids, non-finite values, and
        duplicate-date / non-Date fallback series identically to full reconstruction.
        """
        if pool_id in self._raw:
            self._raw[pool_id] = (pnl, sharpe)
            self._build(self._raw)
            return
        self._ids.append(pool_id)
        self._sharpes[pool_id] = sharpe
        self._raw[pool_id] = (pnl, sharpe)

        extracted = _extract_finite_date_pnl(pnl)
        if extracted is None or extracted[2]:
            self._fallback.append((pool_id, pnl))
            return
        dates, vals, _ = extracted
        if dates.size < MIN_OVERLAP:
            return
        if self._n_rows == 0:
            self._dates = dates.copy()
            self._buf = np.empty((16, dates.size), dtype=np.float64)
            self._buf[0] = vals
            self._n_rows = 1
            self._matrix = self._buf[:1]
            self._row_of[pool_id] = 0
            self._indexed_ids.append(pool_id)
            self._all_finite = True
            self._slice_cache.clear()
            return
        if dates.shape == self._dates.shape and np.array_equal(dates, self._dates):
            self._ensure_row_capacity()
            self._buf[self._n_rows] = vals
            self._row_of[pool_id] = self._n_rows
            self._n_rows += 1
            self._matrix = self._buf[:self._n_rows]
            self._indexed_ids.append(pool_id)
            self._slice_cache.clear()
            return
        pos = np.searchsorted(self._dates, dates)
        if bool((pos < self._dates.size).all()) and bool(np.array_equal(self._dates[pos], dates)):
            self._ensure_row_capacity()
            self._buf[self._n_rows, :] = np.nan
            self._buf[self._n_rows, pos] = vals
            self._row_of[pool_id] = self._n_rows
            self._n_rows += 1
            self._matrix = self._buf[:self._n_rows]
            self._indexed_ids.append(pool_id)
            self._all_finite = False
            self._slice_cache.clear()
            return
        new_dates = np.union1d(self._dates, dates)
        new_cap = max(self._n_rows + 1, self._n_rows + min(32, max(8, self._n_rows // 8)))
        new_buf = np.full((new_cap, new_dates.size), np.nan, dtype=np.float64)
        old_pos = np.searchsorted(new_dates, self._dates)
        new_buf[:self._n_rows, old_pos] = self._matrix
        new_pos = np.searchsorted(new_dates, dates)
        new_buf[self._n_rows, new_pos] = vals
        self._dates = new_dates
        self._buf = new_buf
        self._row_of[pool_id] = self._n_rows
        self._n_rows += 1
        self._matrix = self._buf[:self._n_rows]
        self._indexed_ids.append(pool_id)
        self._all_finite = False
        self._slice_cache.clear()

    def _get_unit_slice(self, col_start: int, col_stop: int) -> tuple[np.ndarray, np.ndarray]:
        """Return cached ``(unit_rows, zero_var)`` for contiguous slice ``[col_start:col_stop]``."""
        key = (col_start, col_stop)
        cached = self._slice_cache.get(key)
        if cached is not None:
            return cached
        entry = _unit_center_rows(self._matrix[:, col_start:col_stop])
        if len(self._slice_cache) >= _SLICE_CACHE_MAX:
            self._slice_cache.pop(next(iter(self._slice_cache)))
        self._slice_cache[key] = entry
        return entry

    def remove(self, pool_id: str) -> None:
        """Remove ``pool_id`` from the index if present."""
        if pool_id not in self._raw:
            return
        del self._raw[pool_id]
        self._build(self._raw)

    def corrs(
        self, new_pnl: pl.DataFrame, window_years: int = 4, *, exclude: str | None = None,
    ) -> dict[str, float]:
        """Compute Pearson correlation of ``new_pnl`` against every qualifying member (``>= MIN_OVERLAP`` days)."""
        if not self._ids or new_pnl.height == 0:
            return {}
        if exclude is not None and len(self._ids) == 1 and self._ids[0] == exclude:
            return {}
        d_ser = new_pnl["date"]
        if d_ser.dtype == pl.Date and d_ser.null_count() == 0:
            last_int = int(d_ser.to_physical().to_numpy().max())
            last_date = _EPOCH + timedelta(days=last_int)
            start_date = _window_start(last_date, window_years)
            start_int: int | None = (start_date - _EPOCH).days
        else:
            last_date = d_ser.max()
            if last_date is None:
                return {}
            start_date = _window_start(last_date, window_years)
            start_int = (start_date - _EPOCH).days if d_ser.dtype == pl.Date else None

        extracted = _extract_finite_date_pnl(new_pnl, start_int=start_int)
        if extracted is None or extracted[2]:
            new_df = (
                new_pnl.select("date", pl.col("pnl").cast(pl.Float64).alias("new"))
                .sort("date")
                .filter(pl.col("date") >= start_date)
            )
            out: dict[str, float] = {}
            for oid in self._ids:
                if oid == exclude:
                    continue
                c = _exact_pair_corr(new_df, self._raw[oid][0])
                if c is not None:
                    out[oid] = c
            return out

        cand_dates, cand_vals, _ = extracted
        out = {}
        if self._indexed_ids and cand_dates.size >= MIN_OVERLAP:
            idx = np.searchsorted(self._dates, cand_dates)
            in_bounds = idx < self._dates.size
            safe_idx = np.where(in_bounds, idx, 0)
            hit = in_bounds & (self._dates[safe_idx] == cand_dates)
            n_hit = int(hit.sum())
            if n_hit >= MIN_OVERLAP:
                col_idx = idx[hit]
                x = cand_vals[hit]
                contiguous = int(col_idx[-1] - col_idx[0] + 1) == n_hit
                excl_row = self._row_of.get(exclude) if exclude is not None else None
                if self._all_finite and contiguous:
                    if excl_row is None or self._n_rows > 1:
                        unit_rows, zero_var = self._get_unit_slice(int(col_idx[0]), int(col_idx[-1]) + 1)
                        if excl_row is None:
                            corrs_arr = _corrs_against_unit(unit_rows, zero_var, x)
                            out.update(zip(self._indexed_ids, corrs_arr.tolist()))
                        else:
                            if excl_row == 0:
                                u_e, zv_e = unit_rows[1:], zero_var[1:]
                            elif excl_row == self._n_rows - 1:
                                u_e, zv_e = unit_rows[:-1], zero_var[:-1]
                            else:
                                keep = np.ones(self._n_rows, dtype=bool)
                                keep[excl_row] = False
                                u_e, zv_e = unit_rows[keep], zero_var[keep]
                            corrs_arr = _corrs_against_unit(u_e, zv_e, x)
                            ids_e = self._indexed_ids[:excl_row] + self._indexed_ids[excl_row + 1:]
                            out.update(zip(ids_e, corrs_arr.tolist()))
                else:
                    Y = self._matrix[:, col_idx[0]:col_idx[-1] + 1] if contiguous else self._matrix[:, col_idx]
                    valid = ~np.isnan(Y)
                    counts = valid.sum(axis=1)
                    eligible = counts >= MIN_OVERLAP
                    if excl_row is not None:
                        eligible[excl_row] = False
                    if np.any(eligible):
                        all_elig = bool(eligible.all())
                        Y_e = Y if all_elig else Y[eligible]
                        valid_e = valid if all_elig else valid[eligible]
                        x_e = x
                        if excl_row is not None and not bool(valid_e.all()):
                            col_keep = valid_e.any(axis=0)
                            if not bool(col_keep.all()):
                                Y_e = Y_e[:, col_keep]
                                valid_e = valid_e[:, col_keep]
                                x_e = x[col_keep]
                        if bool(valid_e.all()):
                            unit_rows, zero_var = _unit_center_rows(Y_e)
                            corrs_arr = _corrs_against_unit(unit_rows, zero_var, x_e)
                        else:
                            n_e = counts[eligible].astype(np.float64)
                            x_row = x_e[None, :]
                            x_mean = ((x_row * valid_e).sum(axis=1) / n_e)[:, None]
                            y_mean = (np.where(valid_e, Y_e, 0.0).sum(axis=1) / n_e)[:, None]
                            dx = np.where(valid_e, x_row - x_mean, 0.0)
                            dy = np.where(valid_e, Y_e - y_mean, 0.0)
                            x_ss = np.einsum("ij,ij->i", dx, dx)
                            y_ss = np.einsum("ij,ij->i", dy, dy)
                            cov = np.einsum("ij,ij->i", dx, dy)
                            denom = np.sqrt(x_ss) * np.sqrt(y_ss)
                            zero_var = (x_ss == 0.0) | (y_ss == 0.0) | (denom == 0.0)
                            safe_denom = np.where(zero_var, 1.0, denom)
                            corrs_arr = np.where(zero_var, 0.0, np.clip(cov / safe_denom, -1.0, 1.0))
                        elig_idx = range(len(self._indexed_ids)) if all_elig else np.flatnonzero(eligible)
                        for idx_pos, c_val in zip(elig_idx, corrs_arr.tolist()):
                            out[self._indexed_ids[idx_pos]] = c_val

        if self._fallback:
            new_df = (
                new_pnl.select("date", pl.col("pnl").cast(pl.Float64).alias("new"))
                .sort("date")
                .filter(pl.col("date") >= start_date)
            )
            for oid, o_pnl in self._fallback:
                if oid == exclude:
                    continue
                c = _exact_pair_corr(new_df, o_pnl)
                if c is not None:
                    out[oid] = c
        return out

    def summarize(
        self, corrs: Mapping[str, float], new_sharpe: float, *,
        ids: Iterable[str] | None = None, exclude: str | None = None,
        threshold: float = 0.7, improvement: float = 0.10,
    ) -> CorrResult:
        """Build a ``CorrResult`` from precomputed ``corrs`` over ``ids`` (default: all indexed members in order)."""
        best: tuple[float, str] | None = None
        blocking: list[str] = []
        for oid in (self._ids if ids is None else ids):
            if oid == exclude or oid not in corrs:
                continue
            c = corrs[oid]
            if best is None or c > best[0]:
                best = (c, oid)
            if c >= threshold and not _beats(new_sharpe, self._sharpes[oid], improvement):
                blocking.append(oid)
        blocking.sort()
        return CorrResult(passed=not blocking, max_corr=best[0] if best else None,
                          max_corr_id=best[1] if best else None, blocking=blocking)

    def check(
        self, new_pnl: pl.DataFrame, new_sharpe: float,
        window_years: int = 4, threshold: float = 0.7, improvement: float = 0.10,
        *, ids: Iterable[str] | None = None, exclude: str | None = None,
    ) -> CorrResult:
        if exclude is None:
            corrs = self.corrs(new_pnl, window_years=window_years)
        else:
            corrs = self.corrs(new_pnl, window_years=window_years, exclude=exclude)
        return self.summarize(corrs, new_sharpe, ids=ids, exclude=exclude,
                              threshold=threshold, improvement=improvement)


def correlation_check(
    new_pnl: pl.DataFrame, new_sharpe: float,
    others: Mapping[str, tuple[pl.DataFrame, float]] | PoolCorrIndex,
    window_years: int = 4, threshold: float = 0.7, improvement: float = 0.10,
    *, exclude: str | None = None,
) -> CorrResult:
    if isinstance(others, PoolCorrIndex):
        return others.check(new_pnl, new_sharpe, window_years=window_years, threshold=threshold,
                            improvement=improvement, exclude=exclude)
    filtered = {pid: val for pid, val in others.items() if pid != exclude} if exclude is not None and exclude in others else others
    return PoolCorrIndex(filtered).check(new_pnl, new_sharpe, window_years=window_years, threshold=threshold,
                                         improvement=improvement)


def pool_pnls(pool: Pool, statuses: Iterable[str],
              exclude: str | None = None) -> dict[str, tuple[pl.DataFrame, float]]:
    """The ``others`` of ``correlation_check``: pool id -> (IS daily PnL, IS Sharpe) of every member with one of
    ``statuses``, less ``exclude`` (the entry being compared)."""
    return {m.pool_id: (pool.pnl(m.pool_id, "IS"), m.is_metrics.sharpe)
            for m in pool.members(set(statuses)) if m.pool_id != exclude}


def admit(
    pool: Pool, pool_id: str, against: set[str] = DEFAULT_AGAINST,
    others: Mapping[str, tuple[pl.DataFrame, float]] | PoolCorrIndex | None = None,
) -> CorrResult:
    """Admit (status ``pooled``) or reject a candidate; stores ``max_corr`` / ``max_corr_id`` either way."""
    entry = pool.get(pool_id)
    if entry.status != "candidate":
        raise PoolStateError(f"{pool_id}: admit requires status candidate, got {entry.status}")
    if others is None:
        compare: Mapping[str, tuple[pl.DataFrame, float]] | PoolCorrIndex = pool_pnls(pool, against, pool_id)
        exclude: str | None = None
    elif isinstance(others, PoolCorrIndex):
        compare = others
        exclude = pool_id if pool_id in others else None
    elif pool_id in others:
        compare = {pid: val for pid, val in others.items() if pid != pool_id}
        exclude = None
    else:
        compare = others
        exclude = None
    res = correlation_check(pool.pnl(pool_id, "IS"), entry.is_metrics.sharpe, compare, exclude=exclude)
    pool.set_correlation(pool_id, res.max_corr, res.max_corr_id)
    checks_ok = all(ln.passed for ln in entry.checks.lines if ln.name != CORR_LINE)
    pool.set_status(pool_id, "pooled" if checks_ok and res.passed else "rejected")
    return res
