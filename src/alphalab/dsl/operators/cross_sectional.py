"""Cross-sectional operators for wide tables.

All operators work row-wise across symbols at each date:
- First column (date) is unchanged
- Operations applied across symbol columns within each row
- Non-finite inputs (+-inf, e.g. from a zero denominator) are missing, like null/NaN: their output is NaN and they
  are excluded from the row statistics (``finite_values``). Arithmetic operators stay IEEE.
"""

from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import numpy as np
import polars as pl
from numba import njit

from alphalab.dsl.operators._numba_kernels import (
    bucket_rows,
    normalize_rows,
    quantile_transform_2d,
    rank_rows,
    scale_asymmetric_rows,
    scale_down_rows,
    scale_symmetric_rows,
    transpose_c_to_f_float64,
    vector_neut_rows,
    winsorize_rows,
    zscore_rows,
)
from alphalab.dsl.validation import _validate_alignment


def _get_value_cols(df: pl.DataFrame) -> list[str]:
    """Get value columns (all except first which is date)."""
    return df.columns[1:]


def finite_values(df: pl.DataFrame, cols: list[str], *, order: Literal["fortran", "c"] = "c") -> np.ndarray:
    """Writable float64 matrix with null and +-inf treated as NaN."""
    values = df.select(pl.col(cols)).to_numpy(order=order, writable=True).astype(np.float64, copy=False)
    values[np.isinf(values)] = np.nan
    return values


def fortran_values(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    """Read-only Fortran-contiguous float64 matrix (null -> NaN; +-inf handled inline by kernels)."""
    if not cols or df.height == 0:
        return np.empty((df.height, len(cols)), dtype=np.float64, order="F")
    if cols == df.columns[1:]:
        sub = df.drop(df.columns[0])
    else:
        sub = df.select(pl.col(cols))
    if all(dt == pl.Float64 for dt in sub.dtypes):
        return sub.to_numpy(order="fortran", writable=False)
    return sub.select(pl.all().cast(pl.Float64)).to_numpy(order="fortran", writable=False)


def _rebuild_dataframe(
    result: np.ndarray,
    x: pl.DataFrame,
    date_col: str,
    value_cols: list[str],
) -> pl.DataFrame:
    """Rebuild DataFrame from a 2D float64 result array."""
    if not value_cols:
        return x.select(date_col)
    if result.flags.f_contiguous:
        f_result = result
    elif result.dtype == np.float64 and result.ndim == 2 and result.flags.c_contiguous:
        f_result = transpose_c_to_f_float64(result).T
    else:
        f_result = np.asfortranarray(result)
    return pl.DataFrame(
        f_result, schema=value_cols, orient="row",
    ).insert_column(0, x[date_col])


_RANK_MAX_WORKERS = 8
_RANK_BLOCK_ROWS = 64


@njit(cache=True, nogil=True)
def _stage_fortran_tile_clean(
    values: np.ndarray, start: int, end: int, tile: np.ndarray
) -> None:
    """Stage a [start:end, :] Fortran-order block into a C-order tile, mapping +-inf to NaN."""
    b_rows = end - start
    n_cols = values.shape[1]
    for j in range(n_cols):
        for r in range(b_rows):
            v = values[start + r, j]
            tile[r, j] = v if np.isfinite(v) else np.nan


@njit(cache=True, nogil=True)
def _assign_and_flush_tile_ranks(
    tile: np.ndarray,
    order: np.ndarray,
    out_tile: np.ndarray,
    out_t: np.ndarray,
    start: int,
) -> None:
    """Scatter average tie ranks into out_tile and flush contiguously to Fortran out_t."""
    b_rows, n_cols = tile.shape
    for r in range(b_rows):
        valid = n_cols
        while valid and np.isnan(tile[r, order[r, valid - 1]]):
            valid -= 1
            out_tile[r, order[r, valid]] = np.nan
        denominator = max(valid - 1, 1)
        s = 0
        while s < valid:
            e = s + 1
            value = tile[r, order[r, s]]
            while e < valid and tile[r, order[r, e]] == value:
                e += 1
            rk = (s + e - 1) / 2.0 / denominator
            for i in range(s, e):
                out_tile[r, order[r, i]] = rk
            s = e
    for j in range(n_cols):
        for r in range(b_rows):
            out_t[j, start + r] = out_tile[r, j]


def _rank_fortran_tiled(values: np.ndarray) -> np.ndarray:
    """Rank Fortran-order values in 64-row tiles using NumPy SIMD sort and F-contiguous output."""
    n_rows, n_cols = values.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty((n_rows, n_cols), dtype=np.float64, order="F")
    if values.size < 100_000:
        return rank_rows(values)

    out_t = np.empty((n_cols, n_rows), dtype=np.float64)
    n_blocks = (n_rows + _RANK_BLOCK_ROWS - 1) // _RANK_BLOCK_ROWS
    workers = min(_RANK_MAX_WORKERS, n_blocks)
    blocks_per_worker = (n_blocks + workers - 1) // workers

    def _run_worker(worker_idx: int) -> None:
        b_start = worker_idx * blocks_per_worker
        b_end = min(b_start + blocks_per_worker, n_blocks)
        if b_start >= b_end:
            return
        tile_buf = np.empty((_RANK_BLOCK_ROWS, n_cols), dtype=np.float64)
        out_buf = np.empty((_RANK_BLOCK_ROWS, n_cols), dtype=np.float64)
        for blk in range(b_start, b_end):
            s = blk * _RANK_BLOCK_ROWS
            e = min(s + _RANK_BLOCK_ROWS, n_rows)
            b_rows = e - s
            tile = tile_buf[:b_rows]
            out_tile = out_buf[:b_rows]
            _stage_fortran_tile_clean(values, s, e, tile)
            order = np.argsort(tile, axis=1, kind="quicksort")
            _assign_and_flush_tile_ranks(tile, order, out_tile, out_t, s)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(_run_worker, range(workers)))
    return out_t.T


def rank(x: pl.DataFrame, rate: int = 2) -> pl.DataFrame:
    """Cross-sectional rank within each row (date).

    Ranks values across symbols and returns floats in [0.0, 1.0]: exact rank / (n_valid - 1) with ties sharing
    their average rank, NaN for null inputs, 0.0 for a lone valid value. Deterministic (no sampling) and
    independent of column order.

    This operator may help reduce outliers and drawdown while improving Sharpe.

    Args:
        x: Wide DataFrame with date + symbol columns
        rate: Accepted for BRAIN compatibility (BRAIN's approximate-sort knob) and ignored: ranking is always
            exact.

    Returns:
        Wide DataFrame with rank values in [0.0, 1.0]

    Examples:
        >>> rank(close)
        >>> # X = (4,3,6,10,2) => rank(x) = (0.5, 0.25, 0.75, 1.0, 0.0)
    """
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    if not value_cols:
        return x.select(date_col)

    values = fortran_values(x, value_cols)
    result = _rank_fortran_tiled(values)
    return _rebuild_dataframe(result, x, date_col, value_cols)


def zscore(x: pl.DataFrame) -> pl.DataFrame:
    """Cross-sectional z-score within each row (date).

    Computes (x - mean) / std across symbols for each date.
    Uses a parallel Numba kernel for fast row-wise operations.

    Args:
        x: Wide DataFrame with date + symbol columns

    Returns:
        Wide DataFrame with z-scored values
    """
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    if not value_cols:
        return x.select(date_col)

    values = fortran_values(x, value_cols)
    result = zscore_rows(values)
    return _rebuild_dataframe(result, x, date_col, value_cols)


def scale(
    x: pl.DataFrame,
    scale_factor: float = 1.0,
    longscale: float = 0.0,
    shortscale: float = 0.0,
) -> pl.DataFrame:
    """Scale values so that sum of absolute values equals target book size.

    Scales the input to the book size. The default scales so that sum(abs(x))
    equals 1. Use `scale_factor` parameter to set a different book size.

    For separate long/short scaling, use `longscale` and `shortscale` parameters
    to scale positive and negative positions independently.

    This operator may help reduce outliers.
    Uses parallel Numba kernels for fast row-wise operations.

    Args:
        x: Wide DataFrame with date + symbol columns
        scale_factor: Target sum of absolute values (default: 1.0). When longscale or
            shortscale are specified, this is ignored.
        longscale: Target sum of positive values (default: 0.0, meaning no scaling).
            When > 0, positive values are scaled so their sum equals this value.
        shortscale: Target sum of absolute negative values (default: 0.0, meaning
            no scaling). When > 0, negative values are scaled so sum(abs(neg)) equals
            this value.

    Returns:
        Wide DataFrame with scaled values

    Examples:
        >>> scale(returns, scale_factor=4)  # Scale to book size 4
        >>> scale(returns, scale_factor=1) + scale(close, scale_factor=20)
        >>> scale(returns, longscale=4, shortscale=3)  # Asymmetric long/short scaling
    """
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    if not value_cols:
        return x.select(date_col)

    values = fortran_values(x, value_cols)
    if longscale > 0 or shortscale > 0:
        result = scale_asymmetric_rows(values, float(longscale), float(shortscale))
    else:
        result = scale_symmetric_rows(values, float(scale_factor))

    return _rebuild_dataframe(result, x, date_col, value_cols)


def normalize(
    x: pl.DataFrame,
    useStd: bool = False,
    limit: float = 0.0,
) -> pl.DataFrame:
    """Cross-sectional normalization within each row (date).

    Subtracts row mean from each value. Optionally divides by std and clips.

    Args:
        x: Wide DataFrame with date + symbol columns
        useStd: If True, divide by std after subtracting mean
        limit: If > 0, clip values to [-limit, +limit]

    Returns:
        Wide DataFrame with normalized values

    Examples:
        >>> # x = [3,5,6,2], mean=4, std=1.82
        >>> normalize(x)  # [-1,1,2,-2]
        >>> normalize(x, useStd=True)  # [-0.55,0.55,1.1,-1.1]
    """
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    if not value_cols:
        return x.select(date_col)

    values = fortran_values(x, value_cols)
    result = normalize_rows(values, bool(useStd), float(limit))
    return _rebuild_dataframe(result, x, date_col, value_cols)


def quantile(
    x: pl.DataFrame,
    driver: str = "gaussian",
    sigma: float = 1.0,
) -> pl.DataFrame:
    """Cross-sectional quantile transformation.

    Ranks input, shifts to avoid boundary issues, then applies distribution.
    This operator may help reduce outliers.

    Steps:
        1. Rank values to [0, 1]
        2. Shift: alpha = 1/N + alpha * (1 - 2/N) -> [1/N, 1-1/N]
        3. Apply inverse CDF of specified distribution

    Args:
        x: Wide DataFrame with date + symbol columns
        driver: Distribution type: "gaussian", "uniform", "cauchy"
        sigma: Scale parameter for the output

    Returns:
        Wide DataFrame with quantile-transformed values
    """
    driver_map = {"gaussian": 0, "uniform": 1, "cauchy": 2}
    if driver not in driver_map:
        raise ValueError(f"Unknown driver: {driver}")
    driver_int = driver_map[driver]

    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    if not value_cols:
        return x.select(date_col)

    values = fortran_values(x, value_cols)
    result = quantile_transform_2d(values, driver_int, float(sigma))
    return _rebuild_dataframe(result, x, date_col, value_cols)


def winsorize(x: pl.DataFrame, std: float = 4.0) -> pl.DataFrame:
    """Cross-sectional winsorization within each row (date).

    Clips values to [mean - std*SD, mean + std*SD].
    Uses a parallel Numba kernel for fast row-wise operations.

    Args:
        x: Wide DataFrame with date + symbol columns
        std: Number of standard deviations for limits (default: 4)

    Returns:
        Wide DataFrame with winsorized values

    Examples:
        >>> # x = (2,4,5,6,3,8,10), mean=5.42, SD=2.61
        >>> winsorize(x, std=1)  # (2.81,4,5,6,3,8,8.03)
    """
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    if not value_cols:
        return x.select(date_col)

    values = fortran_values(x, value_cols)
    result = winsorize_rows(values, float(std))
    return _rebuild_dataframe(result, x, date_col, value_cols)


def scale_down(x: pl.DataFrame, constant: float = 0.0) -> pl.DataFrame:
    """Map each row's range to [0, 1], then subtract ``constant``."""
    date_col = x.columns[0]
    cols = _get_value_cols(x)
    if not cols:
        return x.select(date_col)
    values = fortran_values(x, cols)
    result = scale_down_rows(values, float(constant))
    return _rebuild_dataframe(result, x, date_col, cols)


def vector_neut(x: pl.DataFrame, y: pl.DataFrame) -> pl.DataFrame:
    """Remove the projection of each row of ``x`` onto the matching row of ``y``."""
    _validate_alignment(x, y)
    if not x.to_series(0).equals(y.to_series(0)):
        raise ValueError("vector_neut requires matching dates")
    date_col = x.columns[0]
    cols = _get_value_cols(x)
    if not cols:
        return x.select(date_col)
    values, direction = fortran_values(x, cols), fortran_values(y, cols)
    result = vector_neut_rows(values, direction)
    return _rebuild_dataframe(result, x, date_col, cols)


def bucket(x: pl.DataFrame, range_spec: str) -> pl.DataFrame:
    """Assign values to discrete buckets based on range specification.

    Buckets values into discrete bins. Each value is assigned the lower bound
    of the bucket it falls into. Values outside the range are clipped to the
    nearest bucket.

    Args:
        x: Wide DataFrame with date + symbol columns
        range_spec: Comma-separated "start,end,step" (e.g., "0,1,0.25")
            Creates buckets: [0, 0.25), [0.25, 0.5), [0.5, 0.75), [0.75, 1.0]

    Returns:
        Wide DataFrame with bucket lower bounds as values

    Examples:
        >>> # Bucket ranked values into quartiles
        >>> bucket(rank(prices), range_spec="0,1,0.25")
        >>> # Values: 0.1 -> 0.0, 0.3 -> 0.25, 0.6 -> 0.5, 0.9 -> 0.75
    """
    # Parse range_spec
    parts = range_spec.split(",")
    if len(parts) != 3:
        raise ValueError(f"range_spec must be 'start,end,step', got: {range_spec}")

    start, end, step = float(parts[0]), float(parts[1]), float(parts[2])

    if step <= 0:
        raise ValueError(f"step must be positive, got: {step}")

    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    if not value_cols:
        return x.select(date_col)

    values = fortran_values(x, value_cols)
    result = bucket_rows(values, start, end, step)
    return _rebuild_dataframe(result, x, date_col, value_cols)
