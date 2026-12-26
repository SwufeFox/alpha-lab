"""Cross-sectional operators for wide tables.

All operators work row-wise across symbols at each date:
- First column (date) is unchanged
- Operations applied across symbol columns within each row
- Non-finite inputs (+-inf, e.g. from a zero denominator) are missing, like null/NaN: their output is NaN and they
  are excluded from the row statistics (``finite_values``). Arithmetic operators stay IEEE.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal

import numpy as np
import polars as pl
from numba import njit

from alphalab.dsl.operators._numba_kernels import (
    bucket_rows,
    clean_inf_and_mask_f64,
    cs_winsorize_pct_rows,
    inv_vol_scale_rows,
    normalize_rows,
    quantile_transform_2d,
    rank_gauss_rows,
    robust_zscore_rows,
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


_ACTIVE_MEMBER_MASK: ContextVar[tuple[pl.DataFrame, np.ndarray] | None] = ContextVar(
    "_ACTIVE_MEMBER_MASK", default=None,
)


@contextmanager
def _member_mask_scope(target: pl.DataFrame, mask: np.ndarray):
    """Scope a read-only 2D boolean universe mask to the next ``finite_values(target, ...)`` call."""
    token = _ACTIVE_MEMBER_MASK.set((target, mask))
    try:
        yield
        if target.height > 0 and target.width > 1 and _ACTIVE_MEMBER_MASK.get() is not None:
            raise RuntimeError("operator exited _member_mask_scope without consuming the universe mask")
    finally:
        _ACTIVE_MEMBER_MASK.reset(token)


def _clean_inf_and_mask(values: np.ndarray, mask: np.ndarray) -> None:
    """In-place replace +-inf and non-member cells with NaN without allocating temporary masks."""
    if values.size >= 16_384 and values.flags.c_contiguous and mask.flags.c_contiguous:
        clean_inf_and_mask_f64(values, mask)
    else:
        values[np.isinf(values)] = np.nan
        values[~mask] = np.nan


def finite_values(df: pl.DataFrame, cols: list[str], *, order: Literal["fortran", "c"] = "c") -> np.ndarray:
    """Writable float64 matrix with null and +-inf treated as NaN."""
    values = df.select(pl.col(cols)).to_numpy(order=order, writable=True).astype(np.float64, copy=False)
    active = _ACTIVE_MEMBER_MASK.get()
    if active is not None:
        target, mask = active
        if df is target and values.shape == mask.shape:
            _clean_inf_and_mask(values, mask)
            _ACTIVE_MEMBER_MASK.set(None)
            return values
    values[np.isinf(values)] = np.nan
    return values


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


@njit(cache=True, nogil=True)
def _assign_row_ranks(values: np.ndarray, order: np.ndarray, ranks: np.ndarray) -> None:
    for row in range(values.shape[0]):
        valid = values.shape[1]
        while valid and np.isnan(values[row, order[row, valid - 1]]):
            valid -= 1
            ranks[row, order[row, valid]] = np.nan
        denominator = max(valid - 1, 1)
        start = 0
        while start < valid:
            end = start + 1
            value = values[row, order[row, start]]
            while end < valid and values[row, order[row, end]] == value:
                end += 1
            rank = (start + end - 1) / 2.0 / denominator
            for i in range(start, end):
                ranks[row, order[row, i]] = rank
            start = end


def _rank_rows(values: np.ndarray, ranks: np.ndarray) -> None:
    """Use NumPy's stable row sort, then scatter average tie ranks into the result."""
    _assign_row_ranks(values, np.argsort(values, axis=1, kind="stable"), ranks)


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

    values = finite_values(x, value_cols, order="c")
    ranked = np.empty_like(values, order="F")
    if values.size >= 100_000:
        workers = min(_RANK_MAX_WORKERS, len(values))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            list(executor.map(_rank_rows, np.array_split(values, workers), np.array_split(ranked, workers)))
    else:
        _rank_rows(values, ranked)
    return pl.DataFrame(ranked, schema=value_cols, orient="row").insert_column(0, x[date_col])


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

    values = finite_values(x, value_cols)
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

    values = finite_values(x, value_cols)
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

    values = finite_values(x, value_cols)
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

    values = finite_values(x, value_cols)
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

    values = finite_values(x, value_cols)
    result = winsorize_rows(values, float(std))
    return _rebuild_dataframe(result, x, date_col, value_cols)


def scale_down(x: pl.DataFrame, constant: float = 0.0) -> pl.DataFrame:
    """Map each row's range to [0, 1], then subtract ``constant``."""
    date_col = x.columns[0]
    cols = _get_value_cols(x)
    if not cols:
        return x.select(date_col)
    values = finite_values(x, cols)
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
    values, direction = finite_values(x, cols), finite_values(y, cols)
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

    values = finite_values(x, value_cols)
    result = bucket_rows(values, start, end, step)
    return _rebuild_dataframe(result, x, date_col, value_cols)


def rank_gauss(x: pl.DataFrame, method: str = "blom") -> pl.DataFrame:
    """Tie-averaged cross-sectional rank mapped through the standard normal inverse CDF.

    Args:
        x: Wide DataFrame with date + symbol columns
        method: Plotting-position formula:
            - ``"blom"``: ``Phi^{-1}((r - 0.375) / (N + 0.25))`` (unbiased for small N)
            - ``"vdw"`` or ``"van_der_waerden"``: ``Phi^{-1}(r / (N + 1))``

    Returns:
        Wide DataFrame with Gaussian normal scores (0.0 for single valid element, NaN for missing)
    """
    method_map = {"blom": 0, "vdw": 1, "van_der_waerden": 1}
    if method not in method_map:
        raise ValueError(f"Unknown method: {method!r}. Expected 'blom', 'vdw', or 'van_der_waerden'.")
    method_int = method_map[method]

    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    if not value_cols:
        return x.select(date_col)

    values = finite_values(x, value_cols)
    result = rank_gauss_rows(values, method_int)
    return _rebuild_dataframe(result, x, date_col, value_cols)


def robust_zscore(x: pl.DataFrame, limit: float = 3.0) -> pl.DataFrame:
    """Cross-sectional MAD robust z-score clipped to ``[-limit, +limit]``.

    Computes ``(x - median) / scale`` with a 3-tier zero-dispersion fallback:
      1. ``1.4826 * MAD`` when ``MAD > 1e-12``
      2. ``IQR / 1.3489795`` when ``> 1e-12``
      3. population ``std`` (ddof=0) when ``> 1e-12``
      4. ``0.0`` when all valid entries are constant (or N == 1)

    Args:
        x: Wide DataFrame with date + symbol columns
        limit: Symmetric clipping bound (default: 3.0; 0 disables clipping)

    Returns:
        Wide DataFrame with robust z-scored values
    """
    limit_f = float(limit)
    if np.isnan(limit_f) or limit_f < 0.0:
        raise ValueError(f"limit must be non-negative, got: {limit}")

    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    if not value_cols:
        return x.select(date_col)

    values = finite_values(x, value_cols)
    result = robust_zscore_rows(values, limit_f)
    return _rebuild_dataframe(result, x, date_col, value_cols)


def cs_winsorize_pct(
    x: pl.DataFrame,
    low: float = 0.05,
    high: float = 0.95,
) -> pl.DataFrame:
    """Cross-sectional percentile winsorization clipping each row to ``[Q(low), Q(high)]``.

    Immune to small-N Samuelson masking where extreme outliers inflate sample std.

    Args:
        x: Wide DataFrame with date + symbol columns
        low: Lower quantile in [0.0, 1.0] (default: 0.05)
        high: Upper quantile in [low, 1.0] (default: 0.95)

    Returns:
        Wide DataFrame with percentile-winsorized values
    """
    low_f = float(low)
    high_f = float(high)
    if not (np.isfinite(low_f) and np.isfinite(high_f)) or low_f < 0.0 or high_f > 1.0 or low_f > high_f:
        raise ValueError(f"Require 0.0 <= low <= high <= 1.0, got low={low}, high={high}")

    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    if not value_cols:
        return x.select(date_col)

    values = finite_values(x, value_cols)
    result = cs_winsorize_pct_rows(values, low_f, high_f)
    return _rebuild_dataframe(result, x, date_col, value_cols)


def inv_vol_scale(
    x: pl.DataFrame,
    vol: pl.DataFrame,
    floor: float = 0.01,
) -> pl.DataFrame:
    """Inverse-volatility risk scaling with median vol imputation and cross-sectional centering.

    Divides each finite entry of ``x`` by ``max(vol, floor)`` (filling missing ``vol`` with the
    cross-sectional median positive volatility among finite ``x`` entries, or ``floor`` if none
    is available), then subtracts the row mean so each date is centered at 0.

    Args:
        x: Wide DataFrame with date + symbol columns
        vol: Wide DataFrame of volatility estimates aligned with ``x``
        floor: Positive lower floor applied to volatility (default: 0.01)

    Returns:
        Wide DataFrame with centered inverse-volatility-scaled values
    """
    floor_f = float(floor)
    if not np.isfinite(floor_f) or floor_f <= 0.0:
        raise ValueError(f"floor must be positive and finite, got: {floor}")

    _validate_alignment(x, vol)
    if not x.to_series(0).equals(vol.to_series(0)):
        raise ValueError("inv_vol_scale requires matching dates")

    date_col = x.columns[0]
    cols = _get_value_cols(x)
    if not cols:
        return x.select(date_col)

    values = finite_values(x, cols)
    vol_values = finite_values(vol, cols)
    result = inv_vol_scale_rows(values, vol_values, floor_f)
    return _rebuild_dataframe(result, x, date_col, cols)
