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

from alphalab.dsl.validation import _validate_alignment


def _get_value_cols(df: pl.DataFrame) -> list[str]:
    """Get value columns (all except first which is date)."""
    return df.columns[1:]


def finite_values(df: pl.DataFrame, cols: list[str], *, order: Literal["fortran", "c"] = "fortran") -> np.ndarray:
    """Writable float64 matrix with null and +-inf treated as NaN."""
    values = df.select(pl.col(cols)).to_numpy(order=order, writable=True).astype(np.float64, copy=False)
    values[np.isinf(values)] = np.nan
    return values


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


def _quantile_transform(values: np.ndarray, driver: str, sigma: float) -> np.ndarray:
    """Apply quantile transformation to values.

    Args:
        values: Array of values to transform
        driver: Distribution type: "gaussian", "uniform", "cauchy"
        sigma: Scale parameter for the output

    Returns:
        Array of transformed values, NaN for invalid inputs
    """
    valid_mask = ~np.isnan(values)
    n_valid = valid_mask.sum()

    if n_valid <= 1:
        result = np.zeros(len(values), dtype=np.float64)
        result[~valid_mask] = np.nan
        return result

    valid_vals = values[valid_mask]

    # Step 1: Rank to [0, 1] using argsort (faster than scipy.stats.rankdata)
    order = np.argsort(valid_vals)
    ranks = np.empty(n_valid, dtype=np.float64)
    ranks[order] = np.arange(n_valid)
    ranks = ranks / (n_valid - 1)  # [0, 1]

    # Step 2: Shift to [1/N, 1-1/N]
    shifted = 1 / n_valid + ranks * (1 - 2 / n_valid)

    # Step 3: Apply inverse CDF
    if driver == "gaussian":
        from scipy.special import ndtri
        transformed = ndtri(shifted) * sigma  # ndtri is faster than norm.ppf
    elif driver == "uniform":
        transformed = (shifted - 0.5) * 2 * sigma  # [-sigma, sigma]
    elif driver == "cauchy":
        # Cauchy inverse CDF: tan(π * (p - 0.5))
        transformed = np.tan(np.pi * (shifted - 0.5)) * sigma
    else:
        raise ValueError(f"Unknown driver: {driver}")

    result = np.zeros(len(values), dtype=np.float64)
    result[valid_mask] = transformed
    result[~valid_mask] = np.nan

    return result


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
    Uses numpy for fast row-wise operations.

    Args:
        x: Wide DataFrame with date + symbol columns

    Returns:
        Wide DataFrame with z-scored values
    """
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)

    # Use numpy for fast row-wise operations
    values = finite_values(x, value_cols)

    row_mean = np.nanmean(values, axis=1, keepdims=True)
    row_std = np.nanstd(values, axis=1, keepdims=True)
    # Avoid division by zero
    row_std = np.where(row_std == 0, np.nan, row_std)

    result = (values - row_mean) / row_std

    return pl.DataFrame({
        date_col: x[date_col],
        **{col: result[:, j] for j, col in enumerate(value_cols)}
    })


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
    Uses numpy for fast row-wise operations.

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

    # Use numpy for fast row-wise operations
    values = finite_values(x, value_cols)

    # Check if using long/short scaling
    use_asymmetric = longscale > 0 or shortscale > 0

    if use_asymmetric:
        # Sum of positive values per row
        pos_mask = values > 0
        long_sum = np.nansum(np.where(pos_mask, values, 0), axis=1, keepdims=True)

        # Sum of absolute negative values per row
        neg_mask = values < 0
        short_sum = np.nansum(np.where(neg_mask, -values, 0), axis=1, keepdims=True)

        # Scale factors (avoid division by zero)
        long_factor = np.where(long_sum > 0, longscale / long_sum, 0.0)
        short_factor = np.where(short_sum > 0, shortscale / short_sum, 0.0)

        # Apply scaling
        result = np.where(pos_mask, values * long_factor,
                         np.where(neg_mask, values * short_factor, 0.0))
        result[np.isnan(values)] = np.nan  # missing stays missing, as in the symmetric case
    else:
        # Standard scaling: sum of absolute values equals scale_factor
        abs_sum = np.nansum(np.abs(values), axis=1, keepdims=True)
        # Avoid division by zero
        abs_sum = np.where(abs_sum == 0, np.nan, abs_sum)
        result = values * scale_factor / abs_sum

    return pl.DataFrame({
        date_col: x[date_col],
        **{col: result[:, j] for j, col in enumerate(value_cols)}
    })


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

    # Use numpy for fast row-wise operations
    values = finite_values(x, value_cols)

    # Row mean (ignoring NaN)
    row_mean = np.nanmean(values, axis=1, keepdims=True)
    result = values - row_mean

    if useStd:
        row_std = np.nanstd(values, axis=1, keepdims=True)
        # Avoid division by zero
        row_std = np.where(row_std == 0, np.nan, row_std)
        result = result / row_std

    if limit > 0:
        result = np.clip(result, -limit, limit)

    # Rebuild DataFrame
    return pl.DataFrame({
        date_col: x[date_col],
        **{col: result[:, j] for j, col in enumerate(value_cols)}
    })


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
    from alphalab.dsl.operators._numba_kernels import quantile_transform_2d

    date_col = x.columns[0]
    value_cols = _get_value_cols(x)

    # Extract values as numpy array (rows × symbols)
    values = finite_values(x, value_cols)

    # Map driver to int for numba
    driver_map = {"gaussian": 0, "uniform": 1, "cauchy": 2}
    if driver not in driver_map:
        raise ValueError(f"Unknown driver: {driver}")
    driver_int = driver_map[driver]

    # Use numba kernel for fast transformation
    result = quantile_transform_2d(values, driver_int, sigma)

    # Rebuild DataFrame
    return pl.DataFrame({
        date_col: x[date_col],
        **{col: result[:, j] for j, col in enumerate(value_cols)}
    })


def winsorize(x: pl.DataFrame, std: float = 4.0) -> pl.DataFrame:
    """Cross-sectional winsorization within each row (date).

    Clips values to [mean - std*SD, mean + std*SD].
    Uses numpy for fast row-wise operations.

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

    # Use numpy for fast row-wise operations
    values = finite_values(x, value_cols)

    row_mean = np.nanmean(values, axis=1, keepdims=True)
    row_std = np.nanstd(values, axis=1, keepdims=True)

    lower = row_mean - std * row_std
    upper = row_mean + std * row_std

    result = np.clip(values, lower, upper)

    return pl.DataFrame({
        date_col: x[date_col],
        **{col: result[:, j] for j, col in enumerate(value_cols)}
    })


def scale_down(x: pl.DataFrame, constant: float = 0.0) -> pl.DataFrame:
    """Map each row's range to [0, 1], then subtract ``constant``."""
    cols = _get_value_cols(x)
    if not cols:
        return x
    values = finite_values(x, cols)
    valid = ~np.isnan(values)
    low = np.min(values, where=valid, initial=np.inf, axis=1, keepdims=True)
    high = np.max(values, where=valid, initial=-np.inf, axis=1, keepdims=True)
    spread = high - low
    spread[spread <= 0] = np.nan
    values -= low
    values /= spread
    values -= constant
    return pl.DataFrame(values, schema=cols, orient="row").insert_column(0, x.to_series(0))


def vector_neut(x: pl.DataFrame, y: pl.DataFrame) -> pl.DataFrame:
    """Remove the projection of each row of ``x`` onto the matching row of ``y``."""
    _validate_alignment(x, y)
    if not x.to_series(0).equals(y.to_series(0)):
        raise ValueError("vector_neut requires matching dates")
    cols = _get_value_cols(x)
    if not cols:
        return x
    values, direction = finite_values(x, cols), finite_values(y, cols)
    valid = ~np.isnan(values) & ~np.isnan(direction)
    direction[~valid] = 0.0
    values[~valid] = 0.0
    denominator = np.einsum("ij,ij->i", direction, direction)
    projection = np.einsum("ij,ij->i", values, direction)
    np.divide(projection, denominator, out=projection, where=denominator > 0)
    values -= projection[:, None] * direction
    values[~valid] = np.nan
    return pl.DataFrame(values, schema=cols, orient="row").insert_column(0, x.to_series(0))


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

    # Use numpy for fast vectorized bucketing
    values = finite_values(x, value_cols)

    # floor((value - start) / step) * step + start, clipped to [start, end - step]
    result = np.floor((values - start) / step) * step + start
    result = np.clip(result, start, end - step)

    return pl.DataFrame({
        date_col: x[date_col],
        **{col: result[:, j] for j, col in enumerate(value_cols)}
    })
