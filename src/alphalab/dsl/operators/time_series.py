"""Time-series operators for wide tables.

All operators preserve the wide table structure:
- First column (date) is unchanged
- Operations applied column-wise to symbol columns
"""

import math
from collections.abc import Callable

import numpy as np
import polars as pl

from alphalab.dsl.operators import _numba_kernels as kernels


def _get_value_cols(df: pl.DataFrame) -> list[str]:
    """Get value columns (all except first which is date)."""
    return df.columns[1:]


def _rolling_frame(
    frame: pl.DataFrame, kernel: Callable, d: int, *args: int | float | bool, other: pl.DataFrame | None = None,
) -> pl.DataFrame:
    if d < 1:
        raise ValueError("rolling window must be positive")
    date_col, *columns = frame.columns
    if not columns:
        return frame.select(date_col)
    value_cols = pl.col(columns)
    values = frame.select(value_cols).to_numpy(order="fortran").astype(np.float64, copy=False).T
    if other is None:
        result = kernel(values, d, *args)
    else:
        if other.height != frame.height:
            raise ValueError("rolling inputs must have the same number of rows")
        paired = other.select(value_cols).to_numpy(order="fortran").astype(np.float64, copy=False).T
        result = kernel(values, paired, d, *args)
    return pl.DataFrame(result.T, schema=columns, orient="row").insert_column(0, frame[date_col])


# =============================================================================
# Module-level helper functions (extracted for testability)
# =============================================================================


def _arg_max_fn(s: pl.Series, d: int) -> float | None:
    """Find days since max in rolling window.

    Args:
        s: Series of values
        d: Window size

    Returns:
        Days since max (0 = today, d-1 = oldest), None if window incomplete
    """
    if len(s) < d:
        return None
    idx = s.arg_max()
    if idx is None:
        return None
    # Convert to "days since": 0 = today (newest), d-1 = oldest
    return float((d - 1) - idx)


def _arg_min_fn(s: pl.Series, d: int) -> float | None:
    """Find days since min in rolling window.

    Args:
        s: Series of values
        d: Window size

    Returns:
        Days since min (0 = today, d-1 = oldest), None if window incomplete
    """
    if len(s) < d:
        return None
    idx = s.arg_min()
    if idx is None:
        return None
    # Convert to "days since": 0 = today (newest), d-1 = oldest
    return float((d - 1) - idx)


def _find_last_diff(s: pl.Series) -> float | None:
    """Find last value different from current in series.

    Args:
        s: Series of values

    Returns:
        Last different value, None if not found or series too short
    """
    if len(s) < 2:
        return None
    current = s[-1]
    for i in range(len(s) - 2, -1, -1):
        if s[i] != current and s[i] is not None:
            return float(s[i])
    return None


def _inv_norm(p: float) -> float:
    """Approximate inverse normal CDF (Abramowitz and Stegun approximation).

    Args:
        p: Probability value in (0, 1)

    Returns:
        Inverse normal CDF value
    """
    if p <= 0:
        return float("-inf")
    if p >= 1:
        return float("inf")
    # Abramowitz and Stegun approximation
    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d_coef = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    ]
    p_low = 0.02425
    p_high = 1 - p_low
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        return (
            ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        ) / ((((d_coef[0] * q + d_coef[1]) * q + d_coef[2]) * q + d_coef[3]) * q + 1)
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            ((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]
        ) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(
            ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        ) / ((((d_coef[0] * q + d_coef[1]) * q + d_coef[2]) * q + d_coef[3]) * q + 1)


def _ts_quantile_transform(s: pl.Series, driver: str) -> float | None:
    """Transform series values using quantile transform.

    Args:
        s: Series of values
        driver: "gaussian" or "uniform"

    Returns:
        Transformed value, None if current is None, 0.0 if single value
    """
    vals = s.to_list()
    current = vals[-1]
    if current is None:
        return None
    sorted_vals = sorted([v for v in vals if v is not None])
    if len(sorted_vals) <= 1:
        return 0.0
    idx = sorted_vals.index(current)
    rank_pct = (idx + 0.5) / len(sorted_vals)
    if driver == "gaussian":
        return _inv_norm(rank_pct)
    else:  # uniform
        return rank_pct * 2 - 1


def ts_mean(x: pl.DataFrame, d: int) -> pl.DataFrame:
    """Rolling mean over d periods (partial windows allowed).

    Args:
        x: Wide DataFrame with date + symbol columns
        d: Window size in periods

    Returns:
        Wide DataFrame with rolling mean values
    """
    date_col = x.columns[0]
    return x.select(pl.first(), pl.exclude(date_col).rolling_mean(window_size=d, min_samples=1))


def ts_sum(x: pl.DataFrame, d: int) -> pl.DataFrame:
    """Rolling sum over d periods (partial windows allowed).

    Args:
        x: Wide DataFrame with date + symbol columns
        d: Window size in periods

    Returns:
        Wide DataFrame with rolling sum values
    """
    date_col = x.columns[0]
    return x.select(pl.first(), pl.exclude(date_col).rolling_sum(window_size=d, min_samples=1))


def ts_std(x: pl.DataFrame, d: int) -> pl.DataFrame:
    """Rolling standard deviation over d periods (partial windows allowed, min 2 for std).

    Args:
        x: Wide DataFrame with date + symbol columns
        d: Window size in periods

    Returns:
        Wide DataFrame with rolling std values
    """
    date_col = x.columns[0]
    return x.select(pl.first(), pl.exclude(date_col).rolling_std(window_size=d, min_samples=2, ddof=0))


def ts_min(x: pl.DataFrame, d: int) -> pl.DataFrame:
    """Rolling minimum over d periods (partial windows allowed).

    Args:
        x: Wide DataFrame with date + symbol columns
        d: Window size in periods

    Returns:
        Wide DataFrame with rolling min values
    """
    date_col = x.columns[0]
    return x.select(pl.first(), pl.exclude(date_col).rolling_min(window_size=d, min_samples=1))


def ts_max(x: pl.DataFrame, d: int) -> pl.DataFrame:
    """Rolling maximum over d periods (partial windows allowed).

    Args:
        x: Wide DataFrame with date + symbol columns
        d: Window size in periods

    Returns:
        Wide DataFrame with rolling max values
    """
    date_col = x.columns[0]
    return x.select(pl.first(), pl.exclude(date_col).rolling_max(window_size=d, min_samples=1))


def ts_delta(
    x: pl.DataFrame, d: int = 1, lookback: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Difference from d periods ago: x - ts_delay(x, d).

    Args:
        x: Wide DataFrame with date + symbol columns
        d: Lag periods (default: 1)
        lookback: Optional DataFrame with prior rows to avoid nulls at start.
                  If provided, uses lookback data for computing initial deltas,
                  then returns only rows from x.

    Returns:
        Wide DataFrame with differenced values
    """
    date_col = x.columns[0]
    frame = x if lookback is None else pl.concat([lookback, x])
    result = frame.select(pl.first(), pl.exclude(date_col).diff(d))
    return result if lookback is None else result.tail(len(x))


def ts_delay(
    x: pl.DataFrame, d: int, lookback: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Lag values by d periods.

    Args:
        x: Wide DataFrame with date + symbol columns
        d: Number of periods to lag
        lookback: Optional DataFrame with prior rows to avoid nulls at start.

    Returns:
        Wide DataFrame with lagged values
    """
    date_col = x.columns[0]
    frame = x if lookback is None else pl.concat([lookback, x])
    result = frame.select(pl.first(), pl.exclude(date_col).shift(d))
    return result if lookback is None else result.tail(len(x))


# Phase 1: Simple Rolling Ops


def ts_product(x: pl.DataFrame, d: int) -> pl.DataFrame:
    """Rolling product over d periods (partial windows allowed).

    Uses O(n) online algorithm with log transform for numerical stability.
    Processes security histories in a single compiled call.

    Args:
        x: Wide DataFrame with date + symbol columns
        d: Window size in periods

    Returns:
        Wide DataFrame with rolling product values
    """
    return _rolling_frame(x, kernels.product_columns, d)


def ts_count_nans(x: pl.DataFrame, d: int) -> pl.DataFrame:
    """Count nulls in rolling window of d periods (partial windows allowed)."""
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    return x.select(
        pl.col(date_col),
        *[
            pl.col(c).is_null().cast(pl.Int64).rolling_sum(window_size=d, min_samples=1).alias(c)
            for c in value_cols
        ],
    )


def ts_zscore(x: pl.DataFrame, d: int) -> pl.DataFrame:
    """Rolling z-score: (x - rolling_mean) / rolling_std (partial windows, min 2 for std)."""
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    return x.select(
        pl.col(date_col),
        *[
            (
                (pl.col(c) - pl.col(c).rolling_mean(window_size=d, min_samples=1))
                / pl.col(c).rolling_std(window_size=d, min_samples=2)
            ).alias(c)
            for c in value_cols
        ],
    )


def ts_scale(x: pl.DataFrame, d: int, constant: float = 0) -> pl.DataFrame:
    """Scale to [constant, 1+constant] based on rolling min/max (partial windows, min 2)."""
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    return x.select(
        pl.col(date_col),
        *[
            (
                (pl.col(c) - pl.col(c).rolling_min(window_size=d, min_samples=2))
                / (pl.col(c).rolling_max(window_size=d, min_samples=2) - pl.col(c).rolling_min(window_size=d, min_samples=2))
                + constant
            ).alias(c)
            for c in value_cols
        ],
    )


def ts_av_diff(x: pl.DataFrame, d: int) -> pl.DataFrame:
    """Difference from rolling mean: x - rolling_mean(x, d)."""
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    return x.select(
        pl.col(date_col),
        *[(pl.col(c) - pl.col(c).rolling_mean(d)).alias(c) for c in value_cols],
    )


def ts_step(x: pl.DataFrame) -> pl.DataFrame:
    """Row counter: 1, 2, 3, ..."""
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    n = len(x)
    step_values = list(range(1, n + 1))
    return x.select(
        pl.col(date_col),
        *[pl.lit(step_values).alias(c).explode() for c in value_cols],
    )


# Phase 2: Arg Ops


def ts_arg_max(x: pl.DataFrame, d: int) -> pl.DataFrame:
    """Days since max in rolling window (0 = today is max, d-1 = oldest day was max).

    Uses an O(n) monotonic queue, preferring the most recent tied value.
    First d-1 values are NaN (window not complete).

    Args:
        x: Wide DataFrame with date + symbol columns
        d: Window size in periods

    Returns:
        Wide DataFrame with days since max values
    """
    return _rolling_frame(x, kernels.arg_extreme_columns, d, True)


def ts_arg_min(x: pl.DataFrame, d: int) -> pl.DataFrame:
    """Days since min in rolling window (0 = today is min, d-1 = oldest day was min).

    Uses an O(n) monotonic queue, preferring the most recent tied value.
    First d-1 values are NaN (window not complete).

    Args:
        x: Wide DataFrame with date + symbol columns
        d: Window size in periods

    Returns:
        Wide DataFrame with days since min values
    """
    return _rolling_frame(x, kernels.arg_extreme_columns, d, False)


# Phase 3: Lookback/Backfill Ops


def ts_backfill(x: pl.DataFrame, d: int) -> pl.DataFrame:
    """Fill NaN with last valid value within d periods."""
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    return x.select(
        pl.col(date_col),
        *[pl.col(c).forward_fill(limit=d).alias(c) for c in value_cols],
    )


def kth_element(x: pl.DataFrame, d: int, k: int) -> pl.DataFrame:  # noqa: ARG001
    """Get k-th element in lookback window (k=0 is current, k=1 is prev, etc)."""
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    return x.select(
        pl.col(date_col),
        *[pl.col(c).shift(k).alias(c) for c in value_cols],
    )


def last_diff_value(x: pl.DataFrame, d: int) -> pl.DataFrame:
    """Last value different from current within d periods.

    Tracks where the current run of equal non-null values began in one pass.

    Args:
        x: Wide DataFrame with date + symbol columns
        d: Window size in periods

    Returns:
        Wide DataFrame with last different value for each position,
        NaN if current is NaN or no different value found in window.
    """
    return _rolling_frame(x, kernels.last_diff_columns, d)


def days_from_last_change(x: pl.DataFrame) -> pl.DataFrame:
    """Days since value changed (numba + column-parallel).

    Polars null (None) is treated as a distinct value - None == None is "same".
    Polars NaN is treated as always different - NaN != NaN.
    """
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor

    from alphalab.dsl.operators._numba_kernels import days_since_change_with_null

    date_col = x.columns[0]
    value_cols = _get_value_cols(x)

    value_df = x.select(value_cols)
    values = value_df.to_numpy().astype(np.float64)
    null_mask = value_df.select(pl.col(c).is_null() for c in value_cols).to_numpy()

    def process_col(idx: int) -> tuple[str, np.ndarray]:
        return (
            value_cols[idx],
            days_since_change_with_null(values[:, idx], null_mask[:, idx]),
        )

    with ThreadPoolExecutor(max_workers=min(8, len(value_cols))) as executor:
        col_results = dict(executor.map(process_col, range(len(value_cols))))

    return pl.DataFrame({date_col: x[date_col], **col_results})


# Phase 4: Stateful Ops


def hump(x: pl.DataFrame, hump_factor: float = 0.01) -> pl.DataFrame:
    """Limit change magnitude using numpy vectorization + numba.

    For each row, limits the change from previous output value to
    hump_factor * sum(abs(row_values)).
    """
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor

    from alphalab.dsl.operators._numba_kernels import hump_column

    date_col = x.columns[0]
    value_cols = _get_value_cols(x)

    # Extract all values as numpy array (n_rows x n_cols)
    values = x.select(value_cols).to_numpy().astype(np.float64)

    # Compute row limits: hump_factor * sum(abs(values)) per row
    row_abs_sum = np.nansum(np.abs(values), axis=1)
    row_limits = hump_factor * row_abs_sum

    def process_col(idx: int) -> tuple[str, np.ndarray]:
        return (value_cols[idx], hump_column(values[:, idx], row_limits))

    with ThreadPoolExecutor(max_workers=min(8, len(value_cols))) as executor:
        col_results = dict(executor.map(process_col, range(len(value_cols))))

    return pl.DataFrame({date_col: x[date_col], **col_results})


def ts_decay_linear(x: pl.DataFrame, d: int, dense: bool = False) -> pl.DataFrame:
    """Weighted average with linear decay weights [1, 2, ..., d].

    The dense mode requires a full window of non-null values. Floating-point NaN is a value and propagates.
    The default mode uses an online update and returns NaN for incomplete windows.
    """
    if not dense:
        return _rolling_frame(x, kernels.decay_columns, d)

    date_col, *cols = x.columns
    schema = x.schema
    floats = [name for name in cols if schema[name] in (pl.Float32, pl.Float64)]
    computed = {}
    if floats:
        values = _rolling_frame(x.select(date_col, *floats), kernels.dense_decay_columns, d)
        valid = x.select(pl.col(floats).is_not_null().cast(pl.UInt32).rolling_sum(d) == d)
        null = pl.Series([None])
        for series, mask in zip(values.get_columns()[1:], valid.get_columns(), strict=True):
            computed[series.name] = series.cast(schema[series.name]).zip_with(mask, null)

    def weighted_avg(s: pl.Series) -> float:
        # Keep integer and decimal arithmetic in the input type until the final division.
        return float(sum(w * v for w, v in enumerate(s, start=1)) / (d * (d + 1) // 2))

    return x.select(pl.col(date_col), *(
        pl.lit(computed[c]).alias(c) if c in computed else pl.col(c).rolling_map(weighted_avg, window_size=d)
        for c in cols
    ))


def ts_rank(x: pl.DataFrame, d: int, constant: float = 0) -> pl.DataFrame:
    """Rank of current value in rolling window, scaled to [constant, 1+constant] (partial windows allowed).

    Counts values in the lookback in a compiled batch over all securities.

    Args:
        x: Wide DataFrame with date + symbol columns
        d: Window size in periods
        constant: Offset for rank scaling (default 0, gives range [0, 1])

    Returns:
        Wide DataFrame with rolling rank values in [constant, 1+constant]
    """
    kernel = kernels.indexed_rank_columns if min(x.height, d) >= 256 else kernels.rank_columns
    return _rolling_frame(x, kernel, d, float(constant))


# Phase 5: Two-Variable Ops


def _is_invalid(v) -> bool:
    """Check if value is None or NaN."""
    return v is None or (isinstance(v, float) and math.isnan(v))


def ts_corr(x: pl.DataFrame, y: pl.DataFrame, d: int) -> pl.DataFrame:
    """Rolling Pearson correlation with an O(n) update for each security."""
    return _rolling_frame(x, kernels.corr_columns, d, other=y)


def ts_covariance(x: pl.DataFrame, y: pl.DataFrame, d: int) -> pl.DataFrame:
    """Rolling covariance with an O(n) update for each security."""
    return _rolling_frame(x, kernels.covariance_columns, d, other=y)


def ts_quantile(x: pl.DataFrame, d: int, driver: str = "gaussian") -> pl.DataFrame:
    """Rolling quantile transform: ts_rank + inverse CDF (partial windows allowed).

    Processes security histories in a single compiled call.

    Args:
        x: Wide DataFrame with date + symbol columns
        d: Window size in periods
        driver: "gaussian" (inverse normal CDF) or "uniform" (scaled to [-1, 1])

    Returns:
        Wide DataFrame with quantile-transformed values
    """
    kernel = kernels.gaussian_quantile_columns if driver == "gaussian" else kernels.uniform_quantile_columns
    return _rolling_frame(x, kernel, d)


# Phase 6: Regression


def _is_nan(v) -> bool:
    """Check if value is NaN (but not None)."""
    return isinstance(v, float) and math.isnan(v)


def _compute_regression_col(
    y_vals: list, x_vals: list, d: int, lag: int, rettype: int
) -> list[float | None]:
    """Compute rolling regression for a single column."""
    if lag > 0:
        x_vals = [None] * lag + x_vals[:-lag] if lag < len(x_vals) else [None] * len(x_vals)

    results: list[float | None] = []
    for i in range(len(y_vals)):
        start_idx = max(0, i - d + 1)
        y_win_raw = y_vals[start_idx : i + 1]
        x_win_raw = x_vals[start_idx : i + 1]

        # If any value in window is NaN, return None (consistent with ts_corr/ts_covariance)
        if any(_is_nan(v) for v in y_win_raw) or any(_is_nan(v) for v in x_win_raw):
            results.append(None)
            continue

        # Filter out None values (backward compatible with original behavior)
        pairs = [(yv, xv) for yv, xv in zip(y_win_raw, x_win_raw, strict=True)
                 if yv is not None and xv is not None]

        if len(pairs) < 2:
            results.append(None)
            continue

        y_win = [p[0] for p in pairs]
        x_win = [p[1] for p in pairs]
        n = len(pairs)

        x_mean = sum(x_win) / n
        y_mean = sum(y_win) / n

        ss_xx = sum((xv - x_mean) ** 2 for xv in x_win)
        ss_yy = sum((yv - y_mean) ** 2 for yv in y_win)
        ss_xy = sum((xv - x_mean) * (yv - y_mean) for xv, yv in zip(x_win, y_win, strict=True))

        if ss_xx == 0:
            results.append(None)
            continue

        beta = ss_xy / ss_xx
        alpha = y_mean - beta * x_mean
        y_pred = [alpha + beta * xv for xv in x_win]
        residuals = [yv - yp for yv, yp in zip(y_win, y_pred, strict=True)]
        ss_res = sum(r**2 for r in residuals)

        # Return based on rettype
        if rettype == 0:  # residual
            if _is_invalid(y_vals[i]) or _is_invalid(x_vals[i]):
                results.append(None)
            else:
                results.append(y_vals[i] - (alpha + beta * x_vals[i]))
        elif rettype == 1:  # beta
            results.append(beta)
        elif rettype == 2:  # alpha
            results.append(alpha)
        elif rettype == 3:  # predicted
            if _is_invalid(x_vals[i]):
                results.append(None)
            else:
                results.append(alpha + beta * x_vals[i])
        elif rettype == 4:  # correlation
            if ss_yy == 0:
                results.append(None)
            else:
                results.append(ss_xy / math.sqrt(ss_xx * ss_yy))
        elif rettype == 5:  # r-squared
            if ss_yy == 0:
                results.append(None)
            else:
                results.append(1 - ss_res / ss_yy)
        elif rettype == 6:  # t-stat beta
            if n <= 2 or ss_res == 0:
                results.append(None)
            else:
                mse = ss_res / (n - 2)
                se_beta = math.sqrt(mse / ss_xx)
                results.append(beta / se_beta if se_beta != 0 else None)
        elif rettype == 7:  # t-stat alpha
            if n <= 2 or ss_res == 0:
                results.append(None)
            else:
                mse = ss_res / (n - 2)
                se_alpha = math.sqrt(mse * (1 / n + x_mean**2 / ss_xx))
                results.append(alpha / se_alpha if se_alpha != 0 else None)
        elif rettype == 8:  # stderr beta
            if n <= 2:
                results.append(None)
            else:
                mse = ss_res / (n - 2)
                results.append(math.sqrt(mse / ss_xx))
        elif rettype == 9:  # stderr alpha
            if n <= 2:
                results.append(None)
            else:
                mse = ss_res / (n - 2)
                results.append(math.sqrt(mse * (1 / n + x_mean**2 / ss_xx)))
        else:
            results.append(None)

    return results


def ts_regression(
    y: pl.DataFrame,
    x: pl.DataFrame,
    d: int,
    lag: int = 0,
    rettype: int | str = 0,
) -> pl.DataFrame:
    """Rolling OLS regression of y on x (online algorithm + numba JIT).

    Uses O(n) online algorithm with full support for lag and all rettype values.

    rettype (int or str):
        0 or "resid": residual (y - predicted)
        1 or "beta": beta (slope)
        2 or "alpha": alpha (intercept)
        3 or "predicted": predicted (alpha + beta * x)
        4 or "corr": correlation
        5 or "r_squared": r-squared
        6 or "tstat_beta": t-stat for beta
        7 or "tstat_alpha": t-stat for alpha
        8 or "stderr_beta": std error of beta
        9 or "stderr_alpha": std error of alpha
    """
    # Map string rettype to int
    rettype_map = {
        "resid": 0, "residual": 0,
        "beta": 1, "slope": 1,
        "alpha": 2, "intercept": 2,
        "predicted": 3, "pred": 3,
        "corr": 4, "correlation": 4,
        "r_squared": 5, "rsquared": 5, "r2": 5,
        "tstat_beta": 6,
        "tstat_alpha": 7,
        "stderr_beta": 8,
        "stderr_alpha": 9,
    }
    if isinstance(rettype, str):
        rettype = rettype_map.get(rettype.lower(), 0)

    if lag == 0:
        return _rolling_frame(y, kernels.regression_columns, d, rettype, other=x)
    return _rolling_frame(y, kernels.lagged_regression_columns, d, lag, rettype, other=x)
