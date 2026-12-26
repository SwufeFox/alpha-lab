"""Time-series operators for wide tables.

All operators preserve the wide table structure:
- First column (date) is unchanged
- Operations applied column-wise to symbol columns
"""

from collections.abc import Callable

import numpy as np
import polars as pl
import polars.selectors as cs

from alphalab.dsl.operators import _numba_kernels as kernels
from alphalab.dsl.operators._elementwise import reconstruct_float64, rolling_zscore
from alphalab.dsl.operators._numba_kernels import _INT32_MAX
from alphalab.dsl.validation import validate_int_param

_INDEXED_RANK_THRESHOLD = 128


def _select_rank_kernel(height: int, d: int) -> Callable:
    """Select the indexed Fenwick kernel for medium/long windows within int32 height bounds."""
    if min(height, d) >= _INDEXED_RANK_THRESHOLD and height <= _INT32_MAX:
        return kernels.indexed_rank_columns
    return kernels.rank_columns


def _get_value_cols(df: pl.DataFrame) -> list[str]:
    """Get value columns (all except first which is date)."""
    return df.columns[1:]


def _rolling_frame(
    frame: pl.DataFrame, kernel: Callable, d: int, *args: int | float | bool, other: pl.DataFrame | None = None,
) -> pl.DataFrame:
    d_int = validate_int_param(d, min_value=1, type_error="rolling window must be positive")
    # Clamping to height + 1 preserves both full-window (> height -> all NaN) and partial-window semantics
    # while keeping d within int64 range for Numba kernels.
    d = min(d_int, frame.height + 1)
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
    """Count missing values (Polars null and floating-point NaN) in rolling window of d periods."""
    date_col = x.columns[0]
    value_dtypes = x.dtypes[1:]
    if all(dt.is_float() for dt in value_dtypes):
        vals = pl.exclude(date_col)
        return x.select(
            pl.first(),
            (vals.is_null() | vals.is_nan()).cast(pl.Int64).rolling_sum(window_size=d, min_samples=1),
        )
    if not any(dt.is_float() for dt in value_dtypes):
        vals = pl.exclude(date_col)
        return x.select(
            pl.first(),
            vals.is_null().cast(pl.Int64).rolling_sum(window_size=d, min_samples=1),
        )
    floats = cs.float() - cs.by_name(date_col)
    others = cs.exclude(date_col) - cs.float()
    res = x.select(
        pl.first(),
        (floats.is_null() | floats.is_nan()).cast(pl.Int64).rolling_sum(window_size=d, min_samples=1),
        others.is_null().cast(pl.Int64).rolling_sum(window_size=d, min_samples=1),
    )
    return pl.DataFrame({c: res.get_column(c) for c in x.columns})


def ts_zscore(x: pl.DataFrame, d: int) -> pl.DataFrame:
    """Rolling z-score: (x - rolling_mean) / rolling_std (partial windows, min 2 for std)."""
    fast = rolling_zscore(x, d)
    if fast is not None:
        return fast
    date_col = x.columns[0]
    vals = pl.exclude(date_col)
    return x.select(
        pl.first(),
        (vals - vals.rolling_mean(window_size=d, min_samples=1))
        / vals.rolling_std(window_size=d, min_samples=2),
    )


def ts_robust_zscore(x: pl.DataFrame, d: int, limit: float = 3.0) -> pl.DataFrame:
    """Rolling MAD robust z-score with IQR -> std -> 0 fallback and +/-limit clipping.

    Treats non-finite inputs (+-inf, NaN) as missing in the trailing window. Returns NaN
    when the current value is non-finite or fewer than 2 finite observations exist in the window.

    Args:
        x: Wide DataFrame with date + symbol columns
        d: Window size in periods
        limit: Symmetric clipping bound (default: 3.0; 0 disables clipping)

    Returns:
        Wide DataFrame with rolling robust z-scored values
    """
    limit_f = float(limit)
    if np.isnan(limit_f) or limit_f < 0.0:
        raise ValueError(f"limit must be non-negative, got: {limit}")
    return _rolling_frame(x, kernels.robust_zscore_columns, d, limit_f)


def ts_winsorize(x: pl.DataFrame, d: int, std: float = 3.0) -> pl.DataFrame:
    """Rolling winsorization clipping each value to [rolling_mean - std*rolling_std, rolling_mean + std*rolling_std].

    Uses two-pass centered population std (ddof=0) over finite values in the trailing window.

    Args:
        x: Wide DataFrame with date + symbol columns
        d: Window size in periods
        std: Number of standard deviations for clipping bounds (default: 3.0)

    Returns:
        Wide DataFrame with rolling winsorized values
    """
    std_f = float(std)
    if np.isnan(std_f) or std_f < 0.0:
        raise ValueError(f"std must be non-negative, got: {std}")
    return _rolling_frame(x, kernels.winsorize_columns, d, std_f)


def ts_scale(x: pl.DataFrame, d: int, constant: float = 0) -> pl.DataFrame:
    """Scale to [constant, 1+constant] based on rolling min/max (partial windows, min 2)."""
    date_col = x.columns[0]
    if len(x.columns) == 1:
        return x.select(pl.first())
    vals = x.drop(date_col)
    rmin = x.select(pl.exclude(date_col).rolling_min(window_size=d, min_samples=2))
    rmax = x.select(pl.exclude(date_col).rolling_max(window_size=d, min_samples=2))
    scaled = (vals - rmin) / (rmax - rmin)
    if constant != 0:
        scaled = scaled.select(pl.all() + constant)
    return scaled.insert_column(0, x[date_col])


def ts_av_diff(x: pl.DataFrame, d: int) -> pl.DataFrame:
    """Difference from rolling mean: x - rolling_mean(x, d)."""
    date_col = x.columns[0]
    vals = pl.exclude(date_col)
    return x.select(pl.first(), vals - vals.rolling_mean(d))


def ts_step(x: pl.DataFrame) -> pl.DataFrame:
    """Row counter: 1, 2, 3, ..."""
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    step = pl.int_range(1, len(x) + 1, eager=True, dtype=pl.Int64)
    return pl.DataFrame([x[date_col], *(step.alias(c) for c in value_cols)])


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
    return x.select(pl.first(), pl.exclude(date_col).forward_fill(limit=d))


def kth_element(x: pl.DataFrame, d: int, k: int) -> pl.DataFrame:  # noqa: ARG001
    """Get k-th element in lookback window (k=0 is current, k=1 is prev, etc)."""
    date_col = x.columns[0]
    return x.select(pl.first(), pl.exclude(date_col).shift(k))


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
    date_col, *columns = x.columns
    if not columns:
        return x.select(date_col)
    if x.height == 0:
        return pl.DataFrame(
            {date_col: x[date_col], **{col: pl.Series([], dtype=pl.Int64) for col in columns}}
        )

    value_df = x.select(columns)
    values = np.ascontiguousarray(
        value_df.to_numpy(order="fortran").astype(np.float64, copy=False).T
    )
    null_mask = np.ascontiguousarray(
        value_df.select(pl.all().is_null()).to_numpy(order="fortran").T,
        dtype=np.bool_,
    )
    result = kernels.days_since_change_columns(values, null_mask)
    return pl.DataFrame(result.T, schema=columns, orient="row").insert_column(0, x[date_col])


# Phase 4: Stateful Ops


def hump(x: pl.DataFrame, hump_factor: float = 0.01) -> pl.DataFrame:
    """Limit change magnitude using numpy vectorization + numba.

    For each row, limits the change from previous output value to
    hump_factor * sum(abs(row_values)).
    """
    date_col, *columns = x.columns
    if not columns:
        return x.select(date_col)
    if x.height == 0:
        return pl.DataFrame(
            {date_col: x[date_col], **{col: pl.Series([], dtype=pl.Float64) for col in columns}}
        )

    values = np.ascontiguousarray(
        x.select(columns).to_numpy(order="fortran").astype(np.float64, copy=False).T
    )
    row_limits = kernels.hump_row_limits(values, float(hump_factor))
    result = kernels.hump_columns(values, row_limits)
    return pl.DataFrame(result.T, schema=columns, orient="row").insert_column(0, x[date_col])


def ts_decay_linear(x: pl.DataFrame, d: int, dense: bool = False) -> pl.DataFrame:
    """Weighted average with linear decay weights [1, 2, ..., d].

    The dense mode requires a full window of non-null values. Floating-point NaN is a value and propagates.
    The default mode uses an online update and returns NaN for incomplete windows.
    """
    if not dense:
        return _rolling_frame(x, kernels.decay_columns, d)

    d = validate_int_param(d, min_value=1, type_error="rolling window must be positive")

    date_col, *cols = x.columns
    if not cols:
        return x.select(date_col)

    schema = x.schema
    floats = [name for name in cols if schema[name] in (pl.Float32, pl.Float64)]
    non_floats = [name for name in cols if schema[name] not in (pl.Float32, pl.Float64)]

    float_df: pl.DataFrame | None = None
    if floats:
        if x.height == 0 or d > x.height:
            float_df = pl.DataFrame(
                [x[date_col], *(pl.Series(c, [None] * x.height, dtype=schema[c]) for c in floats)]
            )
        else:
            float_input = x.select(floats)
            values = np.ascontiguousarray(
                float_input.to_numpy(order="fortran").astype(np.float64, copy=False).T
            )
            has_nulls = any(float_input[c].null_count() > 0 for c in floats)
            if has_nulls:
                null_mask = np.ascontiguousarray(
                    float_input.select(pl.all().is_null()).to_numpy(order="fortran").T,
                    dtype=np.bool_,
                )
            else:
                null_mask = np.empty((0, 0), dtype=np.bool_)

            result, valid_bits, null_counts = kernels.dense_decay_columns(values, null_mask, d)
            float_df = reconstruct_float64(x[date_col], floats, result, valid_bits, null_counts)
            f32_cols = [c for c in floats if schema[c] == pl.Float32]
            if f32_cols:
                float_df = float_df.with_columns(pl.col(f32_cols).cast(pl.Float32))

    if not non_floats:
        assert float_df is not None
        return float_df

    if x.height == 0 or d > x.height:
        non_float_df = pl.DataFrame(
            [pl.Series(c, [None] * x.height, dtype=schema[c]) for c in non_floats]
        )
    else:
        def weighted_avg(s: pl.Series) -> float:
            # Keep integer and decimal arithmetic in the input type until the final division.
            return float(sum(w * v for w, v in enumerate(s, start=1)) / (d * (d + 1) // 2))

        non_float_df = x.select(
            pl.col(c).rolling_map(weighted_avg, window_size=d) for c in non_floats
        )

    col_map: dict[str, pl.Series] = {}
    if float_df is not None:
        for s in float_df.get_columns():
            col_map[s.name] = s
    for s in non_float_df.get_columns():
        col_map[s.name] = s

    return pl.DataFrame([x[date_col], *(col_map[c] for c in cols)])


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
    d_int = validate_int_param(d, min_value=1, type_error="rolling window must be positive")
    kernel = _select_rank_kernel(x.height, d_int)
    return _rolling_frame(x, kernel, d_int, float(constant), kernels.RANK)


def ts_corr(x: pl.DataFrame, y: pl.DataFrame, d: int) -> pl.DataFrame:
    """Rolling Pearson correlation with an O(n) update for each security."""
    return _rolling_frame(x, kernels.corr_columns, d, other=y)


def ts_covariance(x: pl.DataFrame, y: pl.DataFrame, d: int) -> pl.DataFrame:
    """Rolling covariance with an O(n) update for each security."""
    return _rolling_frame(x, kernels.covariance_columns, d, other=y)


def ts_quantile(x: pl.DataFrame, d: int, driver: str = "gaussian") -> pl.DataFrame:
    """Transform the current value's trailing-window rank percentile.

    Processes security histories in a single compiled call.

    Args:
        x: Wide DataFrame with date + symbol columns
        d: Window size in periods
        driver: "gaussian" (inverse normal CDF) or "uniform" (scaled to [-1, 1])

    Returns:
        Wide DataFrame with quantile-transformed values
    """
    d_int = validate_int_param(d, min_value=1, type_error="rolling window must be positive")
    if driver == "gaussian":
        kind = kernels.GAUSSIAN_QUANTILE
    elif driver == "uniform":
        kind = kernels.UNIFORM_QUANTILE
    else:
        raise ValueError(f"Unknown driver: {driver!r}. Expected 'gaussian' or 'uniform'.")
    kernel = _select_rank_kernel(x.height, d_int)
    return _rolling_frame(x, kernel, d_int, 0.0, kind)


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
    lag_int = validate_int_param(
        lag,
        min_value=0,
        type_error="lag must be an integer",
        range_error="lag must be non-negative",
    )
    lag = min(lag_int, y.height)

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

    return _rolling_frame(y, kernels.regression_columns, d, lag, rettype, other=x)
