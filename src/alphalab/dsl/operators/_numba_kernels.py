"""Numba-optimized kernels for operators.

Contains:
- Time-series kernels: Online/incremental algorithms for O(n) complexity
- Group kernels: Row-wise operations across symbols within each date
"""

import numpy as np
from numba import get_num_threads, njit, prange
from numba.extending import register_jitable


@register_jitable(inline="always")
def _rolling_columns(values: np.ndarray, kernel, args: tuple) -> np.ndarray:
    """Apply a kernel to contiguous security histories, writing straight into the result."""
    out = np.empty(values.shape, dtype=np.float64)
    for i in prange(values.shape[0]):
        kernel(values[i], out[i], *args)
    return out


@register_jitable(inline="always")
def _rolling_pairs(left: np.ndarray, right: np.ndarray, kernel, args: tuple) -> np.ndarray:
    out = np.empty(left.shape, dtype=np.float64)
    for i in prange(left.shape[0]):
        kernel(left[i], right[i], out[i], *args)
    return out


@njit(cache=True)
def rolling_corr_online(x: np.ndarray, y: np.ndarray, result: np.ndarray, d: int) -> None:
    """O(n) rolling correlation using online algorithm.

    Uses the formula: corr = cov(x,y) / (std(x) * std(y))
    where cov and std are computed incrementally.
    Tracks NaN count in window to handle NaN propagation correctly.
    """
    n = len(x)
    result[:d-1] = np.nan

    if n < d:
        result[:] = np.nan
        return

    # Initialize running sums for first window
    sx = 0.0   # sum of x
    sy = 0.0   # sum of y
    sxy = 0.0  # sum of x*y
    sx2 = 0.0  # sum of x^2
    sy2 = 0.0  # sum of y^2
    nan_count = 0  # count of NaN values in current window

    # Initialize first window
    for j in range(d):
        if np.isnan(x[j]) or np.isnan(y[j]):
            nan_count += 1
        else:
            sx += x[j]
            sy += y[j]
            sxy += x[j] * y[j]
            sx2 += x[j] * x[j]
            sy2 += y[j] * y[j]

    if nan_count > 0:
        result[d-1] = np.nan
    else:
        # Compute correlation for first window
        cov = (sxy - sx * sy / d) / d
        vx = (sx2 - sx * sx / d) / d
        vy = (sy2 - sy * sy / d) / d
        if vx > 0 and vy > 0:
            result[d-1] = cov / np.sqrt(vx * vy)
        else:
            result[d-1] = np.nan

    # Slide window: O(1) per step
    for i in range(d, n):
        old_x, old_y = x[i-d], y[i-d]
        new_x, new_y = x[i], y[i]
        old_is_nan = np.isnan(old_x) or np.isnan(old_y)
        new_is_nan = np.isnan(new_x) or np.isnan(new_y)

        # Update NaN count
        if old_is_nan:
            nan_count -= 1
        if new_is_nan:
            nan_count += 1

        # Update running sums (only for non-NaN values)
        if not old_is_nan:
            sx -= old_x
            sy -= old_y
            sxy -= old_x * old_y
            sx2 -= old_x * old_x
            sy2 -= old_y * old_y
        if not new_is_nan:
            sx += new_x
            sy += new_y
            sxy += new_x * new_y
            sx2 += new_x * new_x
            sy2 += new_y * new_y

        # Compute result only if no NaN in window
        if nan_count > 0:
            result[i] = np.nan
        else:
            cov = (sxy - sx * sy / d) / d
            vx = (sx2 - sx * sx / d) / d
            vy = (sy2 - sy * sy / d) / d
            if vx > 0 and vy > 0:
                result[i] = cov / np.sqrt(vx * vy)
            else:
                result[i] = np.nan


@njit(cache=True)
def rolling_cov_online(x: np.ndarray, y: np.ndarray, result: np.ndarray, d: int) -> None:
    """O(n) rolling covariance using online algorithm.

    Tracks NaN count in window to handle NaN propagation correctly.
    """
    n = len(x)
    result[:d-1] = np.nan

    if n < d:
        result[:] = np.nan
        return

    # Initialize running sums
    sx = 0.0
    sy = 0.0
    sxy = 0.0
    nan_count = 0

    # Initialize first window
    for j in range(d):
        if np.isnan(x[j]) or np.isnan(y[j]):
            nan_count += 1
        else:
            sx += x[j]
            sy += y[j]
            sxy += x[j] * y[j]

    if nan_count > 0:
        result[d-1] = np.nan
    else:
        result[d-1] = (sxy - sx * sy / d) / d

    # Slide window
    for i in range(d, n):
        old_x, old_y = x[i-d], y[i-d]
        new_x, new_y = x[i], y[i]
        old_is_nan = np.isnan(old_x) or np.isnan(old_y)
        new_is_nan = np.isnan(new_x) or np.isnan(new_y)

        # Update NaN count
        if old_is_nan:
            nan_count -= 1
        if new_is_nan:
            nan_count += 1

        # Update running sums (only for non-NaN values)
        if not old_is_nan:
            sx -= old_x
            sy -= old_y
            sxy -= old_x * old_y
        if not new_is_nan:
            sx += new_x
            sy += new_y
            sxy += new_x * new_y

        # Compute result only if no NaN in window
        if nan_count > 0:
            result[i] = np.nan
        else:
            result[i] = (sxy - sx * sy / d) / d


@njit(cache=True)
def _compute_regression_result(
    sx: float, sy: float, sxy: float, sx2: float, sy2: float,
    d: int, curr_x: float, curr_y: float, rettype: int
) -> float:
    """Compute regression statistic from running sums.

    rettype: 0=residual, 1=beta, 2=alpha, 3=predicted, 4=corr, 5=r2,
             6=tstat_beta, 7=tstat_alpha, 8=stderr_beta, 9=stderr_alpha
    """
    x_mean = sx / d
    y_mean = sy / d

    ss_xx = sx2 - sx * sx / d
    ss_yy = sy2 - sy * sy / d
    ss_xy = sxy - sx * sy / d

    if ss_xx == 0:
        return np.nan

    beta = ss_xy / ss_xx
    alpha = y_mean - beta * x_mean

    if rettype == 0:  # residual
        return curr_y - (alpha + beta * curr_x)
    elif rettype == 1:  # beta
        return beta
    elif rettype == 2:  # alpha
        return alpha
    elif rettype == 3:  # predicted
        return alpha + beta * curr_x
    elif rettype == 4:  # correlation
        if ss_yy == 0:
            return np.nan
        return ss_xy / np.sqrt(ss_xx * ss_yy)
    elif rettype == 5:  # r-squared
        if ss_yy == 0:
            return np.nan
        # r2 = 1 - SS_res / SS_tot = corr^2
        corr = ss_xy / np.sqrt(ss_xx * ss_yy)
        return corr * corr
    elif rettype >= 6 and rettype <= 9:  # t-stats and std errors
        # SS_res = SS_yy - SS_xy^2 / SS_xx (OLS identity)
        ss_res = ss_yy - ss_xy * ss_xy / ss_xx
        if d <= 2 or ss_res <= 0:
            return np.nan
        mse = ss_res / (d - 2)

        if rettype == 6:  # t-stat beta
            se_beta = np.sqrt(mse / ss_xx)
            if se_beta == 0:
                return np.nan
            return beta / se_beta
        elif rettype == 7:  # t-stat alpha
            se_alpha = np.sqrt(mse * (1.0 / d + x_mean * x_mean / ss_xx))
            if se_alpha == 0:
                return np.nan
            return alpha / se_alpha
        elif rettype == 8:  # stderr beta
            return np.sqrt(mse / ss_xx)
        else:  # rettype == 9, stderr alpha
            return np.sqrt(mse * (1.0 / d + x_mean * x_mean / ss_xx))
    else:
        return np.nan


@njit(cache=True)
def rolling_regression_online_with_lag(
    y: np.ndarray, x: np.ndarray, result: np.ndarray, d: int, lag: int, rettype: int,
) -> None:
    """O(n) rolling OLS regression with lag support.

    rettype: 0=residual, 1=beta, 2=alpha, 3=predicted, 4=corr, 5=r2,
             6=tstat_beta, 7=tstat_alpha, 8=stderr_beta, 9=stderr_alpha
    lag: shift x backward by lag positions (x[i] uses x[i-lag])
    """
    if d < 1:
        raise ValueError("rolling window must be positive")
    if lag < 0:
        raise ValueError("lag must be non-negative")

    n = len(y)

    # Need at least d + lag observations (checked without risking int64 overflow)
    if d > n or lag >= n - (d - 1):
        result[:] = np.nan
        return

    min_idx = d - 1 + lag
    result[:min_idx] = np.nan

    # Running sums
    sx = 0.0
    sy = 0.0
    sxy = 0.0
    sx2 = 0.0
    sy2 = 0.0
    nan_count = 0

    # Initialize first window (indices lag to lag+d-1 for x, 0 to d-1 for y alignment)
    # But we compute at index d-1+lag, so window covers y[lag:lag+d] and x[0:d]
    for j in range(d):
        y_idx = lag + j
        x_idx = j
        if y_idx >= n or np.isnan(x[x_idx]) or np.isnan(y[y_idx]):
            nan_count += 1
        else:
            sx += x[x_idx]
            sy += y[y_idx]
            sxy += x[x_idx] * y[y_idx]
            sx2 += x[x_idx] * x[x_idx]
            sy2 += y[y_idx] * y[y_idx]

    if nan_count > 0:
        result[min_idx] = np.nan
    else:
        # curr_x and curr_y for residual/predicted
        curr_x = x[d - 1]
        curr_y = y[min_idx]
        result[min_idx] = _compute_regression_result(
            sx, sy, sxy, sx2, sy2, d, curr_x, curr_y, rettype
        )

    # Slide window
    for i in range(min_idx + 1, n):
        # Window for y: [i - d + 1, i], window for x: [i - d + 1 - lag, i - lag]
        old_y_idx = i - d
        new_y_idx = i
        old_x_idx = i - d - lag
        new_x_idx = i - lag

        old_y = y[old_y_idx] if old_y_idx >= 0 else np.nan
        new_y = y[new_y_idx]
        old_x = x[old_x_idx] if old_x_idx >= 0 else np.nan
        new_x = x[new_x_idx] if new_x_idx >= 0 else np.nan

        old_is_nan = np.isnan(old_x) or np.isnan(old_y)
        new_is_nan = np.isnan(new_x) or np.isnan(new_y)

        # Update NaN count
        if old_is_nan:
            nan_count -= 1
        if new_is_nan:
            nan_count += 1

        # Update running sums
        if not old_is_nan:
            sx -= old_x
            sy -= old_y
            sxy -= old_x * old_y
            sx2 -= old_x * old_x
            sy2 -= old_y * old_y
        if not new_is_nan:
            sx += new_x
            sy += new_y
            sxy += new_x * new_y
            sx2 += new_x * new_x
            sy2 += new_y * new_y

        if nan_count > 0:
            result[i] = np.nan
        else:
            result[i] = _compute_regression_result(
                sx, sy, sxy, sx2, sy2, d, new_x, new_y, rettype
            )


@njit(cache=True, inline="always")
def _resync_decay_sums(x: np.ndarray, start: int, d: int) -> tuple[float, float, float]:
    """Recompute weighted and unweighted sums (and max |x|) with Neumaier compensation."""
    wsum, wcorr = 0.0, 0.0
    sx, scorr = 0.0, 0.0
    max_abs = 0.0
    for j in range(d):
        val = x[start + j]
        av = abs(val)
        if av > max_abs:
            max_abs = av
        wval = (j + 1) * val
        wupd = wsum + wval
        if abs(wsum) >= abs(wval):
            wcorr += (wsum - wupd) + wval
        else:
            wcorr += (wval - wupd) + wsum
        wsum = wupd

        supd = sx + val
        if abs(sx) >= abs(val):
            scorr += (sx - supd) + val
        else:
            scorr += (val - supd) + sx
        sx = supd
    return wsum + wcorr, sx + scorr, max_abs


@njit(cache=True)
def rolling_decay_linear_online(x: np.ndarray, result: np.ndarray, d: int) -> None:
    """O(n) rolling weighted average with linear decay weights [1, 2, ..., d].

    Online update: wsum_new = wsum_old - sx_old + d * new_x
    Uses spike-triggered and periodic Neumaier resynchronization to prevent
    floating-point drift after extreme values and avoids inf poisoning.
    """
    n = len(x)
    if n < d:
        result[:] = np.nan
        return

    result[:d - 1] = np.nan
    weight_sum = d * (d + 1) / 2.0
    resync_interval = max(d * 4, 64)

    wsum = 0.0
    sx = 0.0
    nan_count = 0
    inf_count = 0
    max_abs = 0.0

    for j in range(d):
        val = x[j]
        if np.isnan(val):
            nan_count += 1
        elif np.isinf(val):
            inf_count += 1
        else:
            av = abs(val)
            if av > max_abs:
                max_abs = av
            wsum += (j + 1) * val
            sx += val

    had_nonfinite = False
    steps_since_resync = 0
    if nan_count > 0:
        result[d - 1] = np.nan
        had_nonfinite = True
    elif inf_count > 0:
        total = 0.0
        for j in range(d):
            total += (j + 1) * x[j]
        result[d - 1] = total / weight_sum
        had_nonfinite = True
    else:
        wsum, sx, max_abs = _resync_decay_sums(x, 0, d)
        result[d - 1] = wsum / weight_sum

    for i in range(d, n):
        old_x = x[i - d]
        new_x = x[i]
        old_is_nan = np.isnan(old_x)
        old_is_inf = np.isinf(old_x)
        old_is_finite = not (old_is_nan or old_is_inf)
        new_is_nan = np.isnan(new_x)
        new_is_inf = np.isinf(new_x)
        new_is_finite = not (new_is_nan or new_is_inf)

        if old_is_nan:
            nan_count -= 1
        elif old_is_inf:
            inf_count -= 1

        if new_is_nan:
            nan_count += 1
        elif new_is_inf:
            inf_count += 1

        if new_is_finite:
            av = abs(new_x)
            if av > max_abs:
                max_abs = av
            wsum = wsum - sx + d * new_x
        else:
            wsum = wsum - sx

        need_resync = False
        if old_is_finite:
            sx -= old_x
            if abs(old_x) > 0.0 and abs(sx) * 1e4 < max_abs:
                need_resync = True
        if new_is_finite:
            sx += new_x

        if nan_count > 0:
            result[i] = np.nan
            had_nonfinite = True
        elif inf_count > 0:
            total = 0.0
            start = i - d + 1
            for j in range(d):
                total += (j + 1) * x[start + j]
            result[i] = total / weight_sum
            had_nonfinite = True
        else:
            steps_since_resync += 1
            if had_nonfinite or need_resync or steps_since_resync >= resync_interval:
                wsum, sx, max_abs = _resync_decay_sums(x, i - d + 1, d)
                had_nonfinite = False
                steps_since_resync = 0
            result[i] = wsum / weight_sum


@njit(cache=True)
def rolling_decay_linear_dense(
    x: np.ndarray,
    is_null: np.ndarray,
    result: np.ndarray,
    valid: np.ndarray,
    d: int,
) -> None:
    """O(n) rolling linear decay distinguishing Polars null, IEEE NaN, and inf."""
    n = len(x)
    if n < d:
        result[:] = np.nan
        valid[:] = False
        return

    result[:d - 1] = np.nan
    valid[:d - 1] = False

    weight_sum = d * (d + 1) / 2.0
    has_nulls = len(is_null) > 0
    resync_interval = max(d * 4, 64)

    wsum = 0.0
    sx = 0.0
    null_count = 0
    nan_count = 0
    inf_count = 0
    max_abs = 0.0

    for j in range(d):
        val = x[j]
        if has_nulls and is_null[j]:
            null_count += 1
        elif np.isnan(val):
            nan_count += 1
        elif np.isinf(val):
            inf_count += 1
        else:
            av = abs(val)
            if av > max_abs:
                max_abs = av
            wsum += (j + 1) * val
            sx += val

    had_nonfinite = False
    steps_since_resync = 0
    if null_count > 0:
        valid[d - 1] = False
        result[d - 1] = np.nan
        had_nonfinite = True
    elif nan_count > 0:
        valid[d - 1] = True
        result[d - 1] = np.nan
        had_nonfinite = True
    elif inf_count > 0:
        valid[d - 1] = True
        total = 0.0
        for j in range(d):
            total += (j + 1) * x[j]
        result[d - 1] = total / weight_sum
        had_nonfinite = True
    else:
        wsum, sx, max_abs = _resync_decay_sums(x, 0, d)
        valid[d - 1] = True
        result[d - 1] = wsum / weight_sum

    for i in range(d, n):
        old_idx = i - d
        old_x = x[old_idx]
        new_x = x[i]

        old_is_null = has_nulls and is_null[old_idx]
        old_is_nan = (not old_is_null) and np.isnan(old_x)
        old_is_inf = (not old_is_null) and np.isinf(old_x)
        old_is_finite = not (old_is_null or old_is_nan or old_is_inf)

        new_is_null = has_nulls and is_null[i]
        new_is_nan = (not new_is_null) and np.isnan(new_x)
        new_is_inf = (not new_is_null) and np.isinf(new_x)
        new_is_finite = not (new_is_null or new_is_nan or new_is_inf)

        if old_is_null:
            null_count -= 1
        elif old_is_nan:
            nan_count -= 1
        elif old_is_inf:
            inf_count -= 1

        if new_is_null:
            null_count += 1
        elif new_is_nan:
            nan_count += 1
        elif new_is_inf:
            inf_count += 1

        if new_is_finite:
            av = abs(new_x)
            if av > max_abs:
                max_abs = av
            wsum = wsum - sx + d * new_x
        else:
            wsum = wsum - sx

        need_resync = False
        if old_is_finite:
            sx -= old_x
            if abs(old_x) > 0.0 and abs(sx) * 1e4 < max_abs:
                need_resync = True
        if new_is_finite:
            sx += new_x

        if null_count > 0:
            valid[i] = False
            result[i] = np.nan
            had_nonfinite = True
        elif nan_count > 0:
            valid[i] = True
            result[i] = np.nan
            had_nonfinite = True
        elif inf_count > 0:
            valid[i] = True
            total = 0.0
            start = i - d + 1
            for j in range(d):
                total += (j + 1) * x[start + j]
            result[i] = total / weight_sum
            had_nonfinite = True
        else:
            steps_since_resync += 1
            if had_nonfinite or need_resync or steps_since_resync >= resync_interval:
                wsum, sx, max_abs = _resync_decay_sums(x, i - d + 1, d)
                had_nonfinite = False
                steps_since_resync = 0
            valid[i] = True
            result[i] = wsum / weight_sum


@njit(cache=True)
def rolling_product_online(x: np.ndarray, result: np.ndarray, d: int) -> None:
    """O(n) rolling product using log transform.

    Uses product = exp(sum(log(|x|))) with sign tracking.
    Handles zeros (product=0), NaNs (propagated), and negative values.
    Partial windows allowed (min_samples=1).
    """
    n = len(x)

    log_sum = 0.0
    neg_count = 0
    zero_count = 0
    nan_count = 0
    valid_count = 0

    # Build up partial windows
    for i in range(min(d, n)):
        val = x[i]

        if np.isnan(val):
            nan_count += 1
        elif val == 0.0:
            zero_count += 1
            valid_count += 1
        else:
            if val < 0:
                neg_count += 1
            log_sum += np.log(np.abs(val))
            valid_count += 1

        if nan_count > 0:
            result[i] = np.nan
        elif zero_count > 0:
            result[i] = 0.0
        elif valid_count == 0:
            result[i] = np.nan
        else:
            sign = -1.0 if (neg_count % 2 == 1) else 1.0
            result[i] = sign * np.exp(log_sum)

    # Slide window
    for i in range(d, n):
        old_val = x[i - d]
        if np.isnan(old_val):
            nan_count -= 1
        elif old_val == 0.0:
            zero_count -= 1
            valid_count -= 1
        else:
            if old_val < 0:
                neg_count -= 1
            log_sum -= np.log(np.abs(old_val))
            valid_count -= 1

        new_val = x[i]
        if np.isnan(new_val):
            nan_count += 1
        elif new_val == 0.0:
            zero_count += 1
            valid_count += 1
        else:
            if new_val < 0:
                neg_count += 1
            log_sum += np.log(np.abs(new_val))
            valid_count += 1

        if nan_count > 0:
            result[i] = np.nan
        elif zero_count > 0:
            result[i] = 0.0
        elif valid_count == 0:
            result[i] = np.nan
        else:
            sign = -1.0 if (neg_count % 2 == 1) else 1.0
            result[i] = sign * np.exp(log_sum)


@njit(cache=True)
def norm_inv_cdf(p: float) -> float:
    """Rational approximation of the standard normal quantile.

    Returns NaN for p <= 0 or p >= 1.
    """
    if p <= 0.0 or p >= 1.0:
        return np.nan

    # Rational approximation coefficients (central region)
    a0, a1, a2, a3, a4, a5 = (
        -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
        1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
    )
    b0, b1, b2, b3, b4 = (
        -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
        6.680131188771972e01, -1.328068155288572e01,
    )
    # Tail region coefficients
    c0, c1, c2, c3, c4, c5 = (
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00,
    )
    d0, d1, d2, d3 = (
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e00, 3.754408661907416e00,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        # Lower tail
        q = np.sqrt(-2.0 * np.log(p))
        numer = ((((c0 * q + c1) * q + c2) * q + c3) * q + c4) * q + c5
        denom = (((d0 * q + d1) * q + d2) * q + d3) * q + 1.0
        return numer / denom
    elif p <= p_high:
        # Central region
        q = p - 0.5
        r = q * q
        numer = (((((a0 * r + a1) * r + a2) * r + a3) * r + a4) * r + a5) * q
        denom = ((((b0 * r + b1) * r + b2) * r + b3) * r + b4) * r + 1.0
        return numer / denom
    else:
        # Upper tail (symmetric)
        q = np.sqrt(-2.0 * np.log(1.0 - p))
        numer = ((((c0 * q + c1) * q + c2) * q + c3) * q + c4) * q + c5
        denom = (((d0 * q + d1) * q + d2) * q + d3) * q + 1.0
        return -numer / denom


RANK, GAUSSIAN_QUANTILE, UNIFORM_QUANTILE = range(3)


@njit(cache=True, inline="always")
def _rank_score(less: int, valid: int, constant: float, kind: int) -> float:
    if kind == RANK:
        return constant + (less / (valid - 1) if valid > 1 else 0.5)
    if valid == 1:
        return 0.0
    probability = (less + 0.5) / valid
    return norm_inv_cdf(probability) if kind == GAUSSIAN_QUANTILE else 2.0 * probability - 1.0


@njit(cache=True)
def rolling_arg_extreme(x: np.ndarray, result: np.ndarray, d: int, largest: bool) -> None:
    """Maintain a monotonic queue of still-eligible extrema, preferring the newest tie."""
    n = len(x)
    result[:d - 1] = np.nan
    if d > n:
        return
    queue = np.empty(n, dtype=np.intp)
    first, stop = 0, 0
    for i in range(n):
        if first < stop and queue[first] <= i - d:
            first += 1
        current = x[i]
        if np.isnan(current):
            result[i] = np.nan
            continue
        while first < stop:
            previous = x[queue[stop - 1]]
            if (largest and previous > current) or (not largest and previous < current):
                break
            stop -= 1
        queue[stop] = i
        stop += 1
        if i >= d - 1:
            result[i] = i - queue[first]


@njit(cache=True)
def rolling_last_diff(x: np.ndarray, result: np.ndarray, d: int) -> None:
    """Keep the last valid value from before the current run of equal values."""
    last, different = -1, -1
    for i in range(len(x)):
        current = x[i]
        result[i] = np.nan
        if np.isnan(current):
            continue
        if last >= 0 and x[last] != current:
            different = last
        last = i
        if different >= 0 and i - different < d:
            result[i] = x[different]


@njit(cache=True)
def rolling_rank(x: np.ndarray, result: np.ndarray, d: int, constant: float, kind: int) -> None:
    """Count strictly smaller non-missing observations in short trailing windows."""
    for i in range(len(x)):
        current = x[i]
        if np.isnan(current):
            result[i] = np.nan
            continue
        valid = 0
        less = 0
        for j in range(max(0, i - d + 1), i + 1):
            value = x[j]
            if not np.isnan(value):
                valid += 1
                less += value < current
        result[i] = _rank_score(less, valid, constant, kind)


@njit(cache=True)
def _rank_codes(x: np.ndarray) -> tuple[np.ndarray, int]:
    """Assign one-based sorted value codes, reserving zero for NaN."""
    codes = np.empty(len(x), dtype=np.intp)
    count, previous = 0, np.nan
    for i in np.argsort(x):
        value = x[i]
        if np.isnan(value):
            codes[i] = 0
        else:
            if value != previous:
                count += 1
                previous = value
            codes[i] = count
    return codes, count


@njit(cache=True, inline="always")
def _update_rank_counts(tree: np.ndarray, pos: int, change: int) -> None:
    while pos < len(tree):
        tree[pos] += change
        pos += pos & -pos


@njit(cache=True)
def _rolling_rank_indexed(x: np.ndarray, result: np.ndarray, d: int, constant: float, kind: int) -> None:
    """Use a Fenwick tree to count strictly smaller values in O(log n) per session."""
    codes, distinct = _rank_codes(x)
    tree = np.zeros(distinct + 1, dtype=np.intp)
    valid = 0
    for i in range(len(codes)):
        if i >= d and codes[i - d]:
            _update_rank_counts(tree, codes[i - d], -1)
            valid -= 1
        code = codes[i]
        if code == 0:
            result[i] = np.nan
            continue
        _update_rank_counts(tree, code, 1)
        valid += 1
        less = 0
        pos = code - 1
        while pos:
            less += tree[pos]
            pos -= pos & -pos
        result[i] = _rank_score(less, valid, constant, kind)


# Keep the operation fixed at each entry point so workers reuse the on-disk compiled code.
@njit(cache=True, parallel=True, nogil=True)
def product_columns(values, d):
    return _rolling_columns(values, rolling_product_online, (d,))


@njit(cache=True, parallel=True, nogil=True)
def arg_extreme_columns(values, d, largest):
    return _rolling_columns(values, rolling_arg_extreme, (d, largest))


@njit(cache=True, parallel=True, nogil=True)
def last_diff_columns(values, d):
    return _rolling_columns(values, rolling_last_diff, (d,))


@njit(cache=True, parallel=True, nogil=True)
def decay_columns(values, d):
    return _rolling_columns(values, rolling_decay_linear_online, (d,))


@njit(cache=True, parallel=True, nogil=True)
def dense_decay_columns(
    values: np.ndarray,
    null_mask: np.ndarray,
    d: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_cols, n_rows = values.shape
    result = np.empty((n_cols, n_rows), dtype=np.float64)
    valid = np.empty((n_cols, n_rows), dtype=np.bool_)
    has_nulls = null_mask.shape[0] > 0
    empty_mask = np.empty(0, dtype=np.bool_)

    for c in prange(n_cols):
        col_null = null_mask[c] if has_nulls else empty_mask
        rolling_decay_linear_dense(values[c], col_null, result[c], valid[c], d)

    return result, valid


@njit(cache=True, parallel=True, nogil=True)
def rank_columns(values, d, constant, kind):
    return _rolling_columns(values, rolling_rank, (d, constant, kind))


@njit(cache=True, parallel=True, nogil=True)
def indexed_rank_columns(values, d, constant, kind):
    return _rolling_columns(values, _rolling_rank_indexed, (d, constant, kind))


@njit(cache=True, parallel=True, nogil=True)
def corr_columns(x, y, d):
    return _rolling_pairs(x, y, rolling_corr_online, (d,))


@njit(cache=True, parallel=True, nogil=True)
def covariance_columns(x, y, d):
    return _rolling_pairs(x, y, rolling_cov_online, (d,))


@njit(cache=True, parallel=True, nogil=True)
def regression_columns(y, x, d, lag, rettype):
    if d < 1:
        raise ValueError("rolling window must be positive")
    if lag < 0:
        raise ValueError("lag must be non-negative")
    return _rolling_pairs(y, x, rolling_regression_online_with_lag, (d, lag, rettype))


@njit(cache=True, nogil=True)
def hump_column(col_data: np.ndarray, row_limits: np.ndarray) -> np.ndarray:
    """Apply hump limiting to a single column.

    For each row, limits the change from previous output to row_limits[i].
    Handles NaN values by passing through without limiting.

    Args:
        col_data: Column values
        row_limits: Pre-computed limit for each row (hump_factor * row_abs_sum)

    Returns:
        Hump-limited column values
    """
    n = len(col_data)
    result = np.empty(n, dtype=np.float64)

    for i in range(n):
        if i == 0:
            result[i] = col_data[i]
        else:
            prev = result[i - 1]
            curr = col_data[i]
            limit = row_limits[i]

            if np.isnan(prev) or np.isnan(curr):
                result[i] = curr
            else:
                change = curr - prev
                if abs(change) > limit:
                    if change > 0:
                        result[i] = prev + limit
                    else:
                        result[i] = prev - limit
                else:
                    result[i] = curr

    return result


@njit(cache=True, parallel=True, nogil=True)
def hump_columns(values: np.ndarray, row_limits: np.ndarray) -> np.ndarray:
    """Apply hump limiting across contiguous (n_cols, n_rows) security histories."""
    n_cols, n_rows = values.shape
    result = np.empty((n_cols, n_rows), dtype=np.float64)

    for c in prange(n_cols):
        col_data = values[c]
        out = result[c]
        if n_rows == 0:
            continue
        out[0] = col_data[0]
        for i in range(1, n_rows):
            prev = out[i - 1]
            curr = col_data[i]
            limit = row_limits[i]

            if np.isnan(prev) or np.isnan(curr):
                out[i] = curr
            else:
                change = curr - prev
                if abs(change) > limit:
                    if change > 0.0:
                        out[i] = prev + limit
                    else:
                        out[i] = prev - limit
                else:
                    out[i] = curr

    return result


@njit(cache=True, parallel=True, nogil=True)
def hump_row_limits(values: np.ndarray, hump_factor: float) -> np.ndarray:
    """Compute per-row hump limits from a contiguous (n_cols, n_rows) array.

    Uses a two-stage parallel block reduction so each thread scans contiguous
    ``values[c]`` rows with unit stride instead of striding across columns.
    """
    n_cols, n_rows = values.shape
    if n_rows == 0:
        return np.empty(0, dtype=np.float64)
    if n_cols == 0:
        return np.full(n_rows, 0.0 * hump_factor, dtype=np.float64)

    n_blocks = 16
    if n_cols < n_blocks:
        n_blocks = n_cols

    block_sums = np.zeros((n_blocks, n_rows), dtype=np.float64)
    base_cols = n_cols // n_blocks
    rem_cols = n_cols % n_blocks

    for b in prange(n_blocks):
        start_c = b * base_cols + (b if b < rem_cols else rem_cols)
        end_c = start_c + base_cols + (1 if b < rem_cols else 0)
        acc = block_sums[b]
        for c in range(start_c, end_c):
            col_data = values[c]
            for i in range(n_rows):
                v = col_data[i]
                if not np.isnan(v):
                    acc[i] += abs(v)

    row_limits = np.empty(n_rows, dtype=np.float64)
    for i in prange(n_rows):
        total = 0.0
        for b in range(n_blocks):
            total += block_sums[b, i]
        row_limits[i] = total * hump_factor

    return row_limits


@njit(cache=True, nogil=True)
def _values_are_same(
    curr_val: float, prev_val: float, curr_is_null: bool, prev_is_null: bool
) -> bool:
    """Determine if two values are considered "same" for change detection.

    Rules:
    - null == null: same (Polars semantics)
    - null vs non-null: different
    - NaN vs anything: different (NaN != NaN)
    - Otherwise: compare values
    """
    # Handle null cases first
    if curr_is_null and prev_is_null:
        return True
    if curr_is_null or prev_is_null:
        return False

    # Handle NaN cases (NaN that isn't Polars null)
    if np.isnan(curr_val) or np.isnan(prev_val):
        return False

    # Both are valid numeric values
    return curr_val == prev_val


@njit(cache=True, nogil=True)
def days_since_change_with_null(x: np.ndarray, is_null: np.ndarray) -> np.ndarray:
    """Compute days since value last changed.

    Handles Polars null vs NaN distinction:
    - Polars null (is_null=True): null == null is "same value"
    - Polars NaN (is_null=False but isnan=True): NaN != NaN is "different"

    Args:
        x: Input array of values (NaN for both null and NaN)
        is_null: Boolean mask where True means Polars null (not NaN)

    Returns:
        Array of integers representing days since last change
    """
    n = len(x)
    result = np.zeros(n, dtype=np.int64)

    last_change_idx = 0
    for i in range(1, n):
        same = _values_are_same(x[i], x[i - 1], is_null[i], is_null[i - 1])
        if same:
            result[i] = i - last_change_idx
        else:
            last_change_idx = i

    return result


@njit(cache=True, parallel=True, nogil=True)
def days_since_change_columns(values: np.ndarray, is_null: np.ndarray) -> np.ndarray:
    """Compute days since value last changed across contiguous (n_cols, n_rows) histories."""
    n_cols, n_rows = values.shape
    result = np.zeros((n_cols, n_rows), dtype=np.int64)

    for c in prange(n_cols):
        col_vals = values[c]
        col_null = is_null[c]
        out = result[c]
        last_change_idx = 0
        for i in range(1, n_rows):
            if _values_are_same(col_vals[i], col_vals[i - 1], col_null[i], col_null[i - 1]):
                out[i] = i - last_change_idx
            else:
                last_change_idx = i

    return result


@njit(cache=True, nogil=True)
def trade_when_column(
    trade_arr: np.ndarray,
    alpha_arr: np.ndarray,
    exit_arr: np.ndarray,
) -> np.ndarray:
    """Apply trade_when logic to a single column.

    Args:
        trade_arr: Trade entry signals (>0 = enter)
        alpha_arr: Alpha values to use on entry
        exit_arr: Exit signals (>0 = exit)

    Returns:
        Conditional alpha values with carry-forward
    """
    n = len(trade_arr)
    result = np.full(n, np.nan, dtype=np.float64)
    prev = np.nan

    for i in range(n):
        if exit_arr[i] > 0:
            prev = np.nan
            result[i] = np.nan
        elif trade_arr[i] > 0:
            prev = alpha_arr[i]
            result[i] = prev
        else:
            result[i] = prev

    return result


@njit(cache=True, parallel=True, nogil=True)
def trade_when_columns(
    trade: np.ndarray,
    alpha: np.ndarray,
    exit_arr: np.ndarray,
) -> np.ndarray:
    """Apply trade_when logic across contiguous (n_cols, n_rows) arrays."""
    n_cols, n_rows = trade.shape
    result = np.empty((n_cols, n_rows), dtype=np.float64)

    for c in prange(n_cols):
        t_col = trade[c]
        a_col = alpha[c]
        e_col = exit_arr[c]
        out = result[c]
        prev = np.nan
        for i in range(n_rows):
            if e_col[i] > 0.0:
                prev = np.nan
                out[i] = np.nan
            elif t_col[i] > 0.0:
                prev = a_col[i]
                out[i] = prev
            else:
                out[i] = prev

    return result


@njit(cache=True, parallel=True, nogil=True)
def trade_when_scalar_exit_columns(
    trade: np.ndarray,
    alpha: np.ndarray,
    exit_val: float,
) -> np.ndarray:
    """Apply trade_when logic with a scalar exit across contiguous (n_cols, n_rows) arrays."""
    n_cols, n_rows = trade.shape
    result = np.empty((n_cols, n_rows), dtype=np.float64)
    always_exit = exit_val > 0.0

    for c in prange(n_cols):
        out = result[c]
        if always_exit:
            for i in range(n_rows):
                out[i] = np.nan
        else:
            t_col = trade[c]
            a_col = alpha[c]
            prev = np.nan
            for i in range(n_rows):
                if t_col[i] > 0.0:
                    prev = a_col[i]
                out[i] = prev

    return result


@njit(cache=True, parallel=True, nogil=True)
def densify_rows(values: np.ndarray) -> np.ndarray:
    """Remap unique non-NaN values in each row to consecutive 0..k-1 float64 codes."""
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)

    for r in prange(n_rows):
        row = values[r]
        out = result[r]
        order = np.argsort(row)
        code = -1.0
        has_prev = False
        prev = 0.0
        for k in range(n_cols):
            idx = order[k]
            val = row[idx]
            if np.isnan(val):
                out[idx] = np.nan
            else:
                if not has_prev or val != prev:
                    code += 1.0
                    prev = val
                    has_prev = True
                out[idx] = code

    return result


# =============================================================================
# Group operator kernels (row-wise across symbols)
# =============================================================================


@njit(cache=True)
def _factorize_float64_bits_serial(bits: np.ndarray) -> np.ndarray:
    """Serial open-addressing hash-table factorization of 1D uint64 float64 bit patterns."""
    n = bits.shape[0]
    out = np.empty(n, dtype=np.int32)
    if n == 0:
        return out

    cap = 64
    mask = np.uint64(cap - 1)
    threshold = cap >> 1
    empty = np.uint64(0x7FF8000000000000)  # Canonical quiet NaN: never a finite float
    exp_mask = np.uint64(0x7FF0000000000000)
    neg_zero = np.uint64(0x8000000000000000)
    zero = np.uint64(0)
    mix = np.uint64(0xFF51AFD7ED558CCD)
    shift33 = np.uint64(33)
    one = np.uint64(1)

    keys = np.full(cap, empty, dtype=np.uint64)
    vals = np.empty(cap, dtype=np.int32)
    next_code = np.int32(0)

    for i in range(n):
        b = bits[i]
        if (b & exp_mask) == exp_mask:
            out[i] = -1
            continue
        if b == neg_zero:
            b = zero

        h = b ^ (b >> shift33)
        h = h * mix
        h = h ^ (h >> shift33)
        slot = h & mask

        while True:
            k = keys[slot]
            if k == b:
                out[i] = vals[slot]
                break
            if k == empty:
                code = next_code
                keys[slot] = b
                vals[slot] = code
                out[i] = code
                next_code = np.int32(code + 1)
                if next_code >= threshold:
                    new_cap = cap << 1
                    new_mask = np.uint64(new_cap - 1)
                    new_keys = np.full(new_cap, empty, dtype=np.uint64)
                    new_vals = np.empty(new_cap, dtype=np.int32)
                    for j in range(cap):
                        old_k = keys[j]
                        if old_k != empty:
                            nh = old_k ^ (old_k >> shift33)
                            nh = nh * mix
                            nh = nh ^ (nh >> shift33)
                            nslot = nh & new_mask
                            while new_keys[nslot] != empty:
                                nslot = (nslot + one) & new_mask
                            new_keys[nslot] = old_k
                            new_vals[nslot] = vals[j]
                    keys = new_keys
                    vals = new_vals
                    cap = new_cap
                    mask = new_mask
                    threshold = cap >> 1
                break
            slot = (slot + one) & mask

    return out


@njit(cache=True, parallel=True)
def _factorize_float64_bits_parallel(bits: np.ndarray, n_chunks: int) -> np.ndarray:
    """Two-pass parallel chunked hash-table factorization of 1D uint64 float64 bit patterns.

    Produces bit-for-bit identical codes to `_factorize_float64_bits_serial`, falling back to
    the serial helper if any chunk exceeds the per-chunk unique key buffer.
    """
    n = bits.shape[0]
    chunk_size = (n + n_chunks - 1) // n_chunks
    max_chunk_unique = 4096

    empty = np.uint64(0x7FF8000000000000)  # Canonical quiet NaN: never a finite float
    exp_mask = np.uint64(0x7FF0000000000000)
    neg_zero = np.uint64(0x8000000000000000)
    zero = np.uint64(0)
    mix = np.uint64(0xFF51AFD7ED558CCD)
    shift33 = np.uint64(33)
    one = np.uint64(1)

    out = np.empty(n, dtype=np.int32)
    chunk_keys = np.empty((n_chunks, max_chunk_unique), dtype=np.uint64)
    chunk_counts = np.zeros(n_chunks, dtype=np.int32)
    overflow = np.zeros(n_chunks, dtype=np.uint8)

    # Pass 1: Build thread-local hash tables and emit chunk-local codes in first-seen order.
    for c in prange(n_chunks):
        start = c * chunk_size
        if start >= n:
            continue
        end = start + chunk_size
        if end > n:
            end = n

        cap = 64
        mask = np.uint64(cap - 1)
        threshold = cap >> 1
        keys = np.full(cap, empty, dtype=np.uint64)
        vals = np.empty(cap, dtype=np.int32)
        local_next = np.int32(0)
        chunk_overflow = False

        for i in range(start, end):
            b = bits[i]
            if (b & exp_mask) == exp_mask:
                out[i] = -1
                continue
            if b == neg_zero:
                b = zero

            h = b ^ (b >> shift33)
            h = h * mix
            h = h ^ (h >> shift33)
            slot = h & mask

            while True:
                k = keys[slot]
                if k == b:
                    out[i] = vals[slot]
                    break
                if k == empty:
                    if local_next >= max_chunk_unique:
                        overflow[c] = 1
                        chunk_overflow = True
                        break
                    code = local_next
                    keys[slot] = b
                    vals[slot] = code
                    chunk_keys[c, code] = b
                    out[i] = code
                    local_next = np.int32(code + 1)
                    if local_next >= threshold:
                        new_cap = cap << 1
                        new_mask = np.uint64(new_cap - 1)
                        new_keys = np.full(new_cap, empty, dtype=np.uint64)
                        new_vals = np.empty(new_cap, dtype=np.int32)
                        for j in range(cap):
                            old_k = keys[j]
                            if old_k != empty:
                                nh = old_k ^ (old_k >> shift33)
                                nh = nh * mix
                                nh = nh ^ (nh >> shift33)
                                nslot = nh & new_mask
                                while new_keys[nslot] != empty:
                                    nslot = (nslot + one) & new_mask
                                new_keys[nslot] = old_k
                                new_vals[nslot] = vals[j]
                        keys = new_keys
                        vals = new_vals
                        cap = new_cap
                        mask = new_mask
                        threshold = cap >> 1
                    break
                slot = (slot + one) & mask

            if chunk_overflow:
                break

        if not chunk_overflow:
            chunk_counts[c] = local_next

    for c in range(n_chunks):
        if overflow[c] != 0:
            return _factorize_float64_bits_serial(bits)

    max_local = np.int32(0)
    for c in range(n_chunks):
        if chunk_counts[c] > max_local:
            max_local = chunk_counts[c]
    if max_local == 0:
        return out

    # Serial merge: unify chunk key lists in chunk order and first-seen order.
    remap = np.empty((n_chunks, max_local), dtype=np.int32)
    needs_remap = np.zeros(n_chunks, dtype=np.uint8)

    g_cap = 64
    c0_count = chunk_counts[0]
    while (g_cap >> 1) <= c0_count:
        g_cap <<= 1
    g_mask = np.uint64(g_cap - 1)
    g_threshold = g_cap >> 1
    g_keys = np.full(g_cap, empty, dtype=np.uint64)
    g_vals = np.empty(g_cap, dtype=np.int32)
    g_next = np.int32(0)

    for k_idx in range(c0_count):
        b = chunk_keys[0, k_idx]
        h = b ^ (b >> shift33)
        h = h * mix
        h = h ^ (h >> shift33)
        slot = h & g_mask
        while g_keys[slot] != empty:
            slot = (slot + one) & g_mask
        g_keys[slot] = b
        g_vals[slot] = np.int32(k_idx)
    g_next = c0_count

    for c in range(1, n_chunks):
        cnt = chunk_counts[c]
        diff = np.uint8(0)
        for k_idx in range(cnt):
            b = chunk_keys[c, k_idx]
            h = b ^ (b >> shift33)
            h = h * mix
            h = h ^ (h >> shift33)
            slot = h & g_mask
            while True:
                k = g_keys[slot]
                if k == b:
                    gcode = g_vals[slot]
                    break
                if k == empty:
                    gcode = g_next
                    g_keys[slot] = b
                    g_vals[slot] = gcode
                    g_next = np.int32(gcode + 1)
                    if g_next >= g_threshold:
                        new_cap = g_cap << 1
                        new_mask = np.uint64(new_cap - 1)
                        new_keys = np.full(new_cap, empty, dtype=np.uint64)
                        new_vals = np.empty(new_cap, dtype=np.int32)
                        for j in range(g_cap):
                            old_k = g_keys[j]
                            if old_k != empty:
                                nh = old_k ^ (old_k >> shift33)
                                nh = nh * mix
                                nh = nh ^ (nh >> shift33)
                                nslot = nh & new_mask
                                while new_keys[nslot] != empty:
                                    nslot = (nslot + one) & new_mask
                                new_keys[nslot] = old_k
                                new_vals[nslot] = g_vals[j]
                        g_keys = new_keys
                        g_vals = new_vals
                        g_cap = new_cap
                        g_mask = new_mask
                        g_threshold = g_cap >> 1
                    break
                slot = (slot + one) & g_mask
            remap[c, k_idx] = gcode
            if gcode != k_idx:
                diff = np.uint8(1)
        needs_remap[c] = diff

    # Pass 2: Remap chunk-local codes to global codes in place (skip chunk 0).
    for c in prange(1, n_chunks):
        if needs_remap[c] == 0 or chunk_counts[c] == 0:
            continue
        start = c * chunk_size
        if start >= n:
            continue
        end = start + chunk_size
        if end > n:
            end = n
        for i in range(start, end):
            code = out[i]
            if code >= 0:
                out[i] = remap[c, code]

    return out


@njit(cache=True, nogil=True)
def _factorize_small_int_serial(bits: np.ndarray, vals: np.ndarray) -> tuple[np.ndarray, bool]:
    """Direct-mapped O(n) factorization for exact non-negative integers in [0, 4095].

    Returns (codes, ok). If any finite value is outside [0, 4095] or non-integer,
    returns (empty, False) so the caller falls back to the 64-bit hash table.
    """
    n = bits.shape[0]
    out = np.empty(n, dtype=np.int32)
    exp_mask = np.uint64(0x7FF0000000000000)
    lut = np.full(4096, -1, dtype=np.int32)
    next_code = np.int32(0)

    for i in range(n):
        b = bits[i]
        if (b & exp_mask) == exp_mask:
            out[i] = -1
            continue
        v = vals[i]
        if v >= 0.0 and v < 4096.0:
            iv = np.int32(v)
            if np.float64(iv) == v:
                code = lut[iv]
                if code < 0:
                    code = next_code
                    lut[iv] = code
                    next_code = np.int32(code + 1)
                out[i] = code
                continue
        return np.empty(0, dtype=np.int32), False

    return out, True


@njit(cache=True, parallel=True)
def _factorize_small_int_parallel(
    bits: np.ndarray, vals: np.ndarray, n_threads: int
) -> tuple[np.ndarray, bool]:
    """Parallel two-pass direct-mapped factorization for exact integers in [0, 4095].

    Preserves bit-for-bit identical first-seen code assignment to the serial kernel.
    """
    n = bits.shape[0]
    n_chunks = n_threads * 4
    if n_chunks < 2:
        n_chunks = 2
    if n_chunks > n:
        n_chunks = n
    chunk_size = (n + n_chunks - 1) // n_chunks

    exp_mask = np.uint64(0x7FF0000000000000)
    out = np.empty(n, dtype=np.int32)
    chunk_keys = np.empty((n_chunks, 4096), dtype=np.int32)
    chunk_counts = np.zeros(n_chunks, dtype=np.int32)
    bailout = np.zeros(n_chunks, dtype=np.uint8)

    # Pass 1: Thread-local L1 direct-mapped LUT per chunk.
    for c in prange(n_chunks):
        start = c * chunk_size
        if start >= n:
            continue
        end = start + chunk_size
        if end > n:
            end = n

        lut = np.full(4096, -1, dtype=np.int32)
        local_next = np.int32(0)
        failed = False

        for i in range(start, end):
            b = bits[i]
            if (b & exp_mask) == exp_mask:
                out[i] = -1
                continue
            v = vals[i]
            if v >= 0.0 and v < 4096.0:
                iv = np.int32(v)
                if np.float64(iv) == v:
                    code = lut[iv]
                    if code < 0:
                        code = local_next
                        lut[iv] = code
                        chunk_keys[c, code] = iv
                        local_next = np.int32(code + 1)
                    out[i] = code
                    continue
            bailout[c] = 1
            failed = True
            break

        if not failed:
            chunk_counts[c] = local_next

    for c in range(n_chunks):
        if bailout[c] != 0:
            return np.empty(0, dtype=np.int32), False

    max_local = np.int32(0)
    for c in range(n_chunks):
        if chunk_counts[c] > max_local:
            max_local = chunk_counts[c]
    if max_local == 0:
        return out, True

    # Serial merge via a single 4096-entry LUT.
    g_lut = np.full(4096, -1, dtype=np.int32)
    remap = np.empty((n_chunks, max_local), dtype=np.int32)
    needs_remap = np.zeros(n_chunks, dtype=np.uint8)

    c0_count = chunk_counts[0]
    for k_idx in range(c0_count):
        g_lut[chunk_keys[0, k_idx]] = np.int32(k_idx)
    g_next = c0_count

    for c in range(1, n_chunks):
        cnt = chunk_counts[c]
        diff = np.uint8(0)
        for k_idx in range(cnt):
            iv = chunk_keys[c, k_idx]
            gcode = g_lut[iv]
            if gcode < 0:
                gcode = g_next
                g_lut[iv] = gcode
                g_next = np.int32(gcode + 1)
            remap[c, k_idx] = gcode
            if gcode != k_idx:
                diff = np.uint8(1)
        needs_remap[c] = diff

    # Pass 2: Remap chunk-local codes to global codes in place.
    for c in prange(1, n_chunks):
        if needs_remap[c] == 0 or chunk_counts[c] == 0:
            continue
        start = c * chunk_size
        if start >= n:
            continue
        end = start + chunk_size
        if end > n:
            end = n
        for i in range(start, end):
            code = out[i]
            if code >= 0:
                out[i] = remap[c, code]

    return out, True


def factorize_float64_bits(bits: np.ndarray) -> np.ndarray:
    """Map IEEE-754 float64 bit patterns (viewed as 1D uint64) to dense int32 codes 0..K-1.

    Non-finite values (NaN, +inf, -inf) map to -1, and -0.0 is normalized to +0.0.
    Uses a direct-mapped L1 lookup table for small non-negative integer IDs in [0, 4095],
    falling back to the two-pass 64-bit hash table for arbitrary float64 labels while
    preserving bit-for-bit identical first-seen code assignment.
    """
    n = bits.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int32)
    vals = bits.view(np.float64)
    n_threads = get_num_threads()
    if n < 65536 or n_threads <= 1:
        codes, ok = _factorize_small_int_serial(bits, vals)
        if ok:
            return codes
        return _factorize_float64_bits_serial(bits)
    codes, ok = _factorize_small_int_parallel(bits, vals, n_threads)
    if ok:
        return codes
    return _factorize_float64_bits_parallel(bits, n_threads)


@njit(cache=True, nogil=True)
def _stable_sort_pairs(
    vals: np.ndarray,
    cols: np.ndarray,
    tmp_v: np.ndarray,
    tmp_c: np.ndarray,
    n: int,
) -> None:
    """In-place allocation-free stable hybrid merge sort on (vals[:n], cols[:n]).

    Uses insertion sort on 32-element runs followed by bottom-up merge passes using
    caller-provided scratch arrays (tmp_v, tmp_c). Strictly preserves input order on ties.
    """
    run = 32
    for lo in range(0, n, run):
        hi = lo + run
        if hi > n:
            hi = n
        for k in range(lo + 1, hi):
            kv = vals[k]
            kc = cols[k]
            m = k - 1
            while m >= lo and vals[m] > kv:
                vals[m + 1] = vals[m]
                cols[m + 1] = cols[m]
                m -= 1
            vals[m + 1] = kv
            cols[m + 1] = kc

    if n <= run:
        return

    width = run
    src_primary = True
    while width < n:
        if src_primary:
            sv = vals
            sc = cols
            dv = tmp_v
            dc = tmp_c
        else:
            sv = tmp_v
            sc = tmp_c
            dv = vals
            dc = cols

        step = width * 2
        for lo in range(0, n, step):
            mid = lo + width
            if mid >= n:
                for p in range(lo, n):
                    dv[p] = sv[p]
                    dc[p] = sc[p]
                break
            hi = mid + width
            if hi > n:
                hi = n
            if sv[mid - 1] <= sv[mid]:
                for p in range(lo, hi):
                    dv[p] = sv[p]
                    dc[p] = sc[p]
                continue
            i = lo
            j = mid
            p = lo
            while i < mid and j < hi:
                if sv[i] <= sv[j]:
                    dv[p] = sv[i]
                    dc[p] = sc[i]
                    i += 1
                else:
                    dv[p] = sv[j]
                    dc[p] = sc[j]
                    j += 1
                p += 1
            while i < mid:
                dv[p] = sv[i]
                dc[p] = sc[i]
                i += 1
                p += 1
            while j < hi:
                dv[p] = sv[j]
                dc[p] = sc[j]
                j += 1
                p += 1

        src_primary = not src_primary
        width = step

    if not src_primary:
        for p in range(n):
            vals[p] = tmp_v[p]
            cols[p] = tmp_c[p]


@njit(cache=True, parallel=True)
def transpose_c_to_f_float64(arr: np.ndarray) -> np.ndarray:
    """Parallel cache-tiled transpose returning C-contiguous (n_cols, n_rows).

    Taking `.T` on the returned array yields a zero-copy F-contiguous
    `(n_rows, n_cols)` view suitable for columnar Polars DataFrame ingestion.
    """
    n_rows, n_cols = arr.shape
    out_t = np.empty((n_cols, n_rows), dtype=np.float64)
    tile = 32
    n_row_tiles = (n_rows + tile - 1) // tile
    n_col_tiles = (n_cols + tile - 1) // tile
    n_tiles = n_row_tiles * n_col_tiles

    for tile_idx in prange(n_tiles):
        rt = tile_idx // n_col_tiles
        ct = tile_idx % n_col_tiles
        i0 = rt * tile
        i1 = min(i0 + tile, n_rows)
        j0 = ct * tile
        j1 = min(j0 + tile, n_cols)
        for i in range(i0, i1):
            for j in range(j0, j1):
                out_t[j, i] = arr[i, j]

    return out_t


@njit(cache=True, nogil=True)
def _next_pow2(n: int) -> int:
    """Return the smallest power of 2 >= n (at least 16)."""
    p = 16
    while p < n:
        p <<= 1
    return p


@njit(cache=True, nogil=True)
def _compact_row_groups(
    groups: np.ndarray,
    row: int,
    n_cols: int,
    local_gids: np.ndarray,
    ht_keys: np.ndarray,
    ht_vals: np.ndarray,
    ht_used: np.ndarray,
    ht_mask: int,
) -> int:
    """Map non-negative group IDs in a single row to dense local IDs 0..local_k-1 (local_k <= n_cols).

    ht_keys must be all -1 on entry and is restored to all -1 on exit in O(local_k) time.
    """
    local_k = 0
    mask_i64 = np.int64(ht_mask)
    mult_i64 = np.int64(2654435761)
    for j in range(n_cols):
        gid = groups[row, j]
        if gid < 0:
            local_gids[j] = -1
            continue
        slot = np.intp((np.int64(gid) * mult_i64) & mask_i64)
        while True:
            k = ht_keys[slot]
            if k == gid:
                local_gids[j] = ht_vals[slot]
                break
            if k == -1:
                ht_keys[slot] = gid
                ht_vals[slot] = local_k
                ht_used[local_k] = slot
                local_gids[j] = local_k
                local_k += 1
                break
            slot = (slot + 1) & ht_mask
    for u in range(local_k):
        ht_keys[ht_used[u]] = -1
    return local_k


@njit(cache=True, parallel=True)
def group_neutralize_rows(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Subtract group mean from each value, row by row, returning Fortran-contiguous output."""
    n_rows, n_cols = values.shape
    out_t = np.empty((n_cols, n_rows), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out_t.T

    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)
        b_rows = end - start

        chunk_max_gid = -1
        for j in range(n_cols):
            for r in range(b_rows):
                gid = groups[start + r, j]
                if gid > chunk_max_gid:
                    chunk_max_gid = gid

        if chunk_max_gid < 0:
            for j in range(n_cols):
                for r in range(b_rows):
                    out_t[j, start + r] = np.nan
            continue

        cap = chunk_max_gid + 1
        if cap <= 512:
            group_sum = np.zeros((b_rows, cap), dtype=np.float64)
            group_count = np.zeros((b_rows, cap), dtype=np.int32)
            group_mean = np.empty((b_rows, cap), dtype=np.float64)

            for j in range(n_cols):
                for r in range(b_rows):
                    gid = groups[start + r, j]
                    val = values[start + r, j]
                    if gid >= 0 and np.isfinite(val):
                        group_sum[r, gid] += val
                        group_count[r, gid] += 1

            for r in range(b_rows):
                for g in range(cap):
                    cnt = group_count[r, g]
                    if cnt > 0:
                        group_mean[r, g] = group_sum[r, g] / cnt
                    else:
                        group_mean[r, g] = np.nan

            for j in range(n_cols):
                for r in range(b_rows):
                    gid = groups[start + r, j]
                    val = values[start + r, j]
                    if gid >= 0 and np.isfinite(val):
                        out_t[j, start + r] = val - group_mean[r, gid]
                    else:
                        out_t[j, start + r] = np.nan
            continue

        # High-cardinality fallback: stage 64-row tile into C-order and reuse O(n_cols) buffers.
        val_tile = np.empty((b_rows, n_cols), dtype=np.float64)
        grp_tile = np.empty((b_rows, n_cols), dtype=np.int32)
        out_tile = np.empty((b_rows, n_cols), dtype=np.float64)
        for j in range(n_cols):
            for r in range(b_rows):
                val_tile[r, j] = values[start + r, j]
                grp_tile[r, j] = groups[start + r, j]

        if chunk_max_gid < n_cols:
            g_sum = np.zeros(cap, dtype=np.float64)
            g_count = np.zeros(cap, dtype=np.int32)
            g_mean = np.empty(cap, dtype=np.float64)

            for r in range(b_rows):
                max_gid = -1
                for j in range(n_cols):
                    gid = grp_tile[r, j]
                    if gid > max_gid:
                        max_gid = gid
                    val = val_tile[r, j]
                    if gid >= 0 and np.isfinite(val):
                        g_sum[gid] += val
                        g_count[gid] += 1

                if max_gid < 0:
                    for j in range(n_cols):
                        out_tile[r, j] = np.nan
                    continue

                n_groups = max_gid + 1
                for g in range(n_groups):
                    if g_count[g] > 0:
                        g_mean[g] = g_sum[g] / g_count[g]
                    else:
                        g_mean[g] = np.nan

                for j in range(n_cols):
                    gid = grp_tile[r, j]
                    val = val_tile[r, j]
                    if gid >= 0 and np.isfinite(val):
                        out_tile[r, j] = val - g_mean[gid]
                    else:
                        out_tile[r, j] = np.nan

                for g in range(n_groups):
                    g_sum[g] = 0.0
                    g_count[g] = 0
        else:
            ht_size = _next_pow2(2 * n_cols)
            ht_mask = ht_size - 1
            ht_keys = np.full(ht_size, -1, dtype=np.int32)
            ht_vals = np.empty(ht_size, dtype=np.int32)
            ht_used = np.empty(n_cols, dtype=np.int32)
            local_gids = np.empty(n_cols, dtype=np.int32)
            g_sum = np.zeros(n_cols, dtype=np.float64)
            g_count = np.zeros(n_cols, dtype=np.int32)
            g_mean = np.empty(n_cols, dtype=np.float64)

            for r in range(b_rows):
                local_k = _compact_row_groups(
                    grp_tile, r, n_cols, local_gids, ht_keys, ht_vals, ht_used, ht_mask
                )
                if local_k == 0:
                    for j in range(n_cols):
                        out_tile[r, j] = np.nan
                    continue

                for j in range(n_cols):
                    gid = local_gids[j]
                    val = val_tile[r, j]
                    if gid >= 0 and np.isfinite(val):
                        g_sum[gid] += val
                        g_count[gid] += 1

                for g in range(local_k):
                    if g_count[g] > 0:
                        g_mean[g] = g_sum[g] / g_count[g]
                    else:
                        g_mean[g] = np.nan

                for j in range(n_cols):
                    gid = local_gids[j]
                    val = val_tile[r, j]
                    if gid >= 0 and np.isfinite(val):
                        out_tile[r, j] = val - g_mean[gid]
                    else:
                        out_tile[r, j] = np.nan

                for g in range(local_k):
                    g_sum[g] = 0.0
                    g_count[g] = 0

        for j in range(n_cols):
            for r in range(b_rows):
                out_t[j, start + r] = out_tile[r, j]

    return out_t.T


@njit(cache=True, parallel=True, nogil=True)
def group_zscore_rows(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Z-score within groups, row by row, using two-pass centered variance (ddof=0)."""
    n_rows, n_cols = values.shape
    out_t = np.empty((n_cols, n_rows), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out_t.T

    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)
        b_rows = end - start

        chunk_max_gid = -1
        for j in range(n_cols):
            for r in range(b_rows):
                gid = groups[start + r, j]
                if gid > chunk_max_gid:
                    chunk_max_gid = gid

        if chunk_max_gid < 0:
            for j in range(n_cols):
                for r in range(b_rows):
                    out_t[j, start + r] = np.nan
            continue

        cap = chunk_max_gid + 1
        if cap <= 512:
            group_sum = np.zeros((b_rows, cap), dtype=np.float64)
            group_sum_sq_dev = np.zeros((b_rows, cap), dtype=np.float64)
            group_count = np.zeros((b_rows, cap), dtype=np.int32)
            group_mean = np.empty((b_rows, cap), dtype=np.float64)
            group_std = np.empty((b_rows, cap), dtype=np.float64)

            for j in range(n_cols):
                for r in range(b_rows):
                    gid = groups[start + r, j]
                    val = values[start + r, j]
                    if gid >= 0 and np.isfinite(val):
                        group_sum[r, gid] += val
                        group_count[r, gid] += 1

            for r in range(b_rows):
                for g in range(cap):
                    cnt = group_count[r, g]
                    if cnt > 0:
                        group_mean[r, g] = group_sum[r, g] / cnt
                    else:
                        group_mean[r, g] = np.nan

            for j in range(n_cols):
                for r in range(b_rows):
                    gid = groups[start + r, j]
                    val = values[start + r, j]
                    if gid >= 0 and np.isfinite(val):
                        diff = val - group_mean[r, gid]
                        group_sum_sq_dev[r, gid] += diff * diff

            for r in range(b_rows):
                for g in range(cap):
                    cnt = group_count[r, g]
                    if cnt > 0:
                        group_std[r, g] = np.sqrt(group_sum_sq_dev[r, g] / cnt)
                    else:
                        group_std[r, g] = np.nan

            for j in range(n_cols):
                for r in range(b_rows):
                    gid = groups[start + r, j]
                    val = values[start + r, j]
                    if gid >= 0 and np.isfinite(val):
                        std = group_std[r, gid]
                        if std > 0.0:
                            out_t[j, start + r] = (val - group_mean[r, gid]) / std
                        else:
                            out_t[j, start + r] = np.nan
                    else:
                        out_t[j, start + r] = np.nan
            continue

        val_tile = np.empty((b_rows, n_cols), dtype=np.float64)
        grp_tile = np.empty((b_rows, n_cols), dtype=np.int32)
        out_tile = np.empty((b_rows, n_cols), dtype=np.float64)
        for j in range(n_cols):
            for r in range(b_rows):
                val_tile[r, j] = values[start + r, j]
                grp_tile[r, j] = groups[start + r, j]

        if chunk_max_gid < n_cols:
            g_sum = np.zeros(cap, dtype=np.float64)
            g_sq = np.zeros(cap, dtype=np.float64)
            g_count = np.zeros(cap, dtype=np.int32)
            g_mean = np.empty(cap, dtype=np.float64)
            g_std = np.empty(cap, dtype=np.float64)

            for r in range(b_rows):
                max_gid = -1
                for j in range(n_cols):
                    gid = grp_tile[r, j]
                    if gid > max_gid:
                        max_gid = gid
                    val = val_tile[r, j]
                    if gid >= 0 and np.isfinite(val):
                        g_sum[gid] += val
                        g_count[gid] += 1

                if max_gid < 0:
                    for j in range(n_cols):
                        out_tile[r, j] = np.nan
                    continue

                n_groups = max_gid + 1
                for g in range(n_groups):
                    if g_count[g] > 0:
                        g_mean[g] = g_sum[g] / g_count[g]
                    else:
                        g_mean[g] = np.nan

                for j in range(n_cols):
                    gid = grp_tile[r, j]
                    val = val_tile[r, j]
                    if gid >= 0 and np.isfinite(val):
                        diff = val - g_mean[gid]
                        g_sq[gid] += diff * diff

                for g in range(n_groups):
                    if g_count[g] > 0:
                        g_std[g] = np.sqrt(g_sq[g] / g_count[g])
                    else:
                        g_std[g] = np.nan

                for j in range(n_cols):
                    gid = grp_tile[r, j]
                    val = val_tile[r, j]
                    if gid >= 0 and np.isfinite(val):
                        std = g_std[gid]
                        if std > 0.0:
                            out_tile[r, j] = (val - g_mean[gid]) / std
                        else:
                            out_tile[r, j] = np.nan
                    else:
                        out_tile[r, j] = np.nan

                for g in range(n_groups):
                    g_sum[g] = 0.0
                    g_sq[g] = 0.0
                    g_count[g] = 0
        else:
            ht_size = _next_pow2(2 * n_cols)
            ht_mask = ht_size - 1
            ht_keys = np.full(ht_size, -1, dtype=np.int32)
            ht_vals = np.empty(ht_size, dtype=np.int32)
            ht_used = np.empty(n_cols, dtype=np.int32)
            local_gids = np.empty(n_cols, dtype=np.int32)
            g_sum = np.zeros(n_cols, dtype=np.float64)
            g_sq = np.zeros(n_cols, dtype=np.float64)
            g_count = np.zeros(n_cols, dtype=np.int32)
            g_mean = np.empty(n_cols, dtype=np.float64)
            g_std = np.empty(n_cols, dtype=np.float64)

            for r in range(b_rows):
                local_k = _compact_row_groups(
                    grp_tile, r, n_cols, local_gids, ht_keys, ht_vals, ht_used, ht_mask
                )
                if local_k == 0:
                    for j in range(n_cols):
                        out_tile[r, j] = np.nan
                    continue

                for j in range(n_cols):
                    gid = local_gids[j]
                    val = val_tile[r, j]
                    if gid >= 0 and np.isfinite(val):
                        g_sum[gid] += val
                        g_count[gid] += 1

                for g in range(local_k):
                    if g_count[g] > 0:
                        g_mean[g] = g_sum[g] / g_count[g]
                    else:
                        g_mean[g] = np.nan

                for j in range(n_cols):
                    gid = local_gids[j]
                    val = val_tile[r, j]
                    if gid >= 0 and np.isfinite(val):
                        diff = val - g_mean[gid]
                        g_sq[gid] += diff * diff

                for g in range(local_k):
                    if g_count[g] > 0:
                        g_std[g] = np.sqrt(g_sq[g] / g_count[g])
                    else:
                        g_std[g] = np.nan

                for j in range(n_cols):
                    gid = local_gids[j]
                    val = val_tile[r, j]
                    if gid >= 0 and np.isfinite(val):
                        std = g_std[gid]
                        if std > 0.0:
                            out_tile[r, j] = (val - g_mean[gid]) / std
                        else:
                            out_tile[r, j] = np.nan
                    else:
                        out_tile[r, j] = np.nan

                for g in range(local_k):
                    g_sum[g] = 0.0
                    g_sq[g] = 0.0
                    g_count[g] = 0

        for j in range(n_cols):
            for r in range(b_rows):
                out_t[j, start + r] = out_tile[r, j]

    return out_t.T


@njit(cache=True, parallel=True)
def group_scale_rows(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Min-max scale within groups to [0, 1], row by row, returning Fortran-contiguous output."""
    n_rows, n_cols = values.shape
    out_t = np.empty((n_cols, n_rows), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out_t.T

    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)
        b_rows = end - start

        chunk_max_gid = -1
        for j in range(n_cols):
            for r in range(b_rows):
                gid = groups[start + r, j]
                if gid > chunk_max_gid:
                    chunk_max_gid = gid

        if chunk_max_gid < 0:
            for j in range(n_cols):
                for r in range(b_rows):
                    out_t[j, start + r] = np.nan
            continue

        cap = chunk_max_gid + 1
        if cap <= 512:
            group_min = np.full((b_rows, cap), np.inf, dtype=np.float64)
            group_max = np.full((b_rows, cap), -np.inf, dtype=np.float64)

            for j in range(n_cols):
                for r in range(b_rows):
                    gid = groups[start + r, j]
                    val = values[start + r, j]
                    if gid >= 0 and np.isfinite(val):
                        if val < group_min[r, gid]:
                            group_min[r, gid] = val
                        if val > group_max[r, gid]:
                            group_max[r, gid] = val

            for j in range(n_cols):
                for r in range(b_rows):
                    gid = groups[start + r, j]
                    val = values[start + r, j]
                    if gid >= 0 and np.isfinite(val):
                        rng = group_max[r, gid] - group_min[r, gid]
                        if rng > 0.0:
                            out_t[j, start + r] = (val - group_min[r, gid]) / rng
                        else:
                            out_t[j, start + r] = np.nan
                    else:
                        out_t[j, start + r] = np.nan
            continue

        val_tile = np.empty((b_rows, n_cols), dtype=np.float64)
        grp_tile = np.empty((b_rows, n_cols), dtype=np.int32)
        out_tile = np.empty((b_rows, n_cols), dtype=np.float64)
        for j in range(n_cols):
            for r in range(b_rows):
                val_tile[r, j] = values[start + r, j]
                grp_tile[r, j] = groups[start + r, j]

        if chunk_max_gid < n_cols:
            g_min = np.full(cap, np.inf, dtype=np.float64)
            g_max = np.full(cap, -np.inf, dtype=np.float64)

            for r in range(b_rows):
                max_gid = -1
                for j in range(n_cols):
                    gid = grp_tile[r, j]
                    if gid > max_gid:
                        max_gid = gid
                    val = val_tile[r, j]
                    if gid >= 0 and np.isfinite(val):
                        if val < g_min[gid]:
                            g_min[gid] = val
                        if val > g_max[gid]:
                            g_max[gid] = val

                if max_gid < 0:
                    for j in range(n_cols):
                        out_tile[r, j] = np.nan
                    continue

                n_groups = max_gid + 1
                for j in range(n_cols):
                    gid = grp_tile[r, j]
                    val = val_tile[r, j]
                    if gid >= 0 and np.isfinite(val):
                        rng = g_max[gid] - g_min[gid]
                        if rng > 0.0:
                            out_tile[r, j] = (val - g_min[gid]) / rng
                        else:
                            out_tile[r, j] = np.nan
                    else:
                        out_tile[r, j] = np.nan

                for g in range(n_groups):
                    g_min[g] = np.inf
                    g_max[g] = -np.inf
        else:
            ht_size = _next_pow2(2 * n_cols)
            ht_mask = ht_size - 1
            ht_keys = np.full(ht_size, -1, dtype=np.int32)
            ht_vals = np.empty(ht_size, dtype=np.int32)
            ht_used = np.empty(n_cols, dtype=np.int32)
            local_gids = np.empty(n_cols, dtype=np.int32)
            g_min = np.full(n_cols, np.inf, dtype=np.float64)
            g_max = np.full(n_cols, -np.inf, dtype=np.float64)

            for r in range(b_rows):
                local_k = _compact_row_groups(
                    grp_tile, r, n_cols, local_gids, ht_keys, ht_vals, ht_used, ht_mask
                )
                if local_k == 0:
                    for j in range(n_cols):
                        out_tile[r, j] = np.nan
                    continue

                for j in range(n_cols):
                    gid = local_gids[j]
                    val = val_tile[r, j]
                    if gid >= 0 and np.isfinite(val):
                        if val < g_min[gid]:
                            g_min[gid] = val
                        if val > g_max[gid]:
                            g_max[gid] = val

                for j in range(n_cols):
                    gid = local_gids[j]
                    val = val_tile[r, j]
                    if gid >= 0 and np.isfinite(val):
                        rng = g_max[gid] - g_min[gid]
                        if rng > 0.0:
                            out_tile[r, j] = (val - g_min[gid]) / rng
                        else:
                            out_tile[r, j] = np.nan
                    else:
                        out_tile[r, j] = np.nan

                for g in range(local_k):
                    g_min[g] = np.inf
                    g_max[g] = -np.inf

        for j in range(n_cols):
            for r in range(b_rows):
                out_t[j, start + r] = out_tile[r, j]

    return out_t.T


@njit(cache=True, parallel=True)
def group_extreme_rows(values: np.ndarray, groups: np.ndarray, minimum: bool) -> np.ndarray:
    """Broadcast each group's finite minimum or maximum to its members."""
    n_rows, n_cols = values.shape
    out_t = np.empty((n_cols, n_rows), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out_t.T

    default = np.inf if minimum else -np.inf
    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)
        b_rows = end - start

        chunk_max_gid = -1
        for j in range(n_cols):
            for r in range(b_rows):
                gid = groups[start + r, j]
                if gid > chunk_max_gid:
                    chunk_max_gid = gid

        if chunk_max_gid < 0:
            for j in range(n_cols):
                for r in range(b_rows):
                    out_t[j, start + r] = np.nan
            continue

        cap = chunk_max_gid + 1
        if cap <= 512:
            extreme = np.full((b_rows, cap), default, dtype=np.float64)

            if minimum:
                for j in range(n_cols):
                    for r in range(b_rows):
                        gid = groups[start + r, j]
                        val = values[start + r, j]
                        if gid >= 0 and np.isfinite(val) and val < extreme[r, gid]:
                            extreme[r, gid] = val
            else:
                for j in range(n_cols):
                    for r in range(b_rows):
                        gid = groups[start + r, j]
                        val = values[start + r, j]
                        if gid >= 0 and np.isfinite(val) and val > extreme[r, gid]:
                            extreme[r, gid] = val

            for j in range(n_cols):
                for r in range(b_rows):
                    gid = groups[start + r, j]
                    if gid >= 0 and extreme[r, gid] != default:
                        out_t[j, start + r] = extreme[r, gid]
                    else:
                        out_t[j, start + r] = np.nan
            continue

        val_tile = np.empty((b_rows, n_cols), dtype=np.float64)
        grp_tile = np.empty((b_rows, n_cols), dtype=np.int32)
        out_tile = np.empty((b_rows, n_cols), dtype=np.float64)
        for j in range(n_cols):
            for r in range(b_rows):
                val_tile[r, j] = values[start + r, j]
                grp_tile[r, j] = groups[start + r, j]

        if chunk_max_gid < n_cols:
            ext = np.full(cap, default, dtype=np.float64)

            for r in range(b_rows):
                max_gid = -1
                for j in range(n_cols):
                    group = grp_tile[r, j]
                    value = val_tile[r, j]
                    if group > max_gid:
                        max_gid = group
                    if group >= 0 and np.isfinite(value) and (value < ext[group] if minimum else value > ext[group]):
                        ext[group] = value

                if max_gid < 0:
                    for j in range(n_cols):
                        out_tile[r, j] = np.nan
                    continue

                n_groups = max_gid + 1
                for j in range(n_cols):
                    group = grp_tile[r, j]
                    if group >= 0 and ext[group] != default:
                        out_tile[r, j] = ext[group]
                    else:
                        out_tile[r, j] = np.nan

                for g in range(n_groups):
                    ext[g] = default
        else:
            ht_size = _next_pow2(2 * n_cols)
            ht_mask = ht_size - 1
            ht_keys = np.full(ht_size, -1, dtype=np.int32)
            ht_vals = np.empty(ht_size, dtype=np.int32)
            ht_used = np.empty(n_cols, dtype=np.int32)
            local_gids = np.empty(n_cols, dtype=np.int32)
            ext = np.full(n_cols, default, dtype=np.float64)

            for r in range(b_rows):
                local_k = _compact_row_groups(
                    grp_tile, r, n_cols, local_gids, ht_keys, ht_vals, ht_used, ht_mask
                )
                if local_k == 0:
                    for j in range(n_cols):
                        out_tile[r, j] = np.nan
                    continue

                for j in range(n_cols):
                    group = local_gids[j]
                    value = val_tile[r, j]
                    if group >= 0 and np.isfinite(value) and (value < ext[group] if minimum else value > ext[group]):
                        ext[group] = value

                for j in range(n_cols):
                    group = local_gids[j]
                    if group >= 0 and ext[group] != default:
                        out_tile[r, j] = ext[group]
                    else:
                        out_tile[r, j] = np.nan

                for g in range(local_k):
                    ext[g] = default

        for j in range(n_cols):
            for r in range(b_rows):
                out_t[j, start + r] = out_tile[r, j]

    return out_t.T


@njit(cache=True, parallel=True)
def group_rank_rows(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Rank within groups normalized to [0, 1], row by row, returning Fortran-contiguous output.

    Uses 64-row tiled blocks, chunk-reused scratch arrays, and an in-place stable merge sort
    that preserves left-to-right column order on ties with zero per-row/per-group allocations.
    """
    n_rows, n_cols = values.shape
    out_t = np.empty((n_cols, n_rows), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out_t.T

    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)
        b_rows = end - start

        val_tile = np.empty((b_rows, n_cols), dtype=np.float64)
        grp_tile = np.empty((b_rows, n_cols), dtype=np.int32)
        chunk_max_gid = -1
        for j in range(n_cols):
            for r in range(b_rows):
                val_tile[r, j] = values[start + r, j]
                gid = groups[start + r, j]
                grp_tile[r, j] = gid
                if gid > chunk_max_gid:
                    chunk_max_gid = gid

        if chunk_max_gid < 0:
            for j in range(n_cols):
                for r in range(b_rows):
                    out_t[j, start + r] = np.nan
            continue

        out_tile = np.empty((b_rows, n_cols), dtype=np.float64)
        group_vals = np.empty(n_cols, dtype=np.float64)
        group_cols = np.empty(n_cols, dtype=np.int32)
        tmp_vals = np.empty(n_cols, dtype=np.float64)
        tmp_cols = np.empty(n_cols, dtype=np.int32)

        if chunk_max_gid < n_cols or chunk_max_gid < 512:
            cap = chunk_max_gid + 1
            group_count = np.zeros(cap, dtype=np.int32)
            group_start = np.empty(cap, dtype=np.int32)
            group_pos = np.empty(cap, dtype=np.int32)
            active_gids = np.empty(n_cols, dtype=np.int32)

            for r in range(b_rows):
                n_active = 0
                for j in range(n_cols):
                    gid = grp_tile[r, j]
                    val = val_tile[r, j]
                    if gid >= 0 and np.isfinite(val):
                        cnt = group_count[gid]
                        if cnt == 0:
                            active_gids[n_active] = gid
                            n_active += 1
                        group_count[gid] = cnt + 1
                    else:
                        out_tile[r, j] = np.nan

                if n_active == 0:
                    continue

                offset = 0
                for a in range(n_active):
                    g = active_gids[a]
                    group_start[g] = offset
                    group_pos[g] = offset
                    offset += group_count[g]

                for j in range(n_cols):
                    gid = grp_tile[r, j]
                    val = val_tile[r, j]
                    if gid >= 0 and np.isfinite(val):
                        pos = group_pos[gid]
                        group_vals[pos] = val
                        group_cols[pos] = j
                        group_pos[gid] = pos + 1

                for a in range(n_active):
                    g = active_gids[a]
                    s = group_start[g]
                    cnt = group_count[g]
                    group_count[g] = 0
                    if cnt == 1:
                        out_tile[r, group_cols[s]] = 0.5
                        continue

                    _stable_sort_pairs(
                        group_vals[s : s + cnt],
                        group_cols[s : s + cnt],
                        tmp_vals,
                        tmp_cols,
                        cnt,
                    )
                    denom = cnt - 1
                    for k in range(cnt):
                        out_tile[r, group_cols[s + k]] = k / denom
        else:
            ht_size = _next_pow2(2 * n_cols)
            ht_mask = ht_size - 1
            ht_keys = np.full(ht_size, -1, dtype=np.int32)
            ht_vals = np.empty(ht_size, dtype=np.int32)
            ht_used = np.empty(n_cols, dtype=np.int32)
            local_gids = np.empty(n_cols, dtype=np.int32)
            group_count = np.zeros(n_cols, dtype=np.int32)
            group_start = np.empty(n_cols, dtype=np.int32)
            group_pos = np.empty(n_cols, dtype=np.int32)

            for r in range(b_rows):
                local_k = _compact_row_groups(
                    grp_tile, r, n_cols, local_gids, ht_keys, ht_vals, ht_used, ht_mask
                )
                if local_k == 0:
                    for j in range(n_cols):
                        out_tile[r, j] = np.nan
                    continue

                total_valid = 0
                for j in range(n_cols):
                    gid = local_gids[j]
                    val = val_tile[r, j]
                    if gid >= 0 and np.isfinite(val):
                        group_count[gid] += 1
                        total_valid += 1
                    else:
                        out_tile[r, j] = np.nan

                if total_valid == 0:
                    continue

                offset = 0
                for g in range(local_k):
                    group_start[g] = offset
                    group_pos[g] = offset
                    offset += group_count[g]

                for j in range(n_cols):
                    gid = local_gids[j]
                    val = val_tile[r, j]
                    if gid >= 0 and np.isfinite(val):
                        pos = group_pos[gid]
                        group_vals[pos] = val
                        group_cols[pos] = j
                        group_pos[gid] = pos + 1

                for g in range(local_k):
                    cnt = group_count[g]
                    if cnt == 0:
                        continue
                    group_count[g] = 0
                    s = group_start[g]
                    if cnt == 1:
                        out_tile[r, group_cols[s]] = 0.5
                        continue

                    _stable_sort_pairs(
                        group_vals[s : s + cnt],
                        group_cols[s : s + cnt],
                        tmp_vals,
                        tmp_cols,
                        cnt,
                    )
                    denom = cnt - 1
                    for k in range(cnt):
                        out_tile[r, group_cols[s + k]] = k / denom

        for j in range(n_cols):
            for r in range(b_rows):
                out_t[j, start + r] = out_tile[r, j]

    return out_t.T


@njit(cache=True, parallel=True)
def group_mean_rows(
    values: np.ndarray,
    weights: np.ndarray,
    groups: np.ndarray,
) -> np.ndarray:
    """Weighted mean within groups, broadcast to all members, returning Fortran-contiguous output."""
    n_rows, n_cols = values.shape
    out_t = np.empty((n_cols, n_rows), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out_t.T

    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)
        b_rows = end - start

        chunk_max_gid = -1
        for j in range(n_cols):
            for r in range(b_rows):
                gid = groups[start + r, j]
                if gid > chunk_max_gid:
                    chunk_max_gid = gid

        if chunk_max_gid < 0:
            for j in range(n_cols):
                for r in range(b_rows):
                    out_t[j, start + r] = np.nan
            continue

        cap = chunk_max_gid + 1
        if cap <= 512:
            weighted_sum = np.zeros((b_rows, cap), dtype=np.float64)
            weight_sum = np.zeros((b_rows, cap), dtype=np.float64)
            group_mean = np.empty((b_rows, cap), dtype=np.float64)

            for j in range(n_cols):
                for r in range(b_rows):
                    gid = groups[start + r, j]
                    val = values[start + r, j]
                    w = weights[start + r, j]
                    if gid >= 0 and np.isfinite(val) and np.isfinite(w):
                        weighted_sum[r, gid] += val * w
                        weight_sum[r, gid] += w

            for r in range(b_rows):
                for g in range(cap):
                    ws = weight_sum[r, g]
                    if ws > 0.0:
                        group_mean[r, g] = weighted_sum[r, g] / ws
                    else:
                        group_mean[r, g] = np.nan

            for j in range(n_cols):
                for r in range(b_rows):
                    gid = groups[start + r, j]
                    if gid >= 0:
                        out_t[j, start + r] = group_mean[r, gid]
                    else:
                        out_t[j, start + r] = np.nan
            continue

        val_tile = np.empty((b_rows, n_cols), dtype=np.float64)
        w_tile = np.empty((b_rows, n_cols), dtype=np.float64)
        grp_tile = np.empty((b_rows, n_cols), dtype=np.int32)
        out_tile = np.empty((b_rows, n_cols), dtype=np.float64)
        for j in range(n_cols):
            for r in range(b_rows):
                val_tile[r, j] = values[start + r, j]
                w_tile[r, j] = weights[start + r, j]
                grp_tile[r, j] = groups[start + r, j]

        if chunk_max_gid < n_cols:
            g_wsum = np.zeros(cap, dtype=np.float64)
            g_wt = np.zeros(cap, dtype=np.float64)
            g_mean = np.empty(cap, dtype=np.float64)

            for r in range(b_rows):
                max_gid = -1
                for j in range(n_cols):
                    gid = grp_tile[r, j]
                    if gid > max_gid:
                        max_gid = gid
                    val = val_tile[r, j]
                    w = w_tile[r, j]
                    if gid >= 0 and np.isfinite(val) and np.isfinite(w):
                        g_wsum[gid] += val * w
                        g_wt[gid] += w

                if max_gid < 0:
                    for j in range(n_cols):
                        out_tile[r, j] = np.nan
                    continue

                n_groups = max_gid + 1
                for g in range(n_groups):
                    if g_wt[g] > 0.0:
                        g_mean[g] = g_wsum[g] / g_wt[g]
                    else:
                        g_mean[g] = np.nan

                for j in range(n_cols):
                    gid = grp_tile[r, j]
                    if gid >= 0:
                        out_tile[r, j] = g_mean[gid]
                    else:
                        out_tile[r, j] = np.nan

                for g in range(n_groups):
                    g_wsum[g] = 0.0
                    g_wt[g] = 0.0
        else:
            ht_size = _next_pow2(2 * n_cols)
            ht_mask = ht_size - 1
            ht_keys = np.full(ht_size, -1, dtype=np.int32)
            ht_vals = np.empty(ht_size, dtype=np.int32)
            ht_used = np.empty(n_cols, dtype=np.int32)
            local_gids = np.empty(n_cols, dtype=np.int32)
            g_wsum = np.zeros(n_cols, dtype=np.float64)
            g_wt = np.zeros(n_cols, dtype=np.float64)
            g_mean = np.empty(n_cols, dtype=np.float64)

            for r in range(b_rows):
                local_k = _compact_row_groups(
                    grp_tile, r, n_cols, local_gids, ht_keys, ht_vals, ht_used, ht_mask
                )
                if local_k == 0:
                    for j in range(n_cols):
                        out_tile[r, j] = np.nan
                    continue

                for j in range(n_cols):
                    gid = local_gids[j]
                    val = val_tile[r, j]
                    w = w_tile[r, j]
                    if gid >= 0 and np.isfinite(val) and np.isfinite(w):
                        g_wsum[gid] += val * w
                        g_wt[gid] += w

                for g in range(local_k):
                    if g_wt[g] > 0.0:
                        g_mean[g] = g_wsum[g] / g_wt[g]
                    else:
                        g_mean[g] = np.nan

                for j in range(n_cols):
                    gid = local_gids[j]
                    if gid >= 0:
                        out_tile[r, j] = g_mean[gid]
                    else:
                        out_tile[r, j] = np.nan

                for g in range(local_k):
                    g_wsum[g] = 0.0
                    g_wt[g] = 0.0

        for j in range(n_cols):
            for r in range(b_rows):
                out_t[j, start + r] = out_tile[r, j]

    return out_t.T


@njit(cache=True, parallel=True)
def group_backfill_kernel(
    values: np.ndarray,
    groups: np.ndarray,
    d: int,
    std: float,
) -> np.ndarray:
    """Fill missing values using each group's time-ordered history, returning Fortran-contiguous output."""
    if d < 1:
        raise ValueError("rolling window must be positive")
    n_rows, n_cols = values.shape
    out_t = np.empty((n_cols, n_rows), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out_t.T

    # Column-parallel copy with inline non-finite -> NaN normalization + max_gid scan.
    col_max_gid = np.full(n_cols, -1, dtype=np.int32)
    for j in prange(n_cols):
        mg = -1
        for i in range(n_rows):
            val = values[i, j]
            out_t[j, i] = val if np.isfinite(val) else np.nan
            gid = groups[i, j]
            if gid > mg:
                mg = gid
        col_max_gid[j] = mg

    max_gid = -1
    for j in range(n_cols):
        if col_max_gid[j] > max_gid:
            max_gid = col_max_gid[j]
    if max_gid < 0:
        return out_t.T
    n_groups = max_gid + 1

    max_groups = n_cols if n_cols > 4096 else 4096
    if n_groups > max_groups:
        raise ValueError("group_backfill group cardinality exceeds maximum allowed limit")
    if np.int64(n_rows + 1) * np.int64(n_groups) > np.int64(4194304):  # 64 MiB / 16 bytes
        raise ValueError("group_backfill prefix table exceeds maximum memory budget")

    # Stage 64-row blocks in C-order so prefix sums and (row, col)-ordered history
    # read Fortran-order columns contiguously while preserving exact summation order.
    cum_sum = np.zeros((n_rows + 1, n_groups), dtype=np.float64)
    cum_count = np.zeros((n_rows + 1, n_groups), dtype=np.intp)
    block_rows = 64
    val_tile = np.empty((block_rows, n_cols), dtype=np.float64)
    grp_tile = np.empty((block_rows, n_cols), dtype=np.int32)

    for start in range(0, n_rows, block_rows):
        end = min(start + block_rows, n_rows)
        b_rows = end - start
        for j in range(n_cols):
            for r in range(b_rows):
                val_tile[r, j] = out_t[j, start + r]
                grp_tile[r, j] = groups[start + r, j]
        for r in range(b_rows):
            i = start + r
            for j in range(n_cols):
                gid = grp_tile[r, j]
                val = val_tile[r, j]
                if gid >= 0 and not np.isnan(val):
                    cum_sum[i + 1, gid] += val
                    cum_count[i + 1, gid] += 1
            for gid in range(n_groups):
                cum_sum[i + 1, gid] = cum_sum[i, gid] + cum_sum[i + 1, gid]
                cum_count[i + 1, gid] += cum_count[i, gid]

    offsets = np.empty(n_groups + 1, dtype=np.intp)
    offsets[0] = 0
    for gid in range(n_groups):
        offsets[gid + 1] = offsets[gid] + cum_count[n_rows, gid]
    history = np.empty(offsets[-1], dtype=np.float64)
    next_value = offsets[:-1].copy()

    for start in range(0, n_rows, block_rows):
        end = min(start + block_rows, n_rows)
        b_rows = end - start
        for j in range(n_cols):
            for r in range(b_rows):
                val_tile[r, j] = out_t[j, start + r]
                grp_tile[r, j] = groups[start + r, j]
        for r in range(b_rows):
            for j in range(n_cols):
                gid = grp_tile[r, j]
                val = val_tile[r, j]
                if gid >= 0 and not np.isnan(val):
                    history[next_value[gid]] = val
                    next_value[gid] += 1

    # Process 64-row chunks in parallel with chunk-reused scratch arrays and contiguous writes.
    n_chunks = (n_rows + block_rows - 1) // block_rows
    for chunk in prange(n_chunks):
        start = chunk * block_rows
        end = min(start + block_rows, n_rows)
        b_rows = end - start

        groups_with_nan = np.zeros((b_rows, n_groups), dtype=np.uint8)
        row_has_nan = np.zeros(b_rows, dtype=np.uint8)
        for j in range(n_cols):
            for r in range(b_rows):
                if np.isnan(out_t[j, start + r]):
                    gid = groups[start + r, j]
                    if gid >= 0:
                        groups_with_nan[r, gid] = 1
                        row_has_nan[r] = 1

        winsorized_mean = np.full((b_rows, n_groups), np.nan, dtype=np.float64)
        for r in range(b_rows):
            if row_has_nan[r] == 0:
                continue
            i = start + r
            start_row = 0 if d > i + 1 else i - d + 1

            for gid in range(n_groups):
                if groups_with_nan[r, gid] == 0:
                    continue

                win_sum = cum_sum[i + 1, gid] - cum_sum[start_row, gid]
                win_count = cum_count[i + 1, gid] - cum_count[start_row, gid]
                if win_count == 0:
                    continue

                mean = win_sum / win_count
                if win_count == 1:
                    winsorized_mean[r, gid] = mean
                    continue

                first = offsets[gid] + cum_count[start_row, gid]
                last = offsets[gid] + cum_count[i + 1, gid]
                sum_sq_dev = 0.0
                for position in range(first, last):
                    diff = history[position] - mean
                    sum_sq_dev += diff * diff
                variance = sum_sq_dev / win_count
                if variance <= 0.0:
                    winsorized_mean[r, gid] = mean
                    continue

                std_val = np.sqrt(variance)
                lower = mean - std * std_val
                upper = mean + std * std_val

                clipped_sum = 0.0
                for position in range(first, last):
                    value = history[position]
                    if value < lower:
                        clipped_sum += lower
                    elif value > upper:
                        clipped_sum += upper
                    else:
                        clipped_sum += value

                winsorized_mean[r, gid] = clipped_sum / win_count

        for j in range(n_cols):
            for r in range(b_rows):
                if np.isnan(out_t[j, start + r]):
                    gid = groups[start + r, j]
                    if gid >= 0:
                        out_t[j, start + r] = winsorized_mean[r, gid]

    return out_t.T


# ============================================================================
# Cross-sectional kernels
# ============================================================================


@njit(cache=True, parallel=True, nogil=True)
def rank_rows(values: np.ndarray) -> np.ndarray:
    """Row-wise exact cross-sectional rank in [0.0, 1.0] with average ties, returning F-contiguous output."""
    n_rows, n_cols = values.shape
    out_t = np.empty((n_cols, n_rows), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out_t.T

    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)
        b_rows = end - start

        val_tile = np.empty((b_rows, n_cols), dtype=np.float64)
        out_tile = np.empty((b_rows, n_cols), dtype=np.float64)
        for j in range(n_cols):
            for r in range(b_rows):
                val_tile[r, j] = values[start + r, j]

        valid_vals = np.empty(n_cols, dtype=np.float64)
        valid_cols = np.empty(n_cols, dtype=np.int32)
        tmp_vals = np.empty(n_cols, dtype=np.float64)
        tmp_cols = np.empty(n_cols, dtype=np.int32)

        for r in range(b_rows):
            valid_count = 0
            for j in range(n_cols):
                val = val_tile[r, j]
                if np.isfinite(val):
                    valid_vals[valid_count] = val
                    valid_cols[valid_count] = j
                    valid_count += 1
                else:
                    out_tile[r, j] = np.nan

            if valid_count == 0:
                continue
            if valid_count == 1:
                out_tile[r, valid_cols[0]] = 0.0
                continue

            _stable_sort_pairs(valid_vals, valid_cols, tmp_vals, tmp_cols, valid_count)

            denom = valid_count - 1
            s = 0
            while s < valid_count:
                e = s + 1
                v = valid_vals[s]
                while e < valid_count and valid_vals[e] == v:
                    e += 1
                avg_rank = (s + e - 1) / 2.0 / denom
                for k in range(s, e):
                    out_tile[r, valid_cols[k]] = avg_rank
                s = e

        for j in range(n_cols):
            for r in range(b_rows):
                out_t[j, start + r] = out_tile[r, j]

    return out_t.T


@njit(cache=True, parallel=True, nogil=True)
def quantile_transform_2d(
    values: np.ndarray,
    driver: int,
    sigma: float,
) -> np.ndarray:
    """Quantile transformation for 2D array (rows × cols), returning Fortran-contiguous output.

    Args:
        values: 2D array of values
        driver: 0=gaussian, 1=uniform, 2=cauchy
        sigma: Scale parameter

    Returns:
        Transformed values (Fortran-contiguous)
    """
    n_rows, n_cols = values.shape
    out_t = np.empty((n_cols, n_rows), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out_t.T

    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)
        b_rows = end - start

        val_tile = np.empty((b_rows, n_cols), dtype=np.float64)
        out_tile = np.empty((b_rows, n_cols), dtype=np.float64)
        for j in range(n_cols):
            for r in range(b_rows):
                val_tile[r, j] = values[start + r, j]

        valid_vals = np.empty(n_cols, dtype=np.float64)
        valid_cols = np.empty(n_cols, dtype=np.int32)
        tmp_vals = np.empty(n_cols, dtype=np.float64)
        tmp_cols = np.empty(n_cols, dtype=np.int32)

        for r in range(b_rows):
            valid_count = 0
            for j in range(n_cols):
                val = val_tile[r, j]
                if np.isfinite(val):
                    valid_vals[valid_count] = val
                    valid_cols[valid_count] = j
                    valid_count += 1
                else:
                    out_tile[r, j] = np.nan

            if valid_count == 0:
                continue
            if valid_count == 1:
                out_tile[r, valid_cols[0]] = 0.0
                continue

            _stable_sort_pairs(valid_vals, valid_cols, tmp_vals, tmp_cols, valid_count)

            n = float(valid_count)
            inv_n = 1.0 / n
            span = 1.0 - 2.0 * inv_n
            denom = n - 1.0
            for k in range(valid_count):
                r_val = k / denom
                shifted = inv_n + r_val * span

                if driver == 0:  # gaussian
                    transformed = norm_inv_cdf(shifted) * sigma
                elif driver == 1:  # uniform
                    transformed = (shifted - 0.5) * 2.0 * sigma
                else:  # cauchy
                    transformed = np.tan(np.pi * (shifted - 0.5)) * sigma

                out_tile[r, valid_cols[k]] = transformed

        for j in range(n_cols):
            for r in range(b_rows):
                out_t[j, start + r] = out_tile[r, j]

    return out_t.T


@njit(cache=True, parallel=True, nogil=True)
def zscore_rows(values: np.ndarray) -> np.ndarray:
    """Row-wise z-score using two-pass centered variance (ddof=0), returning F-contiguous output."""
    n_rows, n_cols = values.shape
    out_t = np.empty((n_cols, n_rows), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out_t.T

    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)
        b_rows = end - start

        row_sum = np.zeros(b_rows, dtype=np.float64)
        row_count = np.zeros(b_rows, dtype=np.int32)
        for j in range(n_cols):
            for r in range(b_rows):
                val = values[start + r, j]
                if np.isfinite(val):
                    row_sum[r] += val
                    row_count[r] += 1

        row_mean = np.empty(b_rows, dtype=np.float64)
        for r in range(b_rows):
            cnt = row_count[r]
            row_mean[r] = row_sum[r] / cnt if cnt > 0 else np.nan

        row_sq = np.zeros(b_rows, dtype=np.float64)
        for j in range(n_cols):
            for r in range(b_rows):
                val = values[start + r, j]
                if np.isfinite(val):
                    diff = val - row_mean[r]
                    row_sq[r] += diff * diff

        row_std = np.empty(b_rows, dtype=np.float64)
        for r in range(b_rows):
            cnt = row_count[r]
            row_std[r] = np.sqrt(row_sq[r] / cnt) if cnt > 0 else 0.0

        for j in range(n_cols):
            for r in range(b_rows):
                val = values[start + r, j]
                std = row_std[r]
                if std > 0.0 and np.isfinite(val):
                    out_t[j, start + r] = (val - row_mean[r]) / std
                else:
                    out_t[j, start + r] = np.nan

    return out_t.T


@njit(cache=True, parallel=True, nogil=True)
def scale_symmetric_rows(values: np.ndarray, scale_factor: float) -> np.ndarray:
    """Row-wise symmetric scaling so sum(abs(x)) equals scale_factor, returning F-contiguous output."""
    n_rows, n_cols = values.shape
    out_t = np.empty((n_cols, n_rows), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out_t.T

    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)
        b_rows = end - start

        abs_sum = np.zeros(b_rows, dtype=np.float64)
        for j in range(n_cols):
            for r in range(b_rows):
                val = values[start + r, j]
                if np.isfinite(val):
                    abs_sum[r] += abs(val)

        for j in range(n_cols):
            for r in range(b_rows):
                val = values[start + r, j]
                s = abs_sum[r]
                if s > 0.0 and np.isfinite(val):
                    out_t[j, start + r] = val * scale_factor / s
                else:
                    out_t[j, start + r] = np.nan

    return out_t.T


@njit(cache=True, parallel=True, nogil=True)
def scale_asymmetric_rows(
    values: np.ndarray,
    longscale: float,
    shortscale: float,
) -> np.ndarray:
    """Row-wise asymmetric scaling of positive and negative entries, returning F-contiguous output."""
    n_rows, n_cols = values.shape
    out_t = np.empty((n_cols, n_rows), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out_t.T

    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)
        b_rows = end - start

        long_sum = np.zeros(b_rows, dtype=np.float64)
        short_sum = np.zeros(b_rows, dtype=np.float64)
        for j in range(n_cols):
            for r in range(b_rows):
                val = values[start + r, j]
                if np.isfinite(val):
                    if val > 0.0:
                        long_sum[r] += val
                    elif val < 0.0:
                        short_sum[r] -= val

        long_factor = np.empty(b_rows, dtype=np.float64)
        short_factor = np.empty(b_rows, dtype=np.float64)
        for r in range(b_rows):
            long_factor[r] = longscale / long_sum[r] if long_sum[r] > 0.0 else 0.0
            short_factor[r] = shortscale / short_sum[r] if short_sum[r] > 0.0 else 0.0

        for j in range(n_cols):
            for r in range(b_rows):
                val = values[start + r, j]
                if not np.isfinite(val):
                    out_t[j, start + r] = np.nan
                elif val > 0.0:
                    out_t[j, start + r] = val * long_factor[r]
                elif val < 0.0:
                    out_t[j, start + r] = val * short_factor[r]
                else:
                    out_t[j, start + r] = 0.0

    return out_t.T


@njit(cache=True, parallel=True, nogil=True)
def normalize_rows(
    values: np.ndarray,
    use_std: bool,
    limit: float,
) -> np.ndarray:
    """Row-wise mean subtraction with optional two-pass std division and clipping, F-contiguous output."""
    n_rows, n_cols = values.shape
    out_t = np.empty((n_cols, n_rows), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out_t.T

    apply_limit = limit > 0.0
    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)
        b_rows = end - start

        row_sum = np.zeros(b_rows, dtype=np.float64)
        row_count = np.zeros(b_rows, dtype=np.int32)
        for j in range(n_cols):
            for r in range(b_rows):
                val = values[start + r, j]
                if np.isfinite(val):
                    row_sum[r] += val
                    row_count[r] += 1

        row_mean = np.empty(b_rows, dtype=np.float64)
        for r in range(b_rows):
            cnt = row_count[r]
            row_mean[r] = row_sum[r] / cnt if cnt > 0 else np.nan

        if use_std:
            row_sq = np.zeros(b_rows, dtype=np.float64)
            for j in range(n_cols):
                for r in range(b_rows):
                    val = values[start + r, j]
                    if np.isfinite(val):
                        diff = val - row_mean[r]
                        row_sq[r] += diff * diff

            row_std = np.empty(b_rows, dtype=np.float64)
            for r in range(b_rows):
                cnt = row_count[r]
                row_std[r] = np.sqrt(row_sq[r] / cnt) if cnt > 0 else 0.0

            if apply_limit:
                for j in range(n_cols):
                    for r in range(b_rows):
                        val = values[start + r, j]
                        std = row_std[r]
                        if std > 0.0 and np.isfinite(val):
                            v = (val - row_mean[r]) / std
                            if v < -limit:
                                v = -limit
                            elif v > limit:
                                v = limit
                            out_t[j, start + r] = v
                        else:
                            out_t[j, start + r] = np.nan
            else:
                for j in range(n_cols):
                    for r in range(b_rows):
                        val = values[start + r, j]
                        std = row_std[r]
                        if std > 0.0 and np.isfinite(val):
                            out_t[j, start + r] = (val - row_mean[r]) / std
                        else:
                            out_t[j, start + r] = np.nan
        else:
            if apply_limit:
                for j in range(n_cols):
                    for r in range(b_rows):
                        val = values[start + r, j]
                        if np.isfinite(val):
                            v = val - row_mean[r]
                            if v < -limit:
                                v = -limit
                            elif v > limit:
                                v = limit
                            out_t[j, start + r] = v
                        else:
                            out_t[j, start + r] = np.nan
            else:
                for j in range(n_cols):
                    for r in range(b_rows):
                        val = values[start + r, j]
                        if np.isfinite(val):
                            out_t[j, start + r] = val - row_mean[r]
                        else:
                            out_t[j, start + r] = np.nan

    return out_t.T


@njit(cache=True, parallel=True, nogil=True)
def winsorize_rows(values: np.ndarray, std_mult: float) -> np.ndarray:
    """Row-wise winsorization to [mean - std_mult * sd, mean + std_mult * sd], F-contiguous output."""
    n_rows, n_cols = values.shape
    out_t = np.empty((n_cols, n_rows), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out_t.T

    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)
        b_rows = end - start

        row_sum = np.zeros(b_rows, dtype=np.float64)
        row_count = np.zeros(b_rows, dtype=np.int32)
        for j in range(n_cols):
            for r in range(b_rows):
                val = values[start + r, j]
                if np.isfinite(val):
                    row_sum[r] += val
                    row_count[r] += 1

        row_mean = np.empty(b_rows, dtype=np.float64)
        for r in range(b_rows):
            cnt = row_count[r]
            row_mean[r] = row_sum[r] / cnt if cnt > 0 else np.nan

        row_sq = np.zeros(b_rows, dtype=np.float64)
        for j in range(n_cols):
            for r in range(b_rows):
                val = values[start + r, j]
                if np.isfinite(val):
                    diff = val - row_mean[r]
                    row_sq[r] += diff * diff

        row_lower = np.empty(b_rows, dtype=np.float64)
        row_upper = np.empty(b_rows, dtype=np.float64)
        for r in range(b_rows):
            cnt = row_count[r]
            if cnt > 0:
                sd = np.sqrt(row_sq[r] / cnt)
                row_lower[r] = row_mean[r] - std_mult * sd
                row_upper[r] = row_mean[r] + std_mult * sd
            else:
                row_lower[r] = np.nan
                row_upper[r] = np.nan

        for j in range(n_cols):
            for r in range(b_rows):
                val = values[start + r, j]
                if not np.isfinite(val):
                    out_t[j, start + r] = np.nan
                else:
                    lo = row_lower[r]
                    hi = row_upper[r]
                    if val < lo:
                        val = lo
                    if val > hi:
                        val = hi
                    out_t[j, start + r] = val

    return out_t.T


@njit(cache=True, parallel=True, nogil=True)
def scale_down_rows(values: np.ndarray, constant: float) -> np.ndarray:
    """Row-wise min-max scaling to [0, 1] followed by subtracting constant, F-contiguous output."""
    n_rows, n_cols = values.shape
    out_t = np.empty((n_cols, n_rows), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out_t.T

    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)
        b_rows = end - start

        row_low = np.full(b_rows, np.inf, dtype=np.float64)
        row_high = np.full(b_rows, -np.inf, dtype=np.float64)
        for j in range(n_cols):
            for r in range(b_rows):
                val = values[start + r, j]
                if np.isfinite(val):
                    if val < row_low[r]:
                        row_low[r] = val
                    if val > row_high[r]:
                        row_high[r] = val

        row_spread = np.empty(b_rows, dtype=np.float64)
        for r in range(b_rows):
            row_spread[r] = row_high[r] - row_low[r]

        for j in range(n_cols):
            for r in range(b_rows):
                val = values[start + r, j]
                sp = row_spread[r]
                if sp > 0.0 and np.isfinite(val):
                    out_t[j, start + r] = (val - row_low[r]) / sp - constant
                else:
                    out_t[j, start + r] = np.nan

    return out_t.T


@njit(cache=True, parallel=True, nogil=True)
def vector_neut_rows(values: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Remove row-wise projection of values onto direction over jointly finite entries, F-contiguous."""
    n_rows, n_cols = values.shape
    out_t = np.empty((n_cols, n_rows), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out_t.T

    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)
        b_rows = end - start

        denom = np.zeros(b_rows, dtype=np.float64)
        dot = np.zeros(b_rows, dtype=np.float64)
        for j in range(n_cols):
            for r in range(b_rows):
                v = values[start + r, j]
                d = direction[start + r, j]
                if np.isfinite(v) and np.isfinite(d):
                    denom[r] += d * d
                    dot[r] += v * d

        proj = np.empty(b_rows, dtype=np.float64)
        for r in range(b_rows):
            proj[r] = dot[r] / denom[r] if denom[r] > 0.0 else 0.0

        for j in range(n_cols):
            for r in range(b_rows):
                v = values[start + r, j]
                d = direction[start + r, j]
                if np.isfinite(v) and np.isfinite(d):
                    out_t[j, start + r] = v - proj[r] * d
                else:
                    out_t[j, start + r] = np.nan

    return out_t.T


@njit(cache=True, parallel=True, nogil=True)
def bucket_rows(
    values: np.ndarray,
    start: float,
    end: float,
    step: float,
) -> np.ndarray:
    """Assign finite values to discrete bucket lower bounds clipped to [start, end - step], F-contiguous."""
    n_rows, n_cols = values.shape
    out_t = np.empty((n_cols, n_rows), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out_t.T

    upper = end - step
    for j in prange(n_cols):
        for i in range(n_rows):
            val = values[i, j]
            if not np.isfinite(val):
                out_t[j, i] = np.nan
            else:
                b = np.floor((val - start) / step) * step + start
                if b < start:
                    b = start
                if b > upper:
                    b = upper
                out_t[j, i] = b

    return out_t.T


# ============================================================================
# Elementwise binary / unary / ternary kernels
# ============================================================================

OP_LT = 0
OP_LE = 1
OP_GT = 2
OP_GE = 3
OP_EQ = 4
OP_NE = 5


@register_jitable(inline="always")
def _pow_ieee(x: float, y: float) -> float:
    """IEEE 754 pow(x, y) with exact fast paths for common exponents."""
    if y == 2.0:
        return x * x
    if y == 1.0:
        return x
    if y == 0.0:
        return 1.0
    if y == -1.0:
        return 1.0 / x
    if y == 0.5 and x > 0.0:
        return np.sqrt(x)
    if x < 0.0 and not np.isinf(x) and np.trunc(y) != y:
        return np.nan
    return x ** y


@njit(parallel=True, cache=True)
def elementwise_logical_binary_bool(
    a: np.ndarray,
    b: np.ndarray,
    is_and: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parallel binary logical AND/OR returning bit-packed Boolean + validity masks.

    Missing (NaN/null) in either operand yields null (no Kleene short-circuiting).
    Input arrays have shape (n_cols, n_rows) C-contiguous float64.
    """
    n_cols, n_rows = a.shape
    n_bytes = (n_rows + 7) >> 3
    full_bytes = n_rows >> 3
    bits = np.empty((n_cols, n_bytes), dtype=np.uint8)
    valid = np.empty((n_cols, n_bytes), dtype=np.uint8)
    null_counts = np.empty(n_cols, dtype=np.int64)

    for j in prange(n_cols):
        aj = a[j]
        bj = b[j]
        nc = 0
        if is_and:
            for byte_idx in range(full_bytes):
                i = byte_idx << 3
                x0, y0 = aj[i], bj[i]
                x1, y1 = aj[i + 1], bj[i + 1]
                x2, y2 = aj[i + 2], bj[i + 2]
                x3, y3 = aj[i + 3], bj[i + 3]
                x4, y4 = aj[i + 4], bj[i + 4]
                x5, y5 = aj[i + 5], bj[i + 5]
                x6, y6 = aj[i + 6], bj[i + 6]
                x7, y7 = aj[i + 7], bj[i + 7]
                v0 = (x0 == x0) & (y0 == y0)
                v1 = (x1 == x1) & (y1 == y1)
                v2 = (x2 == x2) & (y2 == y2)
                v3 = (x3 == x3) & (y3 == y3)
                v4 = (x4 == x4) & (y4 == y4)
                v5 = (x5 == x5) & (y5 == y5)
                v6 = (x6 == x6) & (y6 == y6)
                v7 = (x7 == x7) & (y7 == y7)
                valid[j, byte_idx] = (
                    v0 | (v1 << 1) | (v2 << 2) | (v3 << 3)
                    | (v4 << 4) | (v5 << 5) | (v6 << 6) | (v7 << 7)
                )
                b0 = (x0 != 0.0) & (y0 != 0.0)
                b1 = (x1 != 0.0) & (y1 != 0.0)
                b2 = (x2 != 0.0) & (y2 != 0.0)
                b3 = (x3 != 0.0) & (y3 != 0.0)
                b4 = (x4 != 0.0) & (y4 != 0.0)
                b5 = (x5 != 0.0) & (y5 != 0.0)
                b6 = (x6 != 0.0) & (y6 != 0.0)
                b7 = (x7 != 0.0) & (y7 != 0.0)
                bits[j, byte_idx] = (
                    b0 | (b1 << 1) | (b2 << 2) | (b3 << 3)
                    | (b4 << 4) | (b5 << 5) | (b6 << 6) | (b7 << 7)
                )
                nc += 8 - (v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7)
            if full_bytes < n_bytes:
                vmask = np.uint8(0)
                bmask = np.uint8(0)
                base = full_bytes << 3
                for k in range(n_rows - base):
                    x = aj[base + k]
                    y = bj[base + k]
                    if x == x and y == y:
                        vmask |= np.uint8(1 << k)
                        if x != 0.0 and y != 0.0:
                            bmask |= np.uint8(1 << k)
                    else:
                        nc += 1
                valid[j, full_bytes] = vmask
                bits[j, full_bytes] = bmask
        else:
            for byte_idx in range(full_bytes):
                i = byte_idx << 3
                x0, y0 = aj[i], bj[i]
                x1, y1 = aj[i + 1], bj[i + 1]
                x2, y2 = aj[i + 2], bj[i + 2]
                x3, y3 = aj[i + 3], bj[i + 3]
                x4, y4 = aj[i + 4], bj[i + 4]
                x5, y5 = aj[i + 5], bj[i + 5]
                x6, y6 = aj[i + 6], bj[i + 6]
                x7, y7 = aj[i + 7], bj[i + 7]
                v0 = (x0 == x0) & (y0 == y0)
                v1 = (x1 == x1) & (y1 == y1)
                v2 = (x2 == x2) & (y2 == y2)
                v3 = (x3 == x3) & (y3 == y3)
                v4 = (x4 == x4) & (y4 == y4)
                v5 = (x5 == x5) & (y5 == y5)
                v6 = (x6 == x6) & (y6 == y6)
                v7 = (x7 == x7) & (y7 == y7)
                valid[j, byte_idx] = (
                    v0 | (v1 << 1) | (v2 << 2) | (v3 << 3)
                    | (v4 << 4) | (v5 << 5) | (v6 << 6) | (v7 << 7)
                )
                b0 = (x0 != 0.0) | (y0 != 0.0)
                b1 = (x1 != 0.0) | (y1 != 0.0)
                b2 = (x2 != 0.0) | (y2 != 0.0)
                b3 = (x3 != 0.0) | (y3 != 0.0)
                b4 = (x4 != 0.0) | (y4 != 0.0)
                b5 = (x5 != 0.0) | (y5 != 0.0)
                b6 = (x6 != 0.0) | (y6 != 0.0)
                b7 = (x7 != 0.0) | (y7 != 0.0)
                bits[j, byte_idx] = (
                    b0 | (b1 << 1) | (b2 << 2) | (b3 << 3)
                    | (b4 << 4) | (b5 << 5) | (b6 << 6) | (b7 << 7)
                )
                nc += 8 - (v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7)
            if full_bytes < n_bytes:
                vmask = np.uint8(0)
                bmask = np.uint8(0)
                base = full_bytes << 3
                for k in range(n_rows - base):
                    x = aj[base + k]
                    y = bj[base + k]
                    if x == x and y == y:
                        vmask |= np.uint8(1 << k)
                        if x != 0.0 or y != 0.0:
                            bmask |= np.uint8(1 << k)
                    else:
                        nc += 1
                valid[j, full_bytes] = vmask
                bits[j, full_bytes] = bmask
        null_counts[j] = nc

    return bits, valid, null_counts


@njit(parallel=True, cache=True)
def elementwise_logical_binary_f64(
    a: np.ndarray,
    b: np.ndarray,
    out: np.ndarray,
    is_and: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel binary logical AND/OR writing Float64 (1.0/0.0) into ``out`` + validity mask."""
    n_cols, n_rows = a.shape
    n_bytes = (n_rows + 7) >> 3
    full_bytes = n_rows >> 3
    valid = np.empty((n_cols, n_bytes), dtype=np.uint8)
    null_counts = np.empty(n_cols, dtype=np.int64)

    for j in prange(n_cols):
        aj = a[j]
        bj = b[j]
        oj = out[j]
        nc = 0
        if is_and:
            for byte_idx in range(full_bytes):
                i = byte_idx << 3
                vmask = np.uint8(0)
                for k in range(8):
                    x = aj[i + k]
                    y = bj[i + k]
                    if x == x and y == y:
                        vmask |= np.uint8(1 << k)
                        oj[i + k] = 1.0 if (x != 0.0 and y != 0.0) else 0.0
                    else:
                        nc += 1
                        oj[i + k] = 0.0
                valid[j, byte_idx] = vmask
            if full_bytes < n_bytes:
                vmask = np.uint8(0)
                base = full_bytes << 3
                for k in range(n_rows - base):
                    x = aj[base + k]
                    y = bj[base + k]
                    if x == x and y == y:
                        vmask |= np.uint8(1 << k)
                        oj[base + k] = 1.0 if (x != 0.0 and y != 0.0) else 0.0
                    else:
                        nc += 1
                        oj[base + k] = 0.0
                valid[j, full_bytes] = vmask
        else:
            for byte_idx in range(full_bytes):
                i = byte_idx << 3
                vmask = np.uint8(0)
                for k in range(8):
                    x = aj[i + k]
                    y = bj[i + k]
                    if x == x and y == y:
                        vmask |= np.uint8(1 << k)
                        oj[i + k] = 1.0 if (x != 0.0 or y != 0.0) else 0.0
                    else:
                        nc += 1
                        oj[i + k] = 0.0
                valid[j, byte_idx] = vmask
            if full_bytes < n_bytes:
                vmask = np.uint8(0)
                base = full_bytes << 3
                for k in range(n_rows - base):
                    x = aj[base + k]
                    y = bj[base + k]
                    if x == x and y == y:
                        vmask |= np.uint8(1 << k)
                        oj[base + k] = 1.0 if (x != 0.0 or y != 0.0) else 0.0
                    else:
                        nc += 1
                        oj[base + k] = 0.0
                valid[j, full_bytes] = vmask
        null_counts[j] = nc

    return valid, null_counts


@njit(parallel=True, cache=True)
def elementwise_logical_not_bool(
    a: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parallel unary logical NOT returning bit-packed Boolean + validity masks."""
    n_cols, n_rows = a.shape
    n_bytes = (n_rows + 7) >> 3
    full_bytes = n_rows >> 3
    bits = np.empty((n_cols, n_bytes), dtype=np.uint8)
    valid = np.empty((n_cols, n_bytes), dtype=np.uint8)
    null_counts = np.empty(n_cols, dtype=np.int64)

    for j in prange(n_cols):
        aj = a[j]
        nc = 0
        for byte_idx in range(full_bytes):
            i = byte_idx << 3
            x0, x1 = aj[i], aj[i + 1]
            x2, x3 = aj[i + 2], aj[i + 3]
            x4, x5 = aj[i + 4], aj[i + 5]
            x6, x7 = aj[i + 6], aj[i + 7]
            v0, v1 = (x0 == x0), (x1 == x1)
            v2, v3 = (x2 == x2), (x3 == x3)
            v4, v5 = (x4 == x4), (x5 == x5)
            v6, v7 = (x6 == x6), (x7 == x7)
            valid[j, byte_idx] = (
                v0 | (v1 << 1) | (v2 << 2) | (v3 << 3)
                | (v4 << 4) | (v5 << 5) | (v6 << 6) | (v7 << 7)
            )
            bits[j, byte_idx] = (
                (x0 == 0.0) | ((x1 == 0.0) << 1) | ((x2 == 0.0) << 2) | ((x3 == 0.0) << 3)
                | ((x4 == 0.0) << 4) | ((x5 == 0.0) << 5) | ((x6 == 0.0) << 6) | ((x7 == 0.0) << 7)
            )
            nc += 8 - (v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7)
        if full_bytes < n_bytes:
            vmask = np.uint8(0)
            bmask = np.uint8(0)
            base = full_bytes << 3
            for k in range(n_rows - base):
                x = aj[base + k]
                if x == x:
                    vmask |= np.uint8(1 << k)
                    if x == 0.0:
                        bmask |= np.uint8(1 << k)
                else:
                    nc += 1
            valid[j, full_bytes] = vmask
            bits[j, full_bytes] = bmask
        null_counts[j] = nc

    return bits, valid, null_counts


@njit(parallel=True, cache=True)
def elementwise_logical_not_f64(
    a: np.ndarray,
    out: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel unary logical NOT writing Float64 (1.0/0.0) into ``out`` + validity mask."""
    n_cols, n_rows = a.shape
    n_bytes = (n_rows + 7) >> 3
    full_bytes = n_rows >> 3
    valid = np.empty((n_cols, n_bytes), dtype=np.uint8)
    null_counts = np.empty(n_cols, dtype=np.int64)

    for j in prange(n_cols):
        aj = a[j]
        oj = out[j]
        nc = 0
        for byte_idx in range(full_bytes):
            i = byte_idx << 3
            vmask = np.uint8(0)
            for k in range(8):
                x = aj[i + k]
                if x == x:
                    vmask |= np.uint8(1 << k)
                    oj[i + k] = 1.0 if x == 0.0 else 0.0
                else:
                    nc += 1
                    oj[i + k] = 0.0
            valid[j, byte_idx] = vmask
        if full_bytes < n_bytes:
            vmask = np.uint8(0)
            base = full_bytes << 3
            for k in range(n_rows - base):
                x = aj[base + k]
                if x == x:
                    vmask |= np.uint8(1 << k)
                    oj[base + k] = 1.0 if x == 0.0 else 0.0
                else:
                    nc += 1
                    oj[base + k] = 0.0
            valid[j, full_bytes] = vmask
        null_counts[j] = nc

    return valid, null_counts


@njit(parallel=True, cache=True)
def elementwise_compare_bool(
    a: np.ndarray,
    b: np.ndarray,
    op: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parallel elementwise comparison returning bit-packed Boolean + validity masks.

    op: 0=<, 1=<=, 2=>, 3=>=, 4===, 5=!=.
    Null/NaN in either operand yields null.
    """
    n_cols, n_rows = a.shape
    n_bytes = (n_rows + 7) >> 3
    full_bytes = n_rows >> 3
    bits = np.empty((n_cols, n_bytes), dtype=np.uint8)
    valid = np.empty((n_cols, n_bytes), dtype=np.uint8)
    null_counts = np.empty(n_cols, dtype=np.int64)

    for j in prange(n_cols):
        aj = a[j]
        bj = b[j]
        nc = 0
        if op == OP_LT:
            for byte_idx in range(full_bytes):
                i = byte_idx << 3
                x0, y0 = aj[i], bj[i]
                x1, y1 = aj[i + 1], bj[i + 1]
                x2, y2 = aj[i + 2], bj[i + 2]
                x3, y3 = aj[i + 3], bj[i + 3]
                x4, y4 = aj[i + 4], bj[i + 4]
                x5, y5 = aj[i + 5], bj[i + 5]
                x6, y6 = aj[i + 6], bj[i + 6]
                x7, y7 = aj[i + 7], bj[i + 7]
                v0 = (x0 == x0) & (y0 == y0)
                v1 = (x1 == x1) & (y1 == y1)
                v2 = (x2 == x2) & (y2 == y2)
                v3 = (x3 == x3) & (y3 == y3)
                v4 = (x4 == x4) & (y4 == y4)
                v5 = (x5 == x5) & (y5 == y5)
                v6 = (x6 == x6) & (y6 == y6)
                v7 = (x7 == x7) & (y7 == y7)
                valid[j, byte_idx] = (
                    v0 | (v1 << 1) | (v2 << 2) | (v3 << 3)
                    | (v4 << 4) | (v5 << 5) | (v6 << 6) | (v7 << 7)
                )
                bits[j, byte_idx] = (
                    (x0 < y0) | ((x1 < y1) << 1) | ((x2 < y2) << 2) | ((x3 < y3) << 3)
                    | ((x4 < y4) << 4) | ((x5 < y5) << 5) | ((x6 < y6) << 6) | ((x7 < y7) << 7)
                )
                nc += 8 - (v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7)
        elif op == OP_LE:
            for byte_idx in range(full_bytes):
                i = byte_idx << 3
                x0, y0 = aj[i], bj[i]
                x1, y1 = aj[i + 1], bj[i + 1]
                x2, y2 = aj[i + 2], bj[i + 2]
                x3, y3 = aj[i + 3], bj[i + 3]
                x4, y4 = aj[i + 4], bj[i + 4]
                x5, y5 = aj[i + 5], bj[i + 5]
                x6, y6 = aj[i + 6], bj[i + 6]
                x7, y7 = aj[i + 7], bj[i + 7]
                v0 = (x0 == x0) & (y0 == y0)
                v1 = (x1 == x1) & (y1 == y1)
                v2 = (x2 == x2) & (y2 == y2)
                v3 = (x3 == x3) & (y3 == y3)
                v4 = (x4 == x4) & (y4 == y4)
                v5 = (x5 == x5) & (y5 == y5)
                v6 = (x6 == x6) & (y6 == y6)
                v7 = (x7 == x7) & (y7 == y7)
                valid[j, byte_idx] = (
                    v0 | (v1 << 1) | (v2 << 2) | (v3 << 3)
                    | (v4 << 4) | (v5 << 5) | (v6 << 6) | (v7 << 7)
                )
                bits[j, byte_idx] = (
                    (x0 <= y0) | ((x1 <= y1) << 1) | ((x2 <= y2) << 2) | ((x3 <= y3) << 3)
                    | ((x4 <= y4) << 4) | ((x5 <= y5) << 5) | ((x6 <= y6) << 6) | ((x7 <= y7) << 7)
                )
                nc += 8 - (v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7)
        elif op == OP_GT:
            for byte_idx in range(full_bytes):
                i = byte_idx << 3
                x0, y0 = aj[i], bj[i]
                x1, y1 = aj[i + 1], bj[i + 1]
                x2, y2 = aj[i + 2], bj[i + 2]
                x3, y3 = aj[i + 3], bj[i + 3]
                x4, y4 = aj[i + 4], bj[i + 4]
                x5, y5 = aj[i + 5], bj[i + 5]
                x6, y6 = aj[i + 6], bj[i + 6]
                x7, y7 = aj[i + 7], bj[i + 7]
                v0 = (x0 == x0) & (y0 == y0)
                v1 = (x1 == x1) & (y1 == y1)
                v2 = (x2 == x2) & (y2 == y2)
                v3 = (x3 == x3) & (y3 == y3)
                v4 = (x4 == x4) & (y4 == y4)
                v5 = (x5 == x5) & (y5 == y5)
                v6 = (x6 == x6) & (y6 == y6)
                v7 = (x7 == x7) & (y7 == y7)
                valid[j, byte_idx] = (
                    v0 | (v1 << 1) | (v2 << 2) | (v3 << 3)
                    | (v4 << 4) | (v5 << 5) | (v6 << 6) | (v7 << 7)
                )
                bits[j, byte_idx] = (
                    (x0 > y0) | ((x1 > y1) << 1) | ((x2 > y2) << 2) | ((x3 > y3) << 3)
                    | ((x4 > y4) << 4) | ((x5 > y5) << 5) | ((x6 > y6) << 6) | ((x7 > y7) << 7)
                )
                nc += 8 - (v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7)
        elif op == OP_GE:
            for byte_idx in range(full_bytes):
                i = byte_idx << 3
                x0, y0 = aj[i], bj[i]
                x1, y1 = aj[i + 1], bj[i + 1]
                x2, y2 = aj[i + 2], bj[i + 2]
                x3, y3 = aj[i + 3], bj[i + 3]
                x4, y4 = aj[i + 4], bj[i + 4]
                x5, y5 = aj[i + 5], bj[i + 5]
                x6, y6 = aj[i + 6], bj[i + 6]
                x7, y7 = aj[i + 7], bj[i + 7]
                v0 = (x0 == x0) & (y0 == y0)
                v1 = (x1 == x1) & (y1 == y1)
                v2 = (x2 == x2) & (y2 == y2)
                v3 = (x3 == x3) & (y3 == y3)
                v4 = (x4 == x4) & (y4 == y4)
                v5 = (x5 == x5) & (y5 == y5)
                v6 = (x6 == x6) & (y6 == y6)
                v7 = (x7 == x7) & (y7 == y7)
                valid[j, byte_idx] = (
                    v0 | (v1 << 1) | (v2 << 2) | (v3 << 3)
                    | (v4 << 4) | (v5 << 5) | (v6 << 6) | (v7 << 7)
                )
                bits[j, byte_idx] = (
                    (x0 >= y0) | ((x1 >= y1) << 1) | ((x2 >= y2) << 2) | ((x3 >= y3) << 3)
                    | ((x4 >= y4) << 4) | ((x5 >= y5) << 5) | ((x6 >= y6) << 6) | ((x7 >= y7) << 7)
                )
                nc += 8 - (v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7)
        elif op == OP_EQ:
            for byte_idx in range(full_bytes):
                i = byte_idx << 3
                x0, y0 = aj[i], bj[i]
                x1, y1 = aj[i + 1], bj[i + 1]
                x2, y2 = aj[i + 2], bj[i + 2]
                x3, y3 = aj[i + 3], bj[i + 3]
                x4, y4 = aj[i + 4], bj[i + 4]
                x5, y5 = aj[i + 5], bj[i + 5]
                x6, y6 = aj[i + 6], bj[i + 6]
                x7, y7 = aj[i + 7], bj[i + 7]
                v0 = (x0 == x0) & (y0 == y0)
                v1 = (x1 == x1) & (y1 == y1)
                v2 = (x2 == x2) & (y2 == y2)
                v3 = (x3 == x3) & (y3 == y3)
                v4 = (x4 == x4) & (y4 == y4)
                v5 = (x5 == x5) & (y5 == y5)
                v6 = (x6 == x6) & (y6 == y6)
                v7 = (x7 == x7) & (y7 == y7)
                valid[j, byte_idx] = (
                    v0 | (v1 << 1) | (v2 << 2) | (v3 << 3)
                    | (v4 << 4) | (v5 << 5) | (v6 << 6) | (v7 << 7)
                )
                bits[j, byte_idx] = (
                    (x0 == y0) | ((x1 == y1) << 1) | ((x2 == y2) << 2) | ((x3 == y3) << 3)
                    | ((x4 == y4) << 4) | ((x5 == y5) << 5) | ((x6 == y6) << 6) | ((x7 == y7) << 7)
                )
                nc += 8 - (v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7)
        else:  # OP_NE
            for byte_idx in range(full_bytes):
                i = byte_idx << 3
                x0, y0 = aj[i], bj[i]
                x1, y1 = aj[i + 1], bj[i + 1]
                x2, y2 = aj[i + 2], bj[i + 2]
                x3, y3 = aj[i + 3], bj[i + 3]
                x4, y4 = aj[i + 4], bj[i + 4]
                x5, y5 = aj[i + 5], bj[i + 5]
                x6, y6 = aj[i + 6], bj[i + 6]
                x7, y7 = aj[i + 7], bj[i + 7]
                v0 = (x0 == x0) & (y0 == y0)
                v1 = (x1 == x1) & (y1 == y1)
                v2 = (x2 == x2) & (y2 == y2)
                v3 = (x3 == x3) & (y3 == y3)
                v4 = (x4 == x4) & (y4 == y4)
                v5 = (x5 == x5) & (y5 == y5)
                v6 = (x6 == x6) & (y6 == y6)
                v7 = (x7 == x7) & (y7 == y7)
                valid[j, byte_idx] = (
                    v0 | (v1 << 1) | (v2 << 2) | (v3 << 3)
                    | (v4 << 4) | (v5 << 5) | (v6 << 6) | (v7 << 7)
                )
                bits[j, byte_idx] = (
                    (x0 != y0) | ((x1 != y1) << 1) | ((x2 != y2) << 2) | ((x3 != y3) << 3)
                    | ((x4 != y4) << 4) | ((x5 != y5) << 5) | ((x6 != y6) << 6) | ((x7 != y7) << 7)
                )
                nc += 8 - (v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7)

        if full_bytes < n_bytes:
            vmask = np.uint8(0)
            bmask = np.uint8(0)
            base = full_bytes << 3
            for k in range(n_rows - base):
                x = aj[base + k]
                y = bj[base + k]
                if x == x and y == y:
                    vmask |= np.uint8(1 << k)
                    if (
                        (op == OP_LT and x < y)
                        or (op == OP_LE and x <= y)
                        or (op == OP_GT and x > y)
                        or (op == OP_GE and x >= y)
                        or (op == OP_EQ and x == y)
                        or (op == OP_NE and x != y)
                    ):
                        bmask |= np.uint8(1 << k)
                else:
                    nc += 1
            valid[j, full_bytes] = vmask
            bits[j, full_bytes] = bmask
        null_counts[j] = nc

    return bits, valid, null_counts


@njit(parallel=True, cache=True)
def elementwise_compare_f64(
    a: np.ndarray,
    b: np.ndarray,
    out: np.ndarray,
    op: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel elementwise comparison writing Float64 (1.0/0.0) into ``out`` + validity mask."""
    n_cols, n_rows = a.shape
    n_bytes = (n_rows + 7) >> 3
    full_bytes = n_rows >> 3
    valid = np.empty((n_cols, n_bytes), dtype=np.uint8)
    null_counts = np.empty(n_cols, dtype=np.int64)

    for j in prange(n_cols):
        aj = a[j]
        bj = b[j]
        oj = out[j]
        nc = 0
        if op == OP_LT:
            for byte_idx in range(full_bytes):
                i = byte_idx << 3
                vmask = np.uint8(0)
                for k in range(8):
                    x = aj[i + k]
                    y = bj[i + k]
                    if x == x and y == y:
                        vmask |= np.uint8(1 << k)
                        oj[i + k] = 1.0 if x < y else 0.0
                    else:
                        nc += 1
                        oj[i + k] = 0.0
                valid[j, byte_idx] = vmask
        elif op == OP_LE:
            for byte_idx in range(full_bytes):
                i = byte_idx << 3
                vmask = np.uint8(0)
                for k in range(8):
                    x = aj[i + k]
                    y = bj[i + k]
                    if x == x and y == y:
                        vmask |= np.uint8(1 << k)
                        oj[i + k] = 1.0 if x <= y else 0.0
                    else:
                        nc += 1
                        oj[i + k] = 0.0
                valid[j, byte_idx] = vmask
        elif op == OP_GT:
            for byte_idx in range(full_bytes):
                i = byte_idx << 3
                vmask = np.uint8(0)
                for k in range(8):
                    x = aj[i + k]
                    y = bj[i + k]
                    if x == x and y == y:
                        vmask |= np.uint8(1 << k)
                        oj[i + k] = 1.0 if x > y else 0.0
                    else:
                        nc += 1
                        oj[i + k] = 0.0
                valid[j, byte_idx] = vmask
        elif op == OP_GE:
            for byte_idx in range(full_bytes):
                i = byte_idx << 3
                vmask = np.uint8(0)
                for k in range(8):
                    x = aj[i + k]
                    y = bj[i + k]
                    if x == x and y == y:
                        vmask |= np.uint8(1 << k)
                        oj[i + k] = 1.0 if x >= y else 0.0
                    else:
                        nc += 1
                        oj[i + k] = 0.0
                valid[j, byte_idx] = vmask
        elif op == OP_EQ:
            for byte_idx in range(full_bytes):
                i = byte_idx << 3
                vmask = np.uint8(0)
                for k in range(8):
                    x = aj[i + k]
                    y = bj[i + k]
                    if x == x and y == y:
                        vmask |= np.uint8(1 << k)
                        oj[i + k] = 1.0 if x == y else 0.0
                    else:
                        nc += 1
                        oj[i + k] = 0.0
                valid[j, byte_idx] = vmask
        else:  # OP_NE
            for byte_idx in range(full_bytes):
                i = byte_idx << 3
                vmask = np.uint8(0)
                for k in range(8):
                    x = aj[i + k]
                    y = bj[i + k]
                    if x == x and y == y:
                        vmask |= np.uint8(1 << k)
                        oj[i + k] = 1.0 if x != y else 0.0
                    else:
                        nc += 1
                        oj[i + k] = 0.0
                valid[j, byte_idx] = vmask

        if full_bytes < n_bytes:
            vmask = np.uint8(0)
            base = full_bytes << 3
            for k in range(n_rows - base):
                x = aj[base + k]
                y = bj[base + k]
                if x == x and y == y:
                    vmask |= np.uint8(1 << k)
                    res = (
                        (op == OP_LT and x < y)
                        or (op == OP_LE and x <= y)
                        or (op == OP_GT and x > y)
                        or (op == OP_GE and x >= y)
                        or (op == OP_EQ and x == y)
                        or (op == OP_NE and x != y)
                    )
                    oj[base + k] = 1.0 if res else 0.0
                else:
                    nc += 1
                    oj[base + k] = 0.0
            valid[j, full_bytes] = vmask
        null_counts[j] = nc

    return valid, null_counts


@njit(parallel=True, cache=True)
def elementwise_if_else_f64_nonull(
    cond: np.ndarray,
    then_arr: np.ndarray,
    has_then_arr: bool,
    then_scalar: float,
    else_arr: np.ndarray,
    has_else_arr: bool,
    else_scalar: float,
    out: np.ndarray,
) -> None:
    """Parallel ternary if_else for Float64 branches with no Polars nulls (IEEE NaNs preserved)."""
    n_cols, n_rows = cond.shape
    for j in prange(n_cols):
        cj = cond[j]
        oj = out[j]
        if has_then_arr and has_else_arr:
            tj = then_arr[j]
            ej = else_arr[j]
            for i in range(n_rows):
                c = cj[i]
                oj[i] = tj[i] if (c == c and c != 0.0) else ej[i]
        elif has_then_arr:
            tj = then_arr[j]
            for i in range(n_rows):
                c = cj[i]
                oj[i] = tj[i] if (c == c and c != 0.0) else else_scalar
        elif has_else_arr:
            ej = else_arr[j]
            for i in range(n_rows):
                c = cj[i]
                oj[i] = then_scalar if (c == c and c != 0.0) else ej[i]
        else:
            for i in range(n_rows):
                c = cj[i]
                oj[i] = then_scalar if (c == c and c != 0.0) else else_scalar


@njit(parallel=True, cache=True)
def elementwise_if_else_f64(
    cond: np.ndarray,
    then_arr: np.ndarray,
    then_valid: np.ndarray,
    has_then_arr: bool,
    has_then_valid: bool,
    then_scalar: float,
    then_scalar_valid: bool,
    else_arr: np.ndarray,
    else_valid: np.ndarray,
    has_else_arr: bool,
    has_else_valid: bool,
    else_scalar: float,
    else_scalar_valid: bool,
    out: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel ternary if_else for Float64 branches preserving Polars null vs IEEE NaN."""
    n_cols, n_rows = cond.shape
    n_bytes = (n_rows + 7) >> 3
    full_bytes = n_rows >> 3
    valid = np.empty((n_cols, n_bytes), dtype=np.uint8)
    null_counts = np.empty(n_cols, dtype=np.int64)

    for j in prange(n_cols):
        cj = cond[j]
        oj = out[j]
        nc = 0
        for byte_idx in range(n_bytes):
            base = byte_idx << 3
            end = base + 8 if byte_idx < full_bytes else n_rows
            vmask = np.uint8(0)
            for k in range(end - base):
                i = base + k
                c = cj[i]
                if c == c and c != 0.0:
                    if has_then_arr:
                        is_v = then_valid[j, i] if has_then_valid else True
                        val = then_arr[j, i]
                    else:
                        is_v = then_scalar_valid
                        val = then_scalar
                else:
                    if has_else_arr:
                        is_v = else_valid[j, i] if has_else_valid else True
                        val = else_arr[j, i]
                    else:
                        is_v = else_scalar_valid
                        val = else_scalar
                if is_v:
                    vmask |= np.uint8(1 << k)
                    oj[i] = val
                else:
                    nc += 1
                    oj[i] = 0.0
            valid[j, byte_idx] = vmask
        null_counts[j] = nc

    return valid, null_counts


@njit(parallel=True, cache=True)
def elementwise_if_else_bool(
    cond: np.ndarray,
    then_arr: np.ndarray,
    then_valid: np.ndarray,
    has_then_arr: bool,
    has_then_valid: bool,
    then_scalar: bool,
    then_scalar_valid: bool,
    else_arr: np.ndarray,
    else_valid: np.ndarray,
    has_else_arr: bool,
    has_else_valid: bool,
    else_scalar: bool,
    else_scalar_valid: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parallel ternary if_else for Boolean branches returning bit-packed values + validity."""
    n_cols, n_rows = cond.shape
    n_bytes = (n_rows + 7) >> 3
    full_bytes = n_rows >> 3
    bits = np.empty((n_cols, n_bytes), dtype=np.uint8)
    valid = np.empty((n_cols, n_bytes), dtype=np.uint8)
    null_counts = np.empty(n_cols, dtype=np.int64)

    for j in prange(n_cols):
        cj = cond[j]
        nc = 0
        for byte_idx in range(n_bytes):
            base = byte_idx << 3
            end = base + 8 if byte_idx < full_bytes else n_rows
            vmask = np.uint8(0)
            bmask = np.uint8(0)
            for k in range(end - base):
                i = base + k
                c = cj[i]
                if c == c and c != 0.0:
                    if has_then_arr:
                        is_v = then_valid[j, i] if has_then_valid else True
                        val = then_arr[j, i] != 0.0
                    else:
                        is_v = then_scalar_valid
                        val = then_scalar
                else:
                    if has_else_arr:
                        is_v = else_valid[j, i] if has_else_valid else True
                        val = else_arr[j, i] != 0.0
                    else:
                        is_v = else_scalar_valid
                        val = else_scalar
                if is_v:
                    vmask |= np.uint8(1 << k)
                    if val:
                        bmask |= np.uint8(1 << k)
                else:
                    nc += 1
            valid[j, byte_idx] = vmask
            bits[j, byte_idx] = bmask
        null_counts[j] = nc

    return bits, valid, null_counts


@njit(parallel=True, cache=True)
def elementwise_if_else_i64(
    cond: np.ndarray,
    then_arr: np.ndarray,
    then_valid: np.ndarray,
    has_then_arr: bool,
    has_then_valid: bool,
    then_scalar: int,
    then_scalar_valid: bool,
    else_arr: np.ndarray,
    else_valid: np.ndarray,
    has_else_arr: bool,
    has_else_valid: bool,
    else_scalar: int,
    else_scalar_valid: bool,
    out: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel ternary if_else for Int64 branches preserving exact 64-bit values and nulls."""
    n_cols, n_rows = cond.shape
    n_bytes = (n_rows + 7) >> 3
    full_bytes = n_rows >> 3
    valid = np.empty((n_cols, n_bytes), dtype=np.uint8)
    null_counts = np.empty(n_cols, dtype=np.int64)

    for j in prange(n_cols):
        cj = cond[j]
        oj = out[j]
        nc = 0
        for byte_idx in range(n_bytes):
            base = byte_idx << 3
            end = base + 8 if byte_idx < full_bytes else n_rows
            vmask = np.uint8(0)
            for k in range(end - base):
                i = base + k
                c = cj[i]
                if c == c and c != 0.0:
                    if has_then_arr:
                        is_v = then_valid[j, i] if has_then_valid else True
                        val = then_arr[j, i]
                    else:
                        is_v = then_scalar_valid
                        val = then_scalar
                else:
                    if has_else_arr:
                        is_v = else_valid[j, i] if has_else_valid else True
                        val = else_arr[j, i]
                    else:
                        is_v = else_scalar_valid
                        val = else_scalar
                if is_v:
                    vmask |= np.uint8(1 << k)
                    oj[i] = val
                else:
                    nc += 1
                    oj[i] = 0
            valid[j, byte_idx] = vmask
        null_counts[j] = nc

    return valid, null_counts


@njit(parallel=True, cache=True, nogil=True, error_model="numpy")
def elementwise_power_f64_nonull(
    a: np.ndarray,
    b: np.ndarray,
    out: np.ndarray,
) -> None:
    """Parallel elementwise power a ** b for Float64 inputs with no Polars nulls."""
    n_cols, n_rows = a.shape
    for j in prange(n_cols):
        aj = a[j]
        bj = b[j]
        oj = out[j]
        for i in range(n_rows):
            oj[i] = _pow_ieee(aj[i], bj[i])


@njit(parallel=True, cache=True, nogil=True, error_model="numpy")
def elementwise_power_f64_with_nulls(
    a: np.ndarray,
    a_valid: np.ndarray,
    has_a_valid: bool,
    b: np.ndarray,
    b_valid: np.ndarray,
    has_b_valid: bool,
    out: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel elementwise power a ** b preserving Polars null vs IEEE NaN."""
    n_cols, n_rows = a.shape
    n_bytes = (n_rows + 7) >> 3
    full_bytes = n_rows >> 3
    valid = np.empty((n_cols, n_bytes), dtype=np.uint8)
    null_counts = np.empty(n_cols, dtype=np.int64)

    for j in prange(n_cols):
        aj = a[j]
        bj = b[j]
        oj = out[j]
        nc = 0
        for byte_idx in range(n_bytes):
            base = byte_idx << 3
            end = base + 8 if byte_idx < full_bytes else n_rows
            vmask = np.uint8(0)
            for k in range(end - base):
                i = base + k
                va = a_valid[j, i] if has_a_valid else True
                vb = b_valid[j, i] if has_b_valid else True
                if va and vb:
                    vmask |= np.uint8(1 << k)
                    oj[i] = _pow_ieee(aj[i], bj[i])
                else:
                    nc += 1
                    oj[i] = 0.0
            valid[j, byte_idx] = vmask
        null_counts[j] = nc

    return valid, null_counts


@njit(parallel=True, cache=True)
def elementwise_extreme_accum_f64(
    a: np.ndarray,
    b: np.ndarray,
    out: np.ndarray,
    largest: bool,
) -> None:
    """Parallel elementwise min/max accumulation propagating NaN into ``out``."""
    n_cols, n_rows = a.shape
    for j in prange(n_cols):
        aj = a[j]
        bj = b[j]
        oj = out[j]
        if largest:
            for i in range(n_rows):
                x = aj[i]
                y = bj[i]
                if x == x and y == y:
                    oj[i] = x if x > y else y
                else:
                    oj[i] = np.nan
        else:
            for i in range(n_rows):
                x = aj[i]
                y = bj[i]
                if x == x and y == y:
                    oj[i] = x if x < y else y
                else:
                    oj[i] = np.nan


@njit(parallel=True, cache=True)
def elementwise_extreme_binary_f64(
    a: np.ndarray,
    b: np.ndarray,
    out: np.ndarray,
    largest: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel elementwise min/max of two Float64 arrays with Arrow validity packing."""
    n_cols, n_rows = a.shape
    n_bytes = (n_rows + 7) >> 3
    full_bytes = n_rows >> 3
    valid = np.empty((n_cols, n_bytes), dtype=np.uint8)
    null_counts = np.empty(n_cols, dtype=np.int64)

    for j in prange(n_cols):
        aj = a[j]
        bj = b[j]
        oj = out[j]
        nc = 0
        if largest:
            for byte_idx in range(full_bytes):
                i = byte_idx << 3
                vmask = np.uint8(0)
                for k in range(8):
                    x = aj[i + k]
                    y = bj[i + k]
                    if x == x and y == y:
                        vmask |= np.uint8(1 << k)
                        oj[i + k] = x if x > y else y
                    else:
                        nc += 1
                        oj[i + k] = 0.0
                valid[j, byte_idx] = vmask
        else:
            for byte_idx in range(full_bytes):
                i = byte_idx << 3
                vmask = np.uint8(0)
                for k in range(8):
                    x = aj[i + k]
                    y = bj[i + k]
                    if x == x and y == y:
                        vmask |= np.uint8(1 << k)
                        oj[i + k] = x if x < y else y
                    else:
                        nc += 1
                        oj[i + k] = 0.0
                valid[j, byte_idx] = vmask

        if full_bytes < n_bytes:
            vmask = np.uint8(0)
            base = full_bytes << 3
            for k in range(n_rows - base):
                x = aj[base + k]
                y = bj[base + k]
                if x == x and y == y:
                    vmask |= np.uint8(1 << k)
                    if largest:
                        oj[base + k] = x if x > y else y
                    else:
                        oj[base + k] = x if x < y else y
                else:
                    nc += 1
                    oj[base + k] = 0.0
            valid[j, full_bytes] = vmask
        null_counts[j] = nc

    return valid, null_counts


@njit(parallel=True, cache=True)
def elementwise_extreme_accum_scalar_f64(
    a: np.ndarray,
    scalar: float,
    out: np.ndarray,
    largest: bool,
    scalar_left: bool,
) -> None:
    """Parallel elementwise min/max accumulation with a finite scalar preserving tie operand order."""
    n_cols, n_rows = a.shape
    for j in prange(n_cols):
        aj = a[j]
        oj = out[j]
        if largest:
            if scalar_left:
                for i in range(n_rows):
                    x = aj[i]
                    oj[i] = (scalar if scalar > x else x) if x == x else np.nan
            else:
                for i in range(n_rows):
                    x = aj[i]
                    oj[i] = (x if x > scalar else scalar) if x == x else np.nan
        else:
            if scalar_left:
                for i in range(n_rows):
                    x = aj[i]
                    oj[i] = (scalar if scalar < x else x) if x == x else np.nan
            else:
                for i in range(n_rows):
                    x = aj[i]
                    oj[i] = (x if x < scalar else scalar) if x == x else np.nan


@njit(parallel=True, cache=True)
def elementwise_extreme_scalar_f64(
    a: np.ndarray,
    scalar: float,
    out: np.ndarray,
    largest: bool,
    scalar_left: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel elementwise min/max of a Float64 array and finite scalar with Arrow validity packing."""
    n_cols, n_rows = a.shape
    n_bytes = (n_rows + 7) >> 3
    full_bytes = n_rows >> 3
    valid = np.empty((n_cols, n_bytes), dtype=np.uint8)
    null_counts = np.empty(n_cols, dtype=np.int64)

    for j in prange(n_cols):
        aj = a[j]
        oj = out[j]
        nc = 0

        for byte_idx in range(full_bytes):
            i = byte_idx << 3
            vmask = np.uint8(0)
            for k in range(8):
                x = aj[i + k]
                if x == x:
                    vmask |= np.uint8(1 << k)
                    if largest:
                        oj[i + k] = (scalar if scalar > x else x) if scalar_left else (x if x > scalar else scalar)
                    else:
                        oj[i + k] = (scalar if scalar < x else x) if scalar_left else (x if x < scalar else scalar)
                else:
                    nc += 1
                    oj[i + k] = 0.0
            valid[j, byte_idx] = vmask

        if full_bytes < n_bytes:
            vmask = np.uint8(0)
            base = full_bytes << 3
            for k in range(n_rows - base):
                x = aj[base + k]
                if x == x:
                    vmask |= np.uint8(1 << k)
                    if largest:
                        oj[base + k] = (scalar if scalar > x else x) if scalar_left else (x if x > scalar else scalar)
                    else:
                        oj[base + k] = (scalar if scalar < x else x) if scalar_left else (x if x < scalar else scalar)
                else:
                    nc += 1
                    oj[base + k] = 0.0
            valid[j, full_bytes] = vmask
        null_counts[j] = nc

    return valid, null_counts
