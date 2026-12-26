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


@njit(cache=True, inline="always")
def _resync_pair_stats(
    x: np.ndarray, y: np.ndarray, start_x: int, start_y: int, d: int
) -> tuple[float, float, float, float, float, float, float, float, float, float]:
    """Exact two-pass centered moments + fresh running sums for a finite pair window.

    Returns (sx, sy, sxy, sx2, sy2, ss_xx, ss_yy, ss_xy, max_abs_x, max_abs_y).
    Centered second moments are immune to catastrophic cancellation on large levels
    (e.g. $50,000 BTC prices or 1e12 market-cap spikes).
    """
    sx = 0.0
    sy = 0.0
    max_abs_x = 0.0
    max_abs_y = 0.0
    for j in range(d):
        xv = x[start_x + j]
        yv = y[start_y + j]
        sx += xv
        sy += yv
        ax = abs(xv)
        ay = abs(yv)
        if ax > max_abs_x:
            max_abs_x = ax
        if ay > max_abs_y:
            max_abs_y = ay
    mx = sx / d
    my = sy / d
    ss_xx = 0.0
    ss_yy = 0.0
    ss_xy = 0.0
    sxy = 0.0
    sx2 = 0.0
    sy2 = 0.0
    for j in range(d):
        xv = x[start_x + j]
        yv = y[start_y + j]
        dx = xv - mx
        dy = yv - my
        ss_xx += dx * dx
        ss_yy += dy * dy
        ss_xy += dx * dy
        sxy += xv * yv
        sx2 += xv * xv
        sy2 += yv * yv
    return sx, sy, sxy, sx2, sy2, ss_xx, ss_yy, ss_xy, max_abs_x, max_abs_y


@njit(cache=True)
def rolling_corr_online(x: np.ndarray, y: np.ndarray, result: np.ndarray, d: int) -> None:
    """O(n) rolling correlation with inf-poisoning guard and spike-triggered two-pass resync."""
    n = len(x)
    result[:d - 1] = np.nan

    if n < d:
        result[:] = np.nan
        return

    resync_interval = max(d * 4, 64)
    sx = 0.0
    sy = 0.0
    sxy = 0.0
    sx2 = 0.0
    sy2 = 0.0
    max_abs_x = 0.0
    max_abs_y = 0.0
    nan_count = 0
    inf_count = 0
    had_inf = False
    steps = 0

    for j in range(d):
        xv, yv = x[j], y[j]
        if np.isnan(xv) or np.isnan(yv):
            nan_count += 1
        elif np.isinf(xv) or np.isinf(yv):
            inf_count += 1
            had_inf = True
        else:
            sx += xv
            sy += yv
            sxy += xv * yv
            sx2 += xv * xv
            sy2 += yv * yv
            ax = abs(xv)
            ay = abs(yv)
            if ax > max_abs_x:
                max_abs_x = ax
            if ay > max_abs_y:
                max_abs_y = ay

    if nan_count > 0 or inf_count > 0:
        result[d - 1] = np.nan
    else:
        sx, sy, sxy, sx2, sy2, ss_xx, ss_yy, ss_xy, max_abs_x, max_abs_y = _resync_pair_stats(
            x, y, 0, 0, d
        )
        if ss_xx > 0.0 and ss_yy > 0.0:
            corr = ss_xy / np.sqrt(ss_xx * ss_yy)
            if corr > 1.0:
                corr = 1.0
            elif corr < -1.0:
                corr = -1.0
            result[d - 1] = corr
        else:
            result[d - 1] = np.nan

    for i in range(d, n):
        old_x, old_y = x[i - d], y[i - d]
        new_x, new_y = x[i], y[i]
        old_nan = np.isnan(old_x) or np.isnan(old_y)
        old_inf = (not old_nan) and (np.isinf(old_x) or np.isinf(old_y))
        new_nan = np.isnan(new_x) or np.isnan(new_y)
        new_inf = (not new_nan) and (np.isinf(new_x) or np.isinf(new_y))

        need_resync = False
        if old_nan:
            nan_count -= 1
        elif old_inf:
            inf_count -= 1
        else:
            sx -= old_x
            sy -= old_y
            sxy -= old_x * old_y
            sx2 -= old_x * old_x
            sy2 -= old_y * old_y
            if (abs(old_x) > 0.0 and abs(old_x) >= max_abs_x * 0.5) or (
                abs(old_y) > 0.0 and abs(old_y) >= max_abs_y * 0.5
            ):
                need_resync = True

        if new_nan:
            nan_count += 1
        elif new_inf:
            inf_count += 1
            had_inf = True
        else:
            sx += new_x
            sy += new_y
            sxy += new_x * new_y
            sx2 += new_x * new_x
            sy2 += new_y * new_y
            ax = abs(new_x)
            ay = abs(new_y)
            if ax > max_abs_x:
                max_abs_x = ax
            if ay > max_abs_y:
                max_abs_y = ay

        steps += 1
        if nan_count > 0 or inf_count > 0:
            result[i] = np.nan
            continue

        ss_xx = sx2 - sx * sx / d
        ss_yy = sy2 - sy * sy / d
        ss_xy = sxy - sx * sy / d
        # Trigger exact two-pass resync on spike exit, cancellation risk, or periodic interval
        if (
            had_inf
            or need_resync
            or steps >= resync_interval
            or not np.isfinite(ss_xx)
            or not np.isfinite(ss_yy)
            or not np.isfinite(ss_xy)
            or ss_xx <= 0.0
            or ss_yy <= 0.0
            or ss_xx < 1e-8 * sx2
            or ss_yy < 1e-8 * sy2
        ):
            sx, sy, sxy, sx2, sy2, ss_xx, ss_yy, ss_xy, max_abs_x, max_abs_y = _resync_pair_stats(
                x, y, i - d + 1, i - d + 1, d
            )
            had_inf = False
            steps = 0

        if ss_xx > 0.0 and ss_yy > 0.0:
            corr = ss_xy / np.sqrt(ss_xx * ss_yy)
            if corr > 1.0:
                corr = 1.0
            elif corr < -1.0:
                corr = -1.0
            result[i] = corr
        else:
            result[i] = np.nan


@njit(cache=True)
def rolling_cov_online(x: np.ndarray, y: np.ndarray, result: np.ndarray, d: int) -> None:
    """O(n) rolling covariance with inf-poisoning guard and spike-triggered two-pass resync."""
    n = len(x)
    result[:d - 1] = np.nan

    if n < d:
        result[:] = np.nan
        return

    resync_interval = max(d * 4, 64)
    sx = 0.0
    sy = 0.0
    sxy = 0.0
    max_abs_x = 0.0
    max_abs_y = 0.0
    nan_count = 0
    inf_count = 0
    had_inf = False
    steps = 0

    for j in range(d):
        xv, yv = x[j], y[j]
        if np.isnan(xv) or np.isnan(yv):
            nan_count += 1
        elif np.isinf(xv) or np.isinf(yv):
            inf_count += 1
            had_inf = True
        else:
            sx += xv
            sy += yv
            sxy += xv * yv
            ax = abs(xv)
            ay = abs(yv)
            if ax > max_abs_x:
                max_abs_x = ax
            if ay > max_abs_y:
                max_abs_y = ay

    if nan_count > 0 or inf_count > 0:
        result[d - 1] = np.nan
    else:
        sx, sy, sxy, _sx2, _sy2, _sxx, _syy, ss_xy, max_abs_x, max_abs_y = _resync_pair_stats(
            x, y, 0, 0, d
        )
        result[d - 1] = ss_xy / d

    for i in range(d, n):
        old_x, old_y = x[i - d], y[i - d]
        new_x, new_y = x[i], y[i]
        old_nan = np.isnan(old_x) or np.isnan(old_y)
        old_inf = (not old_nan) and (np.isinf(old_x) or np.isinf(old_y))
        new_nan = np.isnan(new_x) or np.isnan(new_y)
        new_inf = (not new_nan) and (np.isinf(new_x) or np.isinf(new_y))

        need_resync = False
        if old_nan:
            nan_count -= 1
        elif old_inf:
            inf_count -= 1
        else:
            sx -= old_x
            sy -= old_y
            sxy -= old_x * old_y
            if (abs(old_x) > 0.0 and abs(old_x) >= max_abs_x * 0.5) or (
                abs(old_y) > 0.0 and abs(old_y) >= max_abs_y * 0.5
            ):
                need_resync = True

        if new_nan:
            nan_count += 1
        elif new_inf:
            inf_count += 1
            had_inf = True
        else:
            sx += new_x
            sy += new_y
            sxy += new_x * new_y
            ax = abs(new_x)
            ay = abs(new_y)
            if ax > max_abs_x:
                max_abs_x = ax
            if ay > max_abs_y:
                max_abs_y = ay

        steps += 1
        if nan_count > 0 or inf_count > 0:
            result[i] = np.nan
            continue

        ss_xy = sxy - sx * sy / d
        if (
            had_inf
            or need_resync
            or steps >= resync_interval
            or not np.isfinite(ss_xy)
            or abs(ss_xy) < 1e-8 * abs(sxy)
        ):
            sx, sy, sxy, _sx2, _sy2, _sxx, _syy, ss_xy, max_abs_x, max_abs_y = _resync_pair_stats(
                x, y, i - d + 1, i - d + 1, d
            )
            had_inf = False
            steps = 0

        result[i] = ss_xy / d


@njit(cache=True)
def _compute_regression_from_centered(
    x_mean: float, y_mean: float, ss_xx: float, ss_yy: float, ss_xy: float,
    d: int, curr_x: float, curr_y: float, rettype: int
) -> float:
    """Compute OLS regression statistic from centered second moments."""
    if ss_xx <= 0.0:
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
        if ss_yy <= 0.0:
            return np.nan
        corr = ss_xy / np.sqrt(ss_xx * ss_yy)
        if corr > 1.0:
            corr = 1.0
        elif corr < -1.0:
            corr = -1.0
        return corr
    elif rettype == 5:  # r-squared
        if ss_yy <= 0.0:
            return np.nan
        corr = ss_xy / np.sqrt(ss_xx * ss_yy)
        if corr > 1.0:
            corr = 1.0
        elif corr < -1.0:
            corr = -1.0
        return corr * corr
    elif 6 <= rettype <= 9:  # t-stats and std errors
        ss_res = ss_yy - ss_xy * ss_xy / ss_xx
        if d <= 2 or ss_res <= 0.0:
            return np.nan
        mse = ss_res / (d - 2)

        if rettype == 6:  # t-stat beta
            se_beta = np.sqrt(mse / ss_xx)
            if se_beta == 0.0:
                return np.nan
            return beta / se_beta
        elif rettype == 7:  # t-stat alpha
            se_alpha = np.sqrt(mse * (1.0 / d + x_mean * x_mean / ss_xx))
            if se_alpha == 0.0:
                return np.nan
            return alpha / se_alpha
        elif rettype == 8:  # stderr beta
            return np.sqrt(mse / ss_xx)
        else:  # rettype == 9, stderr alpha
            return np.sqrt(mse * (1.0 / d + x_mean * x_mean / ss_xx))
    else:
        return np.nan


@njit(cache=True)
def _compute_regression_result(
    sx: float, sy: float, sxy: float, sx2: float, sy2: float,
    d: int, curr_x: float, curr_y: float, rettype: int
) -> float:
    """Compute regression statistic from running sums (backward-compatible helper)."""
    return _compute_regression_from_centered(
        sx / d, sy / d, sx2 - sx * sx / d, sy2 - sy * sy / d, sxy - sx * sy / d,
        d, curr_x, curr_y, rettype,
    )


@njit(cache=True)
def rolling_regression_online_with_lag(
    y: np.ndarray, x: np.ndarray, result: np.ndarray, d: int, lag: int, rettype: int,
) -> None:
    """O(n) rolling OLS regression with lag support, inf guard, and spike-triggered two-pass resync.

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

    resync_interval = max(d * 4, 64)
    sx = 0.0
    sy = 0.0
    sxy = 0.0
    sx2 = 0.0
    sy2 = 0.0
    max_abs_x = 0.0
    max_abs_y = 0.0
    nan_count = 0
    inf_count = 0
    had_inf = False
    steps = 0

    for j in range(d):
        y_idx = lag + j
        x_idx = j
        if y_idx >= n or np.isnan(x[x_idx]) or np.isnan(y[y_idx]):
            nan_count += 1
        elif np.isinf(x[x_idx]) or np.isinf(y[y_idx]):
            inf_count += 1
            had_inf = True
        else:
            xv, yv = x[x_idx], y[y_idx]
            sx += xv
            sy += yv
            sxy += xv * yv
            sx2 += xv * xv
            sy2 += yv * yv
            ax = abs(xv)
            ay = abs(yv)
            if ax > max_abs_x:
                max_abs_x = ax
            if ay > max_abs_y:
                max_abs_y = ay

    if nan_count > 0 or inf_count > 0:
        result[min_idx] = np.nan
    else:
        sx, sy, sxy, sx2, sy2, ss_xx, ss_yy, ss_xy, max_abs_x, max_abs_y = _resync_pair_stats(
            x, y, 0, lag, d
        )
        result[min_idx] = _compute_regression_from_centered(
            sx / d, sy / d, ss_xx, ss_yy, ss_xy, d, x[d - 1], y[min_idx], rettype
        )

    for i in range(min_idx + 1, n):
        old_y_idx = i - d
        new_y_idx = i
        old_x_idx = i - d - lag
        new_x_idx = i - lag

        old_y = y[old_y_idx] if old_y_idx >= 0 else np.nan
        new_y = y[new_y_idx]
        old_x = x[old_x_idx] if old_x_idx >= 0 else np.nan
        new_x = x[new_x_idx] if new_x_idx >= 0 else np.nan

        old_nan = np.isnan(old_x) or np.isnan(old_y)
        old_inf = (not old_nan) and (np.isinf(old_x) or np.isinf(old_y))
        new_nan = np.isnan(new_x) or np.isnan(new_y)
        new_inf = (not new_nan) and (np.isinf(new_x) or np.isinf(new_y))

        need_resync = False
        if old_nan:
            nan_count -= 1
        elif old_inf:
            inf_count -= 1
        else:
            sx -= old_x
            sy -= old_y
            sxy -= old_x * old_y
            sx2 -= old_x * old_x
            sy2 -= old_y * old_y
            if (abs(old_x) > 0.0 and abs(old_x) >= max_abs_x * 0.5) or (
                abs(old_y) > 0.0 and abs(old_y) >= max_abs_y * 0.5
            ):
                need_resync = True

        if new_nan:
            nan_count += 1
        elif new_inf:
            inf_count += 1
            had_inf = True
        else:
            sx += new_x
            sy += new_y
            sxy += new_x * new_y
            sx2 += new_x * new_x
            sy2 += new_y * new_y
            ax = abs(new_x)
            ay = abs(new_y)
            if ax > max_abs_x:
                max_abs_x = ax
            if ay > max_abs_y:
                max_abs_y = ay

        steps += 1
        if nan_count > 0 or inf_count > 0:
            result[i] = np.nan
            continue

        ss_xx = sx2 - sx * sx / d
        ss_yy = sy2 - sy * sy / d
        ss_xy = sxy - sx * sy / d
        if (
            had_inf
            or need_resync
            or steps >= resync_interval
            or not np.isfinite(ss_xx)
            or not np.isfinite(ss_yy)
            or not np.isfinite(ss_xy)
            or ss_xx <= 0.0
            or ss_yy <= 0.0
            or ss_xx < 1e-8 * sx2
            or ss_yy < 1e-8 * sy2
        ):
            sx, sy, sxy, sx2, sy2, ss_xx, ss_yy, ss_xy, max_abs_x, max_abs_y = _resync_pair_stats(
                x, y, i - d + 1 - lag, i - d + 1, d
            )
            had_inf = False
            steps = 0

        result[i] = _compute_regression_from_centered(
            sx / d, sy / d, ss_xx, ss_yy, ss_xy, d, new_x, new_y, rettype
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
    valid_bits: np.ndarray,
    d: int,
) -> int:
    """O(n) rolling linear decay distinguishing Polars null, IEEE NaN, and inf.

    Writes an Arrow LSB-first validity bitmap into zero-initialized ``valid_bits``
    and returns the number of null rows in ``[0, len(x))``.
    """
    n = len(x)
    if n < d:
        result[:] = np.nan
        return n

    result[:d - 1] = np.nan
    out_nulls = d - 1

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
    idx0 = d - 1
    if null_count > 0:
        out_nulls += 1
        result[idx0] = np.nan
        had_nonfinite = True
    elif nan_count > 0:
        valid_bits[idx0 >> 3] |= np.uint8(1 << (idx0 & 7))
        result[idx0] = np.nan
        had_nonfinite = True
    elif inf_count > 0:
        valid_bits[idx0 >> 3] |= np.uint8(1 << (idx0 & 7))
        total = 0.0
        for j in range(d):
            total += (j + 1) * x[j]
        result[idx0] = total / weight_sum
        had_nonfinite = True
    else:
        wsum, sx, max_abs = _resync_decay_sums(x, 0, d)
        valid_bits[idx0 >> 3] |= np.uint8(1 << (idx0 & 7))
        result[idx0] = wsum / weight_sum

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
            out_nulls += 1
            result[i] = np.nan
            had_nonfinite = True
        elif nan_count > 0:
            valid_bits[i >> 3] |= np.uint8(1 << (i & 7))
            result[i] = np.nan
            had_nonfinite = True
        elif inf_count > 0:
            valid_bits[i >> 3] |= np.uint8(1 << (i & 7))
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
            valid_bits[i >> 3] |= np.uint8(1 << (i & 7))
            result[i] = wsum / weight_sum

    return out_nulls


@njit(cache=True)
def rolling_product_online(x: np.ndarray, result: np.ndarray, d: int) -> None:
    """O(n) rolling product using log transform with inf-poisoning guard and periodic resync.

    Uses product = exp(sum(log(|x|))) with sign tracking.
    Handles zeros (product=0), NaNs and +-inf (propagated as NaN without poisoning
    later windows), and negative values. Partial windows allowed (min_samples=1).
    """
    n = len(x)
    resync_interval = max(d * 4, 64)

    log_sum = 0.0
    neg_count = 0
    zero_count = 0
    nan_count = 0
    inf_count = 0
    valid_count = 0
    steps = 0

    # Build up partial windows
    for i in range(min(d, n)):
        val = x[i]

        if np.isnan(val):
            nan_count += 1
        elif np.isinf(val):
            inf_count += 1
        elif val == 0.0:
            zero_count += 1
            valid_count += 1
        else:
            if val < 0:
                neg_count += 1
            log_sum += np.log(np.abs(val))
            valid_count += 1

        if nan_count > 0 or inf_count > 0:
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
        elif np.isinf(old_val):
            inf_count -= 1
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
        elif np.isinf(new_val):
            inf_count += 1
        elif new_val == 0.0:
            zero_count += 1
            valid_count += 1
        else:
            if new_val < 0:
                neg_count += 1
            log_sum += np.log(np.abs(new_val))
            valid_count += 1

        steps += 1
        if nan_count > 0 or inf_count > 0:
            result[i] = np.nan
        elif zero_count > 0:
            result[i] = 0.0
        elif valid_count == 0:
            result[i] = np.nan
        else:
            if steps >= resync_interval:
                ls = 0.0
                for j in range(i - d + 1, i + 1):
                    v = x[j]
                    if v != 0.0 and np.isfinite(v):
                        ls += np.log(np.abs(v))
                log_sum = ls
                steps = 0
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
def _sorted_percentile(sorted_vals: np.ndarray, n: int, q: float) -> float:
    """Linear-interpolated quantile q in [0, 1] on ascending sorted_vals[:n] (n >= 1)."""
    if n <= 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(np.floor(pos))
    if lo < 0:
        lo = 0
    elif lo >= n - 1:
        return sorted_vals[n - 1]
    hi = lo + 1
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


@njit(cache=True, inline="always")
def _robust_median_and_scale(
    sorted_vals: np.ndarray,
    abs_dev: np.ndarray,
    n: int,
) -> tuple[float, float]:
    """Compute (median, scale) on ascending finite sorted_vals[:n] (n >= 1).

    Exact 3-tier zero-dispersion fallback:
      1. 1.4826 * MAD if MAD > 1e-12
      2. IQR / 1.3489795 if > 1e-12
      3. population std (ddof=0, overflow-safe centered) if > 1e-12
      4. 0.0 (constant; callers emit 0.0)
    """
    mid = n // 2
    if n % 2 == 1:
        med = sorted_vals[mid]
    else:
        med = 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])

    if n <= 1:
        return med, 0.0

    for k in range(n):
        abs_dev[k] = abs(sorted_vals[k] - med)
    abs_dev[:n].sort()

    if n % 2 == 1:
        mad = abs_dev[mid]
    else:
        mad = 0.5 * (abs_dev[mid - 1] + abs_dev[mid])

    if mad > 1e-12:
        return med, 1.4826 * mad

    q25 = _sorted_percentile(sorted_vals, n, 0.25)
    q75 = _sorted_percentile(sorted_vals, n, 0.75)
    iqr_scale = (q75 - q25) / 1.3489795
    if iqr_scale > 1e-12:
        return med, iqr_scale

    shift_sum = 0.0
    for k in range(n):
        shift_sum += sorted_vals[k] - med
    shift_mean = shift_sum / n
    max_dev = max(
        abs((sorted_vals[0] - med) - shift_mean),
        abs((sorted_vals[n - 1] - med) - shift_mean),
    )
    if max_dev > 0.0:
        sq = 0.0
        inv_max = 1.0 / max_dev
        for k in range(n):
            diff = ((sorted_vals[k] - med) - shift_mean) * inv_max
            sq += diff * diff
        std = max_dev * np.sqrt(sq / n)
        if std > 1e-12:
            return med, std

    return med, 0.0


@njit(cache=True)
def rolling_robust_zscore(
    x: np.ndarray,
    result: np.ndarray,
    d: int,
    limit: float,
) -> None:
    """Rolling MAD robust z-score with IQR -> std -> 0 fallback and +/-limit clipping."""
    n = len(x)
    if n == 0:
        return
    apply_limit = limit > 0.0
    buf = np.empty(d, dtype=np.float64)
    abs_dev = np.empty(d, dtype=np.float64)

    for t in range(n):
        cur = x[t]
        if not np.isfinite(cur):
            result[t] = np.nan
            continue
        lo = t - d + 1
        if lo < 0:
            lo = 0
        cnt = 0
        for k in range(lo, t + 1):
            v = x[k]
            if np.isfinite(v):
                buf[cnt] = v
                cnt += 1
        if cnt < 2:
            result[t] = np.nan
            continue
        buf[:cnt].sort()
        med, scale = _robust_median_and_scale(buf, abs_dev, cnt)
        if scale <= 1e-12:
            result[t] = 0.0
        else:
            z = (cur - med) / scale
            if apply_limit:
                if z < -limit:
                    z = -limit
                elif z > limit:
                    z = limit
            result[t] = z


@njit(cache=True)
def rolling_winsorize(
    x: np.ndarray,
    result: np.ndarray,
    d: int,
    std_mult: float,
) -> None:
    """Rolling winsorization clipping current value to [mean - std_mult*sd, mean + std_mult*sd]."""
    n = len(x)
    if n == 0:
        return

    for t in range(n):
        cur = x[t]
        if not np.isfinite(cur):
            result[t] = np.nan
            continue
        lo = t - d + 1
        if lo < 0:
            lo = 0
        cnt = 0
        shift_sum = 0.0
        for k in range(lo, t + 1):
            v = x[k]
            if np.isfinite(v):
                shift_sum += v - cur
                cnt += 1
        if cnt <= 1:
            result[t] = cur
            continue
        shift_mean = shift_sum / cnt
        max_dev = 0.0
        for k in range(lo, t + 1):
            v = x[k]
            if np.isfinite(v):
                ad = abs((v - cur) - shift_mean)
                if ad > max_dev:
                    max_dev = ad
        if max_dev == 0.0:
            sd = 0.0
        else:
            sq = 0.0
            inv_max = 1.0 / max_dev
            for k in range(lo, t + 1):
                v = x[k]
                if np.isfinite(v):
                    diff = ((v - cur) - shift_mean) * inv_max
                    sq += diff * diff
            sd = max_dev * np.sqrt(sq / cnt)
        lower_delta = shift_mean - std_mult * sd
        upper_delta = shift_mean + std_mult * sd
        if 0.0 < lower_delta:
            result[t] = cur + lower_delta
        elif 0.0 > upper_delta:
            result[t] = cur + upper_delta
        else:
            result[t] = cur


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


_INT32_MAX = (1 << 31) - 1


@njit(cache=True)
def _rank_codes(x: np.ndarray) -> tuple[np.ndarray, int]:
    """Assign one-based sorted value codes, reserving zero for NaN."""
    codes = np.empty(len(x), dtype=np.int32)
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
    if len(x) > _INT32_MAX:
        rolling_rank(x, result, d, constant, kind)
        return
    codes, distinct = _rank_codes(x)
    tree = np.zeros(distinct + 1, dtype=np.int32)
    valid = 0
    for i in range(len(codes)):
        if i >= d:
            old_code = int(codes[i - d])
            if old_code:
                _update_rank_counts(tree, old_code, -1)
                valid -= 1
        code = int(codes[i])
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_cols, n_rows = values.shape
    result = np.empty((n_cols, n_rows), dtype=np.float64)
    valid_bits = np.zeros((n_cols, (n_rows + 7) >> 3), dtype=np.uint8)
    null_counts = np.empty(n_cols, dtype=np.int64)
    has_nulls = null_mask.shape[0] > 0
    empty_mask = np.empty(0, dtype=np.bool_)

    for c in prange(n_cols):
        col_null = null_mask[c] if has_nulls else empty_mask
        null_counts[c] = rolling_decay_linear_dense(
            values[c], col_null, result[c], valid_bits[c], d
        )

    return result, valid_bits, null_counts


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


@njit(cache=True, parallel=True, nogil=True)
def robust_zscore_columns(values, d, limit):
    return _rolling_columns(values, rolling_robust_zscore, (d, limit))


@njit(cache=True, parallel=True, nogil=True)
def winsorize_columns(values, d, std_mult):
    return _rolling_columns(values, rolling_winsorize, (d, std_mult))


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


@njit(cache=True, parallel=True, nogil=True)
def densify_rows_f_order(values_t: np.ndarray, out: np.ndarray) -> None:
    """Remap unique non-NaN values per row to 0..k-1 float64 codes on (n_cols, n_rows) buffers.

    Uses a per-row open-addressing hash table for low-cardinality rows (<= 512 distinct values)
    and sorts only the distinct values, falling back to ``np.argsort`` for high-cardinality rows.
    Safe when ``out`` aliases ``values_t`` because each row-chunk buffers its own slice.
    """
    n_cols, n_rows = values_t.shape
    if n_rows == 0 or n_cols == 0:
        return

    tile_r = 32
    tile_c = 32
    n_chunks = (n_rows + tile_r - 1) // tile_r

    cap = 1024
    max_unique = 512
    mask = np.uint64(cap - 1)
    empty = np.uint64(0x7FF8000000000000)  # Canonical quiet NaN: never a non-NaN float
    neg_zero = np.uint64(0x8000000000000000)
    zero = np.uint64(0)
    mix = np.uint64(0xFF51AFD7ED558CCD)
    shift33 = np.uint64(33)
    one = np.uint64(1)

    for chunk in prange(n_chunks):
        r0 = chunk * tile_r
        r1 = min(r0 + tile_r, n_rows)
        h = r1 - r0

        row_buf = np.empty((h, n_cols), dtype=np.float64)
        for j0 in range(0, n_cols, tile_c):
            j1 = min(j0 + tile_c, n_cols)
            for j in range(j0, j1):
                vj = values_t[j]
                for dr in range(h):
                    row_buf[dr, j] = vj[r0 + dr]

        row_buf_bits = row_buf.view(np.uint64)
        keys = np.full(cap, empty, dtype=np.uint64)
        vals = np.empty(cap, dtype=np.int32)
        uniq_vals = np.empty(max_unique, dtype=np.float64)
        used_slots = np.empty(max_unique, dtype=np.int32)
        rank_of_u = np.empty(max_unique, dtype=np.float64)
        raw_codes = np.empty(n_cols, dtype=np.int32)
        tmp_out = np.empty(n_cols, dtype=np.float64)

        for dr in range(h):
            row = row_buf[dr]
            row_bits = row_buf_bits[dr]
            n_uniq = 0
            overflow = False

            for j in range(n_cols):
                v = row[j]
                if v != v:
                    raw_codes[j] = -1
                    continue
                b = row_bits[j]
                if b == neg_zero:
                    b = zero
                    v = 0.0

                hv = b ^ (b >> shift33)
                hv = hv * mix
                hv = hv ^ (hv >> shift33)
                slot = hv & mask

                while True:
                    k = keys[slot]
                    if k == b:
                        raw_codes[j] = vals[slot]
                        break
                    if k == empty:
                        if n_uniq >= max_unique:
                            overflow = True
                            break
                        keys[slot] = b
                        vals[slot] = n_uniq
                        uniq_vals[n_uniq] = v
                        used_slots[n_uniq] = np.int32(slot)
                        raw_codes[j] = n_uniq
                        n_uniq += 1
                        break
                    slot = (slot + one) & mask

                if overflow:
                    break

            for u in range(n_uniq):
                keys[used_slots[u]] = empty

            if not overflow:
                if n_uniq == 0:
                    for j in range(n_cols):
                        row[j] = np.nan
                elif n_uniq == 1:
                    for j in range(n_cols):
                        row[j] = 0.0 if raw_codes[j] >= 0 else np.nan
                else:
                    order = np.argsort(uniq_vals[:n_uniq])
                    for rank in range(n_uniq):
                        rank_of_u[order[rank]] = float(rank)
                    for j in range(n_cols):
                        c = raw_codes[j]
                        row[j] = rank_of_u[c] if c >= 0 else np.nan
            else:
                order = np.argsort(row)
                code = -1.0
                has_prev = False
                prev = 0.0
                for k_idx in range(n_cols):
                    idx = order[k_idx]
                    val = row[idx]
                    if val != val:
                        tmp_out[idx] = np.nan
                    else:
                        if not has_prev or val != prev:
                            code += 1.0
                            prev = val
                            has_prev = True
                        tmp_out[idx] = code
                for j in range(n_cols):
                    row[j] = tmp_out[j]

        for j0 in range(0, n_cols, tile_c):
            j1 = min(j0 + tile_c, n_cols)
            for j in range(j0, j1):
                oj = out[j]
                for dr in range(h):
                    oj[r0 + dr] = row_buf[dr, j]


@njit(cache=True, parallel=True, nogil=True)
def group_cartesian_product_f_order(
    a: np.ndarray,
    b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fused pair encoding, missing-value masking, column-major layout, and Arrow validity bitmap.

    Args:
        a: C-contiguous ``(n_rows, n_cols)`` ``int32`` dense codes (``-1`` for missing).
        b: C-contiguous ``(n_rows, n_cols)`` ``int32`` dense codes (``-1`` for missing).

    Returns:
        ``(out, valid_bits, null_counts)`` where ``out`` is C-contiguous ``(n_cols, n_rows)``
        ``int64``, ``valid_bits`` is C-contiguous ``(n_cols, (n_rows + 7) >> 3)`` ``uint8``
        (Arrow LSB-first validity bitmap), and ``null_counts`` is ``(n_cols,)`` ``int64``.
    """
    n_rows, n_cols = a.shape
    n_bytes = (n_rows + 7) >> 3
    out = np.empty((n_cols, n_rows), dtype=np.int64)
    valid_bits = np.empty((n_cols, n_bytes), dtype=np.uint8)
    null_counts = np.empty(n_cols, dtype=np.int64)
    if n_rows == 0 or n_cols == 0:
        for j in range(n_cols):
            null_counts[j] = 0
        return out, valid_bits, null_counts

    row_max = np.empty(n_rows, dtype=np.int32)
    for i in prange(n_rows):
        bi = b[i]
        m = np.int32(-1)
        for j in range(n_cols):
            v = bi[j]
            if v > m:
                m = v
        row_max[i] = m

    max_b = np.int32(-1)
    for i in range(n_rows):
        if row_max[i] > max_b:
            max_b = row_max[i]
    stride = np.int64(max_b) + np.int64(1)

    full_bytes = n_rows >> 3
    tile_c = 32
    n_col_tiles = (n_cols + tile_c - 1) // tile_c

    for col_tile in prange(n_col_tiles):
        j0 = col_tile * tile_c
        j1 = min(j0 + tile_c, n_cols)
        w = j1 - j0
        ncs = np.zeros(w, dtype=np.int64)

        for byte_idx in range(n_bytes):
            base = byte_idx << 3
            end = base + 8 if byte_idx < full_bytes else n_rows
            n_k = end - base
            for jj in range(w):
                j = j0 + jj
                oj = out[j]
                vmask = np.uint8(0)
                nc_local = 0
                for k in range(n_k):
                    i = base + k
                    av = a[i, j]
                    bv = b[i, j]
                    if av >= 0 and bv >= 0:
                        oj[i] = np.int64(av) * stride + np.int64(bv)
                        vmask |= np.uint8(1 << k)
                    else:
                        oj[i] = 0
                        nc_local += 1
                valid_bits[j, byte_idx] = vmask
                ncs[jj] += nc_local

        for jj in range(w):
            null_counts[j0 + jj] = ncs[jj]

    return out, valid_bits, null_counts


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


def factorize_float64_bits(bits: np.ndarray) -> np.ndarray:
    """Map IEEE-754 float64 bit patterns (viewed as 1D uint64) to dense int32 codes 0..K-1.

    Non-finite values (NaN, +inf, -inf) map to -1, and -0.0 is normalized to +0.0.
    Dispatches to the parallel two-pass kernel on multi-threaded runs for large inputs
    while preserving bit-for-bit identical first-seen code assignment.
    """
    n_threads = get_num_threads()
    if bits.shape[0] < 65536 or n_threads <= 1:
        return _factorize_float64_bits_serial(bits)
    return _factorize_float64_bits_parallel(bits, n_threads)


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


@njit(cache=True)
def _next_pow2(n: int) -> int:
    """Return the smallest power of 2 >= n (at least 16)."""
    p = 16
    while p < n:
        p <<= 1
    return p


@njit(cache=True)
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
    """Subtract group mean from each value, row by row."""
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return result

    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)

        chunk_max_gid = -1
        for i in range(start, end):
            for j in range(n_cols):
                gid = groups[i, j]
                if gid > chunk_max_gid:
                    chunk_max_gid = gid

        if chunk_max_gid < 0:
            for i in range(start, end):
                for j in range(n_cols):
                    result[i, j] = np.nan
            continue

        if chunk_max_gid < n_cols:
            cap = chunk_max_gid + 1
            group_sum = np.zeros(cap, dtype=np.float64)
            group_count = np.zeros(cap, dtype=np.int32)
            group_mean = np.empty(cap, dtype=np.float64)

            for i in range(start, end):
                max_gid = -1
                for j in range(n_cols):
                    gid = groups[i, j]
                    if gid > max_gid:
                        max_gid = gid
                    val = values[i, j]
                    if gid >= 0 and not np.isnan(val):
                        group_sum[gid] += val
                        group_count[gid] += 1

                if max_gid < 0:
                    for j in range(n_cols):
                        result[i, j] = np.nan
                    continue

                n_groups = max_gid + 1
                for g in range(n_groups):
                    if group_count[g] > 0:
                        group_mean[g] = group_sum[g] / group_count[g]
                    else:
                        group_mean[g] = np.nan

                for j in range(n_cols):
                    gid = groups[i, j]
                    val = values[i, j]
                    if gid >= 0 and not np.isnan(val):
                        result[i, j] = val - group_mean[gid]
                    else:
                        result[i, j] = np.nan

                for g in range(n_groups):
                    group_sum[g] = 0.0
                    group_count[g] = 0
        else:
            ht_size = _next_pow2(2 * n_cols)
            ht_mask = ht_size - 1
            ht_keys = np.full(ht_size, -1, dtype=np.int32)
            ht_vals = np.empty(ht_size, dtype=np.int32)
            ht_used = np.empty(n_cols, dtype=np.int32)
            local_gids = np.empty(n_cols, dtype=np.int32)
            group_sum = np.zeros(n_cols, dtype=np.float64)
            group_count = np.zeros(n_cols, dtype=np.int32)
            group_mean = np.empty(n_cols, dtype=np.float64)

            for i in range(start, end):
                local_k = _compact_row_groups(
                    groups, i, n_cols, local_gids, ht_keys, ht_vals, ht_used, ht_mask
                )
                if local_k == 0:
                    for j in range(n_cols):
                        result[i, j] = np.nan
                    continue

                for j in range(n_cols):
                    gid = local_gids[j]
                    val = values[i, j]
                    if gid >= 0 and not np.isnan(val):
                        group_sum[gid] += val
                        group_count[gid] += 1

                for g in range(local_k):
                    if group_count[g] > 0:
                        group_mean[g] = group_sum[g] / group_count[g]
                    else:
                        group_mean[g] = np.nan

                for j in range(n_cols):
                    gid = local_gids[j]
                    val = values[i, j]
                    if gid >= 0 and not np.isnan(val):
                        result[i, j] = val - group_mean[gid]
                    else:
                        result[i, j] = np.nan

                for g in range(local_k):
                    group_sum[g] = 0.0
                    group_count[g] = 0

    return result


@njit(cache=True, parallel=True, nogil=True)
def group_zscore_rows(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Z-score within groups, row by row, using two-pass centered variance (ddof=0)."""
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return result

    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)

        chunk_max_gid = -1
        for i in range(start, end):
            for j in range(n_cols):
                gid = groups[i, j]
                if gid > chunk_max_gid:
                    chunk_max_gid = gid

        if chunk_max_gid < 0:
            for i in range(start, end):
                for j in range(n_cols):
                    result[i, j] = np.nan
            continue

        if chunk_max_gid < n_cols:
            cap = chunk_max_gid + 1
            group_sum = np.zeros(cap, dtype=np.float64)
            group_sum_sq_dev = np.zeros(cap, dtype=np.float64)
            group_count = np.zeros(cap, dtype=np.int32)
            group_mean = np.empty(cap, dtype=np.float64)
            group_std = np.empty(cap, dtype=np.float64)

            for i in range(start, end):
                max_gid = -1
                for j in range(n_cols):
                    gid = groups[i, j]
                    if gid > max_gid:
                        max_gid = gid
                    val = values[i, j]
                    if gid >= 0 and not np.isnan(val):
                        group_sum[gid] += val
                        group_count[gid] += 1

                if max_gid < 0:
                    for j in range(n_cols):
                        result[i, j] = np.nan
                    continue

                n_groups = max_gid + 1
                for g in range(n_groups):
                    if group_count[g] > 0:
                        group_mean[g] = group_sum[g] / group_count[g]
                    else:
                        group_mean[g] = np.nan

                for j in range(n_cols):
                    gid = groups[i, j]
                    val = values[i, j]
                    if gid >= 0 and not np.isnan(val):
                        diff = val - group_mean[gid]
                        group_sum_sq_dev[gid] += diff * diff

                for g in range(n_groups):
                    if group_count[g] > 0:
                        group_std[g] = np.sqrt(group_sum_sq_dev[g] / group_count[g])
                    else:
                        group_std[g] = np.nan

                for j in range(n_cols):
                    gid = groups[i, j]
                    val = values[i, j]
                    if gid >= 0 and not np.isnan(val):
                        std = group_std[gid]
                        if std > 0:
                            result[i, j] = (val - group_mean[gid]) / std
                        else:
                            result[i, j] = np.nan
                    else:
                        result[i, j] = np.nan

                for g in range(n_groups):
                    group_sum[g] = 0.0
                    group_sum_sq_dev[g] = 0.0
                    group_count[g] = 0
        else:
            ht_size = _next_pow2(2 * n_cols)
            ht_mask = ht_size - 1
            ht_keys = np.full(ht_size, -1, dtype=np.int32)
            ht_vals = np.empty(ht_size, dtype=np.int32)
            ht_used = np.empty(n_cols, dtype=np.int32)
            local_gids = np.empty(n_cols, dtype=np.int32)
            group_sum = np.zeros(n_cols, dtype=np.float64)
            group_sum_sq_dev = np.zeros(n_cols, dtype=np.float64)
            group_count = np.zeros(n_cols, dtype=np.int32)
            group_mean = np.empty(n_cols, dtype=np.float64)
            group_std = np.empty(n_cols, dtype=np.float64)

            for i in range(start, end):
                local_k = _compact_row_groups(
                    groups, i, n_cols, local_gids, ht_keys, ht_vals, ht_used, ht_mask
                )
                if local_k == 0:
                    for j in range(n_cols):
                        result[i, j] = np.nan
                    continue

                for j in range(n_cols):
                    gid = local_gids[j]
                    val = values[i, j]
                    if gid >= 0 and not np.isnan(val):
                        group_sum[gid] += val
                        group_count[gid] += 1

                for g in range(local_k):
                    if group_count[g] > 0:
                        group_mean[g] = group_sum[g] / group_count[g]
                    else:
                        group_mean[g] = np.nan

                for j in range(n_cols):
                    gid = local_gids[j]
                    val = values[i, j]
                    if gid >= 0 and not np.isnan(val):
                        diff = val - group_mean[gid]
                        group_sum_sq_dev[gid] += diff * diff

                for g in range(local_k):
                    if group_count[g] > 0:
                        group_std[g] = np.sqrt(group_sum_sq_dev[g] / group_count[g])
                    else:
                        group_std[g] = np.nan

                for j in range(n_cols):
                    gid = local_gids[j]
                    val = values[i, j]
                    if gid >= 0 and not np.isnan(val):
                        std = group_std[gid]
                        if std > 0:
                            result[i, j] = (val - group_mean[gid]) / std
                        else:
                            result[i, j] = np.nan
                    else:
                        result[i, j] = np.nan

                for g in range(local_k):
                    group_sum[g] = 0.0
                    group_sum_sq_dev[g] = 0.0
                    group_count[g] = 0

    return result


@njit(cache=True, parallel=True)
def group_scale_rows(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Min-max scale within groups to [0, 1], row by row."""
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return result

    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)

        chunk_max_gid = -1
        for i in range(start, end):
            for j in range(n_cols):
                gid = groups[i, j]
                if gid > chunk_max_gid:
                    chunk_max_gid = gid

        if chunk_max_gid < 0:
            for i in range(start, end):
                for j in range(n_cols):
                    result[i, j] = np.nan
            continue

        if chunk_max_gid < n_cols:
            cap = chunk_max_gid + 1
            group_min = np.full(cap, np.inf, dtype=np.float64)
            group_max = np.full(cap, -np.inf, dtype=np.float64)

            for i in range(start, end):
                max_gid = -1
                for j in range(n_cols):
                    gid = groups[i, j]
                    if gid > max_gid:
                        max_gid = gid
                    val = values[i, j]
                    if gid >= 0 and not np.isnan(val):
                        if val < group_min[gid]:
                            group_min[gid] = val
                        if val > group_max[gid]:
                            group_max[gid] = val

                if max_gid < 0:
                    for j in range(n_cols):
                        result[i, j] = np.nan
                    continue

                n_groups = max_gid + 1
                for j in range(n_cols):
                    gid = groups[i, j]
                    val = values[i, j]
                    if gid >= 0 and not np.isnan(val):
                        rng = group_max[gid] - group_min[gid]
                        if rng > 0:
                            result[i, j] = (val - group_min[gid]) / rng
                        else:
                            result[i, j] = np.nan
                    else:
                        result[i, j] = np.nan

                for g in range(n_groups):
                    group_min[g] = np.inf
                    group_max[g] = -np.inf
        else:
            ht_size = _next_pow2(2 * n_cols)
            ht_mask = ht_size - 1
            ht_keys = np.full(ht_size, -1, dtype=np.int32)
            ht_vals = np.empty(ht_size, dtype=np.int32)
            ht_used = np.empty(n_cols, dtype=np.int32)
            local_gids = np.empty(n_cols, dtype=np.int32)
            group_min = np.full(n_cols, np.inf, dtype=np.float64)
            group_max = np.full(n_cols, -np.inf, dtype=np.float64)

            for i in range(start, end):
                local_k = _compact_row_groups(
                    groups, i, n_cols, local_gids, ht_keys, ht_vals, ht_used, ht_mask
                )
                if local_k == 0:
                    for j in range(n_cols):
                        result[i, j] = np.nan
                    continue

                for j in range(n_cols):
                    gid = local_gids[j]
                    val = values[i, j]
                    if gid >= 0 and not np.isnan(val):
                        if val < group_min[gid]:
                            group_min[gid] = val
                        if val > group_max[gid]:
                            group_max[gid] = val

                for j in range(n_cols):
                    gid = local_gids[j]
                    val = values[i, j]
                    if gid >= 0 and not np.isnan(val):
                        rng = group_max[gid] - group_min[gid]
                        if rng > 0:
                            result[i, j] = (val - group_min[gid]) / rng
                        else:
                            result[i, j] = np.nan
                    else:
                        result[i, j] = np.nan

                for g in range(local_k):
                    group_min[g] = np.inf
                    group_max[g] = -np.inf

    return result


@njit(cache=True, parallel=True)
def group_extreme_rows(values: np.ndarray, groups: np.ndarray, minimum: bool) -> np.ndarray:
    """Broadcast each group's finite minimum or maximum to its members."""
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return result

    default = np.inf if minimum else -np.inf
    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)

        chunk_max_gid = -1
        for i in range(start, end):
            for j in range(n_cols):
                gid = groups[i, j]
                if gid > chunk_max_gid:
                    chunk_max_gid = gid

        if chunk_max_gid < 0:
            for i in range(start, end):
                for j in range(n_cols):
                    result[i, j] = np.nan
            continue

        if chunk_max_gid < n_cols:
            cap = chunk_max_gid + 1
            extreme = np.full(cap, default, dtype=np.float64)

            for i in range(start, end):
                max_gid = -1
                for j in range(n_cols):
                    group, value = groups[i, j], values[i, j]
                    if group > max_gid:
                        max_gid = group
                    if group >= 0 and (value < extreme[group] if minimum else value > extreme[group]):
                        extreme[group] = value

                if max_gid < 0:
                    for j in range(n_cols):
                        result[i, j] = np.nan
                    continue

                n_groups = max_gid + 1
                for j in range(n_cols):
                    group = groups[i, j]
                    if group >= 0 and extreme[group] != default:
                        result[i, j] = extreme[group]
                    else:
                        result[i, j] = np.nan

                for g in range(n_groups):
                    extreme[g] = default
        else:
            ht_size = _next_pow2(2 * n_cols)
            ht_mask = ht_size - 1
            ht_keys = np.full(ht_size, -1, dtype=np.int32)
            ht_vals = np.empty(ht_size, dtype=np.int32)
            ht_used = np.empty(n_cols, dtype=np.int32)
            local_gids = np.empty(n_cols, dtype=np.int32)
            extreme = np.full(n_cols, default, dtype=np.float64)

            for i in range(start, end):
                local_k = _compact_row_groups(
                    groups, i, n_cols, local_gids, ht_keys, ht_vals, ht_used, ht_mask
                )
                if local_k == 0:
                    for j in range(n_cols):
                        result[i, j] = np.nan
                    continue

                for j in range(n_cols):
                    group, value = local_gids[j], values[i, j]
                    if group >= 0 and (value < extreme[group] if minimum else value > extreme[group]):
                        extreme[group] = value

                for j in range(n_cols):
                    group = local_gids[j]
                    if group >= 0 and extreme[group] != default:
                        result[i, j] = extreme[group]
                    else:
                        result[i, j] = np.nan

                for g in range(local_k):
                    extreme[g] = default

    return result


@njit(cache=True)
def _rank_row_with_gids(
    values: np.ndarray,
    row: int,
    row_gids: np.ndarray,
    n_cols: int,
    n_groups: int,
    result: np.ndarray,
) -> None:
    """Rank finite values within dense local/global group IDs 0..n_groups-1 for one row."""
    group_count = np.zeros(n_groups, dtype=np.int32)
    for j in range(n_cols):
        gid = row_gids[j]
        val = values[row, j]
        if gid >= 0 and not np.isnan(val):
            group_count[gid] += 1

    group_start = np.zeros(n_groups + 1, dtype=np.int32)
    for g in range(n_groups):
        group_start[g + 1] = group_start[g] + group_count[g]

    total_valid = group_start[n_groups]
    if total_valid == 0:
        for j in range(n_cols):
            result[row, j] = np.nan
        return

    group_vals = np.empty(total_valid, dtype=np.float64)
    group_cols = np.empty(total_valid, dtype=np.int32)
    group_pos = np.zeros(n_groups, dtype=np.int32)

    for j in range(n_cols):
        gid = row_gids[j]
        val = values[row, j]
        if gid >= 0 and not np.isnan(val):
            pos = group_start[gid] + group_pos[gid]
            group_vals[pos] = val
            group_cols[pos] = j
            group_pos[gid] += 1

    for g in range(n_groups):
        start = group_start[g]
        end = group_start[g + 1]
        count = end - start

        if count == 0:
            continue
        elif count == 1:
            result[row, group_cols[start]] = 0.5
            continue

        group_slice_vals = group_vals[start:end]
        group_slice_cols = group_cols[start:end]

        if count <= 32:
            for k in range(1, count):
                key_val = group_slice_vals[k]
                key_col = group_slice_cols[k]
                m = k - 1
                while m >= 0 and group_slice_vals[m] > key_val:
                    group_slice_vals[m + 1] = group_slice_vals[m]
                    group_slice_cols[m + 1] = group_slice_cols[m]
                    m -= 1
                group_slice_vals[m + 1] = key_val
                group_slice_cols[m + 1] = key_col

            for k in range(count):
                col = group_slice_cols[k]
                result[row, col] = k / (count - 1)
        else:
            order = np.argsort(group_slice_vals, kind="mergesort")
            for k in range(count):
                col = group_slice_cols[order[k]]
                result[row, col] = k / (count - 1)

    for j in range(n_cols):
        gid = row_gids[j]
        if gid < 0 or np.isnan(values[row, j]):
            result[row, j] = np.nan


@njit(cache=True, parallel=True)
def group_rank_rows(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Rank within groups normalized to [0, 1], row by row.

    Optimized using sort-based ranking: O(n_rows × n_cols × log(n_cols))
    instead of O(n_rows × n_cols²).
    """
    n_rows, n_cols = values.shape
    result = np.empty_like(values)
    if n_rows == 0 or n_cols == 0:
        return result

    for i in prange(n_rows):
        max_gid = -1
        for j in range(n_cols):
            if groups[i, j] > max_gid:
                max_gid = groups[i, j]

        if max_gid < 0:
            for j in range(n_cols):
                result[i, j] = np.nan
            continue

        if max_gid < n_cols:
            _rank_row_with_gids(values, i, groups[i], n_cols, max_gid + 1, result)
        else:
            ht_size = _next_pow2(2 * n_cols)
            ht_mask = ht_size - 1
            ht_keys = np.full(ht_size, -1, dtype=np.int32)
            ht_vals = np.empty(ht_size, dtype=np.int32)
            ht_used = np.empty(n_cols, dtype=np.int32)
            local_gids = np.empty(n_cols, dtype=np.int32)
            local_k = _compact_row_groups(
                groups, i, n_cols, local_gids, ht_keys, ht_vals, ht_used, ht_mask
            )
            if local_k == 0:
                for j in range(n_cols):
                    result[i, j] = np.nan
            else:
                _rank_row_with_gids(values, i, local_gids, n_cols, local_k, result)

    return result


@njit(cache=True)
def _group_rank_gauss_row_with_gids(
    values: np.ndarray,
    row: int,
    row_gids: np.ndarray,
    n_cols: int,
    n_groups: int,
    method: int,
    result: np.ndarray,
) -> None:
    """Tie-averaged normal quantile within dense group IDs 0..n_groups-1 for one row."""
    group_count = np.zeros(n_groups, dtype=np.int32)
    for j in range(n_cols):
        gid = row_gids[j]
        val = values[row, j]
        if gid >= 0 and np.isfinite(val):
            group_count[gid] += 1

    group_start = np.zeros(n_groups + 1, dtype=np.int32)
    for g in range(n_groups):
        group_start[g + 1] = group_start[g] + group_count[g]

    total_valid = group_start[n_groups]
    if total_valid == 0:
        for j in range(n_cols):
            result[row, j] = np.nan
        return

    group_vals = np.empty(total_valid, dtype=np.float64)
    group_cols = np.empty(total_valid, dtype=np.int32)
    group_pos = np.zeros(n_groups, dtype=np.int32)

    for j in range(n_cols):
        gid = row_gids[j]
        val = values[row, j]
        if gid >= 0 and np.isfinite(val):
            pos = group_start[gid] + group_pos[gid]
            group_vals[pos] = val
            group_cols[pos] = j
            group_pos[gid] += 1

    for g in range(n_groups):
        start = group_start[g]
        end = group_start[g + 1]
        count = end - start

        if count == 0:
            continue
        elif count == 1:
            result[row, group_cols[start]] = 0.0
            continue

        group_slice_vals = group_vals[start:end]
        group_slice_cols = group_cols[start:end]
        n_f = float(count)

        if count <= 32:
            for k in range(1, count):
                key_val = group_slice_vals[k]
                key_col = group_slice_cols[k]
                m = k - 1
                while m >= 0 and group_slice_vals[m] > key_val:
                    group_slice_vals[m + 1] = group_slice_vals[m]
                    group_slice_cols[m + 1] = group_slice_cols[m]
                    m -= 1
                group_slice_vals[m + 1] = key_val
                group_slice_cols[m + 1] = key_col

            s = 0
            while s < count:
                e = s + 1
                val = group_slice_vals[s]
                while e < count and group_slice_vals[e] == val:
                    e += 1
                avg_r = 0.5 * (s + e + 1)
                p = (avg_r - 0.375) / (n_f + 0.25) if method == 0 else avg_r / (n_f + 1.0)
                score = norm_inv_cdf(p)
                for m in range(s, e):
                    result[row, group_slice_cols[m]] = score
                s = e
        else:
            order = np.argsort(group_slice_vals, kind="mergesort")
            s = 0
            while s < count:
                e = s + 1
                val = group_slice_vals[order[s]]
                while e < count and group_slice_vals[order[e]] == val:
                    e += 1
                avg_r = 0.5 * (s + e + 1)
                p = (avg_r - 0.375) / (n_f + 0.25) if method == 0 else avg_r / (n_f + 1.0)
                score = norm_inv_cdf(p)
                for m in range(s, e):
                    result[row, group_slice_cols[order[m]]] = score
                s = e

    for j in range(n_cols):
        gid = row_gids[j]
        if gid < 0 or not np.isfinite(values[row, j]):
            result[row, j] = np.nan


@njit(cache=True, parallel=True, nogil=True)
def group_rank_gauss_rows(
    values: np.ndarray,
    groups: np.ndarray,
    method: int,
) -> np.ndarray:
    """Within-group tie-averaged normal quantile (0=Blom, 1=Van der Waerden)."""
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return result

    for i in prange(n_rows):
        max_gid = -1
        for j in range(n_cols):
            if groups[i, j] > max_gid:
                max_gid = groups[i, j]

        if max_gid < 0:
            for j in range(n_cols):
                result[i, j] = np.nan
            continue

        if max_gid < n_cols:
            _group_rank_gauss_row_with_gids(values, i, groups[i], n_cols, max_gid + 1, method, result)
        else:
            ht_size = _next_pow2(2 * n_cols)
            ht_mask = ht_size - 1
            ht_keys = np.full(ht_size, -1, dtype=np.int32)
            ht_vals = np.empty(ht_size, dtype=np.int32)
            ht_used = np.empty(n_cols, dtype=np.int32)
            local_gids = np.empty(n_cols, dtype=np.int32)
            local_k = _compact_row_groups(
                groups, i, n_cols, local_gids, ht_keys, ht_vals, ht_used, ht_mask
            )
            if local_k == 0:
                for j in range(n_cols):
                    result[i, j] = np.nan
            else:
                _group_rank_gauss_row_with_gids(values, i, local_gids, n_cols, local_k, method, result)

    return result


@njit(cache=True)
def _group_robust_zscore_row_with_gids(
    values: np.ndarray,
    row: int,
    row_gids: np.ndarray,
    n_cols: int,
    n_groups: int,
    limit: float,
    result: np.ndarray,
) -> None:
    """Within-group MAD robust z-score with IQR -> std -> 0 fallback for one row."""
    apply_limit = limit > 0.0
    group_count = np.zeros(n_groups, dtype=np.int32)
    for j in range(n_cols):
        gid = row_gids[j]
        val = values[row, j]
        if gid >= 0 and np.isfinite(val):
            group_count[gid] += 1

    group_start = np.zeros(n_groups + 1, dtype=np.int32)
    for g in range(n_groups):
        group_start[g + 1] = group_start[g] + group_count[g]

    total_valid = group_start[n_groups]
    if total_valid == 0:
        for j in range(n_cols):
            result[row, j] = np.nan
        return

    group_vals = np.empty(total_valid, dtype=np.float64)
    group_cols = np.empty(total_valid, dtype=np.int32)
    group_pos = np.zeros(n_groups, dtype=np.int32)

    for j in range(n_cols):
        gid = row_gids[j]
        val = values[row, j]
        if gid >= 0 and np.isfinite(val):
            pos = group_start[gid] + group_pos[gid]
            group_vals[pos] = val
            group_cols[pos] = j
            group_pos[gid] += 1

    sorted_buf = np.empty(total_valid, dtype=np.float64)
    abs_dev = np.empty(total_valid, dtype=np.float64)

    for g in range(n_groups):
        start = group_start[g]
        end = group_start[g + 1]
        count = end - start

        if count == 0:
            continue
        elif count == 1:
            result[row, group_cols[start]] = 0.0
            continue

        for k in range(count):
            sorted_buf[k] = group_vals[start + k]
        sorted_buf[:count].sort()
        med, scale = _robust_median_and_scale(sorted_buf, abs_dev, count)

        if scale <= 1e-12:
            for k in range(count):
                result[row, group_cols[start + k]] = 0.0
        else:
            for k in range(count):
                z = (group_vals[start + k] - med) / scale
                if apply_limit:
                    if z < -limit:
                        z = -limit
                    elif z > limit:
                        z = limit
                result[row, group_cols[start + k]] = z

    for j in range(n_cols):
        gid = row_gids[j]
        if gid < 0 or not np.isfinite(values[row, j]):
            result[row, j] = np.nan


@njit(cache=True, parallel=True, nogil=True)
def group_robust_zscore_rows(
    values: np.ndarray,
    groups: np.ndarray,
    limit: float,
) -> np.ndarray:
    """Within-group MAD robust z-score with IQR -> std -> 0 fallback, row by row."""
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return result

    for i in prange(n_rows):
        max_gid = -1
        for j in range(n_cols):
            if groups[i, j] > max_gid:
                max_gid = groups[i, j]

        if max_gid < 0:
            for j in range(n_cols):
                result[i, j] = np.nan
            continue

        if max_gid < n_cols:
            _group_robust_zscore_row_with_gids(values, i, groups[i], n_cols, max_gid + 1, limit, result)
        else:
            ht_size = _next_pow2(2 * n_cols)
            ht_mask = ht_size - 1
            ht_keys = np.full(ht_size, -1, dtype=np.int32)
            ht_vals = np.empty(ht_size, dtype=np.int32)
            ht_used = np.empty(n_cols, dtype=np.int32)
            local_gids = np.empty(n_cols, dtype=np.int32)
            local_k = _compact_row_groups(
                groups, i, n_cols, local_gids, ht_keys, ht_vals, ht_used, ht_mask
            )
            if local_k == 0:
                for j in range(n_cols):
                    result[i, j] = np.nan
            else:
                _group_robust_zscore_row_with_gids(values, i, local_gids, n_cols, local_k, limit, result)

    return result


@njit(cache=True, parallel=True)
def group_mean_rows(
    values: np.ndarray,
    weights: np.ndarray,
    groups: np.ndarray,
) -> np.ndarray:
    """Weighted mean within groups, broadcast to all members, row by row."""
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return result

    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size

    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_rows)

        chunk_max_gid = -1
        for i in range(start, end):
            for j in range(n_cols):
                gid = groups[i, j]
                if gid > chunk_max_gid:
                    chunk_max_gid = gid

        if chunk_max_gid < 0:
            for i in range(start, end):
                for j in range(n_cols):
                    result[i, j] = np.nan
            continue

        if chunk_max_gid < n_cols:
            cap = chunk_max_gid + 1
            weighted_sum = np.zeros(cap, dtype=np.float64)
            weight_sum = np.zeros(cap, dtype=np.float64)
            group_mean = np.empty(cap, dtype=np.float64)

            for i in range(start, end):
                max_gid = -1
                for j in range(n_cols):
                    gid = groups[i, j]
                    if gid > max_gid:
                        max_gid = gid
                    val = values[i, j]
                    w = weights[i, j]
                    if gid >= 0 and not np.isnan(val) and not np.isnan(w):
                        weighted_sum[gid] += val * w
                        weight_sum[gid] += w

                if max_gid < 0:
                    for j in range(n_cols):
                        result[i, j] = np.nan
                    continue

                n_groups = max_gid + 1
                for g in range(n_groups):
                    if weight_sum[g] > 0:
                        group_mean[g] = weighted_sum[g] / weight_sum[g]
                    else:
                        group_mean[g] = np.nan

                for j in range(n_cols):
                    gid = groups[i, j]
                    if gid >= 0:
                        result[i, j] = group_mean[gid]
                    else:
                        result[i, j] = np.nan

                for g in range(n_groups):
                    weighted_sum[g] = 0.0
                    weight_sum[g] = 0.0
        else:
            ht_size = _next_pow2(2 * n_cols)
            ht_mask = ht_size - 1
            ht_keys = np.full(ht_size, -1, dtype=np.int32)
            ht_vals = np.empty(ht_size, dtype=np.int32)
            ht_used = np.empty(n_cols, dtype=np.int32)
            local_gids = np.empty(n_cols, dtype=np.int32)
            weighted_sum = np.zeros(n_cols, dtype=np.float64)
            weight_sum = np.zeros(n_cols, dtype=np.float64)
            group_mean = np.empty(n_cols, dtype=np.float64)

            for i in range(start, end):
                local_k = _compact_row_groups(
                    groups, i, n_cols, local_gids, ht_keys, ht_vals, ht_used, ht_mask
                )
                if local_k == 0:
                    for j in range(n_cols):
                        result[i, j] = np.nan
                    continue

                for j in range(n_cols):
                    gid = local_gids[j]
                    val = values[i, j]
                    w = weights[i, j]
                    if gid >= 0 and not np.isnan(val) and not np.isnan(w):
                        weighted_sum[gid] += val * w
                        weight_sum[gid] += w

                for g in range(local_k):
                    if weight_sum[g] > 0:
                        group_mean[g] = weighted_sum[g] / weight_sum[g]
                    else:
                        group_mean[g] = np.nan

                for j in range(n_cols):
                    gid = local_gids[j]
                    if gid >= 0:
                        result[i, j] = group_mean[gid]
                    else:
                        result[i, j] = np.nan

                for g in range(local_k):
                    weighted_sum[g] = 0.0
                    weight_sum[g] = 0.0

    return result


GROUP_BACKFILL_MIN_GROUPS = 4096
"""Floor of the group_backfill cardinality cap (the cap is ``max(n_cols, GROUP_BACKFILL_MIN_GROUPS)``)."""
GROUP_BACKFILL_CELL_BYTES = 16
"""Bytes per (row, group) cell of the group_backfill prefix tables: float64 cum_sum + intp cum_count."""
GROUP_BACKFILL_DEFAULT_TABLE_BYTES = 256 * 1024 * 1024


@njit(cache=True, parallel=True)
def group_backfill_kernel(
    values: np.ndarray,
    groups: np.ndarray,
    d: int,
    std: float,
    min_groups: int = GROUP_BACKFILL_MIN_GROUPS,
    max_table_cells: int = GROUP_BACKFILL_DEFAULT_TABLE_BYTES // GROUP_BACKFILL_CELL_BYTES,
) -> np.ndarray:
    """Fill missing values using each group's time-ordered history.

    ``min_groups``/``max_table_cells`` bound the prefix tables (``(n_rows + 1) * n_groups`` cells); callers pass the
    configured limits so the Python-side guard and the kernel never disagree.
    """
    if d < 1:
        raise ValueError("rolling window must be positive")
    n_rows, n_cols = values.shape
    result = values.copy()
    if n_rows == 0 or n_cols == 0:
        return result

    # Find max group id
    max_gid = -1
    for i in range(n_rows):
        for j in range(n_cols):
            if groups[i, j] > max_gid:
                max_gid = groups[i, j]
    if max_gid < 0:
        return result
    n_groups = max_gid + 1

    max_groups = n_cols if n_cols > min_groups else min_groups
    if n_groups > max_groups:
        raise ValueError("group_backfill group cardinality exceeds maximum allowed limit")
    if np.int64(n_rows + 1) * np.int64(n_groups) > np.int64(max_table_cells):
        raise ValueError("group_backfill prefix table exceeds maximum memory budget")

    cum_sum = np.zeros((n_rows + 1, n_groups), dtype=np.float64)
    cum_count = np.zeros((n_rows + 1, n_groups), dtype=np.intp)
    for i in range(n_rows):
        for j in range(n_cols):
            gid = groups[i, j]
            val = values[i, j]
            if gid >= 0 and not np.isnan(val):
                cum_sum[i + 1, gid] += val
                cum_count[i + 1, gid] += 1
        for gid in range(n_groups):
            cum_sum[i + 1, gid] = cum_sum[i, gid] + cum_sum[i + 1, gid]
            cum_count[i + 1, gid] += cum_count[i, gid]

    # Prefix counts address a slice within each group. Appending in (row, column) order
    # keeps the clipping sum in its original order, including when group membership changes.
    offsets = np.empty(n_groups + 1, dtype=np.intp)
    offsets[0] = 0
    for gid in range(n_groups):
        offsets[gid + 1] = offsets[gid] + cum_count[n_rows, gid]
    history = np.empty(offsets[-1], dtype=np.float64)
    next_value = offsets[:-1].copy()
    for i in range(n_rows):
        for j in range(n_cols):
            gid = groups[i, j]
            val = values[i, j]
            if gid >= 0 and not np.isnan(val):
                history[next_value[gid]] = val
                next_value[gid] += 1

    # Process rows in parallel
    for i in prange(n_rows):
        start_row = 0 if d > i + 1 else i - d + 1

        # Identify groups with NaNs in this row
        groups_with_nan = np.zeros(n_groups, dtype=np.int32)
        for j in range(n_cols):
            if np.isnan(values[i, j]):
                gid = groups[i, j]
                if gid >= 0:
                    groups_with_nan[gid] = 1

        # Compute winsorized mean once per group (not per NaN)
        winsorized_mean = np.full(n_groups, np.nan, dtype=np.float64)

        for gid in range(n_groups):
            if groups_with_nan[gid] == 0:
                continue

            # O(1) window mean & count using prefix sums
            win_sum = cum_sum[i + 1, gid] - cum_sum[start_row, gid]
            win_count = cum_count[i + 1, gid] - cum_count[start_row, gid]

            if win_count == 0:
                continue

            mean = win_sum / win_count
            if win_count == 1:
                winsorized_mean[gid] = mean
                continue

            first = offsets[gid] + cum_count[start_row, gid]
            last = offsets[gid] + cum_count[i + 1, gid]
            sum_sq_dev = 0.0
            for position in range(first, last):
                diff = history[position] - mean
                sum_sq_dev += diff * diff
            variance = sum_sq_dev / win_count
            if variance <= 0:
                winsorized_mean[gid] = mean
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

            winsorized_mean[gid] = clipped_sum / win_count

        # Fill all NaNs in this row using cached winsorized means
        for j in range(n_cols):
            if np.isnan(values[i, j]):
                gid = groups[i, j]
                if gid >= 0:
                    result[i, j] = winsorized_mean[gid]

    return result


# ============================================================================
# Cross-sectional kernels
# ============================================================================


@njit(cache=True, parallel=True, nogil=True)
def quantile_transform_2d(
    values: np.ndarray,
    driver: int,
    sigma: float,
) -> np.ndarray:
    """Quantile transformation for 2D array (rows × cols).

    Args:
        values: 2D array of values
        driver: 0=gaussian, 1=uniform, 2=cauchy
        sigma: Scale parameter

    Returns:
        Transformed values
    """
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)

    for i in prange(n_rows):
        row = values[i]
        out = result[i]

        # Count finite values and mark non-finite as NaN
        valid_count = 0
        for j in range(n_cols):
            if np.isfinite(row[j]):
                valid_count += 1
            else:
                out[j] = np.nan

        if valid_count <= 1:
            for j in range(n_cols):
                if np.isfinite(row[j]):
                    out[j] = 0.0
            continue

        # Extract finite values and their indices
        valid_vals = np.empty(valid_count, dtype=np.float64)
        valid_idx = np.empty(valid_count, dtype=np.int64)
        k = 0
        for j in range(n_cols):
            if np.isfinite(row[j]):
                valid_vals[k] = row[j]
                valid_idx[k] = j
                k += 1

        # Tie-averaged ranks (permutation-invariant across equal values)
        order = np.argsort(valid_vals, kind="mergesort")
        ranks = np.empty(valid_count, dtype=np.float64)
        start = 0
        while start < valid_count:
            end = start + 1
            val = valid_vals[order[start]]
            while end < valid_count and valid_vals[order[end]] == val:
                end += 1
            avg_rank = 0.5 * (start + end - 1)
            for m in range(start, end):
                ranks[order[m]] = avg_rank
            start = end

        # Normalize to [0, 1] and shift to [1/N, 1-1/N]
        n = float(valid_count)
        for k in range(valid_count):
            r = ranks[k] / (n - 1.0)  # [0, 1]
            shifted = 1.0 / n + r * (1.0 - 2.0 / n)  # [1/N, 1-1/N]

            # Apply inverse CDF
            if driver == 0:  # gaussian
                transformed = norm_inv_cdf(shifted) * sigma
            elif driver == 1:  # uniform
                transformed = (shifted - 0.5) * 2.0 * sigma
            else:  # cauchy
                transformed = np.tan(np.pi * (shifted - 0.5)) * sigma

            out[valid_idx[k]] = transformed

    return result


@njit(parallel=True, cache=True, nogil=True)
def clean_inf_and_mask_f64(values: np.ndarray, mask: np.ndarray) -> None:
    """In-place replace +-inf and non-member cells with NaN on C-contiguous arrays."""
    n_rows, n_cols = values.shape
    for i in prange(n_rows):
        for j in range(n_cols):
            if not mask[i, j] or np.isinf(values[i, j]):
                values[i, j] = np.nan


@njit(cache=True, parallel=True, nogil=True)
def zscore_rows(values: np.ndarray) -> np.ndarray:
    """Row-wise z-score using two-pass centered variance (ddof=0)."""
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)

    for i in prange(n_rows):
        row = values[i]
        out = result[i]

        total = 0.0
        count = 0
        for j in range(n_cols):
            val = row[j]
            if not np.isnan(val):
                total += val
                count += 1

        if count == 0:
            for j in range(n_cols):
                out[j] = np.nan
            continue

        mean = total / count
        sq = 0.0
        for j in range(n_cols):
            val = row[j]
            if not np.isnan(val):
                diff = val - mean
                sq += diff * diff

        std = np.sqrt(sq / count)
        if std == 0.0:
            for j in range(n_cols):
                out[j] = np.nan
            continue

        for j in range(n_cols):
            val = row[j]
            if np.isnan(val):
                out[j] = np.nan
            else:
                out[j] = (val - mean) / std

    return result


@njit(cache=True, parallel=True, nogil=True)
def scale_symmetric_rows(values: np.ndarray, scale_factor: float) -> np.ndarray:
    """Row-wise symmetric scaling so sum(abs(x)) equals scale_factor."""
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)

    for i in prange(n_rows):
        row = values[i]
        out = result[i]

        abs_sum = 0.0
        for j in range(n_cols):
            val = row[j]
            if not np.isnan(val):
                abs_sum += abs(val)

        if abs_sum == 0.0:
            for j in range(n_cols):
                out[j] = np.nan
            continue

        for j in range(n_cols):
            val = row[j]
            if np.isnan(val):
                out[j] = np.nan
            else:
                out[j] = val * scale_factor / abs_sum

    return result


@njit(cache=True, parallel=True, nogil=True)
def scale_asymmetric_rows(
    values: np.ndarray,
    longscale: float,
    shortscale: float,
) -> np.ndarray:
    """Row-wise asymmetric scaling of positive and negative entries."""
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)

    for i in prange(n_rows):
        row = values[i]
        out = result[i]

        long_sum = 0.0
        short_sum = 0.0
        for j in range(n_cols):
            val = row[j]
            if val > 0.0:
                long_sum += val
            elif val < 0.0:
                short_sum -= val

        long_factor = longscale / long_sum if long_sum > 0.0 else 0.0
        short_factor = shortscale / short_sum if short_sum > 0.0 else 0.0

        for j in range(n_cols):
            val = row[j]
            if np.isnan(val):
                out[j] = np.nan
            elif val > 0.0:
                out[j] = val * long_factor
            elif val < 0.0:
                out[j] = val * short_factor
            else:
                out[j] = 0.0

    return result


@njit(cache=True, parallel=True, nogil=True)
def normalize_rows(
    values: np.ndarray,
    use_std: bool,
    limit: float,
) -> np.ndarray:
    """Row-wise mean subtraction with optional two-pass std division and clipping."""
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)
    apply_limit = limit > 0.0

    for i in prange(n_rows):
        row = values[i]
        out = result[i]

        total = 0.0
        count = 0
        for j in range(n_cols):
            val = row[j]
            if not np.isnan(val):
                total += val
                count += 1

        if count == 0:
            for j in range(n_cols):
                out[j] = np.nan
            continue

        mean = total / count
        if use_std:
            sq = 0.0
            for j in range(n_cols):
                val = row[j]
                if not np.isnan(val):
                    diff = val - mean
                    sq += diff * diff

            std = np.sqrt(sq / count)
            if std == 0.0:
                for j in range(n_cols):
                    out[j] = np.nan
                continue

            for j in range(n_cols):
                val = row[j]
                if np.isnan(val):
                    out[j] = np.nan
                else:
                    v = (val - mean) / std
                    if apply_limit:
                        if v < -limit:
                            v = -limit
                        elif v > limit:
                            v = limit
                    out[j] = v
        else:
            for j in range(n_cols):
                val = row[j]
                if np.isnan(val):
                    out[j] = np.nan
                else:
                    v = val - mean
                    if apply_limit:
                        if v < -limit:
                            v = -limit
                        elif v > limit:
                            v = limit
                    out[j] = v

    return result


@njit(cache=True, parallel=True, nogil=True)
def winsorize_rows(values: np.ndarray, std_mult: float) -> np.ndarray:
    """Row-wise winsorization to [mean - std_mult * sd, mean + std_mult * sd]."""
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)

    for i in prange(n_rows):
        row = values[i]
        out = result[i]

        total = 0.0
        count = 0
        for j in range(n_cols):
            val = row[j]
            if not np.isnan(val):
                total += val
                count += 1

        if count == 0:
            for j in range(n_cols):
                out[j] = np.nan
            continue

        mean = total / count
        sq = 0.0
        for j in range(n_cols):
            val = row[j]
            if not np.isnan(val):
                diff = val - mean
                sq += diff * diff

        sd = np.sqrt(sq / count)
        lower = mean - std_mult * sd
        upper = mean + std_mult * sd

        for j in range(n_cols):
            val = row[j]
            if np.isnan(val):
                out[j] = np.nan
            else:
                if val < lower:
                    val = lower
                if val > upper:
                    val = upper
                out[j] = val

    return result


@njit(cache=True, parallel=True, nogil=True)
def scale_down_rows(values: np.ndarray, constant: float) -> np.ndarray:
    """Row-wise min-max scaling to [0, 1] followed by subtracting constant."""
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)

    for i in prange(n_rows):
        row = values[i]
        out = result[i]

        low = np.inf
        high = -np.inf
        for j in range(n_cols):
            val = row[j]
            if not np.isnan(val):
                if val < low:
                    low = val
                if val > high:
                    high = val

        spread = high - low
        if not (spread > 0.0):
            for j in range(n_cols):
                out[j] = np.nan
            continue

        for j in range(n_cols):
            val = row[j]
            if np.isnan(val):
                out[j] = np.nan
            else:
                out[j] = (val - low) / spread - constant

    return result


@njit(cache=True, parallel=True, nogil=True)
def vector_neut_rows(values: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Remove row-wise projection of values onto direction over jointly finite entries."""
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)

    for i in prange(n_rows):
        v_row = values[i]
        d_row = direction[i]
        out = result[i]

        denom = 0.0
        dot = 0.0
        for j in range(n_cols):
            v = v_row[j]
            d = d_row[j]
            if not np.isnan(v) and not np.isnan(d):
                denom += d * d
                dot += v * d

        proj = dot / denom if denom > 0.0 else 0.0

        for j in range(n_cols):
            v = v_row[j]
            d = d_row[j]
            if np.isnan(v) or np.isnan(d):
                out[j] = np.nan
            else:
                out[j] = v - proj * d

    return result


@njit(cache=True, parallel=True, nogil=True)
def bucket_rows(
    values: np.ndarray,
    start: float,
    end: float,
    step: float,
) -> np.ndarray:
    """Assign finite values to discrete bucket lower bounds clipped to [start, end - step]."""
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)
    upper = end - step

    for i in prange(n_rows):
        row = values[i]
        out = result[i]

        for j in range(n_cols):
            val = row[j]
            if np.isnan(val):
                out[j] = np.nan
            else:
                b = np.floor((val - start) / step) * step + start
                if b < start:
                    b = start
                if b > upper:
                    b = upper
                out[j] = b

    return result


@njit(cache=True, parallel=True, nogil=True)
def rank_gauss_rows(values: np.ndarray, method: int) -> np.ndarray:
    """Row-wise tie-averaged rank mapped through standard normal inverse CDF.

    Args:
        values: 2D array (rows x cols)
        method: 0=Blom (r - 0.375) / (N + 0.25), 1=Van der Waerden r / (N + 1)
    """
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)

    for i in prange(n_rows):
        row = values[i]
        out = result[i]

        valid_count = 0
        for j in range(n_cols):
            if np.isfinite(row[j]):
                valid_count += 1
            else:
                out[j] = np.nan

        if valid_count <= 1:
            for j in range(n_cols):
                if np.isfinite(row[j]):
                    out[j] = 0.0
            continue

        valid_vals = np.empty(valid_count, dtype=np.float64)
        valid_idx = np.empty(valid_count, dtype=np.int64)
        k = 0
        for j in range(n_cols):
            if np.isfinite(row[j]):
                valid_vals[k] = row[j]
                valid_idx[k] = j
                k += 1

        order = np.argsort(valid_vals, kind="mergesort")
        n_f = float(valid_count)
        start = 0
        while start < valid_count:
            end = start + 1
            val = valid_vals[order[start]]
            while end < valid_count and valid_vals[order[end]] == val:
                end += 1
            avg_r = 0.5 * (start + end + 1)
            p = (avg_r - 0.375) / (n_f + 0.25) if method == 0 else avg_r / (n_f + 1.0)
            score = norm_inv_cdf(p)
            for m in range(start, end):
                out[valid_idx[order[m]]] = score
            start = end

    return result


@njit(cache=True, parallel=True, nogil=True)
def robust_zscore_rows(values: np.ndarray, limit: float) -> np.ndarray:
    """Row-wise MAD robust z-score with IQR -> std -> 0 fallback and +/-limit clipping."""
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)
    apply_limit = limit > 0.0

    for i in prange(n_rows):
        row = values[i]
        out = result[i]

        valid_count = 0
        for j in range(n_cols):
            if np.isfinite(row[j]):
                valid_count += 1
            else:
                out[j] = np.nan

        if valid_count == 0:
            continue
        if valid_count == 1:
            for j in range(n_cols):
                if np.isfinite(row[j]):
                    out[j] = 0.0
            continue

        sorted_vals = np.empty(valid_count, dtype=np.float64)
        abs_dev = np.empty(valid_count, dtype=np.float64)
        k = 0
        for j in range(n_cols):
            if np.isfinite(row[j]):
                sorted_vals[k] = row[j]
                k += 1

        sorted_vals.sort()
        med, scale = _robust_median_and_scale(sorted_vals, abs_dev, valid_count)

        if scale <= 1e-12:
            for j in range(n_cols):
                if np.isfinite(row[j]):
                    out[j] = 0.0
        else:
            for j in range(n_cols):
                if np.isfinite(row[j]):
                    z = (row[j] - med) / scale
                    if apply_limit:
                        if z < -limit:
                            z = -limit
                        elif z > limit:
                            z = limit
                    out[j] = z

    return result


@njit(cache=True, parallel=True, nogil=True)
def cs_winsorize_pct_rows(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """Row-wise percentile winsorization clipping finite entries to [Q(low), Q(high)]."""
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)

    for i in prange(n_rows):
        row = values[i]
        out = result[i]

        valid_count = 0
        for j in range(n_cols):
            if np.isfinite(row[j]):
                valid_count += 1
            else:
                out[j] = np.nan

        if valid_count == 0:
            continue
        if valid_count == 1:
            for j in range(n_cols):
                if np.isfinite(row[j]):
                    out[j] = row[j]
            continue

        sorted_vals = np.empty(valid_count, dtype=np.float64)
        k = 0
        for j in range(n_cols):
            if np.isfinite(row[j]):
                sorted_vals[k] = row[j]
                k += 1

        sorted_vals.sort()
        lo_bound = _sorted_percentile(sorted_vals, valid_count, low)
        hi_bound = _sorted_percentile(sorted_vals, valid_count, high)

        for j in range(n_cols):
            val = row[j]
            if np.isfinite(val):
                if val < lo_bound:
                    val = lo_bound
                elif val > hi_bound:
                    val = hi_bound
                out[j] = val

    return result


@njit(cache=True, parallel=True, nogil=True)
def inv_vol_scale_rows(
    values: np.ndarray,
    vol: np.ndarray,
    floor: float,
) -> np.ndarray:
    """Divide finite x by max(vol, floor) (median-imputing missing vol) and center row."""
    n_rows, n_cols = values.shape
    result = np.empty((n_rows, n_cols), dtype=np.float64)

    for i in prange(n_rows):
        row_x = values[i]
        row_v = vol[i]
        out = result[i]

        valid_count = 0
        vol_count = 0
        for j in range(n_cols):
            if np.isfinite(row_x[j]):
                valid_count += 1
                if np.isfinite(row_v[j]) and row_v[j] > 0.0:
                    vol_count += 1
            else:
                out[j] = np.nan

        if valid_count == 0:
            continue
        if valid_count == 1:
            for j in range(n_cols):
                if np.isfinite(row_x[j]):
                    out[j] = 0.0
            continue

        if vol_count > 0:
            v_buf = np.empty(vol_count, dtype=np.float64)
            k = 0
            for j in range(n_cols):
                if np.isfinite(row_x[j]) and np.isfinite(row_v[j]) and row_v[j] > 0.0:
                    v_buf[k] = row_v[j]
                    k += 1
            v_buf.sort()
            mid = vol_count // 2
            if vol_count % 2 == 1:
                v_med = v_buf[mid]
            else:
                v_med = 0.5 * (v_buf[mid - 1] + v_buf[mid])
            if v_med < floor:
                v_med = floor
        else:
            v_med = floor

        total = 0.0
        for j in range(n_cols):
            if np.isfinite(row_x[j]):
                v = row_v[j]
                if np.isfinite(v):
                    v_eff = v if v > floor else floor
                else:
                    v_eff = v_med
                s = row_x[j] / v_eff
                out[j] = s
                total += s

        mean = total / valid_count
        for j in range(n_cols):
            if np.isfinite(row_x[j]):
                out[j] -= mean

    return result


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


@njit(cache=True, inline="always")
def _resync_zscore_ring(
    win: np.ndarray,
    vj: np.ndarray,
    has_nulls: bool,
    mask: int,
    start: int,
    end: int,
) -> tuple[float, float, float]:
    """Exact two-pass centered mean, sum of squared deviations, and sample std (ddof=1) from ring buffer."""
    cnt = 0
    s = 0.0
    for k in range(start, end):
        if (not has_nulls) or vj[k]:
            s += win[k & mask]
            cnt += 1
    mean = s / cnt
    ss = 0.0
    max_adx = 0.0
    for k in range(start, end):
        if (not has_nulls) or vj[k]:
            dx = win[k & mask] - mean
            adx = abs(dx)
            if adx > max_adx:
                max_adx = adx
            ss += dx * dx
    if np.isfinite(ss):
        return mean, ss, np.sqrt(ss / (cnt - 1))
    if max_adx == 0.0 or not np.isfinite(max_adx):
        return mean, np.nan, np.nan
    inv_scale = 1.0 / max_adx
    ss_scaled = 0.0
    for k in range(start, end):
        if (not has_nulls) or vj[k]:
            ds = (win[k & mask] - mean) * inv_scale
            ss_scaled += ds * ds
    return mean, np.inf, max_adx * np.sqrt(ss_scaled / (cnt - 1))


@njit(parallel=True, cache=True, nogil=True, error_model="numpy")
def rolling_zscore_f64(
    values: np.ndarray,
    in_valid: np.ndarray,
    has_nulls: bool,
    d: int,
    n_threads: int,
    out: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-pass parallel rolling z-score (ddof=1, min_samples=2) safe for in-place out == values.

    Uses a single pre-allocated per-worker ring buffer (zero per-column heap allocations inside
    ``prange``), emits canonical Arrow validity bitmaps (trailing padding bits past ``n_rows`` are
    always 0), and preserves exact IEEE 754 / Polars division semantics on underflow.
    """
    n_cols, n_rows = values.shape
    n_bytes = (n_rows + 7) >> 3
    full_bytes = n_rows >> 3
    valid = np.empty((n_cols, n_bytes), dtype=np.uint8)
    null_counts = np.zeros(n_cols, dtype=np.int64)
    if n_rows == 0 or n_cols == 0:
        return valid, null_counts

    d_eff = d if d < n_rows else n_rows
    cap = _next_pow2(d_eff)
    mask = cap - 1
    resync_interval = max(d * 4, 64)
    n_chunks = n_threads if n_threads < n_cols else n_cols
    if n_chunks < 1:
        n_chunks = 1
    scratch = np.empty((n_chunks, cap), dtype=np.float64)

    for tid in prange(n_chunks):
        win = scratch[tid]
        j_start = (tid * n_cols) // n_chunks
        j_end = ((tid + 1) * n_cols) // n_chunks
        for j in range(j_start, j_end):
            xj = values[j]
            oj = out[j]
            vj = in_valid[j] if has_nulls else in_valid[0]
            nc = 0
            cnt = 0
            nonfinite = 0
            shift = 0.0
            has_shift = False
            sum_dx = 0.0
            sum_dx2 = 0.0
            peak_dx2 = 0.0
            need_resync = False
            steps = 0

            for byte_idx in range(n_bytes):
                base = byte_idx << 3
                end_i = base + 8 if byte_idx < full_bytes else n_rows
                vmask = np.uint8(0)

                for k in range(end_i - base):
                    i = base + k
                    start = i - d + 1 if i >= d else 0

                    if i >= d and ((not has_nulls) or vj[i - d]):
                        cnt -= 1
                        v_old = win[(i - d) & mask]
                        if np.isfinite(v_old):
                            dx_old = v_old - shift
                            sum_dx -= dx_old
                            sum_dx2 -= dx_old * dx_old
                        else:
                            nonfinite -= 1
                            if nonfinite == 0:
                                need_resync = True
                        if cnt == 0:
                            has_shift = False
                            sum_dx = 0.0
                            sum_dx2 = 0.0
                            peak_dx2 = 0.0
                            need_resync = False

                    if has_nulls and not vj[i]:
                        nc += 1
                        oj[i] = 0.0
                        continue

                    cnt += 1
                    v = xj[i]
                    win[i & mask] = v
                    if np.isfinite(v):
                        if not has_shift:
                            shift = v
                            has_shift = True
                            sum_dx = 0.0
                            sum_dx2 = 0.0
                            peak_dx2 = 0.0
                        else:
                            dx = v - shift
                            sum_dx += dx
                            sum_dx2 += dx * dx
                            if sum_dx2 > peak_dx2:
                                peak_dx2 = sum_dx2
                    else:
                        nonfinite += 1
                        need_resync = True

                    if cnt < 2:
                        nc += 1
                        oj[i] = 0.0
                    else:
                        vmask |= np.uint8(1 << k)
                        if nonfinite > 0:
                            oj[i] = np.nan
                        else:
                            steps += 1
                            if need_resync or steps >= resync_interval or not np.isfinite(sum_dx2):
                                mean, ss, std = _resync_zscore_ring(win, vj, has_nulls, mask, start, i + 1)
                                shift = mean
                                has_shift = True
                                sum_dx = 0.0
                                sum_dx2 = ss
                                peak_dx2 = ss
                                need_resync = False
                                steps = 0
                                oj[i] = (v - mean) / std
                            elif peak_dx2 == 0.0 and sum_dx == 0.0 and v == shift:
                                oj[i] = np.nan
                            else:
                                mean_dx = sum_dx / cnt
                                ss = sum_dx2 - sum_dx * mean_dx
                                if peak_dx2 == 0.0 or ss <= 1e-4 * peak_dx2:
                                    mean, ss, std = _resync_zscore_ring(win, vj, has_nulls, mask, start, i + 1)
                                    shift = mean
                                    has_shift = True
                                    sum_dx = 0.0
                                    sum_dx2 = ss
                                    peak_dx2 = ss
                                    steps = 0
                                    oj[i] = (v - mean) / std
                                else:
                                    mean = shift + mean_dx
                                    std = np.sqrt(ss / (cnt - 1))
                                    oj[i] = (v - mean) / std

                valid[j, byte_idx] = vmask
            null_counts[j] = nc

    return valid, null_counts
