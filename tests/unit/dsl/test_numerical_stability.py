"""Regression tests for numerical stability, inf recovery, NaN counting, and cache isolation."""
from __future__ import annotations

import numpy as np
import polars as pl

from alphalab.dsl import operators as ops


def test_single_inf_does_not_permanently_poison_rolling_kernels() -> None:
    """A single +/-inf must only invalidate overlapping windows, never subsequent ones."""
    n = 30
    x = np.arange(1.0, n + 1.0)
    y = np.sin(x) + 2.0
    x[5] = np.inf
    dates = [f"2026-01-{i + 1:02d}" for i in range(n)]
    df_x = pl.DataFrame({"Date": dates, "A": x})
    df_y = pl.DataFrame({"Date": dates, "A": y})

    for fn in (
        lambda: ops.ts_corr(df_x, df_y, 5),
        lambda: ops.ts_covariance(df_x, df_y, 5),
        lambda: ops.ts_regression(df_y, df_x, 5, lag=0, rettype=1),
        lambda: ops.ts_product(df_x, 5),
    ):
        arr = fn()["A"].to_numpy()
        assert np.all(np.isnan(arr[5:10])), "overlapping window with inf must be NaN"
        assert np.all(np.isfinite(arr[10:])), "windows after inf exits must recover cleanly"


def test_spike_does_not_cause_catastrophic_cancellation_after_exit() -> None:
    """A 1e12 outlier spike on large-level prices must not corrupt later corr/cov/regression."""
    n = 40
    x = np.full(n, 50_000.0) + np.sin(np.arange(n)) * 10.0
    y = np.full(n, 2_000.0) + np.cos(np.arange(n)) * 5.0
    x[10] = 1e12
    dates = [f"2026-02-{i + 1:02d}" for i in range(n)]
    df_x = pl.DataFrame({"Date": dates, "A": x})
    df_y = pl.DataFrame({"Date": dates, "A": y})

    c = ops.ts_corr(df_x, df_y, 5)["A"].to_numpy()[29]
    cov = ops.ts_covariance(df_x, df_y, 5)["A"].to_numpy()[29]
    beta = ops.ts_regression(df_y, df_x, 5, lag=0, rettype=1)["A"].to_numpy()[29]

    true_c = float(np.corrcoef(x[25:30], y[25:30])[0, 1])
    true_cov = float(np.cov(x[25:30], y[25:30], ddof=0)[0, 1])
    true_beta = true_cov / float(np.var(x[25:30]))

    assert abs(float(c) - true_c) < 1e-10
    assert abs(float(cov) - true_cov) < 1e-9
    assert abs(float(beta) - true_beta) < 1e-10


def test_finite_square_overflow_recovers_cleanly_after_exit() -> None:
    """A finite value whose square overflows float64 (1e200^2 -> inf) must not poison later windows."""
    n = 30
    x = np.linspace(1.0, 30.0, n)
    y = np.sin(x) + 2.0
    x[5] = 1e200
    dates = [f"2026-03-{i + 1:02d}" for i in range(n)]
    df_x = pl.DataFrame({"Date": dates, "A": x})
    df_y = pl.DataFrame({"Date": dates, "A": y})

    c = ops.ts_corr(df_x, df_y, 5)["A"].to_numpy()
    cov = ops.ts_covariance(df_x, df_y, 5)["A"].to_numpy()
    beta = ops.ts_regression(df_y, df_x, 5, lag=0, rettype=1)["A"].to_numpy()

    assert np.all(np.isfinite(c[10:]))
    assert np.all(np.isfinite(cov[10:]))
    assert np.all(np.isfinite(beta[10:]))
    true_c = float(np.corrcoef(x[15:20], y[15:20])[0, 1])
    assert abs(float(c[19]) - true_c) < 1e-10


def test_ts_count_nans_counts_both_null_and_float_nan() -> None:
    """Float NaNs emitted by Numba operators must be counted alongside Polars nulls."""
    dates = [f"2026-01-{i + 1:02d}" for i in range(6)]
    df = pl.DataFrame(
        {
            "Date": dates,
            "F": [1.0, float("nan"), None, 4.0, float("nan"), 6.0],
            "I": [1, None, 3, None, 5, 6],
        }
    )
    out = ops.ts_count_nans(df, 3)
    assert out["F"].to_list() == [0, 1, 2, 2, 2, 1]
    assert out["I"].to_list() == [0, 1, 1, 2, 1, 1]


def test_ts_count_nans_mixed_dtypes_preserves_order_and_constant_expr_count() -> None:
    """Mixed float/non-float frames preserve column order and use constant expression counts."""
    from hypothesis import given, settings, strategies as st

    @settings(max_examples=20, deadline=None)
    @given(
        is_float_flags=st.lists(st.booleans(), min_size=1, max_size=8),
        window=st.integers(min_value=1, max_value=5),
    )
    def _check(is_float_flags: list[bool], window: int) -> None:
        n_rows = 6
        dates = [f"2026-01-{i + 1:02d}" for i in range(n_rows)]
        data: dict[str, list[object]] = {"Date": dates}
        expected: dict[str, list[int]] = {}
        for idx, is_flt in enumerate(is_float_flags):
            col = f"c{idx}"
            if is_flt:
                vals: list[object] = [1.0, float("nan"), None, 4.0, float("nan"), 6.0]
                missing = [0, 1, 1, 0, 1, 0]
            else:
                vals = [1, None, 3, None, 5, 6]
                missing = [0, 1, 0, 1, 0, 0]
            data[col] = vals
            expected[col] = [
                sum(missing[max(0, i - window + 1) : i + 1]) for i in range(n_rows)
            ]

        df = pl.DataFrame(data)
        out = ops.ts_count_nans(df, window)
        assert out.columns == df.columns
        for col, exp in expected.items():
            assert out[col].to_list() == exp

    _check()
