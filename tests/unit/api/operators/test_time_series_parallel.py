# tests/unit/api/operators/test_time_series_parallel.py
"""Tests for parallelized time-series operators."""

import math

import polars as pl
import pytest


def is_missing(value) -> bool:
    """Check if value is missing (None or NaN)."""
    if value is None:
        return True
    try:
        return math.isnan(value)
    except (TypeError, ValueError):
        return False


def test_days_from_last_change_correctness():
    """Parallelized version produces same results as original."""
    from alphalab.dsl.operators.time_series import days_from_last_change

    df = pl.DataFrame({
        "Date": [1, 2, 3, 4, 5, 6, 7],
        "A": [1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0],
        "B": [5.0, 5.0, 5.0, 6.0, 6.0, 6.0, 7.0],
    })

    result = days_from_last_change(df)

    # A: changes at idx 2 and 5
    assert result["A"].to_list() == [0, 1, 0, 1, 2, 0, 1]
    # B: changes at idx 3 and 6
    assert result["B"].to_list() == [0, 1, 2, 0, 1, 2, 0]


def test_days_from_last_change_single_column():
    """Works with single value column."""
    from alphalab.dsl.operators.time_series import days_from_last_change

    df = pl.DataFrame({
        "Date": [1, 2, 3, 4],
        "A": [1.0, 1.0, 2.0, 2.0],
    })

    result = days_from_last_change(df)
    assert result["A"].to_list() == [0, 1, 0, 1]


def test_days_from_last_change_with_nulls():
    """Null values are treated as same value (None == None)."""
    from alphalab.dsl.operators.time_series import days_from_last_change

    df = pl.DataFrame({
        "Date": [1, 2, 3, 4],
        "A": [1.0, None, None, 2.0],
    })

    result = days_from_last_change(df)
    # None to None is NOT a change (None == None is True)
    # But 1.0 to None IS a change, and None to 2.0 IS a change
    assert result["A"].to_list() == [0, 0, 1, 0]


def test_days_from_last_change_with_nans():
    """NaN values are treated as changes (NaN != NaN)."""
    from alphalab.dsl.operators.time_series import days_from_last_change
    import math

    df = pl.DataFrame({
        "Date": [1, 2, 3, 4],
        "A": [1.0, float("nan"), float("nan"), 2.0],
    })

    result = days_from_last_change(df)
    # NaN != NaN is True, so each NaN is a "change"
    assert result["A"].to_list() == [0, 0, 0, 0]


def test_ts_corr_correctness():
    """Parallelized ts_corr produces same results."""
    from alphalab.dsl.operators.time_series import ts_corr

    df_x = pl.DataFrame({
        "Date": list(range(10)),
        "A": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "B": [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
    })
    df_y = pl.DataFrame({
        "Date": list(range(10)),
        "A": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "B": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
    })

    result = ts_corr(df_x, df_y, 5)

    # A correlates perfectly with itself (corr = 1.0)
    assert result["A"][4] == pytest.approx(1.0, rel=1e-6)
    # B is negatively correlated (corr = -1.0)
    assert result["B"][4] == pytest.approx(-1.0, rel=1e-6)


def test_ts_corr_with_nan():
    """NaN values in window return None."""
    from alphalab.dsl.operators.time_series import ts_corr

    df_x = pl.DataFrame({
        "Date": [1, 2, 3, 4, 5],
        "A": [1.0, 2.0, float("nan"), 4.0, 5.0],
    })
    df_y = pl.DataFrame({
        "Date": [1, 2, 3, 4, 5],
        "A": [1.0, 2.0, 3.0, 4.0, 5.0],
    })
    result = ts_corr(df_x, df_y, 3)
    # Window containing NaN returns missing value
    assert is_missing(result["A"][2])  # Window [1,2,nan] contains NaN
    assert is_missing(result["A"][3])  # Window [2,nan,4] contains NaN
    assert is_missing(result["A"][4])  # Window [nan,4,5] contains NaN


def test_ts_covariance_correctness():
    """Parallelized ts_covariance produces same results."""
    from alphalab.dsl.operators.time_series import ts_covariance

    df_x = pl.DataFrame({
        "Date": list(range(5)),
        "A": [1.0, 2.0, 3.0, 4.0, 5.0],
    })
    df_y = pl.DataFrame({
        "Date": list(range(5)),
        "A": [2.0, 4.0, 6.0, 8.0, 10.0],  # y = 2*x
    })

    result = ts_covariance(df_x, df_y, 3)

    # Covariance of x with 2*x = 2 * var(x)
    # For window [3,4,5] and [6,8,10]: cov should be 2 * var([3,4,5])
    assert result["A"][4] is not None


def test_ts_covariance_with_nan():
    """NaN values in window return None."""
    from alphalab.dsl.operators.time_series import ts_covariance

    df_x = pl.DataFrame({
        "Date": [1, 2, 3, 4, 5],
        "A": [1.0, 2.0, float("nan"), 4.0, 5.0],
    })
    df_y = pl.DataFrame({
        "Date": [1, 2, 3, 4, 5],
        "A": [1.0, 2.0, 3.0, 4.0, 5.0],
    })
    result = ts_covariance(df_x, df_y, 3)
    # Windows containing NaN return missing value
    assert is_missing(result["A"][2])
    assert is_missing(result["A"][3])
    assert is_missing(result["A"][4])


def test_ts_regression_correctness():
    """Parallelized ts_regression produces same results."""
    from alphalab.dsl.operators.time_series import ts_regression

    df_y = pl.DataFrame({
        "Date": list(range(5)),
        "A": [2.0, 4.0, 6.0, 8.0, 10.0],
    })
    df_x = pl.DataFrame({
        "Date": list(range(5)),
        "A": [1.0, 2.0, 3.0, 4.0, 5.0],
    })

    # y = 2*x, so beta should be ~2.0
    result = ts_regression(df_y, df_x, 3, rettype="beta")
    assert result["A"][4] == pytest.approx(2.0, rel=1e-6)

    # alpha should be ~0.0
    result_alpha = ts_regression(df_y, df_x, 3, rettype="alpha")
    assert result_alpha["A"][4] == pytest.approx(0.0, abs=1e-6)


def test_ts_regression_with_nan():
    """NaN values in window return None."""
    from alphalab.dsl.operators.time_series import ts_regression

    df_y = pl.DataFrame({
        "Date": [1, 2, 3, 4, 5],
        "A": [1.0, 2.0, float("nan"), 4.0, 5.0],
    })
    df_x = pl.DataFrame({
        "Date": [1, 2, 3, 4, 5],
        "A": [1.0, 2.0, 3.0, 4.0, 5.0],
    })
    result = ts_regression(df_y, df_x, 3, rettype="beta")
    # Windows containing NaN return missing value
    assert is_missing(result["A"][2])
    assert is_missing(result["A"][3])
    assert is_missing(result["A"][4])


def test_hump_correctness():
    """Parallelized hump produces same results."""
    from alphalab.dsl.operators.time_series import hump

    df = pl.DataFrame({
        "Date": [1, 2, 3],
        "A": [1.0, 10.0, 2.0],  # Large jump at row 2
        "B": [5.0, 5.5, 5.2],   # Small changes
    })

    result = hump(df, hump_factor=0.1)

    # First row should be unchanged
    assert result["A"].to_list()[0] == 1.0
    assert result["B"].to_list()[0] == 5.0


def test_ts_decay_linear_correctness():
    """Parallelized ts_decay_linear produces correct weighted average."""
    from alphalab.dsl.operators.time_series import ts_decay_linear

    # Window of 3 with weights [1, 2, 3], weight_sum = 6
    df = pl.DataFrame({
        "Date": list(range(5)),
        "A": [1.0, 2.0, 3.0, 4.0, 5.0],
        "B": [10.0, 20.0, 30.0, 40.0, 50.0],
    })

    result = ts_decay_linear(df, d=3)

    # First 2 values should be NaN (not enough data for window)
    assert is_missing(result["A"][0])
    assert is_missing(result["A"][1])

    # Index 2: window [1, 2, 3], weighted = (1*1 + 2*2 + 3*3) / 6 = (1 + 4 + 9) / 6 = 14/6 = 2.333...
    assert result["A"][2] == pytest.approx(14.0 / 6.0, rel=1e-9)

    # Index 3: window [2, 3, 4], weighted = (1*2 + 2*3 + 3*4) / 6 = (2 + 6 + 12) / 6 = 20/6 = 3.333...
    assert result["A"][3] == pytest.approx(20.0 / 6.0, rel=1e-9)

    # Index 4: window [3, 4, 5], weighted = (1*3 + 2*4 + 3*5) / 6 = (3 + 8 + 15) / 6 = 26/6 = 4.333...
    assert result["A"][4] == pytest.approx(26.0 / 6.0, rel=1e-9)

    # B column should follow same pattern (values are 10x A)
    assert result["B"][2] == pytest.approx(140.0 / 6.0, rel=1e-9)
    assert result["B"][3] == pytest.approx(200.0 / 6.0, rel=1e-9)
    assert result["B"][4] == pytest.approx(260.0 / 6.0, rel=1e-9)


def test_ts_decay_linear_with_nan():
    """NaN values in window return NaN for dense=False (numba kernel)."""
    from alphalab.dsl.operators.time_series import ts_decay_linear

    df = pl.DataFrame({
        "Date": [1, 2, 3, 4, 5, 6],
        "A": [1.0, 2.0, float("nan"), 4.0, 5.0, 6.0],
    })

    result = ts_decay_linear(df, d=3)

    # Windows containing NaN should return NaN
    assert is_missing(result["A"][2])  # window [1, 2, nan]
    assert is_missing(result["A"][3])  # window [2, nan, 4]
    assert is_missing(result["A"][4])  # window [nan, 4, 5]

    # Index 5: window [4, 5, 6] - no NaN, should compute correctly
    # weighted = (1*4 + 2*5 + 3*6) / 6 = (4 + 10 + 18) / 6 = 32/6
    assert result["A"][5] == pytest.approx(32.0 / 6.0, rel=1e-9)


def test_ts_decay_linear_multiple_columns():
    """Verify parallel processing works correctly with multiple columns."""
    from alphalab.dsl.operators.time_series import ts_decay_linear

    # Create DataFrame with many columns to test parallel processing
    df = pl.DataFrame({
        "Date": list(range(10)),
        **{f"Col_{i}": [float(j + i) for j in range(10)] for i in range(10)},
    })

    result = ts_decay_linear(df, d=3)

    # Verify all columns are present
    assert result.columns == df.columns

    # Verify first two rows are NaN for all columns (window not full)
    for col in df.columns[1:]:
        assert is_missing(result[col][0])
        assert is_missing(result[col][1])

    # Verify computation is correct for Col_0: values [0, 1, 2, 3, ...]
    # Index 2: window [0, 1, 2], weighted = (1*0 + 2*1 + 3*2) / 6 = 8/6
    assert result["Col_0"][2] == pytest.approx(8.0 / 6.0, rel=1e-9)


def test_ts_product_correctness():
    """Parallelized ts_product produces correct rolling products."""
    from alphalab.dsl.operators.time_series import ts_product

    df = pl.DataFrame({
        "Date": list(range(6)),
        "A": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        "B": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    })

    result = ts_product(df, d=3)

    # Partial windows (min_samples=1)
    # Index 0: window [2.0] -> product = 2.0
    assert result["A"][0] == pytest.approx(2.0, rel=1e-9)
    # Index 1: window [2.0, 3.0] -> product = 6.0
    assert result["A"][1] == pytest.approx(6.0, rel=1e-9)
    # Index 2: window [2.0, 3.0, 4.0] -> product = 24.0
    assert result["A"][2] == pytest.approx(24.0, rel=1e-9)
    # Index 3: window [3.0, 4.0, 5.0] -> product = 60.0
    assert result["A"][3] == pytest.approx(60.0, rel=1e-9)
    # Index 4: window [4.0, 5.0, 6.0] -> product = 120.0
    assert result["A"][4] == pytest.approx(120.0, rel=1e-9)
    # Index 5: window [5.0, 6.0, 7.0] -> product = 210.0
    assert result["A"][5] == pytest.approx(210.0, rel=1e-9)

    # Column B
    # Index 2: window [1.0, 2.0, 3.0] -> product = 6.0
    assert result["B"][2] == pytest.approx(6.0, rel=1e-9)
    # Index 5: window [4.0, 5.0, 6.0] -> product = 120.0
    assert result["B"][5] == pytest.approx(120.0, rel=1e-9)


def test_ts_product_with_nan():
    """NaN values in window return NaN."""
    from alphalab.dsl.operators.time_series import ts_product

    df = pl.DataFrame({
        "Date": [1, 2, 3, 4, 5, 6],
        "A": [2.0, 3.0, float("nan"), 4.0, 5.0, 6.0],
    })

    result = ts_product(df, d=3)

    # Index 0, 1: partial windows before NaN
    assert result["A"][0] == pytest.approx(2.0, rel=1e-9)
    assert result["A"][1] == pytest.approx(6.0, rel=1e-9)

    # Windows containing NaN should return NaN
    assert is_missing(result["A"][2])  # window [2, 3, nan]
    assert is_missing(result["A"][3])  # window [3, nan, 4]
    assert is_missing(result["A"][4])  # window [nan, 4, 5]

    # Index 5: window [4, 5, 6] - no NaN
    assert result["A"][5] == pytest.approx(120.0, rel=1e-9)


def test_ts_product_with_zero():
    """Zero in window returns zero (not NaN)."""
    from alphalab.dsl.operators.time_series import ts_product

    df = pl.DataFrame({
        "Date": [1, 2, 3, 4, 5, 6],
        "A": [2.0, 3.0, 0.0, 4.0, 5.0, 6.0],
    })

    result = ts_product(df, d=3)

    # Index 0, 1: partial windows before zero
    assert result["A"][0] == pytest.approx(2.0, rel=1e-9)
    assert result["A"][1] == pytest.approx(6.0, rel=1e-9)

    # Windows containing zero should return 0.0
    assert result["A"][2] == pytest.approx(0.0, abs=1e-12)  # window [2, 3, 0]
    assert result["A"][3] == pytest.approx(0.0, abs=1e-12)  # window [3, 0, 4]
    assert result["A"][4] == pytest.approx(0.0, abs=1e-12)  # window [0, 4, 5]

    # Index 5: window [4, 5, 6] - no zero
    assert result["A"][5] == pytest.approx(120.0, rel=1e-9)


def test_ts_product_partial_window():
    """Partial windows (min_samples=1) compute product of available values."""
    from alphalab.dsl.operators.time_series import ts_product

    df = pl.DataFrame({
        "Date": [1, 2, 3, 4],
        "A": [2.0, 3.0, 4.0, 5.0],
    })

    result = ts_product(df, d=10)  # Window larger than data

    # All windows are partial
    # Index 0: [2.0] -> 2.0
    assert result["A"][0] == pytest.approx(2.0, rel=1e-9)
    # Index 1: [2.0, 3.0] -> 6.0
    assert result["A"][1] == pytest.approx(6.0, rel=1e-9)
    # Index 2: [2.0, 3.0, 4.0] -> 24.0
    assert result["A"][2] == pytest.approx(24.0, rel=1e-9)
    # Index 3: [2.0, 3.0, 4.0, 5.0] -> 120.0
    assert result["A"][3] == pytest.approx(120.0, rel=1e-9)


def test_ts_product_with_negative():
    """Negative values handled correctly (sign tracking)."""
    from alphalab.dsl.operators.time_series import ts_product

    df = pl.DataFrame({
        "Date": [1, 2, 3, 4, 5],
        "A": [2.0, -3.0, 4.0, -5.0, 6.0],
    })

    result = ts_product(df, d=3)

    # Index 0: [2.0] -> 2.0
    assert result["A"][0] == pytest.approx(2.0, rel=1e-9)
    # Index 1: [2.0, -3.0] -> -6.0
    assert result["A"][1] == pytest.approx(-6.0, rel=1e-9)
    # Index 2: [2.0, -3.0, 4.0] -> -24.0 (1 negative)
    assert result["A"][2] == pytest.approx(-24.0, rel=1e-9)
    # Index 3: [-3.0, 4.0, -5.0] -> 60.0 (2 negatives = positive)
    assert result["A"][3] == pytest.approx(60.0, rel=1e-9)
    # Index 4: [4.0, -5.0, 6.0] -> -120.0 (1 negative)
    assert result["A"][4] == pytest.approx(-120.0, rel=1e-9)


def test_ts_product_multiple_columns():
    """Verify parallel processing works correctly with multiple columns."""
    from alphalab.dsl.operators.time_series import ts_product

    # Create DataFrame with many columns to test parallel processing
    df = pl.DataFrame({
        "Date": list(range(5)),
        **{f"Col_{i}": [float(j + 1) for j in range(5)] for i in range(10)},
    })

    result = ts_product(df, d=3)

    # Verify all columns are present
    assert result.columns == df.columns

    # All columns have same values [1, 2, 3, 4, 5], so products should match
    for col in df.columns[1:]:
        # Index 2: [1, 2, 3] -> 6.0
        assert result[col][2] == pytest.approx(6.0, rel=1e-9)
        # Index 4: [3, 4, 5] -> 60.0
        assert result[col][4] == pytest.approx(60.0, rel=1e-9)


def test_ts_rank_correctness():
    """Parallelized ts_rank produces correct rolling ranks."""
    from alphalab.dsl.operators.time_series import ts_rank

    df = pl.DataFrame({
        "Date": list(range(6)),
        "A": [1.0, 3.0, 2.0, 5.0, 4.0, 6.0],
        "B": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    })

    result = ts_rank(df, d=3)

    # Partial windows (min_samples=1)
    # Index 0: window [1.0] -> single value -> 0.5
    assert result["A"][0] == pytest.approx(0.5, rel=1e-9)

    # Index 1: window [1.0, 3.0] -> current=3.0, sorted=[1,3]
    # count_less=1, valid=2 -> rank = 1/(2-1) = 1.0
    assert result["A"][1] == pytest.approx(1.0, rel=1e-9)

    # Index 2: window [1.0, 3.0, 2.0] -> current=2.0, sorted=[1,2,3]
    # count_less=1, valid=3 -> rank = 1/(3-1) = 0.5
    assert result["A"][2] == pytest.approx(0.5, rel=1e-9)

    # Index 3: window [3.0, 2.0, 5.0] -> current=5.0, sorted=[2,3,5]
    # count_less=2, valid=3 -> rank = 2/(3-1) = 1.0
    assert result["A"][3] == pytest.approx(1.0, rel=1e-9)

    # Index 4: window [2.0, 5.0, 4.0] -> current=4.0, sorted=[2,4,5]
    # count_less=1, valid=3 -> rank = 1/(3-1) = 0.5
    assert result["A"][4] == pytest.approx(0.5, rel=1e-9)

    # Index 5: window [5.0, 4.0, 6.0] -> current=6.0, sorted=[4,5,6]
    # count_less=2, valid=3 -> rank = 2/(3-1) = 1.0
    assert result["A"][5] == pytest.approx(1.0, rel=1e-9)

    # Column B: monotonically increasing, so current is always max in window
    # All full windows should have rank = 1.0 (current is largest)
    assert result["B"][2] == pytest.approx(1.0, rel=1e-9)
    assert result["B"][5] == pytest.approx(1.0, rel=1e-9)


def test_ts_rank_with_nan():
    """NaN in current value returns NaN; NaN in window is skipped."""
    from alphalab.dsl.operators.time_series import ts_rank

    df = pl.DataFrame({
        "Date": [1, 2, 3, 4, 5, 6],
        "A": [1.0, 2.0, float("nan"), 4.0, 5.0, 6.0],
    })

    result = ts_rank(df, d=3)

    # Index 0, 1: partial windows, no NaN
    assert result["A"][0] == pytest.approx(0.5, rel=1e-9)  # single value
    assert result["A"][1] == pytest.approx(1.0, rel=1e-9)  # [1,2], 2 is max

    # Index 2: current is NaN -> NaN
    assert is_missing(result["A"][2])

    # Index 3: window [2, nan, 4], current=4.0 (not NaN)
    # valid values: [2, 4], count_less=1, valid=2 -> rank=1.0
    assert result["A"][3] == pytest.approx(1.0, rel=1e-9)

    # Index 4: window [nan, 4, 5], current=5.0 (not NaN)
    # valid values: [4, 5], count_less=1, valid=2 -> rank=1.0
    assert result["A"][4] == pytest.approx(1.0, rel=1e-9)

    # Index 5: window [4, 5, 6], no NaN
    # valid values: [4, 5, 6], count_less=2, valid=3 -> rank=2/2=1.0
    assert result["A"][5] == pytest.approx(1.0, rel=1e-9)


def test_ts_rank_constant_values():
    """Constant values (ties) handled correctly."""
    from alphalab.dsl.operators.time_series import ts_rank

    df = pl.DataFrame({
        "Date": list(range(5)),
        "A": [3.0, 3.0, 3.0, 3.0, 3.0],  # All same
        "B": [1.0, 2.0, 2.0, 2.0, 3.0],  # Some ties
    })

    result = ts_rank(df, d=3)

    # Column A: all values are 3.0 (constant)
    # For any window, count_less=0, so rank = 0/(valid-1) = 0.0
    assert result["A"][0] == pytest.approx(0.5, rel=1e-9)  # single value
    assert result["A"][1] == pytest.approx(0.0, rel=1e-9)  # [3,3], 0 less
    assert result["A"][2] == pytest.approx(0.0, rel=1e-9)  # [3,3,3], 0 less
    assert result["A"][3] == pytest.approx(0.0, rel=1e-9)
    assert result["A"][4] == pytest.approx(0.0, rel=1e-9)

    # Column B: [1, 2, 2, 2, 3]
    # Index 2: window [1, 2, 2], current=2.0
    # count_less=1 (only 1 is less than 2), valid=3 -> rank=1/2=0.5
    assert result["B"][2] == pytest.approx(0.5, rel=1e-9)

    # Index 3: window [2, 2, 2], current=2.0
    # count_less=0, valid=3 -> rank=0/2=0.0
    assert result["B"][3] == pytest.approx(0.0, rel=1e-9)

    # Index 4: window [2, 2, 3], current=3.0
    # count_less=2, valid=3 -> rank=2/2=1.0
    assert result["B"][4] == pytest.approx(1.0, rel=1e-9)


def test_ts_rank_with_constant():
    """ts_rank with constant parameter shifts range to [constant, 1+constant]."""
    from alphalab.dsl.operators.time_series import ts_rank

    df = pl.DataFrame({
        "Date": list(range(5)),
        "A": [1.0, 2.0, 3.0, 4.0, 5.0],
    })

    result = ts_rank(df, d=3, constant=1.0)

    # With constant=1.0, ranks are in [1.0, 2.0] instead of [0.0, 1.0]
    # Index 2: window [1, 2, 3], current=3.0 (max) -> rank = 1.0 + 1.0 = 2.0
    assert result["A"][2] == pytest.approx(2.0, rel=1e-9)

    # Index 0: single value -> 1.0 + 0.5 = 1.5
    assert result["A"][0] == pytest.approx(1.5, rel=1e-9)


def test_ts_rank_multiple_columns():
    """Verify parallel processing works correctly with multiple columns."""
    from alphalab.dsl.operators.time_series import ts_rank

    # Create DataFrame with many columns to test parallel processing
    df = pl.DataFrame({
        "Date": list(range(5)),
        **{f"Col_{i}": [float(j + 1) for j in range(5)] for i in range(10)},
    })

    result = ts_rank(df, d=3)

    # Verify all columns are present
    assert result.columns == df.columns

    # All columns have same values [1, 2, 3, 4, 5] (monotonically increasing)
    # Current value is always the max in window -> rank = 1.0
    for col in df.columns[1:]:
        # Index 2: [1, 2, 3] -> current=3 is max -> rank=1.0
        assert result[col][2] == pytest.approx(1.0, rel=1e-9)
        # Index 4: [3, 4, 5] -> current=5 is max -> rank=1.0
        assert result[col][4] == pytest.approx(1.0, rel=1e-9)


@pytest.mark.parametrize("window", [128, 252, 256])
def test_long_rank_expires_values_and_excludes_tied_or_missing_values(window: int):
    import numpy as np
    from alphalab.dsl.operators import _numba_kernels as kernels
    from alphalab.dsl.operators.time_series import ts_quantile, ts_rank

    # Includes -inf, ties, None, NaN, +inf, and single-valid-value windows
    values = [float("nan"), 42.0] + [float("-inf"), 0.0, None, 1.0, 1.0, float("nan"), float("inf")] * 51
    df = pl.DataFrame({"Date": range(len(values)), "A": values})

    expected = []
    for i, current in enumerate(values):
        history = [v for v in values[max(0, i - window + 1):i + 1] if not is_missing(v)]
        if is_missing(current):
            expected.append(float("nan"))
        else:
            expected.append(0.5 if len(history) == 1 else sum(v < current for v in history) / (len(history) - 1))

    rank_df = ts_rank(df, window)
    assert rank_df["A"].to_list() == pytest.approx(expected, nan_ok=True)

    # Exact parity between rank_columns and indexed_rank_columns across rank and quantile modes
    arr = df.select("A").to_numpy(order="fortran").astype(np.float64, copy=False).T
    for constant, kind in [
        (0.0, kernels.RANK),
        (0.25, kernels.RANK),
        (0.0, kernels.GAUSSIAN_QUANTILE),
        (0.0, kernels.UNIFORM_QUANTILE),
    ]:
        linear = kernels.rank_columns(arr, window, constant, kind)
        indexed = kernels.indexed_rank_columns(arr, window, constant, kind)
        np.testing.assert_array_equal(indexed, linear)

    # End-to-end ts_rank (with constant) and ts_quantile parity against rank_columns
    np.testing.assert_array_equal(
        ts_rank(df, window, constant=0.25)["A"].to_numpy(),
        kernels.rank_columns(arr, window, 0.25, kernels.RANK)[0],
    )
    np.testing.assert_array_equal(
        ts_quantile(df, window, driver="gaussian")["A"].to_numpy(),
        kernels.rank_columns(arr, window, 0.0, kernels.GAUSSIAN_QUANTILE)[0],
    )
    np.testing.assert_array_equal(
        ts_quantile(df, window, driver="uniform")["A"].to_numpy(),
        kernels.rank_columns(arr, window, 0.0, kernels.UNIFORM_QUANTILE)[0],
    )


def test_select_rank_kernel_threshold_and_int32_guard():
    import numpy as np
    from alphalab.dsl.operators import _numba_kernels as kernels
    from alphalab.dsl.operators.time_series import (
        _INDEXED_RANK_THRESHOLD,
        _INT32_MAX,
        _select_rank_kernel,
        ts_quantile,
        ts_rank,
    )

    assert _select_rank_kernel(2500, _INDEXED_RANK_THRESHOLD - 1) is kernels.rank_columns
    assert _select_rank_kernel(_INDEXED_RANK_THRESHOLD - 1, 2500) is kernels.rank_columns
    assert _select_rank_kernel(2500, _INDEXED_RANK_THRESHOLD) is kernels.indexed_rank_columns
    assert _select_rank_kernel(2500, 252) is kernels.indexed_rank_columns
    assert _select_rank_kernel(_INT32_MAX, 252) is kernels.indexed_rank_columns
    assert _select_rank_kernel(_INT32_MAX + 1, 252) is kernels.rank_columns

    # Window larger than height stays exact on both kernels
    values = [float("-inf"), 1.0, float("nan"), 1.0, 2.0, float("inf")] * 25
    df = pl.DataFrame({"Date": range(len(values)), "A": values})
    arr = df.select("A").to_numpy(order="fortran").astype(np.float64, copy=False).T
    large_d = len(values) + 50
    np.testing.assert_array_equal(
        ts_rank(df, large_d)["A"].to_numpy(),
        kernels.rank_columns(arr, large_d, 0.0, kernels.RANK)[0],
    )
    np.testing.assert_array_equal(
        ts_quantile(df, large_d, driver="gaussian")["A"].to_numpy(),
        kernels.rank_columns(arr, large_d, 0.0, kernels.GAUSSIAN_QUANTILE)[0],
    )


def test_ts_quantile_gaussian_correctness():
    """ts_quantile with gaussian driver produces correct quantile transform."""
    from alphalab.dsl.operators.time_series import ts_quantile

    df = pl.DataFrame({
        "Date": list(range(6)),
        "A": [1.0, 3.0, 2.0, 5.0, 4.0, 6.0],
        "B": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    })

    result = ts_quantile(df, d=3, driver="gaussian")

    # Index 0: single value -> 0.0 (inv_norm(0.5) = 0)
    assert result["A"][0] == pytest.approx(0.0, abs=1e-9)

    # Index 1: window [1.0, 3.0], current=3.0 (max)
    # count_less=1, valid=2, rank_pct = (1 + 0.5) / 2 = 0.75
    # inv_norm(0.75) ~ 0.6745
    assert result["A"][1] == pytest.approx(0.6745, rel=0.01)

    # Index 2: window [1.0, 3.0, 2.0], current=2.0 (middle)
    # count_less=1, valid=3, rank_pct = (1 + 0.5) / 3 = 0.5
    # inv_norm(0.5) = 0.0
    assert result["A"][2] == pytest.approx(0.0, abs=1e-9)

    # Column B: monotonically increasing, current is always max
    # Index 2: [10, 20, 30], current=30 (max)
    # count_less=2, valid=3, rank_pct = (2 + 0.5) / 3 = 0.833...
    # inv_norm(0.833) ~ 0.9674
    assert result["B"][2] == pytest.approx(0.9674, rel=0.01)


def test_ts_quantile_uniform_correctness():
    """ts_quantile with uniform driver produces correct scaled rank."""
    from alphalab.dsl.operators.time_series import ts_quantile

    df = pl.DataFrame({
        "Date": list(range(6)),
        "A": [1.0, 3.0, 2.0, 5.0, 4.0, 6.0],
        "B": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    })

    result = ts_quantile(df, d=3, driver="uniform")

    # Index 0: single value -> 0.0 (0.5 * 2 - 1 = 0)
    assert result["A"][0] == pytest.approx(0.0, abs=1e-9)

    # Index 1: window [1.0, 3.0], current=3.0 (max)
    # count_less=1, valid=2, rank_pct = (1 + 0.5) / 2 = 0.75
    # uniform: 0.75 * 2 - 1 = 0.5
    assert result["A"][1] == pytest.approx(0.5, rel=1e-9)

    # Index 2: window [1.0, 3.0, 2.0], current=2.0 (middle)
    # count_less=1, valid=3, rank_pct = (1 + 0.5) / 3 = 0.5
    # uniform: 0.5 * 2 - 1 = 0.0
    assert result["A"][2] == pytest.approx(0.0, abs=1e-9)

    # Index 3: window [3.0, 2.0, 5.0], current=5.0 (max)
    # count_less=2, valid=3, rank_pct = (2 + 0.5) / 3 = 0.833...
    # uniform: 0.833 * 2 - 1 = 0.666...
    assert result["A"][3] == pytest.approx(2.0 / 3.0, rel=1e-9)

    # Column B: monotonically increasing
    # Index 2: [10, 20, 30], current=30 (max)
    # count_less=2, valid=3, rank_pct = (2 + 0.5) / 3 = 0.833...
    # uniform: 0.833 * 2 - 1 = 0.666...
    assert result["B"][2] == pytest.approx(2.0 / 3.0, rel=1e-9)

    # Index 0 (B): single value -> 0.0
    assert result["B"][0] == pytest.approx(0.0, abs=1e-9)


def test_ts_quantile_with_nan():
    """NaN in current value returns NaN; NaN in window is skipped."""
    from alphalab.dsl.operators.time_series import ts_quantile

    df = pl.DataFrame({
        "Date": [1, 2, 3, 4, 5, 6],
        "A": [1.0, 2.0, float("nan"), 4.0, 5.0, 6.0],
    })

    result_gaussian = ts_quantile(df, d=3, driver="gaussian")
    result_uniform = ts_quantile(df, d=3, driver="uniform")

    # Index 0, 1: partial windows, no NaN
    assert not is_missing(result_gaussian["A"][0])
    assert not is_missing(result_gaussian["A"][1])
    assert not is_missing(result_uniform["A"][0])
    assert not is_missing(result_uniform["A"][1])

    # Index 2: current is NaN -> NaN
    assert is_missing(result_gaussian["A"][2])
    assert is_missing(result_uniform["A"][2])

    # Index 3: window [2, nan, 4], current=4.0 (not NaN)
    # valid values: [2, 4], count_less=1, valid=2
    # rank_pct = (1 + 0.5) / 2 = 0.75
    # gaussian: inv_norm(0.75) ~ 0.6745
    # uniform: 0.75 * 2 - 1 = 0.5
    assert result_gaussian["A"][3] == pytest.approx(0.6745, rel=0.01)
    assert result_uniform["A"][3] == pytest.approx(0.5, rel=1e-9)

    # Index 4: window [nan, 4, 5], current=5.0 (not NaN)
    # valid values: [4, 5], count_less=1, valid=2
    assert result_gaussian["A"][4] == pytest.approx(0.6745, rel=0.01)
    assert result_uniform["A"][4] == pytest.approx(0.5, rel=1e-9)

    # Index 5: window [4, 5, 6], no NaN
    # valid values: [4, 5, 6], current=6 (max)
    # count_less=2, valid=3, rank_pct = (2 + 0.5) / 3 = 0.833...
    assert result_gaussian["A"][5] == pytest.approx(0.9674, rel=0.01)
    assert result_uniform["A"][5] == pytest.approx(2.0 / 3.0, rel=1e-9)


def test_ts_quantile_constant_values():
    """Constant values (ties) handled correctly."""
    from alphalab.dsl.operators.time_series import ts_quantile

    df = pl.DataFrame({
        "Date": list(range(5)),
        "A": [3.0, 3.0, 3.0, 3.0, 3.0],  # All same
    })

    result_gaussian = ts_quantile(df, d=3, driver="gaussian")
    result_uniform = ts_quantile(df, d=3, driver="uniform")

    # All values are 3.0 (constant)
    # For any window, count_less=0
    # rank_pct = (0 + 0.5) / valid_count

    # Index 0: single value -> rank_pct = 0.5 -> gaussian: 0.0, uniform: 0.0
    assert result_gaussian["A"][0] == pytest.approx(0.0, abs=1e-9)
    assert result_uniform["A"][0] == pytest.approx(0.0, abs=1e-9)

    # Index 1: [3, 3], count_less=0, valid=2
    # rank_pct = 0.5 / 2 = 0.25
    # gaussian: inv_norm(0.25) ~ -0.6745
    # uniform: 0.25 * 2 - 1 = -0.5
    assert result_gaussian["A"][1] == pytest.approx(-0.6745, rel=0.01)
    assert result_uniform["A"][1] == pytest.approx(-0.5, rel=1e-9)

    # Index 2+: [3, 3, 3], count_less=0, valid=3
    # rank_pct = 0.5 / 3 = 0.1666...
    # gaussian: inv_norm(0.1666) ~ -0.9674
    # uniform: 0.1666 * 2 - 1 = -0.6666...
    assert result_gaussian["A"][2] == pytest.approx(-0.9674, rel=0.01)
    assert result_uniform["A"][2] == pytest.approx(-2.0 / 3.0, rel=1e-9)


def test_ts_quantile_multiple_columns():
    """Verify parallel processing works correctly with multiple columns."""
    from alphalab.dsl.operators.time_series import ts_quantile

    # Create DataFrame with many columns to test parallel processing
    df = pl.DataFrame({
        "Date": list(range(5)),
        **{f"Col_{i}": [float(j + 1) for j in range(5)] for i in range(10)},
    })

    result_gaussian = ts_quantile(df, d=3, driver="gaussian")
    result_uniform = ts_quantile(df, d=3, driver="uniform")

    # Verify all columns are present
    assert result_gaussian.columns == df.columns
    assert result_uniform.columns == df.columns

    # All columns have same values [1, 2, 3, 4, 5] (monotonically increasing)
    # Current value is always the max in window
    for col in df.columns[1:]:
        # Index 2: [1, 2, 3], current=3 is max
        # count_less=2, valid=3, rank_pct = 2.5/3 = 0.833...
        # gaussian: inv_norm(0.833) ~ 0.9674
        # uniform: 0.833 * 2 - 1 = 0.666...
        assert result_gaussian[col][2] == pytest.approx(0.9674, rel=0.01)
        assert result_uniform[col][2] == pytest.approx(2.0 / 3.0, rel=1e-9)


def test_ts_arg_max_correctness():
    """ts_arg_max produces correct days since max in rolling window."""
    from alphalab.dsl.operators.time_series import ts_arg_max

    df = pl.DataFrame({
        "Date": list(range(7)),
        "A": [1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 5.5],
        "B": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0],  # Monotonically increasing
    })

    result = ts_arg_max(df, d=3)

    # First 2 values should be NaN (window not complete)
    assert is_missing(result["A"][0])
    assert is_missing(result["A"][1])

    # Index 2: window [1.0, 3.0, 2.0] -> max=3.0 at idx 1
    # days_since = 2 - 1 = 1
    assert result["A"][2] == pytest.approx(1.0, abs=1e-9)

    # Index 3: window [3.0, 2.0, 5.0] -> max=5.0 at idx 3
    # days_since = 3 - 3 = 0 (current is max)
    assert result["A"][3] == pytest.approx(0.0, abs=1e-9)

    # Index 4: window [2.0, 5.0, 4.0] -> max=5.0 at idx 3
    # days_since = 4 - 3 = 1
    assert result["A"][4] == pytest.approx(1.0, abs=1e-9)

    # Index 5: window [5.0, 4.0, 6.0] -> max=6.0 at idx 5
    # days_since = 5 - 5 = 0 (current is max)
    assert result["A"][5] == pytest.approx(0.0, abs=1e-9)

    # Index 6: window [4.0, 6.0, 5.5] -> max=6.0 at idx 5
    # days_since = 6 - 5 = 1
    assert result["A"][6] == pytest.approx(1.0, abs=1e-9)

    # Column B: monotonically increasing, so current is always max
    # All values from index 2 onwards should be 0 (current is max)
    assert result["B"][2] == pytest.approx(0.0, abs=1e-9)
    assert result["B"][3] == pytest.approx(0.0, abs=1e-9)
    assert result["B"][4] == pytest.approx(0.0, abs=1e-9)
    assert result["B"][5] == pytest.approx(0.0, abs=1e-9)
    assert result["B"][6] == pytest.approx(0.0, abs=1e-9)


def test_ts_arg_max_with_nan():
    """NaN in current value returns NaN; NaN in window is skipped."""
    from alphalab.dsl.operators.time_series import ts_arg_max

    df = pl.DataFrame({
        "Date": [1, 2, 3, 4, 5, 6, 7],
        "A": [1.0, 2.0, float("nan"), 4.0, 5.0, 3.0, 6.0],
    })

    result = ts_arg_max(df, d=3)

    # Index 0, 1: window not complete
    assert is_missing(result["A"][0])
    assert is_missing(result["A"][1])

    # Index 2: current is NaN -> NaN
    assert is_missing(result["A"][2])

    # Index 3: window [2.0, nan, 4.0], current=4.0 (not NaN)
    # valid values: [2.0, 4.0], max=4.0 at idx 3
    # days_since = 3 - 3 = 0
    assert result["A"][3] == pytest.approx(0.0, abs=1e-9)

    # Index 4: window [nan, 4.0, 5.0], current=5.0 (not NaN)
    # valid values: [4.0, 5.0], max=5.0 at idx 4
    # days_since = 4 - 4 = 0
    assert result["A"][4] == pytest.approx(0.0, abs=1e-9)

    # Index 5: window [4.0, 5.0, 3.0], no NaN
    # max=5.0 at idx 4, days_since = 5 - 4 = 1
    assert result["A"][5] == pytest.approx(1.0, abs=1e-9)

    # Index 6: window [5.0, 3.0, 6.0], no NaN
    # max=6.0 at idx 6, days_since = 6 - 6 = 0
    assert result["A"][6] == pytest.approx(0.0, abs=1e-9)


def test_ts_arg_max_ties():
    """When multiple values tie for max, prefer the most recent (closest to current)."""
    from alphalab.dsl.operators.time_series import ts_arg_max

    df = pl.DataFrame({
        "Date": list(range(5)),
        "A": [3.0, 3.0, 3.0, 2.0, 3.0],  # Ties at indices 0, 1, 2, 4
    })

    result = ts_arg_max(df, d=3)

    # Index 2: window [3.0, 3.0, 3.0] -> all tie, prefer most recent (idx 2)
    # days_since = 2 - 2 = 0
    assert result["A"][2] == pytest.approx(0.0, abs=1e-9)

    # Index 3: window [3.0, 3.0, 2.0] -> max=3.0, tie at idx 1 and 2, prefer idx 2
    # days_since = 3 - 2 = 1
    assert result["A"][3] == pytest.approx(1.0, abs=1e-9)

    # Index 4: window [3.0, 2.0, 3.0] -> max=3.0, tie at idx 2 and 4, prefer idx 4
    # days_since = 4 - 4 = 0
    assert result["A"][4] == pytest.approx(0.0, abs=1e-9)


def test_ts_arg_max_multiple_columns():
    """Verify parallel processing works correctly with multiple columns."""
    from alphalab.dsl.operators.time_series import ts_arg_max

    # Create DataFrame with many columns to test parallel processing
    df = pl.DataFrame({
        "Date": list(range(6)),
        **{f"Col_{i}": [float(j + 1) for j in range(6)] for i in range(10)},
    })

    result = ts_arg_max(df, d=3)

    # Verify all columns are present
    assert result.columns == df.columns

    # All columns have same values [1, 2, 3, 4, 5, 6] (monotonically increasing)
    # Current value is always the max in window -> days_since = 0
    for col in df.columns[1:]:
        # First 2 values are NaN
        assert is_missing(result[col][0])
        assert is_missing(result[col][1])
        # Rest should be 0 (current is max)
        assert result[col][2] == pytest.approx(0.0, abs=1e-9)
        assert result[col][5] == pytest.approx(0.0, abs=1e-9)


def test_ts_arg_min_correctness():
    """ts_arg_min produces correct days since min in rolling window."""
    from alphalab.dsl.operators.time_series import ts_arg_min

    df = pl.DataFrame({
        "Date": list(range(7)),
        "A": [5.0, 3.0, 4.0, 1.0, 2.0, 0.5, 1.5],
        "B": [70.0, 60.0, 50.0, 40.0, 30.0, 20.0, 10.0],  # Monotonically decreasing
    })

    result = ts_arg_min(df, d=3)

    # First 2 values should be NaN (window not complete)
    assert is_missing(result["A"][0])
    assert is_missing(result["A"][1])

    # Index 2: window [5.0, 3.0, 4.0] -> min=3.0 at idx 1
    # days_since = 2 - 1 = 1
    assert result["A"][2] == pytest.approx(1.0, abs=1e-9)

    # Index 3: window [3.0, 4.0, 1.0] -> min=1.0 at idx 3
    # days_since = 3 - 3 = 0 (current is min)
    assert result["A"][3] == pytest.approx(0.0, abs=1e-9)

    # Index 4: window [4.0, 1.0, 2.0] -> min=1.0 at idx 3
    # days_since = 4 - 3 = 1
    assert result["A"][4] == pytest.approx(1.0, abs=1e-9)

    # Index 5: window [1.0, 2.0, 0.5] -> min=0.5 at idx 5
    # days_since = 5 - 5 = 0 (current is min)
    assert result["A"][5] == pytest.approx(0.0, abs=1e-9)

    # Index 6: window [2.0, 0.5, 1.5] -> min=0.5 at idx 5
    # days_since = 6 - 5 = 1
    assert result["A"][6] == pytest.approx(1.0, abs=1e-9)

    # Column B: monotonically decreasing, so current is always min
    # All values from index 2 onwards should be 0 (current is min)
    assert result["B"][2] == pytest.approx(0.0, abs=1e-9)
    assert result["B"][3] == pytest.approx(0.0, abs=1e-9)
    assert result["B"][4] == pytest.approx(0.0, abs=1e-9)
    assert result["B"][5] == pytest.approx(0.0, abs=1e-9)
    assert result["B"][6] == pytest.approx(0.0, abs=1e-9)


def test_ts_arg_min_with_nan():
    """NaN in current value returns NaN; NaN in window is skipped."""
    from alphalab.dsl.operators.time_series import ts_arg_min

    df = pl.DataFrame({
        "Date": [1, 2, 3, 4, 5, 6, 7],
        "A": [5.0, 4.0, float("nan"), 2.0, 1.0, 3.0, 0.5],
    })

    result = ts_arg_min(df, d=3)

    # Index 0, 1: window not complete
    assert is_missing(result["A"][0])
    assert is_missing(result["A"][1])

    # Index 2: current is NaN -> NaN
    assert is_missing(result["A"][2])

    # Index 3: window [4.0, nan, 2.0], current=2.0 (not NaN)
    # valid values: [4.0, 2.0], min=2.0 at idx 3
    # days_since = 3 - 3 = 0
    assert result["A"][3] == pytest.approx(0.0, abs=1e-9)

    # Index 4: window [nan, 2.0, 1.0], current=1.0 (not NaN)
    # valid values: [2.0, 1.0], min=1.0 at idx 4
    # days_since = 4 - 4 = 0
    assert result["A"][4] == pytest.approx(0.0, abs=1e-9)

    # Index 5: window [2.0, 1.0, 3.0], no NaN
    # min=1.0 at idx 4, days_since = 5 - 4 = 1
    assert result["A"][5] == pytest.approx(1.0, abs=1e-9)

    # Index 6: window [1.0, 3.0, 0.5], no NaN
    # min=0.5 at idx 6, days_since = 6 - 6 = 0
    assert result["A"][6] == pytest.approx(0.0, abs=1e-9)


def test_ts_arg_min_ties():
    """When multiple values tie for min, prefer the most recent (closest to current)."""
    from alphalab.dsl.operators.time_series import ts_arg_min

    df = pl.DataFrame({
        "Date": list(range(5)),
        "A": [1.0, 1.0, 1.0, 2.0, 1.0],  # Ties at indices 0, 1, 2, 4
    })

    result = ts_arg_min(df, d=3)

    # Index 2: window [1.0, 1.0, 1.0] -> all tie, prefer most recent (idx 2)
    # days_since = 2 - 2 = 0
    assert result["A"][2] == pytest.approx(0.0, abs=1e-9)

    # Index 3: window [1.0, 1.0, 2.0] -> min=1.0, tie at idx 1 and 2, prefer idx 2
    # days_since = 3 - 2 = 1
    assert result["A"][3] == pytest.approx(1.0, abs=1e-9)

    # Index 4: window [1.0, 2.0, 1.0] -> min=1.0, tie at idx 2 and 4, prefer idx 4
    # days_since = 4 - 4 = 0
    assert result["A"][4] == pytest.approx(0.0, abs=1e-9)


def test_ts_arg_min_multiple_columns():
    """Verify parallel processing works correctly with multiple columns."""
    from alphalab.dsl.operators.time_series import ts_arg_min

    # Create DataFrame with many columns to test parallel processing
    # Use monotonically decreasing values so current is always min
    df = pl.DataFrame({
        "Date": list(range(6)),
        **{f"Col_{i}": [float(6 - j) for j in range(6)] for i in range(10)},  # [6, 5, 4, 3, 2, 1]
    })

    result = ts_arg_min(df, d=3)

    # Verify all columns are present
    assert result.columns == df.columns

    # All columns have values [6, 5, 4, 3, 2, 1] (monotonically decreasing)
    # Current value is always the min in window -> days_since = 0
    for col in df.columns[1:]:
        # First 2 values are NaN
        assert is_missing(result[col][0])
        assert is_missing(result[col][1])
        # Rest should be 0 (current is min)
        assert result[col][2] == pytest.approx(0.0, abs=1e-9)
        assert result[col][5] == pytest.approx(0.0, abs=1e-9)


def test_last_diff_value_correctness():
    """last_diff_value finds the last different value in rolling window."""
    from alphalab.dsl.operators.time_series import last_diff_value

    df = pl.DataFrame({
        "Date": list(range(8)),
        "A": [1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0],
        "B": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],  # All different
    })

    result = last_diff_value(df, d=3)

    # Column A: [1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0]
    # Index 0: current=1.0, no previous -> NaN
    assert is_missing(result["A"][0])

    # Index 1: current=2.0, window=[1.0, 2.0], look back at 1.0 != 2.0 -> 1.0
    assert result["A"][1] == pytest.approx(1.0, rel=1e-9)

    # Index 2: current=2.0, window=[1.0, 2.0, 2.0], look back at 2.0 (same), then 1.0 != 2.0 -> 1.0
    assert result["A"][2] == pytest.approx(1.0, rel=1e-9)

    # Index 3: current=3.0, window=[2.0, 2.0, 3.0], look back at 2.0 != 3.0 -> 2.0
    assert result["A"][3] == pytest.approx(2.0, rel=1e-9)

    # Index 4: current=3.0, window=[2.0, 3.0, 3.0], look back at 3.0 (same), then 2.0 != 3.0 -> 2.0
    assert result["A"][4] == pytest.approx(2.0, rel=1e-9)

    # Index 5: current=3.0, window=[3.0, 3.0, 3.0], all same -> NaN
    assert is_missing(result["A"][5])

    # Index 6: current=4.0, window=[3.0, 3.0, 4.0], look back at 3.0 != 4.0 -> 3.0
    assert result["A"][6] == pytest.approx(3.0, rel=1e-9)

    # Index 7: current=4.0, window=[3.0, 4.0, 4.0], look back at 4.0 (same), then 3.0 != 4.0 -> 3.0
    assert result["A"][7] == pytest.approx(3.0, rel=1e-9)

    # Column B: all different values, always finds the immediately previous value
    # Index 0: no previous -> NaN
    assert is_missing(result["B"][0])

    # Index 1: current=20.0, look back at 10.0 != 20.0 -> 10.0
    assert result["B"][1] == pytest.approx(10.0, rel=1e-9)

    # Index 2: current=30.0, look back at 20.0 != 30.0 -> 20.0
    assert result["B"][2] == pytest.approx(20.0, rel=1e-9)

    # Index 5: current=60.0, look back at 50.0 != 60.0 -> 50.0
    assert result["B"][5] == pytest.approx(50.0, rel=1e-9)


def test_last_diff_value_with_nan():
    """NaN in current value returns NaN; NaN in window is skipped."""
    from alphalab.dsl.operators.time_series import last_diff_value

    df = pl.DataFrame({
        "Date": [1, 2, 3, 4, 5, 6, 7],
        "A": [1.0, 2.0, float("nan"), 3.0, 3.0, 4.0, 4.0],
    })

    result = last_diff_value(df, d=3)

    # Index 0: no previous -> NaN
    assert is_missing(result["A"][0])

    # Index 1: current=2.0, look back at 1.0 != 2.0 -> 1.0
    assert result["A"][1] == pytest.approx(1.0, rel=1e-9)

    # Index 2: current is NaN -> NaN
    assert is_missing(result["A"][2])

    # Index 3: current=3.0, window=[2.0, nan, 3.0]
    # Look back at nan (skip), then 2.0 != 3.0 -> 2.0
    assert result["A"][3] == pytest.approx(2.0, rel=1e-9)

    # Index 4: current=3.0, window=[nan, 3.0, 3.0]
    # Look back at 3.0 (same), then nan (skip) -> NaN (no valid different value)
    assert is_missing(result["A"][4])

    # Index 5: current=4.0, window=[3.0, 3.0, 4.0]
    # Look back at 3.0 != 4.0 -> 3.0
    assert result["A"][5] == pytest.approx(3.0, rel=1e-9)

    # Index 6: current=4.0, window=[3.0, 4.0, 4.0]
    # Look back at 4.0 (same), then 3.0 != 4.0 -> 3.0
    assert result["A"][6] == pytest.approx(3.0, rel=1e-9)


def test_dense_decay_preserves_nulls_nan_and_integer_rounding():
    from alphalab.dsl.operators.time_series import ts_decay_linear

    df = pl.DataFrame({
        "Date": list(range(9)),
        "F": [4., 1., None, 3., 2., float("nan"), 9., 6., 8.],
        "I": [4, 1, None, 3, 2, 0, 9, 6, 8],
    })
    result = ts_decay_linear(df, 3, dense=True)
    assert result.schema == df.schema
    assert result["F"].to_list()[:5] == [None] * 5
    assert all(math.isnan(val) for val in result["F"].to_list()[5:8])
    assert result["F"][-1] == 7.5
    assert result["I"][-1] == 7


def test_last_diff_value_all_same():
    """When all values in window are the same, returns NaN."""
    from alphalab.dsl.operators.time_series import last_diff_value

    df = pl.DataFrame({
        "Date": list(range(6)),
        "A": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],  # All same
        "B": [1.0, 1.0, 1.0, 2.0, 2.0, 2.0],  # Changes at index 3
    })

    result = last_diff_value(df, d=3)

    # Column A: all values are 5.0
    # All results should be NaN (no different value found)
    for i in range(6):
        assert is_missing(result["A"][i])

    # Column B: [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]
    # Index 0, 1, 2: all 1.0 in window -> NaN
    assert is_missing(result["B"][0])
    assert is_missing(result["B"][1])
    assert is_missing(result["B"][2])

    # Index 3: current=2.0, window=[1.0, 1.0, 2.0], look back at 1.0 != 2.0 -> 1.0
    assert result["B"][3] == pytest.approx(1.0, rel=1e-9)

    # Index 4: current=2.0, window=[1.0, 2.0, 2.0], look back at 2.0 (same), then 1.0 != 2.0 -> 1.0
    assert result["B"][4] == pytest.approx(1.0, rel=1e-9)

    # Index 5: current=2.0, window=[2.0, 2.0, 2.0], all same -> NaN
    assert is_missing(result["B"][5])


def test_last_diff_value_multiple_columns():
    """Verify parallel processing works correctly with multiple columns."""
    from alphalab.dsl.operators.time_series import last_diff_value

    # Create DataFrame with many columns to test parallel processing
    df = pl.DataFrame({
        "Date": list(range(5)),
        **{f"Col_{i}": [float(j + 1) for j in range(5)] for i in range(10)},  # [1, 2, 3, 4, 5]
    })

    result = last_diff_value(df, d=3)

    # Verify all columns are present
    assert result.columns == df.columns

    # All columns have monotonically increasing values [1, 2, 3, 4, 5]
    # Each value is different from the previous
    for col in df.columns[1:]:
        # Index 0: no previous -> NaN
        assert is_missing(result[col][0])
        # Index 1: current=2, prev=1 != 2 -> 1.0
        assert result[col][1] == pytest.approx(1.0, rel=1e-9)
        # Index 2: current=3, prev=2 != 3 -> 2.0
        assert result[col][2] == pytest.approx(2.0, rel=1e-9)
        # Index 4: current=5, prev=4 != 5 -> 4.0
        assert result[col][4] == pytest.approx(4.0, rel=1e-9)


def _reference_dense_decay(values: list[float | None], d: int) -> list[float | None]:
    """Reference dense linear decay using compensated summation."""
    n = len(values)
    denom = d * (d + 1) / 2.0
    out: list[float | None] = [None] * n
    for i in range(d - 1, n):
        window = values[i - d + 1 : i + 1]
        if any(v is None for v in window):
            out[i] = None
        elif any(math.isnan(v) for v in window):
            out[i] = float("nan")
        elif any(math.isinf(v) for v in window):
            out[i] = sum((j + 1) * v for j, v in enumerate(window)) / denom
        else:
            out[i] = math.fsum((j + 1) * v for j, v in enumerate(window)) / denom
    return out


def _assert_dense_series_matches(
    actual: list[float | None],
    expected: list[float | None],
    *,
    rel: float = 1e-11,
    abs_tol: float = 1e-12,
) -> None:
    assert len(actual) == len(expected)
    for idx, (a, e) in enumerate(zip(actual, expected, strict=True)):
        if e is None:
            assert a is None, f"row {idx}: expected None, got {a!r}"
        elif math.isnan(e):
            assert a is not None and math.isnan(a), f"row {idx}: expected NaN, got {a!r}"
        elif math.isinf(e):
            assert a == e, f"row {idx}: expected {e}, got {a!r}"
        else:
            assert a is not None and not math.isnan(a), f"row {idx}: expected {e}, got {a!r}"
            assert a == pytest.approx(e, rel=rel, abs=abs_tol), f"row {idx}: {a} != {e}"


def test_dense_decay_matches_reference_mixed_dtypes_nulls_nan_inf():
    """Verify dense=True matches compensated reference across dtypes, nulls, NaN, and inf."""
    from alphalab.dsl.operators.time_series import ts_decay_linear

    f64_vals = [
        1.5, -2.0, 3.25, None, 4.0, 5.0, float("nan"), 6.0, 7.0, 8.0,
        float("inf"), 1.0, float("-inf"), 2.0, 3.0, 4.0, 5.0,
    ]
    f32_vals = [
        1.0, 2.0, 3.0, 4.0, None, float("nan"), 7.0, 8.0, 9.0, 10.0,
        11.0, float("inf"), 13.0, 14.0, 15.0, 16.0, 17.0,
    ]
    f64_clean = [float(i * 0.5 - 3.0) for i in range(len(f64_vals))]
    int_vals = [i if i != 3 else None for i in range(len(f64_vals))]

    df = pl.DataFrame({
        "Date": list(range(len(f64_vals))),
        "I1": pl.Series("I1", int_vals, dtype=pl.Int64),
        "F32": pl.Series("F32", f32_vals, dtype=pl.Float32),
        "F64": pl.Series("F64", f64_vals, dtype=pl.Float64),
        "F64_clean": pl.Series("F64_clean", f64_clean, dtype=pl.Float64),
        "__valid_0": pl.Series("__valid_0", f64_vals, dtype=pl.Float64),
    })

    for d in (1, 3, 4):
        result = ts_decay_linear(df, d, dense=True)
        assert result.columns == df.columns
        assert result.schema == df.schema

        _assert_dense_series_matches(result["F64"].to_list(), _reference_dense_decay(f64_vals, d))
        _assert_dense_series_matches(result["__valid_0"].to_list(), _reference_dense_decay(f64_vals, d))
        _assert_dense_series_matches(result["F64_clean"].to_list(), _reference_dense_decay(f64_clean, d))
        _assert_dense_series_matches(
            result["F32"].to_list(),
            _reference_dense_decay(f32_vals, d),
            rel=1e-6,
            abs_tol=1e-6,
        )


def test_dense_decay_long_series_drift_control():
    """Verify O(n) dense kernel resyncs to prevent drift over long series."""
    import numpy as np
    from alphalab.dsl.operators.time_series import ts_decay_linear

    rng = np.random.default_rng(123)
    n = 1500
    a_vals = rng.standard_normal(n).tolist()
    b_vals: list[float | None] = rng.standard_normal(n).tolist()
    for idx in (10, 200, 700, 1200):
        b_vals[idx] = None
    for idx in (50, 400, 900):
        b_vals[idx] = float("nan")
    b_vals[600] = float("inf")
    b_vals[602] = float("-inf")

    df = pl.DataFrame({
        "Date": list(range(n)),
        "A": pl.Series("A", a_vals, dtype=pl.Float64),
        "B": pl.Series("B", b_vals, dtype=pl.Float64),
    })

    for d in (20, 60):
        result = ts_decay_linear(df, d, dense=True)
        _assert_dense_series_matches(result["A"].to_list(), _reference_dense_decay(a_vals, d))
        _assert_dense_series_matches(result["B"].to_list(), _reference_dense_decay(b_vals, d))


def test_dense_decay_edge_cases():
    """Verify d<1, d=1, empty frames, d > height, and date-only frames."""
    from alphalab.dsl.operators.time_series import ts_decay_linear

    df = pl.DataFrame({
        "Date": [0, 1, 2],
        "F32": pl.Series("F32", [1.0, 2.0, 3.0], dtype=pl.Float32),
        "F64": pl.Series("F64", [1.0, float("nan"), 3.0], dtype=pl.Float64),
        "I": pl.Series("I", [1, 2, 3], dtype=pl.Int64),
    })

    # d < 1 raises ValueError
    with pytest.raises(ValueError, match="positive"):
        ts_decay_linear(df, 0, dense=True)
    with pytest.raises(ValueError, match="positive"):
        ts_decay_linear(df, -2, dense=True)

    # d = 1 returns values directly (no nulls in this frame)
    res_d1 = ts_decay_linear(df, 1, dense=True)
    assert res_d1.schema == df.schema
    assert res_d1["F32"].to_list() == [1.0, 2.0, 3.0]
    assert res_d1["F64"][0] == 1.0 and math.isnan(res_d1["F64"][1]) and res_d1["F64"][2] == 3.0
    assert res_d1["I"].to_list() == [1, 2, 3]

    # d > height returns all-null columns with preserved schema
    res_large = ts_decay_linear(df, 10, dense=True)
    assert res_large.schema == df.schema
    assert res_large["F32"].to_list() == [None, None, None]
    assert res_large["F64"].to_list() == [None, None, None]
    assert res_large["I"].to_list() == [None, None, None]

    # Empty frame returns empty frame with preserved schema
    empty_df = df.head(0)
    res_empty = ts_decay_linear(empty_df, 3, dense=True)
    assert res_empty.height == 0
    assert res_empty.schema == empty_df.schema

    # Date-only frame
    date_only = pl.DataFrame({"Date": [0, 1, 2]})
    res_date = ts_decay_linear(date_only, 3, dense=True)
    assert res_date.equals(date_only)

    # Reject bool, non-integral float, and inf in dense=True; handle huge d without overflow
    for bad_d in (True, False, 2.5, float("inf"), float("nan"), "3"):
        with pytest.raises(ValueError, match="positive"):
            ts_decay_linear(df, bad_d, dense=True)  # type: ignore[arg-type]
    res_huge = ts_decay_linear(df, 10**20, dense=True)
    assert res_huge.schema == df.schema
    assert res_huge["F64"].to_list() == [None, None, None]
    assert res_huge["I"].to_list() == [None, None, None]


def test_decay_linear_spike_and_inf_recovery():
    """Both online and dense linear decay must resync after spikes and inf without unbounded drift."""
    import numpy as np
    from alphalab.dsl.operators.time_series import ts_decay_linear

    vals = [1.0] * 200
    vals[5] = 1e16
    df = pl.DataFrame({"Date": list(range(200)), "A": pl.Series("A", vals, dtype=pl.Float64)})

    for dense in (False, True):
        got = ts_decay_linear(df, 10, dense=dense)["A"].to_numpy()
        np.testing.assert_allclose(got[15:], 1.0, rtol=1e-12, atol=1e-12)

    inf_vals = [1.0, float("inf"), 1.0, 2.0, 3.0, 4.0, 5.0]
    df_inf = pl.DataFrame({"Date": list(range(len(inf_vals))), "A": inf_vals})
    for dense in (False, True):
        got_inf = ts_decay_linear(df_inf, 2, dense=dense)["A"].to_list()
        assert math.isinf(got_inf[1]) and math.isinf(got_inf[2])
        assert got_inf[3] == pytest.approx((1.0 + 2 * 2.0) / 3.0)
        assert got_inf[6] == pytest.approx((4.0 + 2 * 5.0) / 3.0)


def test_rolling_frame_huge_d_and_quantile_driver_validation():
    """Huge d values must not crash Numba with TypingError; bad d/driver raise ValueError."""
    from alphalab.dsl.operators.time_series import (
        ts_corr,
        ts_product,
        ts_quantile,
        ts_rank,
        ts_regression,
    )

    df = pl.DataFrame({"Date": [0, 1, 2, 3], "A": [1.0, 2.0, 3.0, 4.0]})
    assert ts_product(df, 10**20).height == 4
    assert ts_rank(df, 10**20).height == 4
    assert ts_corr(df, df, 10**20).height == 4
    assert ts_regression(df, df, 10**20).height == 4

    with pytest.raises(ValueError, match="positive"):
        ts_rank(df, "bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive"):
        ts_quantile(df, "bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown driver"):
        ts_quantile(df, 3, driver="invalid")


@pytest.mark.parametrize("n_rows", [1, 7, 8, 9, 15, 16, 17, 23, 24, 25])
def test_dense_decay_arrow_bitmap_byte_boundaries(n_rows: int):
    """Validity bitmap packing and null counts are exact across 8-bit byte boundaries."""
    from alphalab.dsl.operators.time_series import ts_decay_linear

    clean_vals = [float(i + 1) * 0.5 for i in range(n_rows)]
    null_vals: list[float | None] = [
        None if i in (0, 7, 8, 15, 16, n_rows - 1) and i % 3 == 0 else float(i + 1)
        for i in range(n_rows)
    ]
    nan_null_vals: list[float | None] = []
    for i in range(n_rows):
        if i % 7 == 2:
            nan_null_vals.append(None)
        elif i % 7 == 5:
            nan_null_vals.append(float("nan"))
        else:
            nan_null_vals.append(float(i - 3))

    df = pl.DataFrame({
        "Date": list(range(n_rows)),
        "clean": pl.Series("clean", clean_vals, dtype=pl.Float64),
        "with_nulls": pl.Series("with_nulls", null_vals, dtype=pl.Float64),
        "nan_and_null": pl.Series("nan_and_null", nan_null_vals, dtype=pl.Float64),
        "f32": pl.Series("f32", null_vals, dtype=pl.Float32),
    })

    for d in (1, 3, 8):
        result = ts_decay_linear(df, d, dense=True)
        assert result.columns == df.columns
        assert result.schema == df.schema
        assert result["Date"].to_list() == list(range(n_rows))

        expected_clean = _reference_dense_decay(clean_vals, d)
        expected_nulls = _reference_dense_decay(null_vals, d)
        expected_nan_null = _reference_dense_decay(nan_null_vals, d)

        assert result["clean"].null_count() == sum(v is None for v in expected_clean)
        assert result["with_nulls"].null_count() == sum(v is None for v in expected_nulls)
        assert result["nan_and_null"].null_count() == sum(v is None for v in expected_nan_null)
        assert result["f32"].null_count() == sum(v is None for v in expected_nulls)

        _assert_dense_series_matches(result["clean"].to_list(), expected_clean)
        _assert_dense_series_matches(result["with_nulls"].to_list(), expected_nulls)
        _assert_dense_series_matches(result["nan_and_null"].to_list(), expected_nan_null)
        _assert_dense_series_matches(
            result["f32"].to_list(), expected_nulls, rel=1e-6, abs_tol=1e-6
        )


def test_dense_decay_d1_zero_nulls_and_float_only_guards():
    """d=1 with zero nulls attaches no validity buffer; empty and d>height keep single date column."""
    from alphalab.dsl.operators.time_series import ts_decay_linear

    # Float-only frame with d=1 and zero nulls (including IEEE NaN, which is not a Polars null)
    df = pl.DataFrame({
        "Date": list(range(10)),
        "F64": pl.Series("F64", [1.0, float("nan"), 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], dtype=pl.Float64),
        "F32": pl.Series("F32", [float(i) for i in range(10)], dtype=pl.Float32),
    })

    res_d1 = ts_decay_linear(df, 1, dense=True)
    assert res_d1.columns == df.columns
    assert res_d1.schema == df.schema
    assert res_d1["F64"].null_count() == 0
    assert res_d1["F32"].null_count() == 0
    assert res_d1["F64"][0] == 1.0
    assert res_d1["F64"][1] is not None and math.isnan(res_d1["F64"][1])
    assert res_d1["F32"].to_list() == [float(i) for i in range(10)]

    # Float-only frame with empty height and d > height (non_floats is empty)
    empty_df = df.head(0)
    res_empty = ts_decay_linear(empty_df, 3, dense=True)
    assert res_empty.columns == empty_df.columns
    assert res_empty.schema == empty_df.schema
    assert res_empty.height == 0

    res_large = ts_decay_linear(df, 20, dense=True)
    assert res_large.columns == df.columns
    assert res_large.schema == df.schema
    assert res_large["F64"].to_list() == [None] * 10
    assert res_large["F32"].to_list() == [None] * 10


def test_dense_decay_mixed_float_and_int_columns_order_and_null_vs_nan():
    """Mixed Float32, Float64, and Int64 frames preserve column order, dtypes, and null vs NaN."""
    from alphalab.dsl.operators.time_series import ts_decay_linear

    f32_vals: list[float | None] = [1.0, 2.0, None, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    f64_vals: list[float | None] = [1.0, float("nan"), 3.0, 4.0, None, 6.0, 7.0, float("inf"), 9.0]
    int_vals: list[int | None] = [10, 20, 30, None, 50, 60, 70, 80, 90]

    df = pl.DataFrame({
        "Date": list(range(9)),
        "I0": pl.Series("I0", int_vals, dtype=pl.Int64),
        "F32": pl.Series("F32", f32_vals, dtype=pl.Float32),
        "F64": pl.Series("F64", f64_vals, dtype=pl.Float64),
        "I1": pl.Series("I1", list(range(9)), dtype=pl.Int64),
    })

    result = ts_decay_linear(df, 3, dense=True)
    assert result.columns == ["Date", "I0", "F32", "F64", "I1"]
    assert result.schema == df.schema

    # Polars null vs IEEE NaN distinction on F64:
    # row 0, 1: incomplete window -> Polars null (None)
    # row 2, 3: window contains NaN (no null) -> IEEE NaN (not None)
    # row 4, 5, 6: window contains None -> Polars null (None)
    # row 7, 8: window contains inf -> +inf
    _assert_dense_series_matches(result["F64"].to_list(), _reference_dense_decay(f64_vals, 3))
    _assert_dense_series_matches(
        result["F32"].to_list(), _reference_dense_decay(f32_vals, 3), rel=1e-6, abs_tol=1e-6
    )
    assert result["F64"].null_count() == 5  # rows 0, 1, 4, 5, 6
    assert result["I0"][2] == int((1 * 10 + 2 * 20 + 3 * 30) / 6)
    assert result["I0"][3] is None
    assert result["I1"][2] == int((1 * 0 + 2 * 1 + 3 * 2) / 6)
