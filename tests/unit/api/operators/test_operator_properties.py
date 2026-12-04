"""Properties of the public DSL, tested against independent small reference models."""

from itertools import product
from statistics import NormalDist

import numpy as np
import polars as pl
import pytest

from alphalab.dsl import compute, operators as op
from alphalab.dsl.parser import AlphaParseError


def _panel(values: np.ndarray) -> pl.DataFrame:
    names = [f"S{j}" for j in range(values.shape[1])]
    return pl.DataFrame(values, schema=names, orient="row").insert_column(0, pl.Series("date", range(len(values))))


def _values(frame: pl.DataFrame) -> np.ndarray:
    return frame.select(pl.exclude("date")).to_numpy()


@pytest.mark.parametrize("window", range(1, 6))
def test_extrema_and_previous_distinct_value_match_trailing_slice(window):
    # Exhaust all four-session histories over this alphabet, including repeated extrema and gaps.
    values = np.array(list(product((-1.0, 0.0, 1.0, np.nan), repeat=4))).T
    frame = _panel(values)
    highest, lowest, distinct = (np.full_like(values, np.nan) for _ in range(3))
    for col, series in enumerate(values.T):
        for row, current in enumerate(series):
            if np.isnan(current):
                continue
            eligible = [(i, series[i]) for i in range(max(0, row - window + 1), row + 1) if not np.isnan(series[i])]
            if row + 1 >= window:
                highest[row, col] = row - max(eligible, key=lambda item: (item[1], item[0]))[0]
                lowest[row, col] = row - min(eligible, key=lambda item: (item[1], -item[0]))[0]
            distinct[row, col] = next((value for _, value in reversed(eligible) if value != current), np.nan)
    for result, expected in ((op.ts_arg_max(frame, window), highest),
                             (op.ts_arg_min(frame, window), lowest),
                             (op.last_diff_value(frame, window), distinct)):
        assert result["date"].equals(frame["date"])
        np.testing.assert_array_equal(_values(result), expected)


@pytest.mark.parametrize("window", [31, 256, 350])
def test_rolling_rank_and_quantile_match_window_counts(window):
    rng = np.random.default_rng(7261)
    values = rng.choice([-np.inf, -1.0, -0.0, 0.0, 1.0, np.inf, np.nan], size=(300, 3))
    frame = _panel(values)
    percentile = np.full_like(values, np.nan)
    ordered_rank = np.full_like(values, np.nan)
    for row, current in enumerate(values):
        trailing = values[max(0, row + 1 - window):row + 1]
        for col, value in enumerate(current):
            if np.isnan(value):
                continue
            column = trailing[:, col]
            count = np.count_nonzero(~np.isnan(column))
            below = np.count_nonzero(column < value)
            percentile[row, col] = (below + 0.5) / count
            ordered_rank[row, col] = 2.0 + (below / (count - 1) if count > 1 else 0.5)
    gaussian = np.full_like(values, np.nan)
    valid = ~np.isnan(percentile)
    normal = NormalDist()
    gaussian[valid] = [normal.inv_cdf(p) for p in percentile[valid]]
    np.testing.assert_array_equal(_values(op.ts_rank(frame, window, 2.0)), ordered_rank)
    np.testing.assert_array_equal(_values(op.ts_quantile(frame, window, "uniform")), 2.0 * percentile - 1.0)
    np.testing.assert_allclose(_values(op.ts_quantile(frame, window)), gaussian, rtol=2e-8, atol=2e-9)


def test_cross_sectional_gaussian_quantile_matches_normal_cdf():
    values = np.vstack((np.arange(64, dtype=float), np.full(64, np.nan), np.full(64, np.nan)))
    values[1, 17] = 5.0
    expected = np.full_like(values, np.nan)
    normal = NormalDist()
    expected[0] = [normal.inv_cdf((1.0 + j * 62.0 / 63.0) / 64.0) for j in range(64)]
    expected[1, 17] = 0.0
    np.testing.assert_allclose(_values(op.quantile(_panel(values))), expected, rtol=2e-8, atol=2e-9)


@pytest.mark.parametrize("lag", [0, 0.0, 1, 3])
def test_regression_aligns_each_outcome_with_its_lagged_predictor(lag):
    x = np.array([2.0, 4.0, -1.0, 0.0, 6.0, -2.0, 11.0])
    offset = int(lag)
    y = np.full_like(x, np.nan)
    y[offset:] = 5.0 + 3.0 * x[:len(x) - offset]
    expected = np.full((len(y), 1), 3.0)
    expected[:offset + 2] = np.nan
    actual = op.ts_regression(_panel(y[:, None]), _panel(x[:, None]), 3, lag=lag, rettype="beta")
    np.testing.assert_allclose(_values(actual), expected, rtol=1e-15, atol=0.0)


@pytest.mark.parametrize("window,cutoff", [(1, 4.0), (3, 0.0), (3, 1.0), (9, 1.5)])
def test_group_backfill_matches_winsorized_history_and_is_prefix_invariant(window, cutoff):
    rng = np.random.default_rng(2004)
    values = rng.choice([-12.0, 0.0, 1.0, 5.0, 100.0, np.inf, np.nan], size=(6, 8))
    groups = rng.choice([1201.0, 2560.0, 3530.0, np.nan], size=values.shape)
    expected = np.where(np.isfinite(values), values, np.nan)
    for row, col in np.argwhere(np.isnan(expected)):
        current_group = groups[row, col]
        candidates = [values[i, j] for i in range(max(0, row + 1 - window), row + 1) for j in range(values.shape[1])
                      if groups[i, j] == current_group and np.isfinite(values[i, j])]
        if candidates:
            mean, deviation = np.mean(candidates), np.std(candidates)
            expected[row, col] = np.mean(np.clip(candidates, mean - cutoff * deviation, mean + cutoff * deviation))
    panel, labels = _panel(values), _panel(groups)
    result = op.group_backfill(panel, labels, window, cutoff)
    np.testing.assert_allclose(_values(result), expected, rtol=2e-13, atol=2e-13)
    assert int(result.null_count().sum_horizontal()[0]) == np.count_nonzero(np.isnan(expected))
    assert result.head(4).equals(op.group_backfill(panel.head(4), labels.head(4), window, cutoff))


def test_cross_sectional_rank_ties_and_missing_values_are_permutation_invariant():
    """The tie and missing-value fixes in 9895e1f, 71250a0 and 409b379."""
    values = np.array(list(product((-1.0, 0.0, 1.0, np.nan, np.inf), repeat=3)))
    panel = _panel(values)
    expected = np.full_like(values, np.nan)
    for i, row in enumerate(values):
        finite = sorted(value for value in row if np.isfinite(value))
        for j, value in enumerate(row):
            if np.isfinite(value):
                indices = [k for k, item in enumerate(finite) if item == value]
                expected[i, j] = (indices[0] + indices[-1]) / (2 * max(len(finite) - 1, 1))
    for names in (("S0", "S1", "S2"), ("S1", "S2", "S0"), ("S2", "S1", "S0")):
        result = op.rank(panel.select("date", *names)).select(panel.columns)
        np.testing.assert_array_equal(_values(result), expected)


@pytest.mark.parametrize("expression, operation", [
    ("x < y", lambda x, y: float(x < y)),
    ("x == y", lambda x, y: float(x == y)),
    ("x & y", lambda x, y: float(bool(x) and bool(y))),
    ("x | y", lambda x, y: float(bool(x) or bool(y))),
    ("min(x, y)", min),
    ("max(x, y)", max),
])
def test_binary_dsl_operations_propagate_missing_operands(expression, operation):
    """Keep the null and NaN propagation fixed in 0cc6ff6."""
    pairs = list(product((None, np.nan, -2.0, 0.0, 3.0), repeat=2))
    left, right = map(list, zip(*pairs, strict=True))
    dates = range(len(pairs))
    actual = compute(expression, x=pl.DataFrame({"date": dates, "S": left}),
                     y=pl.DataFrame({"date": dates, "S": right}))
    expected = [None if a is None or b is None or np.isnan(a) or np.isnan(b) else operation(a, b) for a, b in pairs]
    assert actual["S"].to_list() == expected


@pytest.mark.parametrize("expression", ["7 if x else 2", "if_else(x, 7, 2)", "a if x else b", "if_else(x, a, b)"])
def test_dsl_conditionals_agree_on_missing_and_nonzero_conditions(expression):
    """The false-on-missing contract from 71250a0 also applies to ternaries."""
    cases = [None, np.nan, -np.inf, -3.0, -0.0, 0.0, 1.0, np.inf]
    dates = range(len(cases))
    x = pl.DataFrame({"date": dates, "S": cases})
    a, b = (pl.DataFrame({"date": dates, "S": [branch] * len(cases)}) for branch in (7, 2))
    expected = [7 if val is not None and not np.isnan(val) and val != 0 else 2 for val in cases]
    assert compute(expression, x=x, a=a, b=b)["S"].to_list() == expected


@pytest.mark.parametrize("driver", ["uniform", "gaussian"])
def test_quantile_driver_literals_are_preserved_by_the_dsl(driver):
    frame = _panel(np.array([[0.0, 1.0], [2.0, 1.0], [np.nan, 3.0]]))
    expected = op.ts_quantile(frame, 2, driver)
    assert compute(f"ts_quantile(x, 2, '{driver}')", x=frame).equals(expected)
    assert compute(f"ops.ts_quantile(x, 2, driver='{driver}')", x=frame).equals(expected)
    with pytest.raises(AlphaParseError, match="Unsupported constant type"):
        compute(f"label = '{driver}'\nx", x=frame)
