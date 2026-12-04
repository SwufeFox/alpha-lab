import math

import numpy as np
import polars as pl
import pytest

from alphalab.dsl import compute
from alphalab.sim.expr import prepare


def test_vector_neutralization_removes_only_the_observed_projection():
    x = pl.DataFrame({"date": [1, 2], "A": [5.0, 2.0], "B": [1.0, -3.0], "C": [None, 7.0]})
    y = pl.DataFrame({"date": [1, 2], "A": [1.0, 0.0], "B": [2.0, 0.0], "C": [6.0, float("inf")]})
    result = compute("vector_neut(x, y)", x=x, y=y)
    row = result.row(0)[1:]
    assert row[:2] == pytest.approx([3.6, -1.8])
    assert row[0] + row[1] * 2 == pytest.approx(0.0)
    assert result.row(1)[1:3] == (2.0, -3.0)
    assert all(math.isnan(value) for value in result["C"])


def test_scale_down_keeps_missing_and_undefined_ranges_missing():
    values = pl.DataFrame({"date": [1, 2], "A": [3.0, 7.0], "B": [5.0, 7.0], "C": [None, 7.0]})
    result = compute("scale_down(x, 0.5)", x=values)
    assert result.row(0)[1:3] == (-0.5, 0.5)
    assert math.isnan(result["C"][0])
    assert all(math.isnan(value) for value in result.row(1)[1:])


def test_fast_expression_comparison_names_and_boolean_flag():
    data = pl.DataFrame({"date": [1, 2, 3, 4], "A": [0.0, 4.0, float("nan"), None]})
    result = compute(prepare("signal = to_nan(x); greater(to_nan(signal, 3, reverse=true), 2)"), x=data)
    assert result["A"].to_list() == [True, True, True, True]
    filled = compute(prepare("to_nan(to_nan(x), -9, reverse=true)"), x=data)
    assert filled["A"].to_list() == [-9.0, 4.0, -9.0, -9.0]


@pytest.mark.parametrize(("name", "peer"), [("group_min", 2.0), ("group_max", 8.0)])
def test_group_extremes_use_both_group_labels_and_ignore_missing_values(name, peer):
    values = pl.DataFrame({"date": [1], "A": [2.0], "B": [8.0], "C": [-100.0], "D": [float("inf")], "E": [25.0]})
    left = pl.DataFrame({"date": [1], "A": ["x"], "B": ["x"], "C": ["x"], "D": ["x"], "E": ["y"]})
    right = pl.DataFrame({"date": [1], "A": [1], "B": [1], "C": [2], "D": [1]})
    result = compute(f"groups = group_cartesian_product(left, right); {name}(x, groups)", x=values, left=left, right=right)
    assert result.row(0)[1:5] == (peer, peer, -100.0, peer)
    assert math.isnan(result["E"][0])


@pytest.mark.parametrize(("name", "expected"), [
    ("vec_max", [5.0, None, None, 7.0]),
    ("vec_min", [1.0, None, None, 7.0]),
    ("vec_stddev", [2.0, None, None, 0.0]),
    ("vec_range", [4.0, None, None, 0.0]),
    ("vec_count", [3, 0, None, 1]),
])
def test_vector_reducers_keep_absent_and_empty_cells_distinct(name, expected):
    data = pl.DataFrame({"date": [1, 2, 3, 4], "A": [[1.0, None, 5.0], [], None, [7.0]]})
    result = compute(f"{name}(x)", x=data)
    values = [None if value is not None and np.isnan(value) else value for value in result["A"]]
    assert values == expected
