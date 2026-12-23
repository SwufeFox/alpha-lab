"""Unit, property, and regression tests for group._dense_codes."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings, strategies as st

from alphalab.dsl.operators import group as group_mod
from alphalab.dsl.operators.group import (
    _dense_codes,
    group_backfill,
    group_cartesian_product,
    group_max,
    group_mean,
    group_min,
    group_neutralize,
    group_rank,
    group_scale,
    group_zscore,
)


def _reference_dense_codes(group: pl.DataFrame) -> np.ndarray:
    """Reference O((R*C) log(R*C)) np.unique implementation for equivalence checks."""
    if group.width == 0 or group.height == 0:
        return np.empty(group.shape, dtype=np.int32)
    if any(dt in (pl.Utf8, pl.Categorical) or isinstance(dt, pl.Enum) for dt in group.dtypes):
        raw = group.select(pl.all().cast(pl.Utf8)).to_numpy().astype(object)
        valid = np.not_equal(raw, None)
    else:
        raw = group.select(pl.all().cast(pl.Float64)).to_numpy()
        valid = np.isfinite(raw)
    codes = np.full(raw.shape, -1, dtype=np.int32)
    if valid.any():
        codes[valid] = np.unique(raw[valid], return_inverse=True)[1]
    return codes


def _assert_partition_equivalent(actual: np.ndarray, expected: np.ndarray) -> None:
    """Verify actual has identical missing mask, dense codes 0..K-1, and bijective group identity."""
    assert actual.shape == expected.shape
    assert actual.dtype == np.int32

    actual_missing = actual == -1
    expected_missing = expected == -1
    np.testing.assert_array_equal(actual_missing, expected_missing)

    valid = ~expected_missing
    if not valid.any():
        return

    a_valid = actual[valid]
    e_valid = expected[valid]

    a_unique = np.unique(a_valid)
    e_unique = np.unique(e_valid)
    n_groups = len(e_unique)
    assert len(a_unique) == n_groups
    np.testing.assert_array_equal(a_unique, np.arange(n_groups, dtype=np.int32))

    # Every code in actual must map to a single unique code in expected, and vice versa.
    forward = np.full(n_groups, -1, dtype=np.int32)
    backward = np.full(n_groups, -1, dtype=np.int32)
    for a_code, e_code in zip(a_valid.tolist(), e_valid.tolist()):
        if forward[a_code] == -1:
            forward[a_code] = e_code
        else:
            assert forward[a_code] == e_code
        if backward[e_code] == -1:
            backward[e_code] = a_code
        else:
            assert backward[e_code] == a_code


class TestDenseCodesEquivalence:
    """Verify exact partition equivalence against the reference np.unique implementation."""

    def test_float64_signed_zero_nonfinite_and_sparse_gics(self) -> None:
        df = pl.DataFrame({
            "A": [-0.0, 0.0, np.nan, np.inf, -np.inf, 45102010.0],
            "B": [0.0, -0.0, 10101010.0, None, 45102010.0, -0.0],
            "C": [1e-308, -1e-308, np.nan, 10101010.0, 9_000_000_001.0, np.inf],
        })
        actual = _dense_codes(df)
        expected = _reference_dense_codes(df)
        _assert_partition_equivalent(actual, expected)
        # Signed zeros must share the exact same non-negative group code
        assert actual[0, 0] == actual[1, 0] == actual[0, 1] == actual[1, 1] == actual[5, 1] >= 0
        # Non-finite and null entries must map to -1
        assert actual[2, 0] == -1
        assert actual[3, 0] == -1
        assert actual[4, 0] == -1
        assert actual[3, 1] == -1
        assert actual[5, 2] == -1

    def test_int64_including_above_int32_and_nulls(self) -> None:
        df = pl.DataFrame({
            "A": pl.Series([45102010, 9_000_000_001, -9_000_000_001, None], dtype=pl.Int64),
            "B": pl.Series([9_000_000_001, 0, 45102010, -9_000_000_001], dtype=pl.Int64),
            "C": pl.Series([None, None, 0, 45102010], dtype=pl.Int64),
        })
        _assert_partition_equivalent(_dense_codes(df), _reference_dense_codes(df))

    def test_utf8_with_nulls_empty_and_unicode(self) -> None:
        df = pl.DataFrame({
            "A": ["tech", "", None, "fin", "αβγ"],
            "B": ["fin", "tech", "tech", "", None],
            "C": [None, "αβγ", "health", "fin", ""],
        })
        _assert_partition_equivalent(_dense_codes(df), _reference_dense_codes(df))

    def test_categorical_is_dense_even_after_prior_interning(self) -> None:
        # Pollute global Polars categorical cache with unrelated strings first.
        _ = pl.Series([f"noise_{i}" for i in range(500)], dtype=pl.Categorical)

        df = pl.DataFrame({
            "A": pl.Series(["tech", "fin", None, "tech"], dtype=pl.Categorical),
            "B": pl.Series(["fin", "energy", "tech", None], dtype=pl.Categorical),
        })
        actual = _dense_codes(df)
        _assert_partition_equivalent(actual, _reference_dense_codes(df))
        assert actual.max() == 2

    def test_enum_and_mixed_string_dtypes(self) -> None:
        enum_a = pl.Enum(["alpha", "beta"])
        enum_b = pl.Enum(["beta", "gamma"])
        df = pl.DataFrame({
            "A": pl.Series(["alpha", "beta", None], dtype=enum_a),
            "B": pl.Series(["beta", "gamma", "beta"], dtype=enum_b),
            "C": pl.Series(["gamma", None, "alpha"], dtype=pl.Utf8),
            "D": pl.Series(["alpha", "gamma", "beta"], dtype=pl.Categorical),
            "E": pl.Series([None, None, None], dtype=pl.Null),
        })
        _assert_partition_equivalent(_dense_codes(df), _reference_dense_codes(df))

    @pytest.mark.parametrize(
        "df",
        [
            pl.DataFrame({"A": pl.Series([None, None], dtype=pl.Float64), "B": pl.Series([np.nan, np.inf], dtype=pl.Float64)}),
            pl.DataFrame({"A": pl.Series([None, None], dtype=pl.Int64), "B": pl.Series([None, None], dtype=pl.Int64)}),
            pl.DataFrame({"A": pl.Series([None, None], dtype=pl.Null), "B": pl.Series([None, None], dtype=pl.Null)}),
            pl.DataFrame({"A": pl.Series([None, None], dtype=pl.Utf8), "B": pl.Series([None, None], dtype=pl.Utf8)}),
            pl.DataFrame({"A": pl.Series([None, None], dtype=pl.Categorical)}),
            pl.DataFrame({"A": pl.Series([None, None], dtype=pl.Enum(["x", "y"]))}),
        ],
    )
    def test_all_null_and_nonfinite_frames(self, df: pl.DataFrame) -> None:
        actual = _dense_codes(df)
        assert actual.shape == df.shape
        assert actual.dtype == np.int32
        assert (actual == -1).all()

    def test_empty_columns_and_empty_rows(self) -> None:
        empty_cols = pl.DataFrame({"Date": [1, 2, 3]}).drop("Date")
        out_cols = _dense_codes(empty_cols)
        assert out_cols.shape == empty_cols.shape
        assert out_cols.dtype == np.int32

        empty_rows_num = pl.DataFrame({"A": pl.Series([], dtype=pl.Float64), "B": pl.Series([], dtype=pl.Float64)})
        out_rows_num = _dense_codes(empty_rows_num)
        assert out_rows_num.shape == (0, 2)
        assert out_rows_num.dtype == np.int32

        empty_rows_str = pl.DataFrame({"A": pl.Series([], dtype=pl.Utf8), "B": pl.Series([], dtype=pl.Utf8)})
        out_rows_str = _dense_codes(empty_rows_str)
        assert out_rows_str.shape == (0, 2)
        assert out_rows_str.dtype == np.int32

    def test_high_cardinality_numeric_triggers_dynamic_resizing(self) -> None:
        # 2,500 distinct finite groups forces multiple hash-table doublings (64 -> ... -> 8192).
        rng = np.random.default_rng(7)
        n_groups = 2500
        values = np.arange(n_groups, dtype=np.float64) * 100.5 - 50000.0
        idx = rng.integers(0, n_groups, size=(120, 40))
        arr = values[idx]
        arr[0, 0] = np.nan
        arr[0, 1] = np.inf
        arr[0, 2] = -np.inf
        # Guarantee all 2,500 distinct values appear at least once
        arr.ravel()[3 : 3 + n_groups] = values
        df = pl.DataFrame(arr, schema=[f"S{j}" for j in range(40)])

        actual = _dense_codes(df)
        expected = _reference_dense_codes(df)
        _assert_partition_equivalent(actual, expected)
        assert actual.max() == n_groups - 1

    def test_high_cardinality_utf8(self) -> None:
        n_groups = 1500
        rng = np.random.default_rng(11)
        labels = [f"GRP_{k:04d}" for k in range(n_groups)]
        idx = rng.integers(0, n_groups, size=(80, 30))
        idx.ravel()[:n_groups] = np.arange(n_groups)
        label_series = pl.Series(labels, dtype=pl.Utf8)
        df = pl.DataFrame({
            f"S{j}": label_series.gather(idx[:, j]).alias(f"S{j}")
            for j in range(30)
        })
        actual = _dense_codes(df)
        expected = _reference_dense_codes(df)
        _assert_partition_equivalent(actual, expected)
        assert actual.max() == n_groups - 1

    def test_all_nine_group_operators_with_signed_zero_and_string_types(self) -> None:
        dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(4)]
        x = pl.DataFrame({
            "Date": dates,
            "A": [1.0, 2.0, np.nan, 4.0],
            "B": [3.0, 6.0, 5.0, 8.0],
            "C": [10.0, 20.0, 30.0, 40.0],
            "D": [14.0, 24.0, 34.0, 44.0],
        })
        w = pl.DataFrame({
            "Date": dates,
            "A": [1.0] * 4,
            "B": [2.0] * 4,
            "C": [1.0] * 4,
            "D": [3.0] * 4,
        })
        g_signed = pl.DataFrame({
            "Date": dates,
            "A": [-0.0, 0.0, -0.0, 0.0],
            "B": [0.0, -0.0, 0.0, -0.0],
            "C": [1.0, 1.0, 1.0, 1.0],
            "D": [1.0, 1.0, 1.0, 1.0],
        })
        g_utf8 = pl.DataFrame({
            "Date": dates,
            "A": ["g0"] * 4,
            "B": ["g0"] * 4,
            "C": ["g1"] * 4,
            "D": ["g1"] * 4,
        })
        g_cat = g_utf8.with_columns(pl.exclude("Date").cast(pl.Categorical))
        g_enum = g_utf8.with_columns(pl.exclude("Date").cast(pl.Enum(["g0", "g1"])))

        for op in (group_min, group_max, group_neutralize, group_zscore, group_scale, group_rank):
            ref = op(x, g_utf8)
            assert op(x, g_signed).equals(ref), op.__name__
            assert op(x, g_cat).equals(ref), op.__name__
            assert op(x, g_enum).equals(ref), op.__name__

        ref_mean = group_mean(x, w, g_utf8)
        assert group_mean(x, w, g_signed).equals(ref_mean)
        assert group_mean(x, w, g_cat).equals(ref_mean)
        assert group_mean(x, w, g_enum).equals(ref_mean)

        ref_bf = group_backfill(x, g_utf8, d=2)
        assert group_backfill(x, g_signed, d=2).equals(ref_bf)
        assert group_backfill(x, g_cat, d=2).equals(ref_bf)
        assert group_backfill(x, g_enum, d=2).equals(ref_bf)

        cp = group_cartesian_product(g_signed, g_utf8)
        assert cp.shape == g_signed.shape
        # (g0, g0) in A and B should share the same product code; (g1, g1) in C and D share another
        assert cp["A"].equals(cp["B"])
        assert cp["C"].equals(cp["D"])
        assert cp["A"][0] != cp["C"][0]


class TestDenseCodesLayout:
    """Verify _dense_codes always returns a C-contiguous int32 matrix."""

    @pytest.mark.parametrize(
        "name,df",
        [
            (
                "float64",
                pl.DataFrame({"A": [1.0, -0.0, np.nan, 2.0], "B": [0.0, 2.0, 1.0, np.inf]}),
            ),
            (
                "int64",
                pl.DataFrame(
                    {
                        "A": pl.Series([10, 20, None, 30], dtype=pl.Int64),
                        "B": pl.Series([20, 30, 10, None], dtype=pl.Int64),
                    }
                ),
            ),
            (
                "utf8",
                pl.DataFrame({"A": ["tech", "fin", None, "tech"], "B": ["fin", "energy", "tech", ""]}),
            ),
            (
                "categorical",
                pl.DataFrame(
                    {
                        "A": pl.Series(["tech", "fin", None, "tech"], dtype=pl.Categorical),
                        "B": pl.Series(["fin", "energy", "tech", None], dtype=pl.Categorical),
                    }
                ),
            ),
            (
                "enum",
                pl.DataFrame(
                    {
                        "A": pl.Series(["g0", "g1", None, "g0"], dtype=pl.Enum(["g0", "g1", "g2"])),
                        "B": pl.Series(["g1", "g2", "g0", "g1"], dtype=pl.Enum(["g0", "g1", "g2"])),
                    }
                ),
            ),
            (
                "empty_cols",
                pl.DataFrame({"Date": [1, 2, 3]}).drop("Date"),
            ),
            (
                "empty_rows_float64",
                pl.DataFrame({"A": pl.Series([], dtype=pl.Float64), "B": pl.Series([], dtype=pl.Float64)}),
            ),
            (
                "empty_rows_utf8",
                pl.DataFrame({"A": pl.Series([], dtype=pl.Utf8), "B": pl.Series([], dtype=pl.Utf8)}),
            ),
        ],
    )
    def test_dense_codes_returns_c_contiguous_int32(self, name: str, df: pl.DataFrame) -> None:
        codes = _dense_codes(df)
        assert codes.dtype == np.int32, name
        assert codes.shape == df.shape, name
        assert codes.flags.c_contiguous, f"{name}: expected C-contiguous array, got flags={codes.flags}"


class TestDenseCodesRegressionGuard:
    """Fail if _dense_codes reverts to np.unique sorting or Python object-array conversion."""

    def test_does_not_call_np_unique_or_object_array(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _forbidden_unique(*args, **kwargs):
            raise AssertionError("_dense_codes must not fall back to np.unique")

        monkeypatch.setattr(np, "unique", _forbidden_unique)

        num_df = pl.DataFrame({"A": [1.0, -0.0, np.nan, np.inf], "B": [0.0, 2.0, 1.0, -np.inf]})
        int_df = pl.DataFrame({"A": [10, 20, None], "B": [20, 9_000_000_001, 10]})
        str_df = pl.DataFrame({"A": ["x", "y", None], "B": ["y", "z", "x"]})
        cat_df = str_df.with_columns(pl.all().cast(pl.Categorical))
        enum_df = str_df.with_columns(pl.all().cast(pl.Enum(["x", "y", "z"])))

        for df in (num_df, int_df, str_df, cat_df, enum_df):
            codes = _dense_codes(df)
            assert codes.dtype == np.int32
            assert codes.shape == df.shape

        import inspect

        src = inspect.getsource(group_mod._dense_codes)
        assert "np.unique" not in src
        assert "astype(object)" not in src


@settings(max_examples=40, deadline=None)
@given(
    rows=st.integers(min_value=1, max_value=8),
    cols=st.integers(min_value=1, max_value=6),
    data=st.data(),
)
def test_property_numeric_dense_codes_matches_reference(rows: int, cols: int, data: st.DataObject) -> None:
    cell_strategy = st.one_of(
        st.sampled_from([-0.0, 0.0, 1.0, -1.0, np.nan, np.inf, -np.inf, 45102010.0, 9_000_000_001.0]),
        st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    )
    matrix = data.draw(
        st.lists(st.lists(cell_strategy, min_size=cols, max_size=cols), min_size=rows, max_size=rows)
    )
    df = pl.DataFrame({f"C{j}": [matrix[i][j] for i in range(rows)] for j in range(cols)})
    _assert_partition_equivalent(_dense_codes(df), _reference_dense_codes(df))


@settings(max_examples=40, deadline=None)
@given(
    rows=st.integers(min_value=1, max_value=8),
    cols=st.integers(min_value=1, max_value=6),
    data=st.data(),
)
def test_property_string_dense_codes_matches_reference(rows: int, cols: int, data: st.DataObject) -> None:
    cell_strategy = st.one_of(st.none(), st.sampled_from(["", "A", "B", "tech", "fin", "αβ"]))
    matrix = data.draw(
        st.lists(st.lists(cell_strategy, min_size=cols, max_size=cols), min_size=rows, max_size=rows)
    )
    df = pl.DataFrame(
        {f"C{j}": pl.Series([matrix[i][j] for i in range(rows)], dtype=pl.Utf8) for j in range(cols)}
    )
    _assert_partition_equivalent(_dense_codes(df), _reference_dense_codes(df))
