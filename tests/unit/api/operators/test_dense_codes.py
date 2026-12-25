"""Unit, property, and regression tests for group._dense_codes."""

from __future__ import annotations

import inspect
from datetime import date, timedelta

import numba
import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings, strategies as st

from alphalab.dsl.operators import group as group_mod
from alphalab.dsl.operators._numba_kernels import (
    _factorize_float64_bits_serial,
    factorize_float64_bits,
    group_cartesian_product_f_order,
)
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


class TestFactorizeFloat64BitsParallel:
    """Verify bit-for-bit equality of parallel factorize_float64_bits against the serial helper."""

    @pytest.mark.parametrize("n", [65535, 65536, 65537, 100_003, 200_000])
    def test_multi_chunk_bit_for_bit_equality(self, n: int) -> None:
        rng = np.random.default_rng(100 + n)
        values = np.arange(60, dtype=np.float64) * 101010.0 - 500.0
        arr = values[rng.integers(0, len(values), size=n)]
        arr[rng.random(n) < 0.05] = np.nan
        # Introduce keys that first appear in later chunks only
        arr[n // 2] = 9_999_999.5
        arr[-1] = -8_888_888.25
        bits = np.ascontiguousarray(arr, dtype=np.float64).view(np.uint64)

        actual = factorize_float64_bits(bits)
        expected = _factorize_float64_bits_serial(bits)
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == np.int32
        assert actual.flags.c_contiguous

    def test_all_nan_first_chunk_and_identity_remap_chunks(self) -> None:
        n = 100_000
        arr = np.full(n, np.nan, dtype=np.float64)
        # First chunk is entirely NaN; later chunks contain repeated keys in identical order
        half = n // 2
        arr[half : half + 1000] = np.arange(1000, dtype=np.float64) % 25
        arr[half + 1000 :] = np.arange(n - half - 1000, dtype=np.float64) % 25
        bits = arr.view(np.uint64)

        np.testing.assert_array_equal(factorize_float64_bits(bits), _factorize_float64_bits_serial(bits))

    def test_signed_zeros_and_nonfinite_bit_patterns_across_chunks(self) -> None:
        n = 100_000
        rng = np.random.default_rng(2026)
        arr = rng.choice(np.array([1.0, 2.0, -3.5, 5e-324, -5e-324], dtype=np.float64), size=n)
        bits = np.ascontiguousarray(arr, dtype=np.float64).view(np.uint64).copy()

        # Place -0.0 in chunk 0 and +0.0 across later chunks
        neg_zero = np.uint64(0x8000000000000000)
        pos_zero = np.uint64(0x0000000000000000)
        bits[10] = neg_zero
        bits[n // 3] = pos_zero
        bits[2 * n // 3] = neg_zero
        bits[-1] = pos_zero

        # Place diverse non-finite IEEE-754 bit patterns across chunks
        nonfinite_positions = [0, 17, n // 4, n // 2, 3 * n // 4, n - 2]
        nonfinite_patterns = [
            np.uint64(0x7FF8000000000000),  # canonical quiet NaN
            np.uint64(0xFFF8000000001234),  # negative quiet NaN with payload
            np.uint64(0x7FF0000000000001),  # signaling NaN
            np.uint64(0x7FF0000000000000),  # +inf
            np.uint64(0xFFF0000000000000),  # -inf
            np.uint64(0x7FFFFFFFFFFFFFFF),  # max NaN payload
        ]
        for pos, pat in zip(nonfinite_positions, nonfinite_patterns):
            bits[pos] = pat

        actual = factorize_float64_bits(bits)
        expected = _factorize_float64_bits_serial(bits)
        np.testing.assert_array_equal(actual, expected)
        assert actual[10] == actual[n // 3] == actual[2 * n // 3] == actual[-1] >= 0
        for pos in nonfinite_positions:
            assert actual[pos] == -1

    def test_high_cardinality_parallel_resizing_and_overflow_fallback(self) -> None:
        rng = np.random.default_rng(77)

        # Case 1: 2,500 distinct keys (< per-chunk buffer limit) -> parallel path with hash resizing
        n = 100_000
        vals = np.arange(2500, dtype=np.float64) * 1.25 - 1000.0
        arr_mid = vals[rng.integers(0, len(vals), size=n)]
        arr_mid[:2500] = vals
        bits_mid = arr_mid.view(np.uint64)
        np.testing.assert_array_equal(
            factorize_float64_bits(bits_mid), _factorize_float64_bits_serial(bits_mid)
        )

        # Case 2: 10,000 distinct keys in chunk 0 -> triggers per-chunk overflow fallback to serial
        arr_over0 = np.arange(n, dtype=np.float64) % 10_000
        bits_over0 = arr_over0.view(np.uint64)
        np.testing.assert_array_equal(
            factorize_float64_bits(bits_over0), _factorize_float64_bits_serial(bits_over0)
        )

        # Case 3: low cardinality in chunk 0, overflow only in a later chunk
        arr_over_late = np.zeros(n, dtype=np.float64)
        arr_over_late[n // 2 : n // 2 + 5000] = np.arange(1, 5001, dtype=np.float64)
        bits_over_late = arr_over_late.view(np.uint64)
        np.testing.assert_array_equal(
            factorize_float64_bits(bits_over_late), _factorize_float64_bits_serial(bits_over_late)
        )

    def test_edge_cases_empty_single_all_nan_and_single_thread(self) -> None:
        empty = np.empty(0, dtype=np.uint64)
        np.testing.assert_array_equal(factorize_float64_bits(empty), _factorize_float64_bits_serial(empty))

        single_finite = np.array([42.0], dtype=np.float64).view(np.uint64)
        np.testing.assert_array_equal(
            factorize_float64_bits(single_finite), _factorize_float64_bits_serial(single_finite)
        )

        single_nan = np.array([np.nan], dtype=np.float64).view(np.uint64)
        np.testing.assert_array_equal(
            factorize_float64_bits(single_nan), _factorize_float64_bits_serial(single_nan)
        )

        all_nan_large = np.full(70_000, np.nan, dtype=np.float64).view(np.uint64)
        out_nan = factorize_float64_bits(all_nan_large)
        np.testing.assert_array_equal(out_nan, _factorize_float64_bits_serial(all_nan_large))
        assert (out_nan == -1).all()

        # Single-thread dispatch path on large array
        orig_threads = numba.get_num_threads()
        try:
            numba.set_num_threads(1)
            rng = np.random.default_rng(9)
            arr = rng.integers(0, 30, size=70_000).astype(np.float64)
            bits = arr.view(np.uint64)
            np.testing.assert_array_equal(
                factorize_float64_bits(bits), _factorize_float64_bits_serial(bits)
            )
        finally:
            numba.set_num_threads(orig_threads)

    def test_repeated_parallel_runs_are_deterministic(self) -> None:
        rng = np.random.default_rng(314)
        arr = rng.integers(0, 60, size=120_000).astype(np.float64)
        arr[rng.random(len(arr)) < 0.05] = np.nan
        bits = arr.view(np.uint64)
        expected = _factorize_float64_bits_serial(bits)

        for _ in range(10):
            np.testing.assert_array_equal(factorize_float64_bits(bits), expected)


class TestGroupCartesianProductFusedKernel:
    """Verify fused Fortran-order group_cartesian_product kernel and Arrow validity bitmaps."""

    @staticmethod
    def _ref_group_cartesian_product(g1: pl.DataFrame, g2: pl.DataFrame) -> pl.DataFrame:
        cols = g1.columns[1:]
        if not cols:
            return g1
        have = set(g2.columns[1:])
        second = g2.with_columns([pl.lit(None).alias(c) for c in cols if c not in have]).select(cols)
        a, b = _dense_codes(g1.select(cols)), _dense_codes(second)
        product = a.astype(np.int64) * (int(b.max(initial=-1)) + 1) + b
        product[(a < 0) | (b < 0)] = -1
        return (
            pl.DataFrame(product, schema=cols, orient="row")
            .with_columns(pl.when(pl.all() >= 0).then(pl.all()).otherwise(None))
            .insert_column(0, g1.to_series(0))
        )

    @pytest.mark.parametrize("n_rows", [1, 7, 8, 9, 15, 16, 17, 65])
    def test_arrow_validity_bitmap_and_null_counts(self, n_rows: int) -> None:
        """Verify LSB-first bit-packed Arrow validity and null_counts across byte boundaries."""
        rng = np.random.default_rng(100 + n_rows)
        n_cols = 40  # spans multiple 32-col tiles
        a = rng.integers(0, 5, size=(n_rows, n_cols), dtype=np.int32)
        b = rng.integers(0, 7, size=(n_rows, n_cols), dtype=np.int32)
        # Col 0: zero nulls, Col 1: all nulls, rest: mixed nulls
        a[rng.random((n_rows, n_cols)) < 0.25] = -1
        b[rng.random((n_rows, n_cols)) < 0.25] = -1
        a[:, 0] = 2
        b[:, 0] = 3
        a[:, 1] = -1
        b[:, 1] = 1

        out, valid_bits, null_counts = group_cartesian_product_f_order(a, b)
        assert out.shape == (n_cols, n_rows)
        assert out.dtype == np.int64
        assert out.flags.c_contiguous
        assert valid_bits.shape == (n_cols, (n_rows + 7) >> 3)
        assert valid_bits.dtype == np.uint8
        assert null_counts.shape == (n_cols,)
        assert null_counts.dtype == np.int64

        stride = int(b.max(initial=-1)) + 1
        expected_valid = (a >= 0) & (b >= 0)
        assert null_counts[0] == 0
        assert null_counts[1] == n_rows
        for j in range(n_cols):
            assert null_counts[j] == int((~expected_valid[:, j]).sum())
            for i in range(n_rows):
                bit = (int(valid_bits[j, i >> 3]) >> (i & 7)) & 1
                assert bit == int(expected_valid[i, j])
                if expected_valid[i, j]:
                    assert out[j, i] == int(a[i, j]) * stride + int(b[i, j])

    def test_matches_reference_with_edge_cases(self) -> None:
        """Verify zero-row, date-only, all-null, mismatched g2 columns, and mismatched dates."""
        # Date-only frame
        dates_only = pl.DataFrame({"Date": [date(2024, 1, 1), date(2024, 1, 2)]})
        assert group_cartesian_product(dates_only, dates_only).equals(dates_only)

        # Zero-row frame with value columns
        empty_g1 = pl.DataFrame({
            "Date": pl.Series([], dtype=pl.Date),
            "A": pl.Series([], dtype=pl.Float64),
            "B": pl.Series([], dtype=pl.Utf8),
        })
        empty_g2 = pl.DataFrame({
            "Date": pl.Series([], dtype=pl.Date),
            "A": pl.Series([], dtype=pl.Int64),
            "C": pl.Series([], dtype=pl.Utf8),
        })
        res_empty = group_cartesian_product(empty_g1, empty_g2)
        assert res_empty.height == 0
        assert res_empty.schema == {"Date": pl.Date, "A": pl.Int64, "B": pl.Int64}

        # Mismatched dates raise ValueError
        d1 = pl.DataFrame({"Date": [date(2024, 1, 1)], "A": [1.0]})
        d2 = pl.DataFrame({"Date": [date(2024, 1, 2)], "A": [1.0]})
        with pytest.raises(ValueError, match="matching dates"):
            group_cartesian_product(d1, d2)

        # Mismatched g2 columns (missing B, extra C, reordered) and all-null row
        dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(5)]
        g1 = pl.DataFrame({
            "Date": dates,
            "A": [1.0, -0.0, np.nan, 2.0, np.inf],
            "B": [0.0, 1.0, np.nan, 1.0, 2.0],
            "C": [2.0, 2.0, np.nan, 0.0, 1.0],
        })
        g2 = pl.DataFrame({
            "Date": dates,
            "C": ["x", "y", None, "x", "z"],
            "A": ["p", None, None, "q", "p"],
            "EXTRA": ["e"] * 5,
        })
        actual = group_cartesian_product(g1, g2)
        expected = self._ref_group_cartesian_product(g1, g2)
        assert actual.schema == expected.schema
        assert actual.equals(expected)
        assert actual["B"].null_count() == 5
        assert all(actual[c][2] is None for c in ("A", "B", "C"))

    def test_parallel_determinism_and_no_c_order_rebuild(self) -> None:
        """Verify repeated parallel runs are deterministic and no C-order or pl.when rebuild is used."""
        src = inspect.getsource(group_cartesian_product)
        assert 'orient="row"' not in src
        assert "orient='row'" not in src
        assert "pl.when" not in src

        rng = np.random.default_rng(77)
        n_rows, n_cols = 130, 70
        dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(n_rows)]
        cols = [f"S{j:03d}" for j in range(n_cols)]
        a_arr = rng.integers(0, 12, size=(n_rows, n_cols)).astype(np.float64)
        b_arr = rng.integers(0, 15, size=(n_rows, n_cols)).astype(np.float64)
        a_arr[rng.random((n_rows, n_cols)) < 0.1] = np.nan
        b_arr[rng.random((n_rows, n_cols)) < 0.1] = np.nan
        g1 = pl.DataFrame(np.asfortranarray(a_arr), schema=cols, orient="row").insert_column(
            0, pl.Series("Date", dates)
        )
        g2 = pl.DataFrame(np.asfortranarray(b_arr), schema=cols, orient="row").insert_column(
            0, pl.Series("Date", dates)
        )

        expected = self._ref_group_cartesian_product(g1, g2)
        first = group_cartesian_product(g1, g2)
        assert first.schema == expected.schema
        assert first.equals(expected)
        for _ in range(5):
            assert group_cartesian_product(g1, g2).equals(first)



@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.lists(st.one_of(st.none(), st.sampled_from(["p", "q", "x", "y", "z", "é", "Z", ""])), min_size=4, max_size=4),
        min_size=1,
        max_size=12,
    )
)
def test_string_codes_are_deterministic_sorted_label_order(rows: list[list[str | None]]) -> None:
    """Regression: string codes came from a shared Categorical table filled by parallel casts (thread-timing order)."""
    df = pl.DataFrame({c: [r[j] for r in rows] for j, c in enumerate("ABCD")}, schema={c: pl.Utf8 for c in "ABCD"})
    first = _dense_codes(df)
    np.testing.assert_array_equal(first, _reference_dense_codes(df))
    for _ in range(5):
        np.testing.assert_array_equal(_dense_codes(df), first)
