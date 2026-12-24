"""Parity, edge-case, and regression tests for Numba elementwise binary DSL kernels."""

from __future__ import annotations

import math
import operator
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from alphalab.dsl import Alpha, ColumnMismatchError, DateMismatchError, compute
from alphalab.dsl import operators as ops


def _make_dates(n: int) -> pl.Series:
    return pl.Series("Date", [date(2024, 1, 1) + timedelta(days=i) for i in range(n)], dtype=pl.Date)


def _assert_frame_bit_exact(actual: pl.DataFrame, expected: pl.DataFrame) -> None:
    """Assert identical columns, dtypes, null positions, NaN positions, and bit-exact values."""
    assert actual.columns == expected.columns
    assert actual.schema == expected.schema
    assert actual.height == expected.height

    for col in actual.columns:
        a = actual[col]
        e = expected[col]
        assert a.dtype == e.dtype, f"dtype mismatch in {col}: {a.dtype} != {e.dtype}"
        assert a.is_null().to_list() == e.is_null().to_list(), f"null mask mismatch in {col}"
        if a.dtype.is_float():
            assert a.is_nan().to_list() == e.is_nan().to_list(), f"NaN mask mismatch in {col}"
            for idx, (av, ev) in enumerate(zip(a.to_list(), e.to_list(), strict=True)):
                if av is None and ev is None:
                    continue
                assert av is not None and ev is not None
                if math.isnan(av) and math.isnan(ev):
                    continue
                assert av == ev, f"value mismatch at {col}[{idx}]: {av!r} != {ev!r}"
                assert math.copysign(1.0, av) == math.copysign(1.0, ev), (
                    f"sign bit mismatch at {col}[{idx}]: {av!r} != {ev!r}"
                )
        else:
            assert a.to_list() == e.to_list(), f"value mismatch in {col}: {a.to_list()} != {e.to_list()}"


# ---------------------------------------------------------------------------
# Reference Polars implementations (mirroring pre-Numba semantics)
# ---------------------------------------------------------------------------


def _ref_truth(e: pl.Expr, dtype: pl.DataType) -> pl.Expr:
    if dtype == pl.Boolean:
        return e
    return (e.fill_nan(None) if dtype.is_float() else e) != 0


def _ref_logical(fn, inputs: list[pl.DataFrame]) -> pl.DataFrame:
    template = inputs[0]
    cols = template.columns[1:]
    schemas = [df.schema for df in inputs]
    numeric = any(sch[c] != pl.Boolean for sch in schemas for c in cols)

    def one(c: str) -> pl.Expr:
        vals = [
            _ref_truth(pl.col(c) if i == 0 else pl.lit(df[c]), sch[c])
            for i, (df, sch) in enumerate(zip(inputs, schemas, strict=True))
        ]
        out = pl.when(pl.any_horizontal(*[v.is_null() for v in vals])).then(None).otherwise(fn(*vals))
        return (out.cast(pl.Float64) if numeric else out).alias(c)

    return template.select(pl.col(template.columns[0]), *[one(c) for c in cols])


def _ref_compare(x: pl.DataFrame, y: pl.DataFrame, op, *, as_float: bool) -> pl.DataFrame:
    def num(e: pl.Expr) -> pl.Expr:
        return e.cast(pl.Float64).fill_nan(None)

    date_col = x.columns[0]
    cols = x.columns[1:]
    exprs = []
    for c in cols:
        e = op(num(pl.col(c)), num(pl.lit(y[c])))
        exprs.append((e.cast(pl.Float64) if as_float else e).alias(c))
    return x.select(pl.col(date_col), *exprs)


def _ref_if_else(cond: pl.DataFrame, then_, else_) -> pl.DataFrame:
    date_col, *cols = cond.columns
    schema = cond.schema

    def truthy(c: str, dtype: pl.DataType) -> pl.Expr:
        if dtype == pl.Boolean:
            return pl.col(c).fill_null(False)
        e = pl.col(c).fill_nan(None) if dtype.is_float() else pl.col(c)
        return (e != 0).fill_null(False)

    return cond.select(
        pl.col(date_col),
        *[
            pl.when(truthy(c, schema[c]))
            .then(then_[c] if isinstance(then_, pl.DataFrame) else pl.lit(then_))
            .otherwise(else_[c] if isinstance(else_, pl.DataFrame) else pl.lit(else_))
            .alias(c)
            for c in cols
        ],
    )


def _ref_power(x: pl.DataFrame, y: pl.DataFrame) -> pl.DataFrame:
    date_col, *cols = x.columns
    return x.select(pl.col(date_col), *[(pl.col(c).pow(y[c])).alias(c) for c in cols])


def _ref_extreme(args: tuple[object, ...], *, largest: bool) -> pl.DataFrame:
    template = next(a for a in args if isinstance(a, pl.DataFrame))
    cols = template.columns[1:]
    if not cols:
        return template.select(template.columns[0])
    reduce = np.maximum if largest else np.minimum
    acc: object = None
    for a in args:
        op = a.select(cols).cast(pl.Float64).to_numpy() if isinstance(a, pl.DataFrame) else np.float64(a)
        acc = op if acc is None else reduce(acc, op)
    out = pl.from_numpy(np.ascontiguousarray(acc), schema=cols, orient="row")
    out = out.select(pl.all().fill_nan(None).cast(pl.Float64))
    return out.insert_column(0, template[template.columns[0]])


# ---------------------------------------------------------------------------
# Bit-exact parity tests across edge values & dtypes
# ---------------------------------------------------------------------------


_SPECIAL_FLOATS = [
    None,
    float("nan"),
    float("inf"),
    float("-inf"),
    0.0,
    -0.0,
    1.0,
    -1.0,
    2.0,
    -2.0,
    0.5,
    -0.5,
]


@pytest.fixture
def special_float_pair() -> tuple[pl.DataFrame, pl.DataFrame]:
    """All pairwise combinations of special Float64 values across two symbol columns."""
    xs = [x for x in _SPECIAL_FLOATS for _ in _SPECIAL_FLOATS]
    ys = [y for _ in _SPECIAL_FLOATS for y in _SPECIAL_FLOATS]
    dates = _make_dates(len(xs))
    df1 = pl.DataFrame({"Date": dates, "A": xs, "B": list(reversed(xs))})
    df2 = pl.DataFrame({"Date": dates, "A": ys, "B": list(reversed(ys))})
    return df1, df2


class TestBitExactParity:
    """Bit-for-bit and dtype parity against reference Polars implementations."""

    @pytest.mark.parametrize(
        "op_fn,ref_fn",
        [
            (ops.and_, operator.and_),
            (ops.or_, operator.or_),
        ],
    )
    def test_logical_binary_special_floats(self, special_float_pair, op_fn, ref_fn) -> None:
        df1, df2 = special_float_pair
        df1_orig = df1.clone()
        df2_orig = df2.clone()
        actual = op_fn(df1, df2)
        expected = _ref_logical(ref_fn, [df1, df2])
        _assert_frame_bit_exact(actual, expected)
        assert df1.equals(df1_orig)
        assert df2.equals(df2_orig)

    def test_logical_not_special_floats(self, special_float_pair) -> None:
        df1, _ = special_float_pair
        actual = ops.not_(df1)
        expected = _ref_logical(operator.invert, [df1])
        _assert_frame_bit_exact(actual, expected)

    @pytest.mark.parametrize(
        "op_fn,ref_op",
        [
            (ops.lt, operator.lt),
            (ops.le, operator.le),
            (ops.gt, operator.gt),
            (ops.ge, operator.ge),
            (ops.eq, operator.eq),
            (ops.ne, operator.ne),
        ],
    )
    def test_compare_ops_special_floats(self, special_float_pair, op_fn, ref_op) -> None:
        df1, df2 = special_float_pair
        actual = op_fn(df1, df2)
        expected = _ref_compare(df1, df2, ref_op, as_float=False)
        _assert_frame_bit_exact(actual, expected)

    @pytest.mark.parametrize(
        "alpha_op,ref_op",
        [
            (operator.lt, operator.lt),
            (operator.le, operator.le),
            (operator.gt, operator.gt),
            (operator.ge, operator.ge),
            (operator.eq, operator.eq),
            (operator.ne, operator.ne),
        ],
    )
    def test_alpha_compare_special_floats(self, special_float_pair, alpha_op, ref_op) -> None:
        df1, df2 = special_float_pair
        actual = alpha_op(Alpha(df1), Alpha(df2)).data
        expected = _ref_compare(df1, df2, ref_op, as_float=True)
        _assert_frame_bit_exact(actual, expected)

    @pytest.mark.parametrize(
        "alpha_op,ref_op",
        [
            (operator.and_, operator.and_),
            (operator.or_, operator.or_),
        ],
    )
    def test_alpha_logical_special_floats(self, special_float_pair, alpha_op, ref_op) -> None:
        df1, df2 = special_float_pair
        actual = alpha_op(Alpha(df1), Alpha(df2)).data
        expected = _ref_logical(ref_op, [df1, df2])
        _assert_frame_bit_exact(actual, expected)

    def test_power_special_floats(self, special_float_pair) -> None:
        df1, df2 = special_float_pair
        actual_ops = ops.power(df1, df2)
        actual_alpha = (Alpha(df1) ** Alpha(df2)).data
        expected = _ref_power(df1, df2)
        _assert_frame_bit_exact(actual_ops, expected)
        _assert_frame_bit_exact(actual_alpha, expected)

    def test_power_mixed_int_and_float_dtypes(self) -> None:
        dates = _make_dates(5)
        df_i = pl.DataFrame({"Date": dates, "A": [2, 3, None, 0, -2], "B": [1, 2, 3, 4, 5]})
        df_f = pl.DataFrame({"Date": dates, "A": [2.0, 0.5, 2.0, 0.0, 2.0], "B": [0.0, float("nan"), None, 1.0, -1.0]})
        _assert_frame_bit_exact(ops.power(df_i, df_f), _ref_power(df_i, df_f))
        _assert_frame_bit_exact(ops.power(df_f, df_i), _ref_power(df_f, df_i))
        _assert_frame_bit_exact((Alpha(df_i) ** Alpha(df_f)).data, _ref_power(df_i, df_f))

        # Pure Int64 ** Int64 (non-negative exponents) falls back to Polars Int64
        df_pos_i = pl.DataFrame({"Date": dates, "A": [2, 3, None, 0, 4], "B": [1, 2, 3, 2, 1]})
        df_exp_i = pl.DataFrame({"Date": dates, "A": [3, 2, 2, 0, 1], "B": [0, 3, 2, 1, None]})
        _assert_frame_bit_exact(ops.power(df_pos_i, df_exp_i), _ref_power(df_pos_i, df_exp_i))
        _assert_frame_bit_exact((Alpha(df_pos_i) ** Alpha(df_exp_i)).data, _ref_power(df_pos_i, df_exp_i))

    def test_signed_power_df_df(self) -> None:
        dates = _make_dates(6)
        x = pl.DataFrame({"Date": dates, "A": [-4.0, -2.0, 0.0, 2.0, None, float("nan")], "B": [9.0, -9.0, 1.0, -1.0, 4.0, -4.0]})
        y = pl.DataFrame({"Date": dates, "A": [0.5, 2.0, 2.0, 3.0, 2.0, 2.0], "B": [0.5, 0.5, None, float("nan"), 0.0, 1.0]})
        res = ops.signed_power(x, y)
        assert res["A"][0] == -2.0
        assert res["A"][1] == -4.0
        assert res["A"][2] == 0.0
        assert res["A"][3] == 8.0
        assert res["A"][4] is None
        assert math.isnan(res["A"][5])
        assert res["B"][0] == 3.0
        assert res["B"][1] == -3.0
        assert res["B"][2] is None

    def test_logical_boolean_int64_mixed_dtypes(self) -> None:
        dates = _make_dates(9)
        b1 = pl.DataFrame({
            "Date": dates,
            "A": pl.Series([True, True, True, False, False, False, None, None, None], dtype=pl.Boolean),
            "B": pl.Series([True, False, None, True, False, None, True, False, None], dtype=pl.Boolean),
        })
        b2 = pl.DataFrame({
            "Date": dates,
            "A": pl.Series([True, False, None, True, False, None, True, False, None], dtype=pl.Boolean),
            "B": pl.Series([False, True, True, None, None, False, True, None, False], dtype=pl.Boolean),
        })
        i1 = pl.DataFrame({"Date": dates, "A": [1, 0, -3, None, 2, 0, 1, None, 0], "B": [0, 1, 2, 0, None, -1, 0, 3, None]})
        f1 = pl.DataFrame({"Date": dates, "A": [1.0, 0.0, float("nan"), None, -2.5, 0.0, 1.0, 0.0, -0.0], "B": [0.0, 1.0, None, float("nan"), 2.0, 0.0, -1.0, 0.0, 1.0]})

        for left, right in [(b1, b2), (i1, f1), (b1, f1), (b1, i1), (i1, i1)]:
            _assert_frame_bit_exact(ops.and_(left, right), _ref_logical(operator.and_, [left, right]))
            _assert_frame_bit_exact(ops.or_(left, right), _ref_logical(operator.or_, [left, right]))
            _assert_frame_bit_exact(ops.not_(left), _ref_logical(operator.invert, [left]))

        # Sliced Boolean DataFrame (non-zero Arrow offset)
        _assert_frame_bit_exact(ops.and_(b1[1:], b2[1:]), _ref_logical(operator.and_, [b1[1:], b2[1:]]))
        _assert_frame_bit_exact(ops.or_(b1[1:], b2[1:]), _ref_logical(operator.or_, [b1[1:], b2[1:]]))
        _assert_frame_bit_exact(ops.not_(b1[1:]), _ref_logical(operator.invert, [b1[1:]]))

    @pytest.mark.parametrize(
        "op_fn,dsl_name,largest",
        [
            (ops.min, "min", False),
            (ops.max, "max", True),
        ],
    )
    def test_extreme_special_floats_and_dsl(self, special_float_pair, op_fn, dsl_name, largest) -> None:
        df1, df2 = special_float_pair
        df1_orig = df1.clone()
        df2_orig = df2.clone()

        # 2-arg DataFrame parity (ops and DSL)
        expected = _ref_extreme((df1, df2), largest=largest)
        _assert_frame_bit_exact(op_fn(df1, df2), expected)
        _assert_frame_bit_exact(compute(f"{dsl_name}(x, y)", x=df1, y=df2), expected)

        # 3-arg DataFrame parity (ops and DSL)
        df3 = df1.select(
            pl.col("Date"),
            pl.col("B").alias("A"),
            pl.col("A").alias("B"),
        )
        expected3 = _ref_extreme((df1, df2, df3), largest=largest)
        _assert_frame_bit_exact(op_fn(df1, df2, df3), expected3)
        _assert_frame_bit_exact(compute(f"{dsl_name}(x, y, z)", x=df1, y=df2, z=df3), expected3)

        # Scalar broadcasting (finite, inf, -inf, -0.0, 0.0, NaN, None, multiple scalars, scalar-first/middle)
        for scalar in (0.0, -0.0, 1.5, -1.5, float("inf"), float("-inf"), float("nan"), None):
            _assert_frame_bit_exact(op_fn(df1, scalar), _ref_extreme((df1, scalar), largest=largest))
            _assert_frame_bit_exact(op_fn(df1, df2, scalar), _ref_extreme((df1, df2, scalar), largest=largest))
            _assert_frame_bit_exact(op_fn(scalar, df1), _ref_extreme((scalar, df1), largest=largest))
            _assert_frame_bit_exact(op_fn(df1, scalar, df2), _ref_extreme((df1, scalar, df2), largest=largest))
            _assert_frame_bit_exact(op_fn(scalar, df1, df2), _ref_extreme((scalar, df1, df2), largest=largest))

        # Multiple scalars folded with DataFrames
        _assert_frame_bit_exact(
            op_fn(df1, 1.5, -0.5, 0.25),
            _ref_extreme((df1, 1.5, -0.5, 0.25), largest=largest),
        )
        _assert_frame_bit_exact(
            compute(f"{dsl_name}(x, 0.5)", x=df1),
            _ref_extreme((df1, 0.5), largest=largest),
        )
        _assert_frame_bit_exact(
            compute(f"{dsl_name}(x, y, 0.5)", x=df1, y=df2),
            _ref_extreme((df1, df2, 0.5), largest=largest),
        )

        # Aliased inputs and immutability
        _assert_frame_bit_exact(op_fn(df1, df1), _ref_extreme((df1, df1), largest=largest))
        _assert_frame_bit_exact(op_fn(df1, df2, df1), _ref_extreme((df1, df2, df1), largest=largest))
        assert df1.equals(df1_orig)
        assert df2.equals(df2_orig)

    def test_extreme_mixed_numeric_dtypes_and_builtins(self) -> None:
        dates = _make_dates(5)
        df_i = pl.DataFrame({"Date": dates, "A": [1, -2, None, 4, 0], "B": [5, 0, -3, None, 2]})
        df_f = pl.DataFrame({"Date": dates, "A": [1.5, -3.0, 2.0, float("nan"), -0.0], "B": [None, 1.0, -3.0, 2.5, 1.5]})
        _assert_frame_bit_exact(ops.min(df_i, df_f), _ref_extreme((df_i, df_f), largest=False))
        _assert_frame_bit_exact(ops.max(df_i, df_f), _ref_extreme((df_i, df_f), largest=True))
        _assert_frame_bit_exact(ops.min(df_i, 0), _ref_extreme((df_i, 0), largest=False))
        _assert_frame_bit_exact(ops.max(df_i, 0), _ref_extreme((df_i, 0), largest=True))

        # Built-in Python fallbacks remain unchanged
        assert ops.min(3, 1, 2) == 1
        assert ops.max(3, 1, 2) == 3
        assert ops.min(["aa", "b"], key=len) == "b"
        assert ops.max(["aa", "b"], key=len) == "aa"


# ---------------------------------------------------------------------------
# Explicit regression tests required by acceptance criteria
# ---------------------------------------------------------------------------


class TestRegressionSemantics:
    """Explicit regression tests for Kleene, if_else null/NaN, alignment, and empty frames."""

    def test_and_or_no_kleene_short_circuiting(self) -> None:
        """and_ and or_ return null on (False, null) and (True, null) without Kleene shortcuts."""
        dates = _make_dates(4)
        # Boolean inputs -> Boolean output
        bx = pl.DataFrame({"Date": dates, "A": pl.Series([False, None, True, None], dtype=pl.Boolean)})
        by = pl.DataFrame({"Date": dates, "A": pl.Series([None, False, None, True], dtype=pl.Boolean)})
        for res in (ops.and_(bx, by), ops.or_(bx, by)):
            assert res.schema["A"] == pl.Boolean
            assert res["A"].to_list() == [None, None, None, None]

        # Float64 inputs (with both null and NaN) -> Float64 output
        fx = pl.DataFrame({"Date": dates, "A": [0.0, None, 1.0, float("nan")]})
        fy = pl.DataFrame({"Date": dates, "A": [None, 0.0, float("nan"), 1.0]})
        for res in (
            ops.and_(fx, fy),
            ops.or_(fx, fy),
            (Alpha(fx) & Alpha(fy)).data,
            (Alpha(fx) | Alpha(fy)).data,
        ):
            assert res.schema["A"] == pl.Float64
            assert res["A"].is_null().to_list() == [True, True, True, True]

    def test_if_else_null_and_nan_condition_and_branch_preservation(self) -> None:
        """if_else treats null/NaN cond as False and preserves null vs NaN from selected branches."""
        dates = _make_dates(8)
        cond_f = pl.DataFrame({
            "Date": dates,
            "A": [1.0, 1.0, 0.0, 0.0, None, None, float("nan"), float("nan")],
            "B": [-2.0, 0.0, float("nan"), None, 1.0, 0.0, -0.0, 3.0],
        })
        then_df = pl.DataFrame({
            "Date": dates,
            "A": [None, float("nan"), 10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
            "B": [float("nan"), 1.0, 2.0, 3.0, None, 5.0, 6.0, 7.0],
        })
        else_df = pl.DataFrame({
            "Date": dates,
            "A": [20.0, 21.0, None, float("nan"), None, float("nan"), None, float("nan")],
            "B": [30.0, None, float("nan"), None, 34.0, float("nan"), None, 37.0],
        })

        actual = ops.if_else(cond_f, then_df, else_df)
        expected = _ref_if_else(cond_f, then_df, else_df)
        _assert_frame_bit_exact(actual, expected)

        # Spot-check null vs NaN preservation directly
        assert actual["A"].is_null().to_list() == [True, False, True, False, True, False, True, False]
        assert actual["A"].is_nan().to_list() == [None, True, None, True, None, True, None, True]

        # Also test Boolean condition, Int64 branches, Boolean branches, and scalar/None branches
        cond_b = pl.DataFrame({
            "Date": dates,
            "A": pl.Series([True, True, False, False, None, None, True, False], dtype=pl.Boolean),
            "B": pl.Series([False, None, True, True, False, True, None, True], dtype=pl.Boolean),
        })
        _assert_frame_bit_exact(ops.if_else(cond_b, then_df, else_df), _ref_if_else(cond_b, then_df, else_df))
        _assert_frame_bit_exact(ops.if_else(cond_b, then_df, 0.0), _ref_if_else(cond_b, then_df, 0.0))
        _assert_frame_bit_exact(ops.if_else(cond_b, float("nan"), else_df), _ref_if_else(cond_b, float("nan"), else_df))
        _assert_frame_bit_exact(ops.if_else(cond_b, then_df, None), _ref_if_else(cond_b, then_df, None))

        int_then = pl.DataFrame({"Date": dates, "A": [10, None, 30, 40, 50, 60, 70, 80], "B": [1, 2, 3, None, 5, 6, 7, 8]})
        int_else = pl.DataFrame({"Date": dates, "A": [None, 2, 3, 4, None, 6, 7, 8], "B": [100, 200, None, 400, 500, 600, 700, None]})
        _assert_frame_bit_exact(ops.if_else(cond_f, int_then, int_else), _ref_if_else(cond_f, int_then, int_else))

        bool_then = pl.DataFrame({"Date": dates, "A": [True, None, False, True, False, None, True, False], "B": [False, True, None, False, True, False, None, True]})
        bool_else = pl.DataFrame({"Date": dates, "A": [False, True, None, False, True, False, None, True], "B": [True, None, False, True, None, True, False, None]})
        _assert_frame_bit_exact(ops.if_else(cond_f, bool_then, bool_else), _ref_if_else(cond_f, bool_then, bool_else))

        # String branches must fall back to Polars cleanly
        str_then = pl.DataFrame({"Date": dates, "A": ["a", None, "c", "d", "e", "f", "g", "h"], "B": ["x"] * 8})
        str_else = pl.DataFrame({"Date": dates, "A": ["z"] * 8, "B": ["y", None, "y", "y", "y", "y", "y", "y"]})
        _assert_frame_bit_exact(ops.if_else(cond_f, str_then, str_else), _ref_if_else(cond_f, str_then, str_else))

    def test_reordered_columns_in_logical_and_arithmetic(self) -> None:
        """RHS columns in a different order are aligned to LHS column order."""
        dates = _make_dates(5)
        x = pl.DataFrame({"Date": dates, "A": [1.0, 2.0, None, 4.0, 0.0], "B": [10.0, 0.0, 3.0, float("nan"), 5.0]})
        y_reordered = pl.DataFrame({"Date": dates, "B": [2.0, 1.0, 2.0, 2.0, 0.0], "A": [3.0, 0.0, 2.0, 2.0, 1.0]})

        _assert_frame_bit_exact(ops.and_(x, y_reordered), _ref_logical(operator.and_, [x, y_reordered]))
        _assert_frame_bit_exact(ops.or_(x, y_reordered), _ref_logical(operator.or_, [x, y_reordered]))
        _assert_frame_bit_exact(ops.lt(x, y_reordered), _ref_compare(x, y_reordered, operator.lt, as_float=False))
        _assert_frame_bit_exact(ops.if_else(x, x, y_reordered), _ref_if_else(x, x, y_reordered))
        _assert_frame_bit_exact(ops.power(x, y_reordered), _ref_power(x, y_reordered))
        _assert_frame_bit_exact(ops.min(x, y_reordered), _ref_extreme((x, y_reordered), largest=False))
        _assert_frame_bit_exact(ops.max(x, y_reordered), _ref_extreme((x, y_reordered), largest=True))

        # Alpha still enforces strict column order via ColumnMismatchError
        with pytest.raises(ColumnMismatchError):
            _ = Alpha(x) & Alpha(y_reordered)
        with pytest.raises(ColumnMismatchError):
            _ = Alpha(x) < Alpha(y_reordered)
        with pytest.raises(ColumnMismatchError):
            _ = Alpha(x) ** Alpha(y_reordered)

        # DateMismatchError still enforced
        short = x.head(3)
        with pytest.raises(DateMismatchError):
            _ = Alpha(x) & Alpha(short)

    def test_date_only_and_zero_row_dataframes(self) -> None:
        """Date-only and 0-row DataFrames return cleanly with preserved schema."""
        dates = _make_dates(4)
        date_only = pl.DataFrame({"Date": dates})

        for res in (
            ops.and_(date_only, date_only),
            ops.or_(date_only, date_only),
            ops.not_(date_only),
            ops.lt(date_only, date_only),
            ops.if_else(date_only, date_only, date_only),
            ops.power(date_only, date_only),
            ops.min(date_only, date_only),
            ops.max(date_only, date_only),
            ops.min(date_only, 0.0),
            ops.max(date_only, float("nan")),
            (Alpha(date_only) & Alpha(date_only)).data,
            (Alpha(date_only) < Alpha(date_only)).data,
            (Alpha(date_only) ** Alpha(date_only)).data,
        ):
            assert res.columns == ["Date"]
            assert res.height == 4

        empty_f = pl.DataFrame({"Date": _make_dates(0), "A": pl.Series([], dtype=pl.Float64), "B": pl.Series([], dtype=pl.Float64)})
        empty_b = pl.DataFrame({"Date": _make_dates(0), "A": pl.Series([], dtype=pl.Boolean), "B": pl.Series([], dtype=pl.Boolean)})

        assert ops.and_(empty_b, empty_b).schema == {"Date": pl.Date, "A": pl.Boolean, "B": pl.Boolean}
        assert ops.and_(empty_f, empty_f).schema == {"Date": pl.Date, "A": pl.Float64, "B": pl.Float64}
        assert ops.lt(empty_f, empty_f).schema == {"Date": pl.Date, "A": pl.Boolean, "B": pl.Boolean}
        assert ops.if_else(empty_f, empty_f, empty_f).schema == {"Date": pl.Date, "A": pl.Float64, "B": pl.Float64}
        assert ops.power(empty_f, empty_f).schema == {"Date": pl.Date, "A": pl.Float64, "B": pl.Float64}
        assert ops.min(empty_f, empty_f).schema == {"Date": pl.Date, "A": pl.Float64, "B": pl.Float64}
        assert ops.max(empty_f, empty_f).schema == {"Date": pl.Date, "A": pl.Float64, "B": pl.Float64}
        assert ops.min(empty_f, 1.0).schema == {"Date": pl.Date, "A": pl.Float64, "B": pl.Float64}
        assert ops.max(empty_f, float("nan")).schema == {"Date": pl.Date, "A": pl.Float64, "B": pl.Float64}
        assert (Alpha(empty_f) & Alpha(empty_f)).data.schema == {"Date": pl.Date, "A": pl.Float64, "B": pl.Float64}
        assert (Alpha(empty_f) < Alpha(empty_f)).data.schema == {"Date": pl.Date, "A": pl.Float64, "B": pl.Float64}
        assert (Alpha(empty_f) ** Alpha(empty_f)).data.schema == {"Date": pl.Date, "A": pl.Float64, "B": pl.Float64}

    @pytest.mark.parametrize("n_rows", [1, 7, 8, 9, 15, 16, 17, 65])
    def test_bitpacking_tail_lengths_and_single_column_immutability(self, n_rows: int) -> None:
        """Exercise bit-packing full bytes + tail bytes and single-column non-mutation."""
        rng = np.random.default_rng(n_rows)
        a_vals = [None if i % 5 == 0 else (float("nan") if i % 7 == 0 else float(rng.standard_normal())) for i in range(n_rows)]
        b_vals = [None if i % 6 == 0 else (float("nan") if i % 4 == 0 else float(rng.standard_normal())) for i in range(n_rows)]
        dates = _make_dates(n_rows)
        df1 = pl.DataFrame({"Date": dates, "A": pl.Series(a_vals, dtype=pl.Float64)})
        df2 = pl.DataFrame({"Date": dates, "A": pl.Series(b_vals, dtype=pl.Float64)})
        df1_orig = df1.clone()

        _assert_frame_bit_exact(ops.and_(df1, df2), _ref_logical(operator.and_, [df1, df2]))
        _assert_frame_bit_exact(ops.or_(df1, df2), _ref_logical(operator.or_, [df1, df2]))
        _assert_frame_bit_exact(ops.not_(df1), _ref_logical(operator.invert, [df1]))
        _assert_frame_bit_exact(ops.lt(df1, df2), _ref_compare(df1, df2, operator.lt, as_float=False))
        _assert_frame_bit_exact((Alpha(df1) < Alpha(df2)).data, _ref_compare(df1, df2, operator.lt, as_float=True))
        _assert_frame_bit_exact(ops.if_else(df1, df1, df2), _ref_if_else(df1, df1, df2))
        _assert_frame_bit_exact(ops.power(df1, df2), _ref_power(df1, df2))
        _assert_frame_bit_exact(ops.min(df1, df2), _ref_extreme((df1, df2), largest=False))
        _assert_frame_bit_exact(ops.max(df1, df2), _ref_extreme((df1, df2), largest=True))
        _assert_frame_bit_exact(ops.min(df1, 0.0), _ref_extreme((df1, 0.0), largest=False))
        _assert_frame_bit_exact(ops.max(df1, 0.0), _ref_extreme((df1, 0.0), largest=True))
        assert df1.equals(df1_orig)

    def test_mismatched_heights_raise_instead_of_oob_read(self) -> None:
        """All functional elementwise operators must reject mismatched row counts before Numba kernels."""
        df5 = pl.DataFrame({"Date": _make_dates(5), "A": [1.0, 2.0, 3.0, 4.0, 5.0]})
        df2 = pl.DataFrame({"Date": _make_dates(2), "A": [9.0, 9.0]})
        b5 = pl.DataFrame({"Date": _make_dates(5), "A": [True, False, True, False, True]})
        b2 = pl.DataFrame({"Date": _make_dates(2), "A": [True, True]})

        for call in (
            lambda: ops.and_(df5, df2),
            lambda: ops.or_(df5, df2),
            lambda: ops.and_(b5, b2),
            lambda: ops.or_(b2, b5),
            lambda: ops.lt(df5, df2),
            lambda: ops.eq(df5, df2),
            lambda: ops.if_else(df5, df2, 0.0),
            lambda: ops.if_else(df5, 1.0, df2),
            lambda: ops.power(df5, df2),
            lambda: ops.min(df5, df2),
            lambda: ops.max(df5, df2),
            lambda: ops.min(df5, df5, df2),
            lambda: ops.max(df5, 0.0, df2),
        ):
            with pytest.raises(ValueError, match="same number of rows"):
                call()

    def test_power_float32_base_and_if_else_dtype_precision_parity(self) -> None:
        """Preserve Float32 ** Float64 dtype, exact 64-bit Int64 precision in mixed frames, and scalar int parity."""
        dates = _make_dates(4)
        f32 = pl.DataFrame({"Date": dates, "A": pl.Series([2.0, 3.0, None, 4.0], dtype=pl.Float32)})
        f64 = pl.DataFrame({"Date": dates, "A": pl.Series([2.0, 0.5, 2.0, -1.0], dtype=pl.Float64)})
        _assert_frame_bit_exact(ops.power(f32, f64), _ref_power(f32, f64))
        _assert_frame_bit_exact((Alpha(f32) ** Alpha(f64)).data, _ref_power(f32, f64))
        assert ops.power(f32, f64).schema["A"] == pl.Float32

        # Mixed Float64 + Int64 DataFrames must not cast Int64 to Float64 and truncate >2^53 integers.
        big = (1 << 60) + 1
        cond = pl.DataFrame({"Date": dates, "I": [True, False, True, None], "F": [True, False, True, False]})
        then_df = pl.DataFrame({
            "Date": dates,
            "I": pl.Series([big, 2, big + 2, 4], dtype=pl.Int64),
            "F": pl.Series([1.5, 2.5, 3.5, 4.5], dtype=pl.Float64),
        })
        else_df = pl.DataFrame({
            "Date": dates,
            "I": pl.Series([0, big + 1, 0, big + 3], dtype=pl.Int64),
            "F": pl.Series([-1.5, -2.5, -3.5, -4.5], dtype=pl.Float64),
        })
        got_mixed = ops.if_else(cond, then_df, else_df)
        _assert_frame_bit_exact(got_mixed, _ref_if_else(cond, then_df, else_df))
        assert got_mixed["I"].to_list() == [big, big + 1, big + 2, big + 3]

        # Pure scalar integer branches match Polars Int32 regardless of cond dtype, and huge ints don't overflow.
        cond_b = pl.DataFrame({"Date": dates, "A": [True, False, None, True]})
        _assert_frame_bit_exact(ops.if_else(cond_b, 1, 0), _ref_if_else(cond_b, 1, 0))
        _assert_frame_bit_exact((~Alpha(f64)).data, _ref_logical(operator.invert, [f64]))


from hypothesis import given, settings as hp_settings, strategies as st


@hp_settings(max_examples=40, deadline=None)
@given(
    n_rows=st.integers(min_value=0, max_value=25),
    n_cols=st.integers(min_value=0, max_value=6),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_elementwise_kernels_property_matches_polars(n_rows: int, n_cols: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    dates = _make_dates(n_rows)
    pool = [-2.0, -1.0, -0.0, 0.0, 0.5, 1.0, 2.0, float("nan"), float("inf"), float("-inf"), None]

    def make_frame() -> pl.DataFrame:
        data: dict[str, object] = {"Date": dates}
        for c in range(n_cols):
            idx = rng.integers(0, len(pool), size=n_rows)
            data[f"S{c}"] = pl.Series([pool[int(i)] for i in idx], dtype=pl.Float64)
        return pl.DataFrame(data)

    a, b, c = make_frame(), make_frame(), make_frame()
    _assert_frame_bit_exact(ops.and_(a, b), _ref_logical(operator.and_, [a, b]))
    _assert_frame_bit_exact(ops.or_(a, b), _ref_logical(operator.or_, [a, b]))
    _assert_frame_bit_exact(ops.not_(a), _ref_logical(operator.invert, [a]))
    _assert_frame_bit_exact(ops.lt(a, b), _ref_compare(a, b, operator.lt, as_float=False))
    _assert_frame_bit_exact(ops.if_else(a, b, c), _ref_if_else(a, b, c))
    _assert_frame_bit_exact(ops.power(a, b), _ref_power(a, b))
    _assert_frame_bit_exact(ops.min(a, b), _ref_extreme((a, b), largest=False))
    _assert_frame_bit_exact(ops.max(a, b), _ref_extreme((a, b), largest=True))
    _assert_frame_bit_exact(ops.min(a, b, c), _ref_extreme((a, b, c), largest=False))
    _assert_frame_bit_exact(ops.max(a, b, c), _ref_extreme((a, b, c), largest=True))
    _assert_frame_bit_exact(ops.min(a, 0.25), _ref_extreme((a, 0.25), largest=False))
    _assert_frame_bit_exact(ops.max(a, 0.25), _ref_extreme((a, 0.25), largest=True))

