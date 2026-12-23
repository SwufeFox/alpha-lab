"""Core Alpha class with operator overloading."""

from __future__ import annotations

import operator

import polars as pl

from alphalab.dsl.operators._elementwise import (
    binary_compare,
    binary_logical,
    binary_power,
)
from alphalab.dsl.operators._numba_kernels import (
    OP_EQ,
    OP_GE,
    OP_GT,
    OP_LE,
    OP_LT,
    OP_NE,
)
from alphalab.dsl.types import AlphaLike, Scalar
from alphalab.dsl.validation import _validate_alignment


def _get_value_cols(df: pl.DataFrame) -> list[str]:
    """Get value columns (all except first which is date)."""
    return df.columns[1:]


_COMPARE = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq,
            "!=": operator.ne}
_COMPARE_OP = {"<": OP_LT, "<=": OP_LE, ">": OP_GT, ">=": OP_GE, "==": OP_EQ, "!=": OP_NE}
_FRAME_ARITHMETIC = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


def _num(e: pl.Expr) -> pl.Expr:
    """Float64 view with NaN -> null, so a missing operand stays missing (polars orders NaN above every number)."""
    return e.cast(pl.Float64).fill_nan(None)


def _compare(left: pl.Expr, op: str, right: pl.Expr) -> pl.Expr:
    """Comparison as Float64 1/0; null where either operand is null or NaN."""
    return _COMPARE[op](_num(left), _num(right)).cast(pl.Float64)


def _logic(left: pl.Expr, op: str, right: pl.Expr) -> pl.Expr:
    """``&`` / ``|`` of truthiness (non-zero is true) as Float64 1/0; null where either operand is null or NaN."""
    a, b = _num(left) != 0, _num(right) != 0
    both = a & b if op == "&" else a | b
    return pl.when(a.is_null() | b.is_null()).then(None).otherwise(both.cast(pl.Float64))


def _scalar_expr(c: pl.Expr, op: str, right: int | float) -> pl.Expr:
    """Build one expression for a scalar operation across all value columns."""
    if op == "+":
        return c + right
    if op == "-":
        return c - right
    if op == "*":
        return c * right
    if op == "/":
        return c / right
    if op == "**":
        return c ** right
    if op in _COMPARE:
        return _compare(c, op, pl.lit(right))
    raise ValueError(f"Unknown op: {op}")


def _df_expr(col: str, op: str, right_col: pl.Series) -> pl.Expr:
    """Build expression for DataFrame binary operation."""
    c = pl.col(col)
    if op == "/":
        return c / right_col
    if op == "**":
        return c ** right_col
    if op in _COMPARE:
        return _compare(c, op, pl.lit(right_col)).alias(col)
    if op in ("&", "|"):
        return _logic(c, op, pl.lit(right_col)).alias(col)
    raise ValueError(f"Unknown op: {op}")


def _apply_binary_op(left: Alpha, right: AlphaLike, op: str) -> Alpha:
    """Apply binary operation between Alpha and AlphaLike.

    Args:
        left: Left operand (Alpha)
        right: Right operand (Alpha, DataFrame, or scalar)
        op: Operation name (+, -, *, /, etc.)

    Returns:
        New Alpha with result
    """
    left_df = left.data
    date_col = left_df.columns[0]
    value_cols = _get_value_cols(left_df)

    if isinstance(right, (int, float)):
        expr = _scalar_expr(pl.exclude(date_col), op, right)
        return Alpha(left_df.select(pl.first(), expr.name.keep()))

    right_df = right.data if isinstance(right, Alpha) else right
    _validate_alignment(left_df, right_df)

    if not value_cols:
        return Alpha(left_df.select(date_col))
    if op in _FRAME_ARITHMETIC:
        result = _FRAME_ARITHMETIC[op](left_df.drop(date_col), right_df.drop(date_col))
        return Alpha(result.insert_column(0, left_df[date_col]))
    if op == "**":
        powered = binary_power(left_df, right_df)
        if powered is not None:
            return Alpha(powered)
    elif op in _COMPARE_OP:
        return Alpha(binary_compare(left_df, right_df, op_code=_COMPARE_OP[op], as_float=True))
    elif op in ("&", "|"):
        return Alpha(binary_logical(left_df, right_df, is_and=(op == "&"), as_float=True))
    exprs = [_df_expr(c.name, op, c) for c in right_df.get_columns()[1:]]
    return Alpha(left_df.select(pl.col(date_col), *exprs))


def _reverse_scalar_expr(c: pl.Expr, left: Scalar, op: str) -> pl.Expr:
    """Build one expression for a scalar left operand across all value columns."""
    if op == "+":
        return left + c
    if op == "-":
        return left - c
    if op == "*":
        return left * c
    if op == "/":
        return left / c
    if op == "**":
        return pl.lit(left) ** c
    if op in _COMPARE:
        return _compare(pl.lit(left), op, c)
    raise ValueError(f"Unknown op: {op}")


def _apply_reverse_binary_op(right: Alpha, left: Scalar, op: str) -> Alpha:
    """Apply reverse binary operation (scalar op Alpha).

    Args:
        right: Right operand (Alpha)
        left: Left operand (scalar)
        op: Operation name

    Returns:
        New Alpha with result
    """
    right_df = right.data
    date_col = right_df.columns[0]
    expr = _reverse_scalar_expr(pl.exclude(date_col), left, op)
    return Alpha(right_df.select(pl.first(), expr.name.keep()))


class Alpha:
    """Wrapper for wide DataFrames with operator overloading.

    Alpha wraps a Polars DataFrame in wide format (date column + symbol columns)
    and provides arithmetic/comparison operators for composing alpha expressions.

    Example:
        >>> prices = Alpha(price_df)
        >>> volume = Alpha(volume_df)
        >>> alpha = (prices / ts_delay(prices.data, 1) - 1) * volume
    """

    __slots__ = ("_data",)

    def __init__(self, data: pl.DataFrame) -> None:
        """Initialize Alpha with a wide DataFrame.

        Args:
            data: Wide DataFrame with date column first, then symbol columns
        """
        self._data = data

    @property
    def data(self) -> pl.DataFrame:
        """Get underlying DataFrame."""
        return self._data

    def __repr__(self) -> str:
        return f"Alpha({self._data.shape[0]} rows x {self._data.shape[1]} cols)"

    # Arithmetic operators

    def __add__(self, other: AlphaLike) -> Alpha:
        return _apply_binary_op(self, other, "+")

    def __radd__(self, other: Scalar) -> Alpha:
        return _apply_reverse_binary_op(self, other, "+")

    def __sub__(self, other: AlphaLike) -> Alpha:
        return _apply_binary_op(self, other, "-")

    def __rsub__(self, other: Scalar) -> Alpha:
        return _apply_reverse_binary_op(self, other, "-")

    def __mul__(self, other: AlphaLike) -> Alpha:
        return _apply_binary_op(self, other, "*")

    def __rmul__(self, other: Scalar) -> Alpha:
        return _apply_reverse_binary_op(self, other, "*")

    def __truediv__(self, other: AlphaLike) -> Alpha:
        return _apply_binary_op(self, other, "/")

    def __rtruediv__(self, other: Scalar) -> Alpha:
        return _apply_reverse_binary_op(self, other, "/")

    def __pow__(self, other: AlphaLike) -> Alpha:
        return _apply_binary_op(self, other, "**")

    def __rpow__(self, other: Scalar) -> Alpha:
        return _apply_reverse_binary_op(self, other, "**")

    def __neg__(self) -> Alpha:
        date_col = self._data.columns[0]
        result = self._data.select(pl.first(), -pl.exclude(date_col))
        return Alpha(result)

    def __abs__(self) -> Alpha:
        date_col = self._data.columns[0]
        result = self._data.select(pl.first(), pl.exclude(date_col).abs())
        return Alpha(result)

    # Comparison operators (return 0.0/1.0 for False/True; null if either operand is null or NaN)

    def __lt__(self, other: AlphaLike) -> Alpha:
        return _apply_binary_op(self, other, "<")

    def __le__(self, other: AlphaLike) -> Alpha:
        return _apply_binary_op(self, other, "<=")

    def __gt__(self, other: AlphaLike) -> Alpha:
        return _apply_binary_op(self, other, ">")

    def __ge__(self, other: AlphaLike) -> Alpha:
        return _apply_binary_op(self, other, ">=")

    def __eq__(self, other: object) -> Alpha:  # type: ignore[override]
        if not isinstance(other, (Alpha, pl.DataFrame, int, float)):
            return NotImplemented
        return _apply_binary_op(self, other, "==")

    def __ne__(self, other: object) -> Alpha:  # type: ignore[override]
        if not isinstance(other, (Alpha, pl.DataFrame, int, float)):
            return NotImplemented
        return _apply_binary_op(self, other, "!=")

    # Logical operators (treat non-zero as True; null if either operand is null or NaN)

    def __and__(self, other: AlphaLike) -> Alpha:
        return _apply_binary_op(self, other, "&")

    def __or__(self, other: AlphaLike) -> Alpha:
        return _apply_binary_op(self, other, "|")

    def __invert__(self) -> Alpha:
        """Logical NOT: ~alpha returns 1.0 where value is 0, else 0.0; null where it is null or NaN."""
        date_col = self._data.columns[0]
        result = self._data.select(
            pl.first(),
            (_num(pl.exclude(date_col)) == 0).cast(pl.Float64),
        )
        return Alpha(result)
