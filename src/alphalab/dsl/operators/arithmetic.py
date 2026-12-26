"""Arithmetic operators for wide tables.

All operators preserve the wide table structure:
- First column (date) is unchanged
- Operations applied element-wise to symbol columns

Note: min, max, abs are designed to be drop-in replacements for Python built-ins.
They detect input types and delegate to built-ins when appropriate.
"""

import builtins
import math
import operator
from collections.abc import Callable
from typing import Any

import numpy as np
import polars as pl

from alphalab.dsl.operators import _numba_kernels as kernels
from alphalab.dsl.operators._elementwise import (
    _writable_output_buffer,
    binary_power,
    extract_float64,
    multi_extreme,
    reconstruct_float64,
)

# Maximum bit length for scalar Python ints, matching IEEE-754 finite float64 range.
MAX_SCALAR_INT_BITS = 1024


def _check_scalar_int(value: int) -> int:
    """Ensure a Python int fits within IEEE-754 finite float range."""
    if isinstance(value, bool):
        return value
    bits = value.bit_length()
    if bits > MAX_SCALAR_INT_BITS:
        raise OverflowError(
            f"Scalar integer exceeds maximum magnitude ({MAX_SCALAR_INT_BITS} bits)"
        )
    if bits == MAX_SCALAR_INT_BITS:
        # Raises OverflowError if a 1024-bit int exceeds sys.float_info.max.
        float(value)
    return value


def _bounded_scalar_binop(
    op: Callable[[Any, Any], Any],
    left: int | float,
    right: int | float,
) -> int | float:
    """Execute a scalar binary arithmetic op with pre- and post-magnitude checks.

    Rejects oversized Python ints and finite-input float64 overflows, while preserving IEEE semantics
    when a caller explicitly passes NaN or +/-inf.
    """
    if isinstance(left, int) and not isinstance(left, bool):
        _check_scalar_int(left)
    if isinstance(right, int) and not isinstance(right, bool):
        _check_scalar_int(right)
    inputs_finite = (
        (isinstance(left, int) or math.isfinite(left))
        and (isinstance(right, int) or math.isfinite(right))
    )
    result = op(left, right)
    if isinstance(result, bool):
        return result
    if isinstance(result, int):
        return _check_scalar_int(result)
    if inputs_finite and not math.isfinite(result):
        raise OverflowError("Scalar arithmetic result is not finite")
    return result


def _get_value_cols(df: pl.DataFrame) -> list[str]:
    """Get value columns (all except first which is date)."""
    return df.columns[1:]


def _has_dataframe(*args: Any) -> bool:
    """Check if any argument is a DataFrame."""
    return any(isinstance(a, pl.DataFrame) for a in args)


def abs(x: Any) -> Any:
    """Absolute value - compatible with Python built-in.

    Args:
        x: Scalar, Wide DataFrame, or any object with __abs__

    Returns:
        Absolute value (type matches input)
    """
    if isinstance(x, pl.DataFrame):
        date_col = x.columns[0]
        return x.select(pl.first(), pl.exclude(date_col).abs())
    # Fallback to Python built-in
    return builtins.abs(x)


def add(*args: pl.DataFrame, filter: bool = False) -> pl.DataFrame:
    """Element-wise addition of two or more DataFrames.

    Args:
        *args: Two or more wide DataFrames with matching structure
        filter: If True, treat NaN as 0

    Returns:
        Wide DataFrame with summed values
    """
    if len(args) < 2:
        raise ValueError("add requires at least 2 inputs")

    date_col = args[0].columns[0]
    if len(args[0].columns) == 1:
        return args[0].select(pl.first())

    value_cols = _get_value_cols(args[0])
    result = args[0].drop(date_col)
    if filter:
        result = result.select(pl.all().fill_null(0))
        for df in args[1:]:
            other = df.drop(date_col) if df.columns == args[0].columns else df.select(value_cols)
            result = result + other.select(pl.all().fill_null(0))
    else:
        for df in args[1:]:
            other = df.drop(date_col) if df.columns == args[0].columns else df.select(value_cols)
            result = result + other
    return result.insert_column(0, args[0][date_col])


def subtract(x: pl.DataFrame, y: pl.DataFrame, filter: bool = False) -> pl.DataFrame:
    """Element-wise subtraction: x - y.

    Args:
        x: Wide DataFrame with date + symbol columns
        y: Wide DataFrame with date + symbol columns
        filter: If True, treat NaN as 0

    Returns:
        Wide DataFrame with x - y values
    """
    date_col = x.columns[0]
    if len(x.columns) == 1:
        return x.select(pl.first())

    left = x.drop(date_col)
    right = y.drop(date_col) if y.columns == x.columns else y.select(_get_value_cols(x))
    if filter:
        result = left.select(pl.all().fill_null(0)) - right.select(pl.all().fill_null(0))
    else:
        result = left - right
    return result.insert_column(0, x[date_col])


def multiply(*args: pl.DataFrame | float | int, filter: bool = False) -> pl.DataFrame | float | int:
    """Element-wise multiplication of two or more values.

    Args:
        *args: Two or more values (scalars or DataFrames)
        filter: If True, treat NaN as 1

    Returns:
        Scalar if all inputs are scalars, otherwise DataFrame
    """
    if len(args) < 2:
        raise ValueError("multiply requires at least 2 inputs")

    # Check if all scalars
    if all(isinstance(a, (int, float)) for a in args):
        scalar_result: float | int = 1
        for a in args:
            assert isinstance(a, (int, float))
            scalar_result = _bounded_scalar_binop(operator.mul, scalar_result, a)
        return scalar_result

    # Find first DataFrame to get structure
    first_df = next(a for a in args if isinstance(a, pl.DataFrame))
    date_col = first_df.columns[0]
    if len(first_df.columns) == 1:
        return first_df.select(pl.first())
    value_cols = _get_value_cols(first_df)

    df_result: pl.DataFrame | None = None
    pending_scalar: float | int | None = None

    for arg in args:
        if isinstance(arg, (int, float)):
            if isinstance(arg, int) and not isinstance(arg, bool):
                _check_scalar_int(arg)
            if df_result is None:
                pending_scalar = (
                    arg
                    if pending_scalar is None
                    else _bounded_scalar_binop(operator.mul, pending_scalar, arg)
                )
            else:
                df_result = df_result.select(pl.all() * arg)
        else:
            other = arg.drop(date_col) if arg.columns == first_df.columns else arg.select(value_cols)
            if df_result is None:
                if pending_scalar is not None:
                    expr = pl.all().fill_null(1) * pending_scalar if filter else pl.all() * pending_scalar
                    df_result = other.select(expr)
                    pending_scalar = None
                else:
                    df_result = other
            elif filter:
                df_result = df_result.select(pl.all().fill_null(1)) * other.select(pl.all().fill_null(1))
            else:
                df_result = df_result * other

    assert df_result is not None
    return df_result.insert_column(0, first_df[date_col])


def divide(x: pl.DataFrame, y: pl.DataFrame) -> pl.DataFrame:
    """Safe element-wise division: x / y.

    Division by zero returns null.

    Args:
        x: Wide DataFrame with date + symbol columns (numerator)
        y: Wide DataFrame with date + symbol columns (denominator)

    Returns:
        Wide DataFrame with x / y values (null where y=0)
    """
    date_col = x.columns[0]
    if len(x.columns) == 1:
        return x.select(pl.first())

    right = y.drop(date_col) if y.columns == x.columns else y.select(_get_value_cols(x))
    denom = right.select(
        pl.when(pl.all() != 0).then(pl.all()).otherwise(None).name.keep()
    )
    result = x.drop(date_col) / denom
    return result.insert_column(0, x[date_col])


def inverse(x: pl.DataFrame) -> pl.DataFrame:
    """Safe multiplicative inverse: 1/x.

    Division by zero returns null.

    Args:
        x: Wide DataFrame with date + symbol columns

    Returns:
        Wide DataFrame with 1/x values (null where x=0)
    """
    date_col = x.columns[0]
    vals = pl.exclude(date_col)
    return x.select(
        pl.first(),
        pl.when(vals != 0).then(1.0 / vals).otherwise(None).name.keep(),
    )


def log(x: pl.DataFrame) -> pl.DataFrame:
    """Natural logarithm.

    Values <= 0 return null.

    Args:
        x: Wide DataFrame with date + symbol columns

    Returns:
        Wide DataFrame with ln(x) values (null where x<=0)
    """
    date_col = x.columns[0]
    vals = pl.exclude(date_col)
    return x.select(
        pl.first(),
        pl.when(vals > 0).then(vals.log()).otherwise(None).name.keep(),
    )


def extreme(args: tuple[Any, ...], largest: bool) -> pl.DataFrame:
    """Element-wise min (``largest=False``) or max of DataFrames and scalars, as Float64.

    Null where any operand is null or NaN, so the result does not depend on argument order. Columns and dates follow
    the first DataFrame.
    """
    return multi_extreme(args, largest=largest)


def max(*args: Any, **kwargs: Any) -> Any:
    """Element-wise maximum - compatible with Python built-in.

    When called with DataFrames: element-wise max across inputs (null if any input is null or NaN).
    Otherwise: delegates to Python's built-in max().

    Args:
        *args: DataFrames for element-wise max, or any args for built-in max
        **kwargs: Passed to built-in max (e.g., key=, default=)

    Returns:
        Wide DataFrame with max values, or result of built-in max

    Examples:
        >>> max(df1, df2)           # Element-wise max of DataFrames
        >>> max([1, 2, 3])          # Python built-in: 3
        >>> max(1, 2, 3)            # Python built-in: 3
        >>> max(items, key=len)     # Python built-in with key
    """
    # If kwargs provided or no DataFrames, use built-in
    if kwargs or not _has_dataframe(*args):
        return builtins.max(*args, **kwargs)

    # Element-wise max for DataFrames (and scalars)
    if len(args) < 2:
        raise ValueError("max requires at least 2 DataFrames for element-wise operation")
    return extreme(args, largest=True)


def min(*args: Any, **kwargs: Any) -> Any:
    """Element-wise minimum - compatible with Python built-in.

    When called with DataFrames: element-wise min across inputs (null if any input is null or NaN).
    Otherwise: delegates to Python's built-in min().

    Args:
        *args: DataFrames for element-wise min, or any args for built-in min
        **kwargs: Passed to built-in min (e.g., key=, default=)

    Returns:
        Wide DataFrame with min values, or result of built-in min

    Examples:
        >>> min(df1, df2)           # Element-wise min of DataFrames
        >>> min([1, 2, 3])          # Python built-in: 1
        >>> min(1, 2, 3)            # Python built-in: 1
        >>> min(items, key=len)     # Python built-in with key
    """
    # If kwargs provided or no DataFrames, use built-in
    if kwargs or not _has_dataframe(*args):
        return builtins.min(*args, **kwargs)

    # Element-wise min for DataFrames (and scalars)
    if len(args) < 2:
        raise ValueError("min requires at least 2 DataFrames for element-wise operation")
    return extreme(args, largest=False)


def power(x: pl.DataFrame | float | int, y: pl.DataFrame | float | int) -> pl.DataFrame | float:
    """Element-wise power: x^y.

    Args:
        x: Base - either scalar or DataFrame
        y: Exponent - either scalar or DataFrame

    Returns:
        If both scalar: returns scalar x^y
        Otherwise: Wide DataFrame with x^y values
    """
    # Case 0: both scalars
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return math.pow(x, y)

    # Case 1: x is scalar, y is DataFrame
    if isinstance(x, (int, float)):
        assert isinstance(y, pl.DataFrame)
        date_col = y.columns[0]
        return y.select(
            pl.first(),
            pl.lit(x).pow(pl.exclude(date_col)).name.keep(),
        )

    date_col = x.columns[0]

    # Case 2: x is DataFrame, y is scalar
    if isinstance(y, (int, float)):
        return x.select(
            pl.first(),
            pl.exclude(date_col).pow(y),
        )

    # Case 3: both are DataFrames
    value_cols = _get_value_cols(x)
    if not value_cols:
        return x.select(date_col)
    fast = binary_power(x, y)
    if fast is not None:
        return fast
    return x.select(
        pl.col(date_col),
        *[(pl.col(c).pow(y[c])).alias(c) for c in value_cols],
    )


def signed_power(x: pl.DataFrame | float | int, y: pl.DataFrame | float | int) -> pl.DataFrame | float:
    """Signed power: sign(x) * |x|^y.

    Preserves sign of x while raising absolute value to power y.

    Args:
        x: Base - either scalar or DataFrame
        y: Exponent - either scalar or DataFrame

    Returns:
        If both scalar: returns scalar sign(x) * |x|^y
        Otherwise: Wide DataFrame with sign(x) * |x|^y values
    """
    # Both scalars: simple multiplication
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return sign(x) * power(abs(x), y)

    # x scalar, y DataFrame: sign(x) is scalar, power returns DataFrame
    if isinstance(x, (int, float)):
        return multiply(sign(x), power(abs(x), y))

    # x DataFrame, y scalar or DataFrame: use multiply
    return multiply(sign(x), power(abs(x), y))


def sqrt(x: pl.DataFrame) -> pl.DataFrame:
    """Square root.

    Negative values return null.

    Args:
        x: Wide DataFrame with date + symbol columns

    Returns:
        Wide DataFrame with sqrt(x) values (null where x<0)
    """
    date_col = x.columns[0]
    vals = pl.exclude(date_col)
    return x.select(
        pl.first(),
        pl.when(vals >= 0).then(vals.sqrt()).otherwise(None).name.keep(),
    )


def sign(x: pl.DataFrame | float | int) -> pl.DataFrame | int:
    """Sign function: 1 for positive, -1 for negative, 0 for zero.

    Null values remain null.

    Args:
        x: Scalar or Wide DataFrame with date + symbol columns

    Returns:
        Scalar or Wide DataFrame with sign values (1, -1, 0, or null)
    """
    if isinstance(x, (int, float)):
        return 1 if x > 0 else -1 if x < 0 else 0
    date_col = x.columns[0]
    return x.select(pl.first(), pl.exclude(date_col).sign())


def reverse(x: pl.DataFrame) -> pl.DataFrame:
    """Negation: -x.

    Args:
        x: Wide DataFrame with date + symbol columns

    Returns:
        Wide DataFrame with negated values
    """
    date_col = x.columns[0]
    return x.select(pl.first(), -pl.exclude(date_col))


def to_nan(x: pl.DataFrame, value: float = 0.0, reverse: bool = False) -> pl.DataFrame:
    """Replace matches with NaN or fill missing values with ``value`` when reversed."""
    cells = pl.col(_get_value_cols(x)).cast(pl.Float64)
    if reverse:
        transformed = cells.fill_nan(value).fill_null(value)
    else:
        transformed = pl.when(cells == value).then(float("nan")).otherwise(cells).name.keep()
    return x.select(x.columns[0], transformed)


def densify(x: pl.DataFrame) -> pl.DataFrame:
    """Remap unique values to consecutive integers 0..n-1 per row.

    Groups values by unique occurrence within each row and assigns
    sequential indices. Useful for categorical encoding.

    Args:
        x: Wide DataFrame with date + symbol columns

    Returns:
        Wide DataFrame with values remapped to 0..n-1 per row
    """
    date_col, *columns = x.columns
    if not columns:
        return x.select(date_col)
    if x.height == 0:
        return pl.DataFrame(
            {date_col: x[date_col], **{col: pl.Series([], dtype=pl.Float64) for col in columns}}
        )

    values_t, owns = extract_float64(x, columns, aligned=True)
    out = _writable_output_buffer(values_t, owns)
    kernels.densify_rows_f_order(values_t, out)
    return reconstruct_float64(x[date_col], columns, out)
