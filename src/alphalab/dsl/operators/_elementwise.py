"""Shared Fortran-order extraction, Arrow reconstruction, and Numba dispatch for elementwise DSL ops.

All wide DataFrames have a leading date column followed by symbol value columns.
Extracting with ``to_numpy(order="fortran").T`` yields C-contiguous ``(n_cols, n_rows)``
arrays where each symbol's history is contiguous in memory, enabling parallel Numba
execution across columns and zero-copy PyArrow reconstruction back to Polars.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa

from alphalab.dsl.operators import _numba_kernels as kernels
from alphalab.dsl.validation import validate_same_height

_PA_FLOAT64 = pa.float64()
_PA_INT64 = pa.int64()
_PA_BOOL = pa.bool_()
_PA_FROM_BUFFERS = pa.Array.from_buffers
_PA_PY_BUFFER = pa.py_buffer

_DUMMY_F64 = np.empty((1, 1), dtype=np.float64)
_DUMMY_I64 = np.empty((1, 1), dtype=np.int64)
_DUMMY_BOOL = np.empty((1, 1), dtype=np.bool_)
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


def _select_aligned(df: pl.DataFrame, value_cols: list[str], *, aligned: bool = False) -> pl.DataFrame:
    """Return value-only DataFrame with columns ordered to match ``value_cols``."""
    if aligned or df.columns[1:] == value_cols:
        return df.drop(df.columns[0])
    return df.select(value_cols)


def _aligned_dtypes(df: pl.DataFrame, value_cols: list[str], *, aligned: bool = False) -> list[pl.DataType]:
    """Return dtypes for ``value_cols`` without rebuilding a schema dict when already aligned."""
    if aligned or df.columns[1:] == value_cols:
        return df.dtypes[1:]
    schema = df.schema
    return [schema[c] for c in value_cols]


def _has_any_nulls(values_df: pl.DataFrame) -> bool:
    """Fast check for whether any column in a value-only DataFrame has Polars nulls."""
    return any(s.null_count() > 0 for s in values_df.get_columns())


def _owns_fortran_buffer(raw: np.ndarray) -> bool:
    """True when Polars's ``to_numpy(order='fortran')`` returned an owned writable buffer.

    Polars marks zero-copy views over Arrow buffers read-only (``writeable=False``) and
    only sets ``writeable=True`` when a fresh buffer was allocated for the conversion.
    """
    return bool(raw.flags.writeable)


def _writable_output_buffer(arr: np.ndarray, owns_buffer: bool) -> np.ndarray:
    """Return ``arr`` for in-place reuse if owned and writable, else allocate a new buffer."""
    if owns_buffer and arr.flags.writeable:
        return arr
    return np.empty_like(arr)


def extract_float64(
    df: pl.DataFrame,
    value_cols: list[str],
    *,
    aligned: bool = False,
    all_float64: bool = False,
) -> tuple[np.ndarray, bool]:
    """Extract aligned value columns as ``(n_cols, n_rows)`` C-contiguous float64.

    Both Polars ``null`` and IEEE ``NaN`` map to ``np.nan``.
    Returns ``(array, owns_buffer)`` where ``owns_buffer`` indicates whether the
    underlying memory is a fresh allocation safe for in-place overwrite.
    """
    values_df = _select_aligned(df, value_cols, aligned=aligned)
    if not all_float64 and not all(dt == pl.Float64 for dt in values_df.dtypes):
        values_df = values_df.cast(pl.Float64)
    raw = values_df.to_numpy(order="fortran")
    if raw.dtype != np.float64:
        raw = raw.astype(np.float64)
    owns = _owns_fortran_buffer(raw)
    arr = raw.T
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
        owns = True
    return arr, owns


def extract_float64_with_validity(
    df: pl.DataFrame,
    value_cols: list[str],
    *,
    aligned: bool = False,
    all_float64: bool = False,
) -> tuple[np.ndarray, bool, np.ndarray | None]:
    """Extract aligned float64 values plus an optional ``(n_cols, n_rows)`` bool validity mask.

    When no column has Polars nulls, the validity mask is ``None`` (zero extra cost).
    """
    values_df = _select_aligned(df, value_cols, aligned=aligned)
    has_nulls = _has_any_nulls(values_df)
    valid: np.ndarray | None = None
    if has_nulls:
        valid_raw = values_df.select(pl.all().is_not_null()).to_numpy(order="fortran")
        valid = np.ascontiguousarray(valid_raw.T, dtype=np.bool_)
    if not all_float64 and not all(dt == pl.Float64 for dt in values_df.dtypes):
        values_df = values_df.cast(pl.Float64)
    raw = values_df.to_numpy(order="fortran")
    if raw.dtype != np.float64:
        raw = raw.astype(np.float64)
    owns = _owns_fortran_buffer(raw)
    arr = raw.T
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
        owns = True
    return arr, owns, valid


def extract_int64_with_validity(
    df: pl.DataFrame,
    value_cols: list[str],
) -> tuple[np.ndarray, bool, np.ndarray | None]:
    """Extract aligned Int64 values without float precision loss plus optional validity mask."""
    values_df = _select_aligned(df, value_cols)
    has_nulls = _has_any_nulls(values_df)
    valid: np.ndarray | None = None
    if has_nulls:
        valid_raw = values_df.select(pl.all().is_not_null()).to_numpy(order="fortran")
        valid = np.ascontiguousarray(valid_raw.T, dtype=np.bool_)
        values_df = values_df.fill_null(0)
    raw = values_df.to_numpy(order="fortran")
    if raw.dtype != np.int64:
        raw = raw.astype(np.int64)
    owns = _owns_fortran_buffer(raw)
    arr = raw.T
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
        owns = True
    return arr, owns, valid


def _empty_frame(date_series: pl.Series, value_cols: list[str], dtype: pl.DataType) -> pl.DataFrame:
    """Build a 0-row wide DataFrame with the given schema."""
    return pl.DataFrame([date_series, *(pl.Series(c, [], dtype=dtype) for c in value_cols)])


def reconstruct_float64(
    date_series: pl.Series,
    value_cols: list[str],
    values: np.ndarray,
    valid_bits: np.ndarray | None = None,
    null_counts: np.ndarray | None = None,
) -> pl.DataFrame:
    """Zero-copy reconstruct a Float64 wide DataFrame from ``(n_cols, n_rows)`` buffers."""
    n_cols, n_rows = values.shape
    if n_rows == 0:
        return _empty_frame(date_series, value_cols, pl.Float64)

    flat_d = _PA_PY_BUFFER(values)
    d_stride = n_rows * 8
    from_buf = _PA_FROM_BUFFERS
    f64 = _PA_FLOAT64

    if valid_bits is None or null_counts is None:
        arrays = [
            from_buf(f64, n_rows, [None, flat_d.slice(j * d_stride, d_stride)], null_count=0)
            for j in range(n_cols)
        ]
    else:
        flat_v = _PA_PY_BUFFER(valid_bits)
        v_stride = valid_bits.shape[1]
        arrays = [
            from_buf(
                f64,
                n_rows,
                [
                    None if null_counts[j] == 0 else flat_v.slice(j * v_stride, v_stride),
                    flat_d.slice(j * d_stride, d_stride),
                ],
                null_count=int(null_counts[j]),
            )
            for j in range(n_cols)
        ]

    batch = pa.RecordBatch.from_arrays(arrays, names=value_cols)
    return pl.from_arrow(batch, rechunk=False).insert_column(0, date_series)  # type: ignore[union-attr]


def reconstruct_bool(
    date_series: pl.Series,
    value_cols: list[str],
    data_bits: np.ndarray,
    valid_bits: np.ndarray | None,
    null_counts: np.ndarray | None,
) -> pl.DataFrame:
    """Zero-copy reconstruct a Boolean wide DataFrame from bit-packed ``(n_cols, n_bytes)`` buffers."""
    n_cols = len(value_cols)
    n_rows = len(date_series)
    if n_rows == 0:
        return _empty_frame(date_series, value_cols, pl.Boolean)

    flat_b = _PA_PY_BUFFER(data_bits)
    stride = data_bits.shape[1]
    from_buf = _PA_FROM_BUFFERS
    btype = _PA_BOOL

    if valid_bits is None or null_counts is None:
        arrays = [
            from_buf(btype, n_rows, [None, flat_b.slice(j * stride, stride)], null_count=0)
            for j in range(n_cols)
        ]
    else:
        flat_v = _PA_PY_BUFFER(valid_bits)
        arrays = [
            from_buf(
                btype,
                n_rows,
                [
                    None if null_counts[j] == 0 else flat_v.slice(j * stride, stride),
                    flat_b.slice(j * stride, stride),
                ],
                null_count=int(null_counts[j]),
            )
            for j in range(n_cols)
        ]

    batch = pa.RecordBatch.from_arrays(arrays, names=value_cols)
    return pl.from_arrow(batch, rechunk=False).insert_column(0, date_series)  # type: ignore[union-attr]


def reconstruct_int64(
    date_series: pl.Series,
    value_cols: list[str],
    values: np.ndarray,
    valid_bits: np.ndarray | None = None,
    null_counts: np.ndarray | None = None,
) -> pl.DataFrame:
    """Zero-copy reconstruct an Int64 wide DataFrame from ``(n_cols, n_rows)`` buffers."""
    n_cols, n_rows = values.shape
    if n_rows == 0:
        return _empty_frame(date_series, value_cols, pl.Int64)

    flat_d = _PA_PY_BUFFER(values)
    d_stride = n_rows * 8
    from_buf = _PA_FROM_BUFFERS
    i64 = _PA_INT64

    if valid_bits is None or null_counts is None:
        arrays = [
            from_buf(i64, n_rows, [None, flat_d.slice(j * d_stride, d_stride)], null_count=0)
            for j in range(n_cols)
        ]
    else:
        flat_v = _PA_PY_BUFFER(valid_bits)
        v_stride = valid_bits.shape[1]
        arrays = [
            from_buf(
                i64,
                n_rows,
                [
                    None if null_counts[j] == 0 else flat_v.slice(j * v_stride, v_stride),
                    flat_d.slice(j * d_stride, d_stride),
                ],
                null_count=int(null_counts[j]),
            )
            for j in range(n_cols)
        ]

    batch = pa.RecordBatch.from_arrays(arrays, names=value_cols)
    return pl.from_arrow(batch, rechunk=False).insert_column(0, date_series)  # type: ignore[union-attr]


# ============================================================================
# High-level operator dispatchers
# ============================================================================


def _arrow_bool_binary(
    left: pl.DataFrame,
    right: pl.DataFrame,
    date_series: pl.Series,
    value_cols: list[str],
    *,
    is_and: bool,
) -> pl.DataFrame | None:
    """Bit-packed Arrow fast path for all-Boolean AND/OR (no Float64 expansion)."""
    n_rows = left.height
    n_bytes = (n_rows + 7) >> 3
    a_tbl = _select_aligned(left, value_cols).to_arrow()
    b_tbl = _select_aligned(right, value_cols).to_arrow()
    from_buf = _PA_FROM_BUFFERS
    py_buf = _PA_PY_BUFFER
    btype = _PA_BOOL

    arrays: list[pa.Array] = []
    for j in range(len(value_cols)):
        ac = a_tbl.column(j)
        bc = b_tbl.column(j)
        if ac.num_chunks != 1 or bc.num_chunks != 1:
            return None
        aa = ac.chunk(0)
        ba = bc.chunk(0)
        if aa.offset != 0 or ba.offset != 0:
            return None
        av, ad = aa.buffers()
        bv, bd = ba.buffers()
        ad_u8 = np.frombuffer(ad, dtype=np.uint8, count=n_bytes)
        bd_u8 = np.frombuffer(bd, dtype=np.uint8, count=n_bytes)
        out_d = np.bitwise_and(ad_u8, bd_u8) if is_and else np.bitwise_or(ad_u8, bd_u8)
        if av is None and bv is None:
            arrays.append(from_buf(btype, n_rows, [None, py_buf(out_d)], null_count=0))
        elif av is None:
            arrays.append(from_buf(btype, n_rows, [bv, py_buf(out_d)], null_count=ba.null_count))
        elif bv is None:
            arrays.append(from_buf(btype, n_rows, [av, py_buf(out_d)], null_count=aa.null_count))
        else:
            av_u8 = np.frombuffer(av, dtype=np.uint8, count=n_bytes)
            bv_u8 = np.frombuffer(bv, dtype=np.uint8, count=n_bytes)
            out_v = np.bitwise_and(av_u8, bv_u8)
            arrays.append(from_buf(btype, n_rows, [py_buf(out_v), py_buf(out_d)]))
    batch = pa.RecordBatch.from_arrays(arrays, names=value_cols)
    return pl.from_arrow(batch, rechunk=False).insert_column(0, date_series)  # type: ignore[union-attr]


def _arrow_bool_not(
    x: pl.DataFrame,
    date_series: pl.Series,
    value_cols: list[str],
) -> pl.DataFrame | None:
    """Bit-packed Arrow fast path for all-Boolean NOT."""
    n_rows = x.height
    n_bytes = (n_rows + 7) >> 3
    a_tbl = _select_aligned(x, value_cols).to_arrow()
    from_buf = _PA_FROM_BUFFERS
    py_buf = _PA_PY_BUFFER
    btype = _PA_BOOL

    arrays: list[pa.Array] = []
    for j in range(len(value_cols)):
        ac = a_tbl.column(j)
        if ac.num_chunks != 1:
            return None
        aa = ac.chunk(0)
        if aa.offset != 0:
            return None
        av, ad = aa.buffers()
        ad_u8 = np.frombuffer(ad, dtype=np.uint8, count=n_bytes)
        out_d = np.bitwise_not(ad_u8)
        arrays.append(from_buf(btype, n_rows, [av, py_buf(out_d)], null_count=aa.null_count))
    batch = pa.RecordBatch.from_arrays(arrays, names=value_cols)
    return pl.from_arrow(batch, rechunk=False).insert_column(0, date_series)  # type: ignore[union-attr]


def binary_logical(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    is_and: bool,
    as_float: bool,
) -> pl.DataFrame:
    """Elementwise logical AND/OR over aligned wide DataFrames."""
    validate_same_height(left, right, "logical inputs")
    date_col = left.columns[0]
    value_cols = left.columns[1:]
    if not value_cols:
        return left.select(date_col)

    date_series = left[date_col]
    if left.height == 0:
        return _empty_frame(date_series, value_cols, pl.Float64 if as_float else pl.Boolean)

    if not as_float:
        fast_bool = _arrow_bool_binary(left, right, date_series, value_cols, is_and=is_and)
        if fast_bool is not None:
            return fast_bool

    a, owns_a = extract_float64(left, value_cols, aligned=True)
    b, _ = extract_float64(right, value_cols)
    if as_float:
        out = _writable_output_buffer(a, owns_a)
        valid, nc = kernels.elementwise_logical_binary_f64(a, b, out, is_and)
        return reconstruct_float64(date_series, value_cols, out, valid, nc)

    bits, valid, nc = kernels.elementwise_logical_binary_bool(a, b, is_and)
    return reconstruct_bool(date_series, value_cols, bits, valid, nc)


def unary_not(x: pl.DataFrame, *, as_float: bool) -> pl.DataFrame:
    """Elementwise logical NOT over a wide DataFrame."""
    date_col = x.columns[0]
    value_cols = x.columns[1:]
    if not value_cols:
        return x.select(date_col)

    date_series = x[date_col]
    if x.height == 0:
        return _empty_frame(date_series, value_cols, pl.Float64 if as_float else pl.Boolean)

    if not as_float:
        fast_bool = _arrow_bool_not(x, date_series, value_cols)
        if fast_bool is not None:
            return fast_bool

    a, owns_a = extract_float64(x, value_cols, aligned=True)
    if as_float:
        out = _writable_output_buffer(a, owns_a)
        valid, nc = kernels.elementwise_logical_not_f64(a, out)
        return reconstruct_float64(date_series, value_cols, out, valid, nc)

    bits, valid, nc = kernels.elementwise_logical_not_bool(a)
    return reconstruct_bool(date_series, value_cols, bits, valid, nc)


def binary_compare(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    op_code: int,
    as_float: bool,
) -> pl.DataFrame:
    """Elementwise comparison over aligned wide DataFrames."""
    validate_same_height(left, right, "comparison inputs")
    date_col = left.columns[0]
    value_cols = left.columns[1:]
    if not value_cols:
        return left.select(date_col)

    date_series = left[date_col]
    if left.height == 0:
        return _empty_frame(date_series, value_cols, pl.Float64 if as_float else pl.Boolean)

    a, owns_a = extract_float64(left, value_cols, aligned=True)
    b, _ = extract_float64(right, value_cols)
    if as_float:
        out = _writable_output_buffer(a, owns_a)
        valid, nc = kernels.elementwise_compare_f64(a, b, out, op_code)
        return reconstruct_float64(date_series, value_cols, out, valid, nc)

    bits, valid, nc = kernels.elementwise_compare_bool(a, b, op_code)
    return reconstruct_bool(date_series, value_cols, bits, valid, nc)


def _branch_kind(branch: Any, value_cols: list[str]) -> str | None:
    """Classify an ``if_else`` branch as 'f64', 'i64', 'bool', 'null', or None (fallback)."""
    if branch is None:
        return "null"
    if isinstance(branch, bool):
        return "bool"
    if isinstance(branch, int):
        if _INT64_MIN <= branch <= _INT64_MAX:
            return "i64"
        return None
    if isinstance(branch, float):
        return "f64"
    if isinstance(branch, pl.DataFrame):
        dtypes = set(_aligned_dtypes(branch, value_cols))
        if dtypes == {pl.Float64}:
            return "f64"
        if dtypes == {pl.Int64}:
            return "i64"
        if dtypes == {pl.Boolean}:
            return "bool"
        if dtypes == {pl.Null}:
            return "null"
        return None
    return None


def _resolve_if_else_dtype(then_kind: str | None, else_kind: str | None) -> str | None:
    """Resolve uniform output dtype for Numba ``if_else``, or None to fall back to Polars."""
    if then_kind is None or else_kind is None:
        return None
    if then_kind == "null" and else_kind == "null":
        return None
    if then_kind == "null":
        return else_kind
    if else_kind == "null":
        return then_kind
    if then_kind == else_kind:
        return then_kind
    if {then_kind, else_kind} == {"f64", "i64"}:
        return "f64"
    return None


def ternary_if_else(
    cond: pl.DataFrame,
    then_: Any,
    else_: Any,
) -> pl.DataFrame | None:
    """Elementwise ternary conditional over aligned wide DataFrames/scalars.

    Returns ``None`` when branch dtypes require falling back to the Polars path
    (e.g. strings, heterogeneous per-column dtypes, or exotic numeric types).
    """
    date_col = cond.columns[0]
    value_cols = cond.columns[1:]
    if not value_cols:
        return cond.select(date_col)

    has_then_df = isinstance(then_, pl.DataFrame)
    has_else_df = isinstance(else_, pl.DataFrame)
    if has_then_df:
        validate_same_height(cond, then_, "if_else then_ branch")
    if has_else_df:
        validate_same_height(cond, else_, "if_else else_ branch")

    # Condition must be numeric/boolean/null
    cond_dtypes = cond.dtypes[1:]
    if not all(
        dt == pl.Boolean or dt.is_numeric() or dt == pl.Null
        for dt in cond_dtypes
    ):
        return None

    then_kind = _branch_kind(then_, value_cols)
    else_kind = _branch_kind(else_, value_cols)
    target = _resolve_if_else_dtype(then_kind, else_kind)
    if target is None:
        return None
    # Pure Python scalar integer branches default to Int32 in Polars; fall back to match Polars dtype.
    if target == "i64" and not (has_then_df or has_else_df):
        return None

    date_series = cond[date_col]
    if cond.height == 0:
        pl_dt = pl.Float64 if target == "f64" else pl.Int64 if target == "i64" else pl.Boolean
        return _empty_frame(date_series, value_cols, pl_dt)

    cond_all_f64 = all(dt == pl.Float64 for dt in cond_dtypes)
    cond_arr, owns_cond = extract_float64(cond, value_cols, aligned=True, all_float64=cond_all_f64)

    if target == "f64":
        cond_valid_checked = False
        cond_valid: np.ndarray | None = None
        if has_then_df:
            if then_ is cond and cond_all_f64:
                then_arr, owns_then = cond_arr, False
                cond_vals = cond.drop(date_col)
                if _has_any_nulls(cond_vals):
                    cond_valid = np.ascontiguousarray(
                        cond_vals.select(pl.all().is_not_null()).to_numpy(order="fortran").T,
                        dtype=np.bool_,
                    )
                cond_valid_checked = True
                then_valid = cond_valid
            else:
                then_arr, owns_then, then_valid = extract_float64_with_validity(then_, value_cols)
            then_scalar = 0.0
            then_scalar_valid = True
        else:
            then_arr, owns_then, then_valid = _DUMMY_F64, False, None
            then_scalar = 0.0 if then_ is None else float(then_)
            then_scalar_valid = then_ is not None

        if has_else_df:
            if else_ is cond and cond_all_f64:
                else_arr, owns_else = cond_arr, False
                if not cond_valid_checked:
                    cond_vals = cond.drop(date_col)
                    if _has_any_nulls(cond_vals):
                        cond_valid = np.ascontiguousarray(
                            cond_vals.select(pl.all().is_not_null()).to_numpy(order="fortran").T,
                            dtype=np.bool_,
                        )
                else_valid = cond_valid
            else:
                else_arr, owns_else, else_valid = extract_float64_with_validity(else_, value_cols)
            else_scalar = 0.0
            else_scalar_valid = True
        else:
            else_arr, owns_else, else_valid = _DUMMY_F64, False, None
            else_scalar = 0.0 if else_ is None else float(else_)
            else_scalar_valid = else_ is not None

        # Choose an owned float64 buffer to reuse for output (without aliasing unread inputs)
        if owns_cond and then_ is not cond and else_ is not cond:
            out = cond_arr
        elif has_then_df and owns_then and then_ is not else_:
            out = then_arr
        elif has_else_df and owns_else and else_ is not then_:
            out = else_arr
        else:
            out = np.empty_like(cond_arr)

        if (
            then_valid is None
            and else_valid is None
            and then_scalar_valid
            and else_scalar_valid
        ):
            kernels.elementwise_if_else_f64_nonull(
                cond_arr,
                then_arr,
                has_then_df,
                then_scalar,
                else_arr,
                has_else_df,
                else_scalar,
                out,
            )
            return reconstruct_float64(date_series, value_cols, out)

        valid, nc = kernels.elementwise_if_else_f64(
            cond_arr,
            then_arr,
            _DUMMY_BOOL if then_valid is None else then_valid,
            has_then_df,
            then_valid is not None,
            then_scalar,
            then_scalar_valid,
            else_arr,
            _DUMMY_BOOL if else_valid is None else else_valid,
            has_else_df,
            else_valid is not None,
            else_scalar,
            else_scalar_valid,
            out,
        )
        return reconstruct_float64(date_series, value_cols, out, valid, nc)

    if target == "bool":
        if has_then_df:
            then_arr, _, then_valid = extract_float64_with_validity(then_, value_cols)
            then_scalar_b = False
            then_scalar_valid = True
        else:
            then_arr, then_valid = _DUMMY_F64, None
            then_scalar_b = False if then_ is None else bool(then_)
            then_scalar_valid = then_ is not None

        if has_else_df:
            else_arr, _, else_valid = extract_float64_with_validity(else_, value_cols)
            else_scalar_b = False
            else_scalar_valid = True
        else:
            else_arr, else_valid = _DUMMY_F64, None
            else_scalar_b = False if else_ is None else bool(else_)
            else_scalar_valid = else_ is not None

        bits, valid, nc = kernels.elementwise_if_else_bool(
            cond_arr,
            then_arr,
            _DUMMY_BOOL if then_valid is None else then_valid,
            has_then_df,
            then_valid is not None,
            then_scalar_b,
            then_scalar_valid,
            else_arr,
            _DUMMY_BOOL if else_valid is None else else_valid,
            has_else_df,
            else_valid is not None,
            else_scalar_b,
            else_scalar_valid,
        )
        return reconstruct_bool(date_series, value_cols, bits, valid, nc)

    # target == "i64"
    if has_then_df:
        then_arr_i, owns_then_i, then_valid = extract_int64_with_validity(then_, value_cols)
        then_scalar_i = 0
        then_scalar_valid = True
    else:
        then_arr_i, owns_then_i, then_valid = _DUMMY_I64, False, None
        then_scalar_i = 0 if then_ is None else int(then_)
        then_scalar_valid = then_ is not None

    if has_else_df:
        else_arr_i, owns_else_i, else_valid = extract_int64_with_validity(else_, value_cols)
        else_scalar_i = 0
        else_scalar_valid = True
    else:
        else_arr_i, owns_else_i, else_valid = _DUMMY_I64, False, None
        else_scalar_i = 0 if else_ is None else int(else_)
        else_scalar_valid = else_ is not None

    if has_then_df and owns_then_i:
        out_i = then_arr_i
    elif has_else_df and owns_else_i:
        out_i = else_arr_i
    else:
        out_i = np.empty(cond_arr.shape, dtype=np.int64)

    valid, nc = kernels.elementwise_if_else_i64(
        cond_arr,
        then_arr_i,
        _DUMMY_BOOL if then_valid is None else then_valid,
        has_then_df,
        then_valid is not None,
        then_scalar_i,
        then_scalar_valid,
        else_arr_i,
        _DUMMY_BOOL if else_valid is None else else_valid,
        has_else_df,
        else_valid is not None,
        else_scalar_i,
        else_scalar_valid,
        out_i,
    )
    return reconstruct_int64(date_series, value_cols, out_i, valid, nc)


def binary_power(left: pl.DataFrame, right: pl.DataFrame) -> pl.DataFrame | None:
    """Elementwise power ``left ** right`` over aligned wide Float64-compatible DataFrames.

    Returns ``None`` when column pairs would not produce ``pl.Float64`` in Polars
    (e.g. ``Int64 ** Int64``, ``Float32 ** Float32``, or ``Float32 ** Float64``) so the caller can fall back.
    """
    validate_same_height(left, right, "power inputs")
    date_col = left.columns[0]
    value_cols = left.columns[1:]
    if not value_cols:
        return left.select(date_col)

    left_dtypes = left.dtypes[1:]
    right_aligned = right.columns[1:] == value_cols
    right_dtypes = right.dtypes[1:] if right_aligned else _aligned_dtypes(right, value_cols)
    all_left_f64 = True
    all_right_f64 = True
    for ldt, rdt in zip(left_dtypes, right_dtypes, strict=True):
        if not (ldt.is_numeric() and rdt.is_numeric()):
            return None
        # In Polars, Float32.pow(Float64) yields Float32; only Float64 base or integer ** Float64 yields Float64.
        if not (ldt == pl.Float64 or (ldt.is_integer() and rdt == pl.Float64)):
            return None
        if ldt != pl.Float64:
            all_left_f64 = False
        if rdt != pl.Float64:
            all_right_f64 = False

    date_series = left[date_col]
    if left.height == 0:
        return _empty_frame(date_series, value_cols, pl.Float64)

    a, owns_a, a_valid = extract_float64_with_validity(
        left, value_cols, aligned=True, all_float64=all_left_f64,
    )
    b, _, b_valid = extract_float64_with_validity(
        right, value_cols, aligned=right_aligned, all_float64=all_right_f64,
    )
    out = _writable_output_buffer(a, owns_a)

    if a_valid is None and b_valid is None:
        kernels.elementwise_power_f64_nonull(a, b, out)
        return reconstruct_float64(date_series, value_cols, out)

    valid, nc = kernels.elementwise_power_f64_with_nulls(
        a,
        _DUMMY_BOOL if a_valid is None else a_valid,
        a_valid is not None,
        b,
        _DUMMY_BOOL if b_valid is None else b_valid,
        b_valid is not None,
        out,
    )
    return reconstruct_float64(date_series, value_cols, out, valid, nc)


def multi_extreme(args: tuple[Any, ...], *, largest: bool) -> pl.DataFrame:
    """Element-wise min (``largest=False``) or max of DataFrames and scalars as Float64.

    Null where any operand is null or NaN, independent of argument order.
    Columns and dates follow the first DataFrame.
    """
    template = next(a for a in args if isinstance(a, pl.DataFrame))
    operands: list[pl.DataFrame | float] = []
    has_null_scalar = False

    for arg in args:
        if isinstance(arg, pl.DataFrame):
            if arg is not template:
                validate_same_height(template, arg, "extreme inputs")
            operands.append(arg)
        elif arg is None:
            has_null_scalar = True
        else:
            val = float(arg)
            if math.isnan(val):
                has_null_scalar = True
            elif operands and isinstance(operands[-1], float):
                prev = operands[-1]
                operands[-1] = (prev if prev > val else val) if largest else (prev if prev < val else val)
            else:
                operands.append(val)

    date_col = template.columns[0]
    value_cols = template.columns[1:]
    if not value_cols:
        return template.select(date_col)

    date_series = template[date_col]
    if template.height == 0:
        return _empty_frame(date_series, value_cols, pl.Float64)

    if has_null_scalar:
        null_col = pl.Series("", [None] * template.height, dtype=pl.Float64)
        return pl.DataFrame([date_series, *(null_col.alias(c) for c in value_cols)])

    if isinstance(operands[0], float):
        # Leading scalar(s) collapsed before the first DataFrame (operands[1] is template).
        leading_scalar = operands[0]
        a, owns_a = extract_float64(operands[1], value_cols, aligned=True)
        out = _writable_output_buffer(a, owns_a)
        if len(operands) == 2:
            valid, nc = kernels.elementwise_extreme_scalar_f64(a, leading_scalar, out, largest, True)
            return reconstruct_float64(date_series, value_cols, out, valid, nc)
        kernels.elementwise_extreme_accum_scalar_f64(a, leading_scalar, out, largest, True)
        a = out
        rest = operands[2:]
    else:
        a, owns_a = extract_float64(operands[0], value_cols, aligned=True)
        out = _writable_output_buffer(a, owns_a)
        rest = operands[1:]

    for op in rest[:-1]:
        if isinstance(op, pl.DataFrame):
            b, _ = extract_float64(op, value_cols)
            kernels.elementwise_extreme_accum_f64(a, b, out, largest)
        else:
            kernels.elementwise_extreme_accum_scalar_f64(a, op, out, largest, False)
        a = out

    last = rest[-1]
    if isinstance(last, pl.DataFrame):
        b = a if (len(operands) == 2 and last is operands[0]) else extract_float64(last, value_cols)[0]
        valid, nc = kernels.elementwise_extreme_binary_f64(a, b, out, largest)
    else:
        valid, nc = kernels.elementwise_extreme_scalar_f64(a, last, out, largest, False)

    return reconstruct_float64(date_series, value_cols, out, valid, nc)


def rolling_zscore(df: pl.DataFrame, d: int) -> pl.DataFrame | None:
    """Single-pass rolling z-score ``(x - rolling_mean) / rolling_std`` (ddof=1, min_samples=2).

    Returns ``None`` when ``d < 2`` or when any value column would not produce ``pl.Float64``
    in Polars (e.g. ``Float32`` or non-numeric columns) so the caller can fall back to Polars.
    """
    if isinstance(d, bool) or not isinstance(d, int) or d < 2:
        return None
    date_col = df.columns[0]
    value_cols = df.columns[1:]
    if not value_cols:
        return df.select(date_col)

    all_f64 = True
    for dt in df.dtypes[1:]:
        if not (dt == pl.Float64 or dt.is_integer()):
            return None
        if dt != pl.Float64:
            all_f64 = False

    date_series = df[date_col]
    if df.height == 0:
        return _empty_frame(date_series, value_cols, pl.Float64)

    a, owns_a, a_valid = extract_float64_with_validity(
        df, value_cols, aligned=True, all_float64=all_f64,
    )
    out = _writable_output_buffer(a, owns_a)

    if a_valid is None:
        valid, nc = kernels.rolling_zscore_f64_nonull(a, d, out)
    else:
        valid, nc = kernels.rolling_zscore_f64_with_nulls(a, a_valid, d, out)
    return reconstruct_float64(date_series, value_cols, out, valid, nc)


def rolling_scale(df: pl.DataFrame, d: int, constant: float = 0) -> pl.DataFrame | None:
    """Single-pass rolling min/max scale to ``[constant, 1 + constant]`` (min_samples=2).

    Returns ``None`` when ``d < 2`` or when any value column would not produce ``pl.Float64``
    in Polars (e.g. ``Float32`` or non-numeric columns) so the caller can fall back to Polars.
    """
    if isinstance(d, bool) or not isinstance(d, int) or d < 2:
        return None
    if isinstance(constant, bool) or not isinstance(constant, (int, float)):
        return None
    date_col = df.columns[0]
    value_cols = df.columns[1:]
    if not value_cols:
        return df.select(date_col)

    all_f64 = True
    for dt in df.dtypes[1:]:
        if not (dt == pl.Float64 or dt.is_integer()):
            return None
        if dt != pl.Float64:
            all_f64 = False

    date_series = df[date_col]
    if df.height == 0:
        return _empty_frame(date_series, value_cols, pl.Float64)

    a, owns_a, a_valid = extract_float64_with_validity(
        df, value_cols, aligned=True, all_float64=all_f64,
    )
    out = _writable_output_buffer(a, owns_a)
    has_constant = constant != 0
    const_f = float(constant) if has_constant else 0.0

    if a_valid is None:
        valid, nc = kernels.rolling_scale_f64_nonull(a, d, const_f, has_constant, out)
    else:
        valid, nc = kernels.rolling_scale_f64_with_nulls(a, a_valid, d, const_f, has_constant, out)
    return reconstruct_float64(date_series, value_cols, out, valid, nc)


def binary_signed_power(left: pl.DataFrame, right: pl.DataFrame) -> pl.DataFrame | None:
    """Fused elementwise ``sign(left) * |left| ** right`` over Float64-compatible DataFrames.

    Returns ``None`` when column pairs would not produce ``pl.Float64`` in Polars so the
    caller can fall back.
    """
    validate_same_height(left, right, "signed_power inputs")
    date_col = left.columns[0]
    value_cols = left.columns[1:]
    if not value_cols:
        return left.select(date_col)

    left_dtypes = left.dtypes[1:]
    right_aligned = right.columns[1:] == value_cols
    right_dtypes = right.dtypes[1:] if right_aligned else _aligned_dtypes(right, value_cols)
    all_left_f64 = True
    all_right_f64 = True
    for ldt, rdt in zip(left_dtypes, right_dtypes, strict=True):
        if not (ldt.is_numeric() and rdt.is_numeric()):
            return None
        if not (ldt == pl.Float64 or (ldt.is_integer() and rdt == pl.Float64)):
            return None
        if ldt != pl.Float64:
            all_left_f64 = False
        if rdt != pl.Float64:
            all_right_f64 = False

    date_series = left[date_col]
    if left.height == 0:
        return _empty_frame(date_series, value_cols, pl.Float64)

    a, owns_a, a_valid = extract_float64_with_validity(
        left, value_cols, aligned=True, all_float64=all_left_f64,
    )
    b, owns_b, b_valid = extract_float64_with_validity(
        right, value_cols, aligned=right_aligned, all_float64=all_right_f64,
    )
    if owns_a and a.flags.writeable:
        out = a
    elif owns_b and b.flags.writeable:
        out = b
    else:
        out = np.empty_like(a)

    if a_valid is None and b_valid is None:
        kernels.elementwise_signed_power_f64_nonull(a, b, out)
        return reconstruct_float64(date_series, value_cols, out)

    valid, nc = kernels.elementwise_signed_power_f64_with_nulls(
        a,
        _DUMMY_BOOL if a_valid is None else a_valid,
        a_valid is not None,
        b,
        _DUMMY_BOOL if b_valid is None else b_valid,
        b_valid is not None,
        out,
    )
    return reconstruct_float64(date_series, value_cols, out, valid, nc)


def signed_power_df_scalar(x: pl.DataFrame, y: float | int) -> pl.DataFrame | None:
    """Fused elementwise ``sign(x) * |x| ** y`` for DataFrame base and scalar exponent.

    Returns ``None`` when any column would not produce ``pl.Float64`` in Polars so the
    caller can fall back.
    """
    if isinstance(y, bool):
        return None
    date_col = x.columns[0]
    value_cols = x.columns[1:]
    if not value_cols:
        return x.select(date_col)

    y_is_float = isinstance(y, float)
    all_f64 = True
    for dt in x.dtypes[1:]:
        if not dt.is_numeric():
            return None
        if not (dt == pl.Float64 or (dt.is_integer() and y_is_float)):
            return None
        if dt != pl.Float64:
            all_f64 = False

    date_series = x[date_col]
    if x.height == 0:
        return _empty_frame(date_series, value_cols, pl.Float64)

    a, owns_a, a_valid = extract_float64_with_validity(
        x, value_cols, aligned=True, all_float64=all_f64,
    )
    out = _writable_output_buffer(a, owns_a)
    y_f = float(y)

    if a_valid is None:
        kernels.elementwise_signed_power_scalar_exp_f64_nonull(a, y_f, out)
        return reconstruct_float64(date_series, value_cols, out)

    valid, nc = kernels.elementwise_signed_power_scalar_exp_f64_with_nulls(a, a_valid, y_f, out)
    return reconstruct_float64(date_series, value_cols, out, valid, nc)


def signed_power_scalar_df(x: float | int, y: pl.DataFrame) -> pl.DataFrame | None:
    """Fused elementwise ``sign(x) * |x| ** y`` for scalar base and DataFrame exponent.

    Returns ``None`` when any column would not produce ``pl.Float64`` in Polars so the
    caller can fall back.
    """
    if isinstance(x, bool):
        return None
    date_col = y.columns[0]
    value_cols = y.columns[1:]
    if not value_cols:
        return y.select(date_col)

    x_is_float = isinstance(x, float)
    all_f64 = True
    for dt in y.dtypes[1:]:
        if not dt.is_numeric():
            return None
        if not (x_is_float or dt == pl.Float64):
            return None
        if dt != pl.Float64:
            all_f64 = False

    date_series = y[date_col]
    if y.height == 0:
        return _empty_frame(date_series, value_cols, pl.Float64)

    b, owns_b, b_valid = extract_float64_with_validity(
        y, value_cols, aligned=True, all_float64=all_f64,
    )
    out = _writable_output_buffer(b, owns_b)
    sx = 1.0 if x > 0 else (-1.0 if x < 0 else 0.0)
    ax = abs(float(x))

    if b_valid is None:
        kernels.elementwise_signed_power_scalar_base_f64_nonull(sx, ax, b, out)
        return reconstruct_float64(date_series, value_cols, out)

    valid, nc = kernels.elementwise_signed_power_scalar_base_f64_with_nulls(sx, ax, b, b_valid, out)
    return reconstruct_float64(date_series, value_cols, out, valid, nc)
