"""Validation utilities for alpha expressions."""

from __future__ import annotations

import numpy as np
import polars as pl


class AlphaError(Exception):
    """Base exception for alpha operations."""


class ColumnMismatchError(AlphaError):
    """Raised when DataFrames have mismatched columns."""

    def __init__(self, left_cols: list[str], right_cols: list[str]) -> None:
        self.left_cols = left_cols
        self.right_cols = right_cols
        super().__init__(
            f"Column mismatch: {left_cols} vs {right_cols}"
        )


class DateMismatchError(AlphaError):
    """Raised when DataFrames have mismatched date indices."""

    def __init__(self, left_dates: int, right_dates: int) -> None:
        self.left_dates = left_dates
        self.right_dates = right_dates
        super().__init__(
            f"Date mismatch: {left_dates} rows vs {right_dates} rows"
        )


def _validate_alignment(left: pl.DataFrame, right: pl.DataFrame) -> None:
    """Validate that two DataFrames are aligned for operations.

    Checks:
    1. Same number of rows (dates)
    2. Same columns (symbols)

    Args:
        left: Left DataFrame
        right: Right DataFrame

    Raises:
        ColumnMismatchError: If columns don't match
        DateMismatchError: If row counts don't match
    """
    if left.columns != right.columns:
        raise ColumnMismatchError(left.columns, right.columns)

    if len(left) != len(right):
        raise DateMismatchError(len(left), len(right))


def validate_same_height(
    left: pl.DataFrame,
    right: pl.DataFrame,
    label: str = "inputs",
) -> None:
    """Raise ValueError when two wide DataFrames have different row counts."""
    if right.height != left.height:
        raise ValueError(
            f"{label} must have the same number of rows ({left.height} vs {right.height})"
        )


def validate_int_param(
    value: object,
    *,
    min_value: int,
    type_error: str,
    range_error: str | None = None,
) -> int:
    """Validate an integer-like DSL parameter (rejecting bool and non-integral floats)."""
    if isinstance(value, bool):
        raise ValueError(type_error)
    if isinstance(value, (int, np.integer)):
        iv = int(value)
    elif isinstance(value, (float, np.floating)) and np.isfinite(value) and float(value).is_integer():
        iv = int(value)
    else:
        raise ValueError(type_error)
    if iv < min_value:
        raise ValueError(range_error or type_error)
    return iv
