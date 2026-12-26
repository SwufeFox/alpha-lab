"""Transformational operators for wide tables.

Transform data based on conditional logic (e.g., trade signals).
Uses numba-optimized kernels for performance.
"""

import numpy as np
import polars as pl

from alphalab.dsl.operators import _numba_kernels as kernels
from alphalab.dsl.operators._elementwise import _aligned_dtypes, extract_bool_mask


def _get_value_cols(df: pl.DataFrame) -> list[str]:
    """Get value columns (all except first which is date)."""
    return df.columns[1:]


def _extract_trigger(
    df: pl.DataFrame,
    columns: list[str],
    *,
    aligned: bool = False,
) -> np.ndarray:
    """Extract trigger columns as 1-byte bool when all-Boolean, else float64."""
    if all(dt == pl.Boolean for dt in _aligned_dtypes(df, columns, aligned=aligned)):
        return extract_bool_mask(df, columns, aligned=aligned)
    return np.ascontiguousarray(
        df.select(columns).to_numpy(order="fortran").astype(np.float64, copy=False).T
    )


def trade_when(
    trigger_trade: pl.DataFrame,
    alpha: pl.DataFrame,
    trigger_exit: pl.DataFrame | int | float,
) -> pl.DataFrame:
    """Conditional alpha with entry/exit signals and carry-forward.

    Per row per symbol:
      - if trigger_exit > 0: result = NaN (exit position)
      - elif trigger_trade > 0: result = alpha (enter/update position)
      - else: result = previous result (carry forward)

    Uses numba-optimized column processing with parallel execution.

    Args:
        trigger_trade: Wide DataFrame with trade entry signals (>0 = enter)
        alpha: Wide DataFrame with alpha values to use on entry
        trigger_exit: Wide DataFrame with exit signals (>0 = exit),
                      or a scalar (e.g., -1 means never exit)

    Returns:
        Wide DataFrame with conditional alpha values
    """
    date_col, *columns = trigger_trade.columns
    if not columns:
        return trigger_trade.select(date_col)
    if trigger_trade.height == 0:
        return pl.DataFrame(
            {
                date_col: trigger_trade[date_col],
                **{col: pl.Series([], dtype=pl.Float64) for col in columns},
            }
        )

    trade_values = _extract_trigger(trigger_trade, columns, aligned=True)
    alpha_values = np.ascontiguousarray(
        alpha.select(columns).to_numpy(order="fortran").astype(np.float64, copy=False).T
    )

    if isinstance(trigger_exit, (int, float)):
        result = kernels.trade_when_scalar_exit_columns(
            trade_values, alpha_values, float(trigger_exit)
        )
    else:
        exit_values = _extract_trigger(
            trigger_exit, columns, aligned=trigger_exit.columns[1:] == columns
        )
        result = kernels.trade_when_columns(trade_values, alpha_values, exit_values)

    return pl.DataFrame(result.T, schema=columns, orient="row").insert_column(
        0, trigger_trade[date_col]
    )
