"""Equivalence and edge-case tests for batch prange nogil Numba operator kernels."""

import inspect
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from alphalab.dsl.operators import _numba_kernels as kernels
from alphalab.dsl.operators.arithmetic import densify
from alphalab.dsl.operators.time_series import days_from_last_change, hump
from alphalab.dsl.operators.transformational import trade_when


def _make_dates(n_rows: int) -> list[date]:
    start = date(2024, 1, 1)
    return [start + timedelta(days=i) for i in range(n_rows)]


def _assert_frames_equal(actual: pl.DataFrame, expected: pl.DataFrame) -> None:
    assert actual.columns == expected.columns
    assert actual.height == expected.height
    assert actual.schema == expected.schema
    assert actual[actual.columns[0]].to_list() == expected[expected.columns[0]].to_list()
    for col in actual.columns[1:]:
        a = actual[col].to_numpy()
        e = expected[col].to_numpy()
        np.testing.assert_array_equal(np.isnan(a), np.isnan(e))
        valid = ~np.isnan(a)
        np.testing.assert_allclose(a[valid], e[valid], rtol=1e-12, atol=1e-12)


# -----------------------------------------------------------------------------
# Reference implementations (pre-batch semantics)
# -----------------------------------------------------------------------------


def _ref_hump(df: pl.DataFrame, hump_factor: float = 0.01) -> pl.DataFrame:
    date_col, *value_cols = df.columns
    values = df.select(value_cols).to_numpy().astype(np.float64)
    row_limits = hump_factor * np.nansum(np.abs(values), axis=1)
    col_results = {
        col: kernels.hump_column(values[:, idx], row_limits)
        for idx, col in enumerate(value_cols)
    }
    return pl.DataFrame({date_col: df[date_col], **col_results})


def _ref_days_from_last_change(df: pl.DataFrame) -> pl.DataFrame:
    date_col, *value_cols = df.columns
    value_df = df.select(value_cols)
    values = value_df.to_numpy().astype(np.float64)
    null_mask = value_df.select(pl.col(c).is_null() for c in value_cols).to_numpy()
    col_results = {
        col: kernels.days_since_change_with_null(values[:, idx], null_mask[:, idx])
        for idx, col in enumerate(value_cols)
    }
    return pl.DataFrame({date_col: df[date_col], **col_results})


def _ref_trade_when(
    trigger_trade: pl.DataFrame,
    alpha: pl.DataFrame,
    trigger_exit: pl.DataFrame | int | float,
) -> pl.DataFrame:
    date_col, *value_cols = trigger_trade.columns
    trade_values = trigger_trade.select(value_cols).to_numpy().astype(np.float64)
    alpha_values = alpha.select(value_cols).to_numpy().astype(np.float64)
    if isinstance(trigger_exit, (int, float)):
        exit_values = np.full_like(trade_values, trigger_exit)
    else:
        exit_values = trigger_exit.select(value_cols).to_numpy().astype(np.float64)
    col_results = {
        col: kernels.trade_when_column(
            trade_values[:, idx], alpha_values[:, idx], exit_values[:, idx]
        )
        for idx, col in enumerate(value_cols)
    }
    return pl.DataFrame({date_col: trigger_trade[date_col], **col_results})


def _ref_densify(df: pl.DataFrame) -> pl.DataFrame:
    date_col, *value_cols = df.columns
    values = df.select(value_cols).to_numpy().astype(np.float64)
    rows = []
    for row in values:
        valid_mask = ~np.isnan(row)
        out = np.full_like(row, np.nan)
        if np.any(valid_mask):
            _, inverse = np.unique(row[valid_mask], return_inverse=True)
            out[valid_mask] = inverse.astype(np.float64)
        rows.append(out)
    result = np.array(rows)
    return pl.DataFrame({
        date_col: df[date_col],
        **{col: result[:, j] for j, col in enumerate(value_cols)},
    })


# -----------------------------------------------------------------------------
# Input builders
# -----------------------------------------------------------------------------


def _build_panel(kind: str) -> pl.DataFrame:
    rng = np.random.default_rng(1234)
    if kind == "random":
        n_rows, n_cols = 60, 25
        data = rng.standard_normal((n_rows, n_cols))
        data[rng.random((n_rows, n_cols)) < 0.15] = np.nan
        cols = [f"S{i:02d}" for i in range(n_cols)]
        return pl.DataFrame(data, schema=cols, orient="row").insert_column(
            0, pl.Series("Date", _make_dates(n_rows))
        )
    if kind == "constant":
        n_rows, n_cols = 20, 10
        data = np.full((n_rows, n_cols), 3.5)
        cols = [f"S{i:02d}" for i in range(n_cols)]
        return pl.DataFrame(data, schema=cols, orient="row").insert_column(
            0, pl.Series("Date", _make_dates(n_rows))
        )
    if kind == "all_nan":
        n_rows, n_cols = 15, 8
        data = np.full((n_rows, n_cols), np.nan)
        cols = [f"S{i:02d}" for i in range(n_cols)]
        return pl.DataFrame(data, schema=cols, orient="row").insert_column(
            0, pl.Series("Date", _make_dates(n_rows))
        )
    if kind == "mixed_null_nan":
        return pl.DataFrame({
            "Date": _make_dates(10),
            "A": [1.0, None, None, float("nan"), float("nan"), 1.0, 1.0, None, float("nan"), 2.0],
            "B": [None, None, None, None, 0.0, -0.0, 0.0, float("nan"), None, None],
            "C": [float("nan"), 5.0, 5.0, None, 5.0, float("-inf"), float("-inf"), float("inf"), float("inf"), 5.0],
            "D": pl.Series([None] * 10, dtype=pl.Float64),
        })
    if kind == "ties_and_extremes":
        return pl.DataFrame({
            "Date": _make_dates(6),
            "A": [10.0, -0.0, float("nan"), float("-inf"), 5.0, float("nan")],
            "B": [10.0, 0.0, float("nan"), float("inf"), 5.0, 1.0],
            "C": [20.0, -0.0, float("nan"), 0.0, 5.0, float("nan")],
            "D": [5.0, 1.0, float("nan"), float("-inf"), 5.0, 1.0],
        })
    raise ValueError(f"Unknown panel kind: {kind}")


# -----------------------------------------------------------------------------
# Equivalence tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["random", "constant", "all_nan", "mixed_null_nan", "ties_and_extremes"])
@pytest.mark.parametrize("hump_factor", [0.0, 0.01, 0.25, 1.0])
def test_hump_matches_reference(kind: str, hump_factor: float) -> None:
    df = _build_panel(kind)
    _assert_frames_equal(hump(df, hump_factor=hump_factor), _ref_hump(df, hump_factor=hump_factor))


@pytest.mark.parametrize("kind", ["random", "constant", "all_nan", "mixed_null_nan", "ties_and_extremes"])
def test_days_from_last_change_matches_reference(kind: str) -> None:
    df = _build_panel(kind)
    actual = days_from_last_change(df)
    expected = _ref_days_from_last_change(df)
    assert actual.schema == expected.schema
    for col in actual.columns[1:]:
        assert actual.schema[col] == pl.Int64
        assert actual[col].to_list() == expected[col].to_list()


@pytest.mark.parametrize("kind", ["random", "constant", "all_nan", "mixed_null_nan", "ties_and_extremes"])
@pytest.mark.parametrize("exit_spec", [-1, 0, 0.0, 1, 0.5, float("nan"), "df_exit"])
def test_trade_when_matches_reference(kind: str, exit_spec) -> None:
    alpha = _build_panel(kind)
    n_rows, n_cols = alpha.height, alpha.width - 1
    rng = np.random.default_rng(5678)
    trade_data = rng.standard_normal((n_rows, n_cols))
    trade_data[rng.random((n_rows, n_cols)) < 0.2] = np.nan
    cols = alpha.columns[1:]
    trigger_trade = pl.DataFrame(trade_data, schema=cols, orient="row").insert_column(
        0, alpha["Date"]
    )
    if exit_spec == "df_exit":
        exit_data = rng.standard_normal((n_rows, n_cols))
        exit_data[rng.random((n_rows, n_cols)) < 0.2] = np.nan
        trigger_exit: pl.DataFrame | int | float = pl.DataFrame(
            exit_data, schema=cols, orient="row"
        ).insert_column(0, alpha["Date"])
    else:
        trigger_exit = exit_spec

    actual = trade_when(trigger_trade, alpha, trigger_exit)
    expected = _ref_trade_when(trigger_trade, alpha, trigger_exit)
    _assert_frames_equal(actual, expected)


@pytest.mark.parametrize("trade_kind", ["bool", "bool_null", "f64"])
@pytest.mark.parametrize("exit_spec", [-1, 1, "bool", "bool_null", "f64"])
def test_trade_when_boolean_triggers_match_reference(trade_kind: str, exit_spec) -> None:
    alpha = _build_panel("random")
    n_rows, n_cols = alpha.height, alpha.width - 1
    cols = alpha.columns[1:]
    rng = np.random.default_rng(9001)

    def _make_trigger(kind: str) -> pl.DataFrame:
        if kind == "f64":
            data = rng.standard_normal((n_rows, n_cols))
            data[rng.random((n_rows, n_cols)) < 0.2] = np.nan
            return pl.DataFrame(data, schema=cols, orient="row").insert_column(0, alpha["Date"])
        raw = rng.random((n_rows, n_cols)) > 0.7
        if kind == "bool":
            return pl.DataFrame(raw, schema=cols, orient="row").insert_column(0, alpha["Date"])
        # bool_null: inject Polars nulls
        null_mask = rng.random((n_rows, n_cols)) < 0.2
        series_map = {
            c: pl.Series(
                c,
                [None if null_mask[r, j] else bool(raw[r, j]) for r in range(n_rows)],
                dtype=pl.Boolean,
            )
            for j, c in enumerate(cols)
        }
        return pl.DataFrame({"Date": alpha["Date"], **series_map})

    trigger_trade = _make_trigger(trade_kind)
    trigger_exit: pl.DataFrame | int | float = (
        _make_trigger(exit_spec) if isinstance(exit_spec, str) else exit_spec
    )

    actual = trade_when(trigger_trade, alpha, trigger_exit)
    expected = _ref_trade_when(trigger_trade, alpha, trigger_exit)
    _assert_frames_equal(actual, expected)


@pytest.mark.parametrize("kind", ["random", "constant", "all_nan", "mixed_null_nan", "ties_and_extremes"])
def test_densify_matches_reference(kind: str) -> None:
    df = _build_panel(kind)
    _assert_frames_equal(densify(df), _ref_densify(df))


# -----------------------------------------------------------------------------
# Edge cases: empty value columns & zero-row DataFrames
# -----------------------------------------------------------------------------


def test_empty_value_columns_return_date_only() -> None:
    df = pl.DataFrame({"Date": _make_dates(5)})
    for actual in (
        hump(df),
        days_from_last_change(df),
        trade_when(df, df, -1),
        trade_when(df, df, df),
        densify(df),
    ):
        assert actual.columns == ["Date"]
        assert actual.height == 5
        assert actual["Date"].to_list() == df["Date"].to_list()


def test_zero_row_dataframes_preserve_schema() -> None:
    df = pl.DataFrame({
        "Date": pl.Series([], dtype=pl.Date),
        "A": pl.Series([], dtype=pl.Float64),
        "B": pl.Series([], dtype=pl.Float64),
    })

    for op_df in (hump(df), trade_when(df, df, -1), trade_when(df, df, df), densify(df)):
        assert op_df.height == 0
        assert op_df.schema == {"Date": pl.Date, "A": pl.Float64, "B": pl.Float64}

    dflc = days_from_last_change(df)
    assert dflc.height == 0
    assert dflc.schema == {"Date": pl.Date, "A": pl.Int64, "B": pl.Int64}


# -----------------------------------------------------------------------------
# Backward compatibility & guardrail checks
# -----------------------------------------------------------------------------


def test_single_column_helpers_still_work() -> None:
    col = np.array([1.0, 10.0, 2.0, np.nan, 5.0], dtype=np.float64)
    limits = np.array([0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    np.testing.assert_allclose(
        kernels.hump_column(col, limits),
        kernels.hump_columns(col.reshape(1, -1), limits)[0],
        equal_nan=True,
    )

    vals = np.array([1.0, np.nan, np.nan, np.nan, 2.0], dtype=np.float64)
    nulls = np.array([False, True, True, False, False], dtype=np.bool_)
    np.testing.assert_array_equal(
        kernels.days_since_change_with_null(vals, nulls),
        kernels.days_since_change_columns(vals.reshape(1, -1), nulls.reshape(1, -1))[0],
    )

    trade = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float64)
    alpha = np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float64)
    exit_arr = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    np.testing.assert_allclose(
        kernels.trade_when_column(trade, alpha, exit_arr),
        kernels.trade_when_columns(
            trade.reshape(1, -1), alpha.reshape(1, -1), exit_arr.reshape(1, -1)
        )[0],
        equal_nan=True,
    )


def test_no_thread_pool_executor_in_optimized_operators() -> None:
    for fn in (days_from_last_change, hump, trade_when, densify):
        src = inspect.getsource(fn)
        assert "ThreadPoolExecutor" not in src


def test_densify_low_and_high_cardinality_paths_and_boundaries() -> None:
    """Exercise hash fast path (<=512), exact boundary (512/513), and argsort fallback (>512)."""
    rng = np.random.default_rng(2025)
    n_cols = 700
    rows = [
        # Row 0: low cardinality (10 distinct) with NaN, -0.0, +0.0, +-inf
        np.concatenate([
            np.array([-np.inf, -0.0, 0.0, np.inf, np.nan, np.nan]),
            rng.integers(-3, 4, size=n_cols - 6).astype(np.float64),
        ]),
        # Row 1: exact fast-path threshold (512 distinct non-NaN values + duplicates + NaN)
        np.concatenate([
            np.arange(512, dtype=np.float64),
            np.arange(100, dtype=np.float64),
            np.full(n_cols - 612, np.nan),
        ]),
        # Row 2: 513 distinct values -> triggers argsort fallback
        np.concatenate([
            np.arange(513, dtype=np.float64),
            np.array([-np.inf, np.inf, -0.0, 0.0, np.nan]),
            np.zeros(n_cols - 518, dtype=np.float64),
        ]),
        # Row 3: high cardinality (all distinct continuous floats with 10% NaN)
        rng.standard_normal(n_cols),
        # Row 4: all NaN
        np.full(n_cols, np.nan),
        # Row 5: single constant value with NaNs
        np.where(np.arange(n_cols) % 5 == 0, np.nan, -0.0),
    ]
    rows[3][::10] = np.nan
    for r in rows[:3]:
        rng.shuffle(r)
    data = np.vstack(rows)

    cols = [f"S{j:04d}" for j in range(n_cols)]
    df = pl.DataFrame(np.asfortranarray(data), schema=cols, orient="row").insert_column(
        0, pl.Series("Date", _make_dates(len(rows)))
    )

    actual = densify(df)
    expected = _ref_densify(df)
    _assert_frames_equal(actual, expected)

    # Verify backward-compatible densify_rows matches densify_rows_f_order (including in-place aliasing)
    c_in = np.ascontiguousarray(data, dtype=np.float64)
    legacy = kernels.densify_rows(c_in)
    f_in = np.ascontiguousarray(data.T, dtype=np.float64)
    f_out = np.empty_like(f_in)
    kernels.densify_rows_f_order(f_in, f_out)
    np.testing.assert_array_equal(f_out.T, legacy)

    # In-place aliasing (out is values_t)
    f_inplace = f_in.copy()
    kernels.densify_rows_f_order(f_inplace, f_inplace)
    np.testing.assert_array_equal(f_inplace.T, legacy)


def test_densify_parallel_determinism_and_no_c_order_rebuild() -> None:
    """Verify densify is deterministic across parallel chunks and does not use orient='row'."""
    src = inspect.getsource(densify)
    assert 'orient="row"' not in src
    assert "orient='row'" not in src

    rng = np.random.default_rng(909)
    n_rows, n_cols = 100, 600  # spans multiple 32-row chunks and mixed cardinalities
    data = np.empty((n_rows, n_cols), dtype=np.float64)
    for r in range(n_rows):
        if r % 2 == 0:
            data[r] = rng.integers(0, 25, size=n_cols).astype(np.float64)
        else:
            data[r] = rng.standard_normal(n_cols)
    data[rng.random((n_rows, n_cols)) < 0.08] = np.nan

    cols = [f"S{j:04d}" for j in range(n_cols)]
    df = pl.DataFrame(np.asfortranarray(data), schema=cols, orient="row").insert_column(
        0, pl.Series("Date", _make_dates(n_rows))
    )

    expected = _ref_densify(df)
    first = densify(df)
    _assert_frames_equal(first, expected)
    for _ in range(5):
        _assert_frames_equal(densify(df), first)


@pytest.mark.parametrize(
    ("n_cols", "n_rows"),
    [
        (1, 10),
        (5, 17),
        (16, 20),
        (17, 25),
        (64, 40),
    ],
)
@pytest.mark.parametrize("hump_factor", [0.0, 0.01, 0.25, 1.0])
def test_hump_row_limits_matches_numpy_random(
    n_cols: int, n_rows: int, hump_factor: float
) -> None:
    rng = np.random.default_rng(2026 + n_cols * 31 + n_rows)
    values = np.ascontiguousarray(rng.standard_normal((n_cols, n_rows)), dtype=np.float64)
    values[rng.random((n_cols, n_rows)) < 0.15] = np.nan

    actual = kernels.hump_row_limits(values, float(hump_factor))
    expected = float(hump_factor) * np.nansum(np.abs(values), axis=0)

    assert actual.dtype == np.float64
    assert actual.flags.c_contiguous
    assert actual.shape == (n_rows,)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("hump_factor", [0.0, 0.01, 1.0])
def test_hump_row_limits_edge_values(hump_factor: float) -> None:
    # Columns x Rows:
    # row 0: all-NaN -> 0.0
    # row 1: signed infinities (+inf, -inf) -> +inf (or NaN when hump_factor == 0.0)
    # row 2: single finite negative + NaNs -> abs(val) * hump_factor
    # row 3: zeros (-0.0, 0.0) -> 0.0
    # row 4: single -inf + finite -> +inf (or NaN when hump_factor == 0.0)
    values = np.ascontiguousarray(
        np.array(
            [
                [np.nan, np.inf, -3.5, -0.0, -np.inf],
                [np.nan, -np.inf, np.nan, 0.0, 2.0],
                [np.nan, 1.0, np.nan, np.nan, np.nan],
            ],
            dtype=np.float64,
        )
    )
    actual = kernels.hump_row_limits(values, float(hump_factor))
    with np.errstate(invalid="ignore"):
        expected = float(hump_factor) * np.nansum(np.abs(values), axis=0)

    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    valid = ~np.isnan(actual)
    np.testing.assert_allclose(actual[valid], expected[valid], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("shape", [(0, 0), (0, 5), (5, 0), (1, 0)])
@pytest.mark.parametrize("hump_factor", [0.0, 0.01])
def test_hump_row_limits_empty_shapes(shape: tuple[int, int], hump_factor: float) -> None:
    values = np.empty(shape, dtype=np.float64)
    actual = kernels.hump_row_limits(values, float(hump_factor))
    expected = float(hump_factor) * np.nansum(np.abs(values), axis=0)

    assert actual.dtype == np.float64
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)


def test_hump_uses_hump_row_limits_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    src = inspect.getsource(hump)
    assert "hump_row_limits" in src
    assert "nansum" not in src

    called = False
    orig = kernels.hump_row_limits

    def spy(values: np.ndarray, hump_factor: float) -> np.ndarray:
        nonlocal called
        called = True
        return orig(values, hump_factor)

    monkeypatch.setattr(kernels, "hump_row_limits", spy)
    df = _build_panel("random")
    result = hump(df, hump_factor=0.01)
    assert called
    _assert_frames_equal(result, _ref_hump(df, hump_factor=0.01))

