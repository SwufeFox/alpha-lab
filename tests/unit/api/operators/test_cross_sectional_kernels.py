"""Parity and edge-case tests for parallel Numba cross-sectional row kernels."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from alphalab.dsl.operators.cross_sectional import (
    _rebuild_dataframe,
    bucket,
    finite_values,
    normalize,
    quantile,
    scale,
    scale_down,
    vector_neut,
    winsorize,
    zscore,
)
from alphalab.dsl.validation import ColumnMismatchError


def _make_df(matrix: np.ndarray, date_col: str = "Date") -> pl.DataFrame:
    n_rows, n_cols = matrix.shape
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(n_rows)]
    cols = [f"S{j}" for j in range(n_cols)]
    if n_cols == 0:
        return pl.DataFrame({date_col: pl.Series(date_col, dates, dtype=pl.Date)})
    return pl.DataFrame(
        np.asfortranarray(matrix.astype(np.float64, copy=False)),
        schema=cols,
        orient="row",
    ).insert_column(0, pl.Series(date_col, dates, dtype=pl.Date))


def _ref_clean(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, dtype=np.float64, copy=True)
    out[np.isinf(out)] = np.nan
    return out


def _ref_zscore(arr: np.ndarray) -> np.ndarray:
    values = _ref_clean(arr)
    with np.errstate(all="ignore"):
        row_mean = np.nanmean(values, axis=1, keepdims=True)
        row_std = np.nanstd(values, axis=1, keepdims=True)
        row_std = np.where(row_std == 0, np.nan, row_std)
        return (values - row_mean) / row_std


def _ref_scale(
    arr: np.ndarray,
    scale_factor: float = 1.0,
    longscale: float = 0.0,
    shortscale: float = 0.0,
) -> np.ndarray:
    values = _ref_clean(arr)
    with np.errstate(all="ignore"):
        if longscale > 0 or shortscale > 0:
            pos_mask = values > 0
            long_sum = np.nansum(np.where(pos_mask, values, 0.0), axis=1, keepdims=True)
            neg_mask = values < 0
            short_sum = np.nansum(np.where(neg_mask, -values, 0.0), axis=1, keepdims=True)
            long_factor = np.where(long_sum > 0, longscale / long_sum, 0.0)
            short_factor = np.where(short_sum > 0, shortscale / short_sum, 0.0)
            result = np.where(
                pos_mask,
                values * long_factor,
                np.where(neg_mask, values * short_factor, 0.0),
            )
            result[np.isnan(values)] = np.nan
            return result
        abs_sum = np.nansum(np.abs(values), axis=1, keepdims=True)
        abs_sum = np.where(abs_sum == 0, np.nan, abs_sum)
        return values * scale_factor / abs_sum


def _ref_normalize(arr: np.ndarray, use_std: bool = False, limit: float = 0.0) -> np.ndarray:
    values = _ref_clean(arr)
    with np.errstate(all="ignore"):
        row_mean = np.nanmean(values, axis=1, keepdims=True)
        result = values - row_mean
        if use_std:
            row_std = np.nanstd(values, axis=1, keepdims=True)
            row_std = np.where(row_std == 0, np.nan, row_std)
            result = result / row_std
        if limit > 0:
            result = np.clip(result, -limit, limit)
        return result


def _ref_winsorize(arr: np.ndarray, std: float = 4.0) -> np.ndarray:
    values = _ref_clean(arr)
    with np.errstate(all="ignore"):
        row_mean = np.nanmean(values, axis=1, keepdims=True)
        row_std = np.nanstd(values, axis=1, keepdims=True)
        lower = row_mean - std * row_std
        upper = row_mean + std * row_std
        return np.clip(values, lower, upper)


def _ref_scale_down(arr: np.ndarray, constant: float = 0.0) -> np.ndarray:
    values = _ref_clean(arr)
    valid = ~np.isnan(values)
    low = np.min(values, where=valid, initial=np.inf, axis=1, keepdims=True)
    high = np.max(values, where=valid, initial=-np.inf, axis=1, keepdims=True)
    spread = high - low
    spread[spread <= 0] = np.nan
    with np.errstate(all="ignore"):
        out = (values - low) / spread - constant
    return out


def _ref_vector_neut(x_arr: np.ndarray, y_arr: np.ndarray) -> np.ndarray:
    values, direction = _ref_clean(x_arr), _ref_clean(y_arr)
    valid = ~np.isnan(values) & ~np.isnan(direction)
    direction[~valid] = 0.0
    values[~valid] = 0.0
    denominator = np.einsum("ij,ij->i", direction, direction)
    projection = np.einsum("ij,ij->i", values, direction)
    np.divide(projection, denominator, out=projection, where=denominator > 0)
    values -= projection[:, None] * direction
    values[~valid] = np.nan
    return values


def _ref_bucket(arr: np.ndarray, start: float, end: float, step: float) -> np.ndarray:
    values = _ref_clean(arr)
    result = np.floor((values - start) / step) * step + start
    return np.clip(result, start, end - step)


def _edge_case_panel() -> np.ndarray:
    """Build a panel covering normal, sparse, constant, near-constant, all-NaN, zero, and +-inf rows."""
    rng = np.random.default_rng(12345)
    n_cols = 8
    rows = [
        rng.standard_normal(n_cols),  # normal mixed sign
        np.array([1.0, np.nan, -2.0, np.inf, -np.inf, 0.0, 3.5, np.nan]),  # +-inf + NaN + zero
        np.array([np.nan] * n_cols),  # all NaN
        np.array([np.inf, -np.inf, np.nan, np.inf, -np.inf, np.nan, np.inf, -np.inf]),  # all non-finite
        np.array([5.0] * n_cols),  # constant non-zero
        np.array([0.0] * n_cols),  # all zeros
        np.array([0.0, np.nan, 0.0, np.nan, 0.0, np.nan, 0.0, np.nan]),  # zeros + NaN
        np.array([42.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]),  # single finite
        np.array([1.0, 2.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]),  # two finite
        np.array([100.0 + 1e-6 * k for k in range(n_cols)]),  # near-constant
        np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),  # strictly positive
        np.array([-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0]),  # strictly negative
        np.array([-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, np.nan]),  # bucket boundary values
    ]
    return np.vstack(rows)


def _assert_df_matches(
    actual: pl.DataFrame,
    expected_df: pl.DataFrame,
    expected_vals: np.ndarray,
    *,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> None:
    assert actual.columns == expected_df.columns
    assert actual[expected_df.columns[0]].equals(expected_df[expected_df.columns[0]])
    actual_vals = actual.select(expected_df.columns[1:]).to_numpy()
    np.testing.assert_allclose(actual_vals, expected_vals, rtol=rtol, atol=atol, equal_nan=True)


class TestFiniteValuesAndRebuild:
    def test_finite_values_defaults_to_c_order_and_cleans_inf(self) -> None:
        df = pl.DataFrame({
            "Date": [date(2024, 1, 1), date(2024, 1, 2)],
            "A": [1.0, float("inf")],
            "B": [None, float("-inf")],
            "C": [float("nan"), -3.5],
        })
        arr = finite_values(df, ["A", "B", "C"])
        assert arr.dtype == np.float64
        assert arr.flags.c_contiguous
        assert arr.flags.writeable
        expected = np.array([[1.0, np.nan, np.nan], [np.nan, np.nan, -3.5]])
        np.testing.assert_allclose(arr, expected, equal_nan=True)

    def test_rebuild_dataframe_empty_value_cols(self) -> None:
        df = _make_df(np.empty((3, 0), dtype=np.float64))
        rebuilt = _rebuild_dataframe(np.empty((3, 0), dtype=np.float64), df, "Date", [])
        assert rebuilt.columns == ["Date"]
        assert rebuilt["Date"].equals(df["Date"])


class TestCrossSectionalKernelParity:
    def test_zscore_parity(self) -> None:
        arr = _edge_case_panel()
        df = _make_df(arr)
        _assert_df_matches(zscore(df), df, _ref_zscore(arr))

    def test_zscore_near_constant_accuracy(self) -> None:
        # 1e-12 spread around 100.0 has condition number ~1e14 (~2% float64 sensitivity),
        # while naive one-pass variance fails completely with catastrophic cancellation.
        n_cols = 8
        arr = np.array([[100.0 + 1e-12 * k for k in range(n_cols)]], dtype=np.float64)
        df = _make_df(arr)
        for out_df, ref in [
            (zscore(df), _ref_zscore(arr)),
            (normalize(df, useStd=True), _ref_normalize(arr, use_std=True)),
            (winsorize(df, std=1.0), _ref_winsorize(arr, std=1.0)),
        ]:
            actual = out_df.select(df.columns[1:]).to_numpy()
            assert np.all(np.isfinite(actual))
            np.testing.assert_allclose(actual, ref, rtol=1e-2, atol=1e-2)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"scale_factor": 4.0},
            {"scale_factor": 0.0},
            {"longscale": 2.0, "shortscale": 1.0},
            {"longscale": 3.0, "shortscale": 0.0},
            {"longscale": 0.0, "shortscale": 2.5},
        ],
    )
    def test_scale_parity(self, kwargs: dict[str, float]) -> None:
        arr = _edge_case_panel()
        df = _make_df(arr)
        _assert_df_matches(scale(df, **kwargs), df, _ref_scale(arr, **kwargs))

    @pytest.mark.parametrize("use_std", [False, True])
    @pytest.mark.parametrize("limit", [0.0, 1.25])
    def test_normalize_parity(self, use_std: bool, limit: float) -> None:
        arr = _edge_case_panel()
        df = _make_df(arr)
        _assert_df_matches(
            normalize(df, useStd=use_std, limit=limit),
            df,
            _ref_normalize(arr, use_std=use_std, limit=limit),
        )

    @pytest.mark.parametrize("std", [4.0, 1.0, 0.0])
    def test_winsorize_parity(self, std: float) -> None:
        arr = _edge_case_panel()
        df = _make_df(arr)
        _assert_df_matches(winsorize(df, std=std), df, _ref_winsorize(arr, std=std))

    @pytest.mark.parametrize("constant", [0.0, 0.5, -1.0])
    def test_scale_down_parity(self, constant: float) -> None:
        arr = _edge_case_panel()
        df = _make_df(arr)
        _assert_df_matches(scale_down(df, constant=constant), df, _ref_scale_down(arr, constant=constant))

    def test_vector_neut_parity(self) -> None:
        x_arr = _edge_case_panel()
        rng = np.random.default_rng(67890)
        y_arr = rng.standard_normal(x_arr.shape)
        # Exercise zero-direction, partial NaN, and +-inf rows in y as well
        y_arr[1, 0] = np.nan
        y_arr[1, 2] = np.inf
        y_arr[4, :] = 0.0
        y_arr[5, :] = np.nan
        y_arr[7, 0] = 0.0

        df_x = _make_df(x_arr)
        df_y = _make_df(y_arr)
        _assert_df_matches(vector_neut(df_x, df_y), df_x, _ref_vector_neut(x_arr, y_arr))

    @pytest.mark.parametrize(
        "range_spec,start,end,step",
        [
            ("0,1,0.25", 0.0, 1.0, 0.25),
            ("-1,1,0.5", -1.0, 1.0, 0.5),
            ("0,10,2", 0.0, 10.0, 2.0),
        ],
    )
    def test_bucket_parity(self, range_spec: str, start: float, end: float, step: float) -> None:
        arr = _edge_case_panel()
        df = _make_df(arr)
        _assert_df_matches(bucket(df, range_spec), df, _ref_bucket(arr, start, end, step))

    @pytest.mark.parametrize("driver", ["gaussian", "uniform", "cauchy"])
    def test_quantile_edge_cases(self, driver: str) -> None:
        arr = _edge_case_panel()
        df = _make_df(arr)
        out = quantile(df, driver=driver, sigma=1.5)
        assert out.columns == df.columns
        assert out["Date"].equals(df["Date"])
        vals = out.select(df.columns[1:]).to_numpy()
        cleaned = _ref_clean(arr)
        assert np.array_equal(np.isnan(vals), np.isnan(cleaned))
        # Single-finite row produces 0.0 at its finite entry
        assert vals[7, 0] == 0.0

    def test_null_handling_matches_nan(self) -> None:
        df_null = pl.DataFrame({
            "Date": [date(2024, 1, 1), date(2024, 1, 2)],
            "A": [1.0, None],
            "B": [2.0, 5.0],
            "C": [None, 10.0],
            "D": [4.0, -3.0],
        })
        df_nan = df_null.with_columns(pl.col(["A", "B", "C", "D"]).fill_null(float("nan")))
        for fn in [
            zscore,
            scale,
            lambda d: scale(d, longscale=2.0, shortscale=1.0),
            lambda d: normalize(d, useStd=True, limit=1.0),
            quantile,
            winsorize,
            scale_down,
            lambda d: bucket(d, "0,10,2"),
        ]:
            a = fn(df_null).select(["A", "B", "C", "D"]).to_numpy()
            b = fn(df_nan).select(["A", "B", "C", "D"]).to_numpy()
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True)

        vn_null = vector_neut(df_null, df_null).select(["A", "B", "C", "D"]).to_numpy()
        vn_nan = vector_neut(df_nan, df_nan).select(["A", "B", "C", "D"]).to_numpy()
        np.testing.assert_allclose(vn_null, vn_nan, rtol=1e-12, atol=1e-12, equal_nan=True)

    def test_empty_value_columns_and_zero_rows(self) -> None:
        empty_cols = _make_df(np.empty((3, 0), dtype=np.float64))
        zero_rows = _make_df(np.empty((0, 3), dtype=np.float64))

        for fn in [
            zscore,
            scale,
            lambda d: scale(d, longscale=1.0, shortscale=1.0),
            normalize,
            quantile,
            winsorize,
            scale_down,
            lambda d: bucket(d, "0,1,0.25"),
        ]:
            out_empty = fn(empty_cols)
            assert out_empty.columns == ["Date"]
            assert out_empty["Date"].equals(empty_cols["Date"])

            out_zero = fn(zero_rows)
            assert out_zero.columns == zero_rows.columns
            assert out_zero.height == 0

        assert vector_neut(empty_cols, empty_cols).columns == ["Date"]
        vn_zero = vector_neut(zero_rows, zero_rows)
        assert vn_zero.columns == zero_rows.columns
        assert vn_zero.height == 0

    def test_validation_errors_preserved(self) -> None:
        empty_cols = _make_df(np.empty((2, 0), dtype=np.float64))
        with pytest.raises(ValueError, match="Unknown driver"):
            quantile(empty_cols, driver="laplace")

        with pytest.raises(ValueError, match="range_spec must be"):
            bucket(empty_cols, "0,1")

        with pytest.raises(ValueError, match="step must be positive"):
            bucket(empty_cols, "0,1,0")

        df_a = _make_df(np.array([[1.0, 2.0], [3.0, 4.0]]))
        df_bad_dates = df_a.with_columns(pl.Series("Date", [date(2024, 1, 1), date(2024, 1, 9)]))
        with pytest.raises(ValueError, match="matching dates"):
            vector_neut(df_a, df_bad_dates)

        df_bad_cols = df_a.rename({"S1": "OTHER"})
        with pytest.raises(ColumnMismatchError):
            vector_neut(df_a, df_bad_cols)
