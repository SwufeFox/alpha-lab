"""Unit tests for the single-pass Numba-fused ts_zscore kernel."""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from alphalab.dsl.operators import time_series as ts


def _make_df(cols: dict[str, list | np.ndarray], *, dtype: pl.DataType | None = None) -> pl.DataFrame:
    n = len(next(iter(cols.values()))) if cols else 0
    dates = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(n)]
    data: dict[str, pl.Series] = {"date": pl.Series("date", dates)}
    for name, vals in cols.items():
        data[name] = pl.Series(name, vals, dtype=dtype) if dtype is not None else pl.Series(name, vals)
    return pl.DataFrame(data)


def _ref_ts_zscore(x: pl.DataFrame, d: int) -> pl.DataFrame:
    date_col = x.columns[0]
    vals = pl.exclude(date_col)
    return x.select(
        pl.first(),
        (vals - vals.rolling_mean(window_size=d, min_samples=1))
        / vals.rolling_std(window_size=d, min_samples=2),
    )


def _assert_frames_equivalent(
    actual: pl.DataFrame,
    expected: pl.DataFrame,
    *,
    rtol: float = 1e-11,
    atol: float = 1e-12,
) -> None:
    assert actual.columns == expected.columns
    assert actual.dtypes == expected.dtypes
    assert actual.height == expected.height
    assert actual[actual.columns[0]].to_list() == expected[expected.columns[0]].to_list()

    for col in actual.columns[1:]:
        sa = actual[col]
        se = expected[col]
        assert sa.null_count() == se.null_count(), f"col={col}: null_count {sa.null_count()} != {se.null_count()}"
        assert sa.is_null().to_list() == se.is_null().to_list(), f"col={col}: null mask mismatch"

        if sa.dtype.is_float():
            va = sa.fill_null(0.0).to_numpy()
            ve = se.fill_null(0.0).to_numpy()
            not_null = ~sa.is_null().to_numpy()
            va_nn = va[not_null]
            ve_nn = ve[not_null]
            assert np.array_equal(np.isnan(va_nn), np.isnan(ve_nn)), f"col={col}: NaN mask mismatch"
            assert np.array_equal(np.isposinf(va_nn), np.isposinf(ve_nn)), f"col={col}: +inf mask mismatch"
            assert np.array_equal(np.isneginf(va_nn), np.isneginf(ve_nn)), f"col={col}: -inf mask mismatch"
            finite = np.isfinite(va_nn)
            np.testing.assert_allclose(va_nn[finite], ve_nn[finite], rtol=rtol, atol=atol)
        else:
            assert sa.to_list() == se.to_list()


@pytest.mark.parametrize("d", [2, 3, 5, 20, 100])
def test_ts_zscore_random_equivalence(d: int) -> None:
    rng = np.random.default_rng(123 + d)
    df = _make_df({f"s{i}": rng.standard_normal(80) for i in range(8)})
    _assert_frames_equivalent(ts.ts_zscore(df, d), _ref_ts_zscore(df, d))


def test_ts_zscore_nulls_nans_and_infs() -> None:
    df = _make_df(
        {
            "const": [5.0] * 12,
            "sparse_null": [None, 1.0, None, 2.0, 4.0, None, None, None, 10.0, 12.0, 14.0, None],
            "nan_mix": [1.0, float("nan"), 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            "inf_recover": [1.0, 2.0, float("inf"), 4.0, 5.0, 6.0, 7.0, 8.0, float("-inf"), 10.0, 11.0, 12.0],
            "all_null": [None] * 12,
        },
        dtype=pl.Float64,
    )
    for d in (2, 3, 5):
        _assert_frames_equivalent(ts.ts_zscore(df, d), _ref_ts_zscore(df, d))


@pytest.mark.parametrize(
    ("vals", "d"),
    [
        ([1e-170, 2e-170], 2),
        ([2e-170, 1e-170], 2),
        ([1e-170, 1e-170], 2),
        ([1e-170, 2e-170, 1.5e-170], 3),
        ([1e-300, 2e-300, 3e-300], 2),
        ([1e-170, 1e-170, 2e-170], 2),
        ([1e-170, None, 2e-170], 3),
    ],
)
def test_ts_zscore_underflow_semantics_match_polars(vals: list[float | None], d: int) -> None:
    """When dx*dx underflows to 0.0 on non-constant tiny inputs, division yields ±inf like Polars."""
    df = _make_df({"a": vals}, dtype=pl.Float64)
    _assert_frames_equivalent(ts.ts_zscore(df, d), _ref_ts_zscore(df, d))


def test_ts_zscore_numerical_stability() -> None:
    t = np.arange(120, dtype=np.float64)
    large_level = 50_000.0 + np.sin(t)
    spike = np.sin(t)
    spike[10] = 1e12
    overflow_sq = np.array([1e200, 2e200, 3e200, 1.0, 2.0, 3.0, 4.0, 5.0] + list(np.sin(t[:112])))
    df = _make_df({"large": large_level, "spike": spike, "overflow_sq": overflow_sq})
    actual = ts.ts_zscore(df, 10)

    for col, arr in [("large", large_level), ("spike", spike), ("overflow_sq", overflow_sq)]:
        out = actual[col].to_numpy()
        assert actual[col].is_null()[0]
        for i in range(1, len(arr)):
            win = arr[max(0, i - 9) : i + 1]
            mean = float(np.mean(win))
            scale = float(np.max(np.abs(win - mean)))
            if scale == 0.0:
                assert np.isnan(out[i])
            else:
                scaled = (win - mean) / scale
                std = scale * float(np.sqrt(np.sum(scaled * scaled) / (len(win) - 1)))
                expected = (arr[i] - mean) / std
                np.testing.assert_allclose(out[i], expected, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("n_rows", [1, 2, 5, 7, 8, 9, 15, 16, 17])
@pytest.mark.parametrize("with_nulls", [False, True])
def test_ts_zscore_canonical_arrow_validity_bitmap(n_rows: int, with_nulls: bool) -> None:
    """Trailing padding bits past n_rows in Arrow validity bitmaps must be 0."""
    vals: list[float | None] = [float(i + 1) for i in range(n_rows)]
    if with_nulls and n_rows >= 2:
        vals[n_rows // 2] = None
    df = _make_df({"a": vals, "b": vals}, dtype=pl.Float64)
    res = ts.ts_zscore(df, 3)

    tail_bits = n_rows & 7
    if tail_bits != 0:
        invalid_padding_mask = (0xFF << tail_bits) & 0xFF
        tbl = res.drop("date").to_arrow()
        for j in range(tbl.num_columns):
            chunk = tbl.column(j).chunk(0)
            vbuf = chunk.buffers()[0]
            assert vbuf is not None
            raw = np.frombuffer(vbuf, dtype=np.uint8)
            last_byte = int(raw[(n_rows - 1) >> 3])
            assert (last_byte & invalid_padding_mask) == 0, (
                f"n_rows={n_rows}, with_nulls={with_nulls}, col={j}: "
                f"non-zero trailing padding bits in 0x{last_byte:02x}"
            )


def test_ts_zscore_edge_cases_and_fallbacks() -> None:
    # Empty rows
    empty = _make_df({"a": [], "b": []}, dtype=pl.Float64)
    _assert_frames_equivalent(ts.ts_zscore(empty, 5), _ref_ts_zscore(empty, 5))

    # Date-only frame
    date_only = pl.DataFrame({"date": [dt.date(2024, 1, 1), dt.date(2024, 1, 2)]})
    assert ts.ts_zscore(date_only, 5).equals(date_only)

    # Single-row frame
    single = _make_df({"a": [42.0]}, dtype=pl.Float64)
    _assert_frames_equivalent(ts.ts_zscore(single, 5), _ref_ts_zscore(single, 5))

    # Integer columns (promoted to Float64 matching Polars)
    int_df = _make_df({"a": [1, 2, 3, 4, 5], "b": [10, None, 30, 40, 50]}, dtype=pl.Int64)
    _assert_frames_equivalent(ts.ts_zscore(int_df, 3), _ref_ts_zscore(int_df, 3))

    # Float32 fallback preserves Float32 dtype
    f32_df = _make_df({"a": [1.0, 2.0, 4.0, 8.0]}, dtype=pl.Float32)
    f32_res = ts.ts_zscore(f32_df, 3)
    assert f32_res.dtypes[1] == pl.Float32
    _assert_frames_equivalent(f32_res, _ref_ts_zscore(f32_df, 3), rtol=1e-5, atol=1e-6)

    # d=1 falls back cleanly to Polars (which raises InvalidOperationError)
    small = _make_df({"a": [1.0, 2.0, 3.0]}, dtype=pl.Float64)
    with pytest.raises(pl.exceptions.InvalidOperationError):
        ts.ts_zscore(small, 1)


def test_ts_zscore_preserves_input_immutability() -> None:
    df = _make_df({"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [5.0, 4.0, 3.0, 2.0, 1.0]}, dtype=pl.Float64)
    snapshot = df.clone()
    _ = ts.ts_zscore(df, 3)
    assert df.equals(snapshot)


def test_ts_zscore_avoids_polars_select_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    df = _make_df({"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [2.0, 4.0, 6.0, 8.0, 10.0]}, dtype=pl.Float64)
    select_calls = 0
    orig_select = pl.DataFrame.select

    def spy_select(self: pl.DataFrame, *args, **kwargs):
        nonlocal select_calls
        select_calls += 1
        return orig_select(self, *args, **kwargs)

    monkeypatch.setattr(pl.DataFrame, "select", spy_select)
    _ = ts.ts_zscore(df, 3)
    assert select_calls == 0
