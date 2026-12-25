"""Parity, cache lifecycle, direct-mapped factorization, and Fortran-layout regression tests."""

from __future__ import annotations

from datetime import date, timedelta
import gc

import numpy as np
import polars as pl
import pytest

from alphalab.dsl.operators import cross_sectional as cs_mod
from alphalab.dsl.operators import group as grp_mod
from alphalab.dsl.operators._numba_kernels import (
    _factorize_float64_bits_serial,
    bucket_rows,
    factorize_float64_bits,
    group_backfill_kernel,
    group_extreme_rows,
    group_mean_rows,
    group_neutralize_rows,
    group_rank_rows,
    group_scale_rows,
    group_zscore_rows,
    normalize_rows,
    quantile_transform_2d,
    rank_rows,
    scale_asymmetric_rows,
    scale_down_rows,
    scale_symmetric_rows,
    vector_neut_rows,
    winsorize_rows,
    zscore_rows,
)
from alphalab.dsl.operators.cross_sectional import (
    bucket,
    fortran_values,
    normalize,
    quantile,
    rank,
    scale,
    scale_down,
    vector_neut,
    winsorize,
    zscore,
)
from alphalab.dsl.operators.group import (
    _GROUP_CODE_CACHE,
    _GroupCodeCache,
    _aligned_codes,
    group_backfill,
    group_max,
    group_mean,
    group_min,
    group_neutralize,
    group_rank,
    group_scale,
    group_zscore,
)


def _make_df(matrix: np.ndarray, prefix: str = "S") -> pl.DataFrame:
    n_rows, n_cols = matrix.shape
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(n_rows)]
    cols = [f"{prefix}{j:03d}" for j in range(n_cols)]
    if n_cols == 0:
        return pl.DataFrame({"Date": pl.Series("Date", dates, dtype=pl.Date)})
    return pl.DataFrame(
        np.asfortranarray(matrix.astype(np.float64, copy=False)),
        schema=cols,
        orient="row",
    ).insert_column(0, pl.Series("Date", dates, dtype=pl.Date))


def _ref_rank(arr: np.ndarray) -> np.ndarray:
    clean = np.where(np.isfinite(arr), arr, np.nan)
    out = np.full_like(clean, np.nan, dtype=np.float64)
    for i in range(clean.shape[0]):
        row = clean[i]
        valid = np.flatnonzero(~np.isnan(row))
        n = len(valid)
        if n == 0:
            continue
        if n == 1:
            out[i, valid[0]] = 0.0
            continue
        vals = row[valid]
        order = np.argsort(vals, kind="mergesort")
        s = 0
        while s < n:
            e = s + 1
            while e < n and vals[order[e]] == vals[order[s]]:
                e += 1
            rk = (s + e - 1) / 2.0 / (n - 1)
            for k in range(s, e):
                out[i, valid[order[k]]] = rk
            s = e
    return out


def _ref_group_ops(
    values: np.ndarray, weights: np.ndarray, groups: np.ndarray
) -> dict[str, np.ndarray]:
    n_rows, n_cols = values.shape
    clean_v = np.where(np.isfinite(values), values, np.nan)
    clean_w = np.where(np.isfinite(weights), weights, np.nan)

    neut = np.full((n_rows, n_cols), np.nan)
    zsc = np.full((n_rows, n_cols), np.nan)
    scl = np.full((n_rows, n_cols), np.nan)
    gmin = np.full((n_rows, n_cols), np.nan)
    gmax = np.full((n_rows, n_cols), np.nan)
    grnk = np.full((n_rows, n_cols), np.nan)
    gmn = np.full((n_rows, n_cols), np.nan)

    for i in range(n_rows):
        uniq = sorted({int(g) for g in groups[i] if g >= 0})
        for g in uniq:
            idx = np.flatnonzero(groups[i] == g)
            v = clean_v[i, idx]
            w = clean_w[i, idx]
            valid = ~np.isnan(v)
            if valid.any():
                vv = v[valid]
                mean = vv.mean()
                std = vv.std(ddof=0)
                lo, hi = vv.min(), vv.max()
                neut[i, idx[valid]] = vv - mean
                if std > 0.0:
                    zsc[i, idx[valid]] = (vv - mean) / std
                if hi - lo > 0.0:
                    scl[i, idx[valid]] = (vv - lo) / (hi - lo)
                gmin[i, idx] = lo
                gmax[i, idx] = hi
                if len(vv) == 1:
                    grnk[i, idx[valid]] = 0.5
                else:
                    order = np.argsort(vv, kind="mergesort")
                    ranks = np.empty(len(vv), dtype=np.float64)
                    ranks[order] = np.arange(len(vv), dtype=np.float64) / (len(vv) - 1)
                    grnk[i, idx[valid]] = ranks
            wvalid = valid & ~np.isnan(w)
            if wvalid.any():
                ws = w[wvalid].sum()
                if ws > 0.0:
                    gmn[i, idx] = (v[wvalid] * w[wvalid]).sum() / ws

    return {
        "neutralize": neut,
        "zscore": zsc,
        "scale": scl,
        "min": gmin,
        "max": gmax,
        "rank": grnk,
        "mean": gmn,
    }


class TestFortranLayoutAndZeroTranspose:
    """Assert hot-path kernels return Fortran-contiguous outputs and bypass transpose_c_to_f_float64."""

    def test_all_kernels_return_fortran_contiguous_arrays(self) -> None:
        rng = np.random.default_rng(7)
        vals = np.asfortranarray(rng.standard_normal((70, 20)))
        vals[0, 0] = np.inf
        vals[0, 1] = -np.inf
        vals[0, 2] = np.nan
        y_vals = np.asfortranarray(rng.standard_normal((70, 20)))
        w_vals = np.asfortranarray(np.abs(rng.standard_normal((70, 20))) + 0.1)
        grps = np.asfortranarray(rng.integers(-1, 6, size=(70, 20)).astype(np.int32))

        kernel_outputs = [
            rank_rows(vals),
            zscore_rows(vals),
            scale_symmetric_rows(vals, 1.0),
            scale_asymmetric_rows(vals, 1.0, 1.0),
            normalize_rows(vals, False, 0.0),
            normalize_rows(vals, True, 2.0),
            quantile_transform_2d(vals, 0, 1.0),
            winsorize_rows(vals, 3.0),
            scale_down_rows(vals, 0.0),
            vector_neut_rows(vals, y_vals),
            bucket_rows(vals, -2.0, 2.0, 0.5),
            group_neutralize_rows(vals, grps),
            group_zscore_rows(vals, grps),
            group_scale_rows(vals, grps),
            group_extreme_rows(vals, grps, True),
            group_extreme_rows(vals, grps, False),
            group_rank_rows(vals, grps),
            group_mean_rows(vals, w_vals, grps),
            group_backfill_kernel(vals, grps, 5, 3.0),
        ]
        for out in kernel_outputs:
            assert out.dtype == np.float64
            assert out.shape == (70, 20)
            assert out.flags.f_contiguous, f"expected F-contiguous kernel output, got flags={out.flags}"

    def test_hot_path_operators_never_call_transpose_c_to_f(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _forbidden_transpose(*args, **kwargs):
            raise AssertionError("hot-path operator must not call transpose_c_to_f_float64")

        monkeypatch.setattr(cs_mod, "transpose_c_to_f_float64", _forbidden_transpose)
        monkeypatch.setattr(grp_mod, "transpose_c_to_f_float64", _forbidden_transpose)

        rng = np.random.default_rng(11)
        x = _make_df(rng.standard_normal((80, 16)))
        y = _make_df(rng.standard_normal((80, 16)))
        w = _make_df(np.abs(rng.standard_normal((80, 16))) + 0.1)
        g = _make_df(rng.integers(0, 5, size=(80, 16)).astype(np.float64))

        for fn in (
            lambda: rank(x),
            lambda: zscore(x),
            lambda: scale(x),
            lambda: scale(x, longscale=1.0, shortscale=1.0),
            lambda: normalize(x),
            lambda: normalize(x, useStd=True, limit=2.0),
            lambda: quantile(x),
            lambda: winsorize(x),
            lambda: scale_down(x),
            lambda: vector_neut(x, y),
            lambda: bucket(x, "-2,2,0.5"),
            lambda: group_neutralize(x, g),
            lambda: group_zscore(x, g),
            lambda: group_scale(x, g),
            lambda: group_min(x, g),
            lambda: group_max(x, g),
            lambda: group_rank(x, g),
            lambda: group_mean(x, w, g),
            lambda: group_backfill(x, g, 4),
        ):
            out = fn()
            assert out.shape == x.shape

    def test_fortran_values_returns_f_contiguous_float64_preserving_nonfinite(self) -> None:
        df = pl.DataFrame({
            "Date": [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)],
            "A": [1.0, float("inf"), None],
            "B": [float("-inf"), 2.0, float("nan")],
        })
        arr = fortran_values(df, ["A", "B"])
        assert arr.dtype == np.float64
        assert arr.flags.f_contiguous
        assert np.isposinf(arr[1, 0])
        assert np.isneginf(arr[0, 1])
        assert np.isnan(arr[2, 0]) and np.isnan(arr[2, 1])


class TestFortranNativeParity:
    """Verify Fortran-native kernels match NumPy reference within rtol=1e-10, atol=1e-12."""

    def test_rank_parity_small_and_large_tiled_paths(self) -> None:
        # Small path (< 100_000 elements) with ties, NaN, +-inf, single-valid, constant rows
        small = np.array(
            [
                [4.0, 3.0, 6.0, 10.0, 2.0],
                [1.0, 1.0, 2.0, np.inf, -np.inf],
                [np.nan, 7.0, np.nan, np.inf, np.nan],
                [5.0, 5.0, 5.0, 5.0, 5.0],
                [np.nan, np.inf, -np.inf, np.nan, np.nan],
            ],
            dtype=np.float64,
        )
        df_small = _make_df(small)
        got_small = rank(df_small).select(df_small.columns[1:]).to_numpy()
        np.testing.assert_allclose(got_small, _ref_rank(small), rtol=1e-10, atol=1e-12, equal_nan=True)

        # Large tiled path (>= 100_000 elements) exercising multi-worker 64-row blocks
        rng = np.random.default_rng(2025)
        large = rng.integers(-5, 6, size=(200, 600)).astype(np.float64)
        large[rng.random(large.shape) < 0.05] = np.nan
        large[rng.random(large.shape) < 0.01] = np.inf
        large[rng.random(large.shape) < 0.01] = -np.inf
        df_large = _make_df(large)
        got_large = rank(df_large).select(df_large.columns[1:]).to_numpy()
        np.testing.assert_allclose(got_large, _ref_rank(large), rtol=1e-10, atol=1e-12, equal_nan=True)

    @pytest.mark.parametrize("n_groups", [6, 600])
    def test_group_kernels_parity_low_and_high_cardinality(self, n_groups: int) -> None:
        """Cover both cap <= 512 (2D L1 accumulator) and cap > 512 (staged fallback) with +-inf/NaN."""
        rng = np.random.default_rng(100 + n_groups)
        n_rows, n_cols = 70, 40
        vals = np.asfortranarray(rng.standard_normal((n_rows, n_cols)))
        vals[rng.random((n_rows, n_cols)) < 0.08] = np.nan
        vals[0, :4] = [np.inf, -np.inf, np.nan, 3.0]
        vals[1, :] = 5.0  # constant row
        weights = np.asfortranarray(np.abs(rng.standard_normal((n_rows, n_cols))) + 0.1)
        weights[0, 0] = np.inf
        weights[2, 1] = -np.inf
        weights[3, 2] = np.nan

        if n_groups > 512:
            # Sparse high-cardinality IDs up to n_groups - 1 (including single-member groups)
            grps = np.asfortranarray(
                rng.integers(0, n_groups, size=(n_rows, n_cols)).astype(np.int32)
            )
            grps[0, 0] = n_groups - 1  # guarantee cap > 512 in chunk 0
            grps[-1, 0] = n_groups - 1  # guarantee cap > 512 in chunk 1
        else:
            grps = np.asfortranarray(
                rng.integers(-1, n_groups, size=(n_rows, n_cols)).astype(np.int32)
            )
            grps[4, :] = -1  # all-missing group row

        ref = _ref_group_ops(vals, weights, grps)
        np.testing.assert_allclose(
            group_neutralize_rows(vals, grps), ref["neutralize"], rtol=1e-10, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            group_zscore_rows(vals, grps), ref["zscore"], rtol=1e-10, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            group_scale_rows(vals, grps), ref["scale"], rtol=1e-10, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            group_extreme_rows(vals, grps, True), ref["min"], rtol=1e-10, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            group_extreme_rows(vals, grps, False), ref["max"], rtol=1e-10, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            group_rank_rows(vals, grps), ref["rank"], rtol=1e-10, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            group_mean_rows(vals, weights, grps), ref["mean"], rtol=1e-10, atol=1e-12, equal_nan=True
        )

    def test_empty_shapes_all_group_kernels(self) -> None:
        for shape in ((0, 0), (0, 4), (4, 0)):
            vals = np.empty(shape, dtype=np.float64, order="F")
            weights = np.empty(shape, dtype=np.float64, order="F")
            grps = np.empty(shape, dtype=np.int32, order="F")
            for out in (
                group_neutralize_rows(vals, grps),
                group_zscore_rows(vals, grps),
                group_scale_rows(vals, grps),
                group_extreme_rows(vals, grps, True),
                group_extreme_rows(vals, grps, False),
                group_rank_rows(vals, grps),
                group_mean_rows(vals, weights, grps),
                group_backfill_kernel(vals, grps, 3, 4.0),
            ):
                assert out.shape == shape
                assert out.flags.f_contiguous


class TestDirectMappedFactorize:
    """Verify the direct-mapped [0, 4095] integer fast path matches serial bit-for-bit."""

    @pytest.mark.parametrize("n", [100, 70_000])
    def test_small_nonnegative_ints_and_signed_zeros_and_nonfinite(self, n: int) -> None:
        rng = np.random.default_rng(42 + n)
        arr = rng.integers(0, 4096, size=n).astype(np.float64)
        arr[0] = -0.0
        arr[n // 2] = 0.0
        arr[1] = 4095.0
        arr[2] = np.nan
        arr[3] = np.inf
        arr[4] = -np.inf
        bits = np.ascontiguousarray(arr, dtype=np.float64).view(np.uint64)

        actual = factorize_float64_bits(bits)
        expected = _factorize_float64_bits_serial(bits)
        np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parametrize("trigger_val", [4096.0, -1.0, 1.5, 45102010.0])
    def test_bailout_to_hash_table_preserves_exact_codes(self, trigger_val: float) -> None:
        n = 70_000
        rng = np.random.default_rng(99)
        arr = rng.integers(0, 50, size=n).astype(np.float64)
        arr[-1] = trigger_val  # triggers bailout in the last chunk
        bits = np.ascontiguousarray(arr, dtype=np.float64).view(np.uint64)

        actual = factorize_float64_bits(bits)
        expected = _factorize_float64_bits_serial(bits)
        np.testing.assert_array_equal(actual, expected)


class TestGroupCodeCache:
    """Verify cache reuse, weak-ref GC eviction, byte-cap LRU eviction, and alignment safety."""

    def test_repeated_calls_reuse_cached_fortran_codes(self) -> None:
        _GROUP_CODE_CACHE.clear()
        rng = np.random.default_rng(1)
        x = _make_df(rng.standard_normal((20, 10)))
        g = _make_df(rng.integers(0, 4, size=(20, 10)).astype(np.float64))
        cols = x.columns[1:]

        c1 = _aligned_codes(g, cols, expected_height=x.height)
        assert c1.flags.f_contiguous
        assert not c1.flags.writeable
        assert _GROUP_CODE_CACHE.misses == 1
        assert _GROUP_CODE_CACHE.hits == 0

        c2 = _aligned_codes(g, cols, expected_height=x.height)
        assert c2 is c1
        assert _GROUP_CODE_CACHE.hits == 1

        # Repeated operator calls reuse the cached codes without re-encoding
        out1 = group_neutralize(x, g)
        out2 = group_rank(x, g)
        assert out1.shape == x.shape
        assert out2.shape == x.shape
        assert _GROUP_CODE_CACHE.hits == 3
        assert _GROUP_CODE_CACHE.misses == 1

    def test_weakref_gc_evicts_entries_automatically(self) -> None:
        cache = _GroupCodeCache(max_bytes=1024 * 1024)
        g = _make_df(np.ones((50, 20), dtype=np.float64))
        codes = np.zeros((50, 20), dtype=np.int32, order="F")
        cache.put(g, g.columns[1:], codes)
        assert len(cache) == 1
        assert cache.total_bytes == codes.nbytes

        del g
        gc.collect()
        assert len(cache) == 0
        assert cache.total_bytes == 0

    def test_byte_cap_evicts_lru_entries(self) -> None:
        # Each 10x10 int32 array is 400 bytes; cap at 900 bytes allows at most 2 entries.
        cache = _GroupCodeCache(max_bytes=900)
        g1 = _make_df(np.ones((10, 10), dtype=np.float64))
        g2 = _make_df(np.ones((10, 10), dtype=np.float64))
        g3 = _make_df(np.ones((10, 10), dtype=np.float64))
        cols = g1.columns[1:]

        cache.put(g1, cols, np.zeros((10, 10), dtype=np.int32, order="F"))
        cache.put(g2, cols, np.ones((10, 10), dtype=np.int32, order="F"))
        assert len(cache) == 2
        assert cache.total_bytes == 800

        # Touch g1 so g2 becomes LRU
        assert cache.get(g1, cols) is not None

        # Inserting g3 should evict g2 (LRU), keeping g1 and g3
        cache.put(g3, cols, np.full((10, 10), 2, dtype=np.int32, order="F"))
        assert len(cache) == 2
        assert cache.total_bytes == 800
        assert cache.get(g2, cols) is None
        assert cache.get(g1, cols) is not None
        assert cache.get(g3, cols) is not None

    def test_no_stale_hits_when_column_alignment_differs(self) -> None:
        _GROUP_CODE_CACHE.clear()
        g = pl.DataFrame({
            "Date": [date(2024, 1, 1), date(2024, 1, 2)],
            "A": [1.0, 1.0],
            "B": [2.0, 3.0],
        })
        c_ab = _aligned_codes(g, ["A", "B"], expected_height=2)
        c_ba = _aligned_codes(g, ["B", "A"], expected_height=2)
        c_ac = _aligned_codes(g, ["A", "C"], expected_height=2)

        assert c_ab is not c_ba
        assert c_ab is not c_ac
        # In ["A", "B"], column 0 (A) is constant across rows and column 1 (B) varies.
        assert c_ab[0, 0] == c_ab[1, 0]
        assert c_ab[0, 1] != c_ab[1, 1]
        # In ["B", "A"], column 0 (B) varies and column 1 (A) is constant across rows.
        assert c_ba[0, 0] != c_ba[1, 0]
        assert c_ba[0, 1] == c_ba[1, 1]
        # Missing column "C" must map to -1
        assert (c_ac[:, 1] == -1).all()
