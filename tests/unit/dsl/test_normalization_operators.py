"""Comprehensive unit tests for normalization bug fixes and new normalization operators.

Covers:
1. quantile() tie-averaging bug fix across all drivers (gaussian, uniform, cauchy)
2. rank_gauss(x, method="blom"|"vdw"|"van_der_waerden")
3. robust_zscore(x, limit=3.0) including exact 3-tier MAD -> IQR -> std -> 0.0 fallback
4. ts_zscore(x, d) +-inf safety without breaking Polars ddof=1 contract
5. ts_robust_zscore(x, d, limit=3.0) and ts_winsorize(x, d, std=3.0)
6. cs_winsorize_pct(x, low=0.05, high=0.95) and inv_vol_scale(x, vol, floor=0.01)
7. group_rank_gauss(x, group) and group_robust_zscore(x, group, limit=3.0)
8. Full DSL expression evaluation via compute(), alpha_eval(), and alpha_query()
"""

from __future__ import annotations

import math
import textwrap
from datetime import date, timedelta
from statistics import NormalDist

import numpy as np
import polars as pl
import pytest
from scipy.stats import rankdata

from alphalab.dsl import compute, operators as ops
from alphalab.dsl.parser import alpha_eval, alpha_query
from alphalab.sim.expr import SIGNATURES, TIME_PARAMS


def _make_df(values: np.ndarray, cols: list[str] | None = None) -> pl.DataFrame:
    n_rows, n_cols = values.shape
    names = cols if cols is not None else [f"S{j}" for j in range(n_cols)]
    dates = [date(2025, 1, 1) + timedelta(days=i) for i in range(n_rows)]
    return pl.DataFrame({"date": dates, **{c: values[:, j] for j, c in enumerate(names)}})


def _vals(df: pl.DataFrame) -> np.ndarray:
    return df.select(pl.exclude(df.columns[0])).cast(pl.Float64).fill_null(np.nan).to_numpy()


# =============================================================================
# 1. quantile() TIE-AVERAGING BUG FIX
# =============================================================================


class TestQuantileTieAveraging:
    """Verify quantile() uses exact tie-averaged ranks and is permutation-invariant."""

    @pytest.mark.parametrize("driver", ["gaussian", "uniform", "cauchy"])
    def test_tied_zeros_receive_identical_scores(self, driver: str) -> None:
        df = pl.DataFrame({"date": [1], "A": [0.0], "B": [0.0], "C": [0.0], "D": [1.0]})
        out = ops.quantile(df, driver=driver, sigma=1.0)
        row = _vals(out)[0]

        # All three tied zeros must receive the exact same score
        assert row[0] == row[1] == row[2], f"{driver}: tied zeros diverged: {row}"
        assert row[3] > row[0], f"{driver}: larger value must score higher: {row}"

        # Exact expected values: avg_rank([0,0,0,1]) = [1, 1, 1, 3], r = [1/3, 1/3, 1/3, 1]
        # shifted = 1/4 + r * (1 - 2/4) = [5/12, 5/12, 5/12, 3/4]
        expected_p = np.array([5.0 / 12.0, 5.0 / 12.0, 5.0 / 12.0, 0.75])
        if driver == "gaussian":
            expected = np.array([NormalDist().inv_cdf(p) for p in expected_p])
            np.testing.assert_allclose(row, expected, rtol=2e-8, atol=2e-9)
        elif driver == "uniform":
            expected = (expected_p - 0.5) * 2.0
            np.testing.assert_allclose(row, expected, rtol=1e-12, atol=1e-12)
        else:
            expected = np.tan(np.pi * (expected_p - 0.5))
            np.testing.assert_allclose(row, expected, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("driver", ["gaussian", "uniform", "cauchy"])
    def test_quantile_permutation_invariant_with_ties_and_nonfinite(self, driver: str) -> None:
        df = pl.DataFrame({
            "date": [1, 2, 3],
            "A": [0.0, 5.0, float("inf")],
            "B": [0.0, 5.0, 2.0],
            "C": [0.0, 5.0, 2.0],
            "D": [1.0, 5.0, float("nan")],
            "E": [1.0, 5.0, -float("inf")],
        })
        base = ops.quantile(df, driver=driver, sigma=1.5)
        for perm in (["E", "D", "C", "B", "A"], ["C", "A", "E", "B", "D"]):
            permuted = ops.quantile(df.select("date", *perm), driver=driver, sigma=1.5).select(df.columns)
            np.testing.assert_allclose(_vals(permuted), _vals(base), rtol=1e-12, atol=1e-12, equal_nan=True)

        # Row 1 (all ties) -> shifted=0.5 -> 0.0 for every driver
        np.testing.assert_allclose(_vals(base)[1], np.zeros(5), atol=1e-12)
        # Row 2 (2 finite tied values B=C=2.0, others inf/nan) -> B=C=0.0, others NaN
        r2 = _vals(base)[2]
        assert np.isnan(r2[0]) and np.isnan(r2[3]) and np.isnan(r2[4])
        assert r2[1] == pytest.approx(0.0, abs=1e-12)
        assert r2[2] == pytest.approx(0.0, abs=1e-12)


# =============================================================================
# 2. rank_gauss(x, method="blom" | "vdw" | "van_der_waerden")
# =============================================================================


class TestRankGauss:
    """Tests for cross-sectional tie-averaged Gaussian normal scores."""

    @pytest.mark.parametrize("method", ["blom", "vdw", "van_der_waerden"])
    def test_matches_scipy_exact_with_ties_and_missing(self, method: str) -> None:
        raw = np.array([
            [0.0, 0.0, 0.0, 1.0, np.nan],
            [10.0, 20.0, 30.0, 40.0, 50.0],
            [5.0, 5.0, 5.0, 5.0, 5.0],
            [np.inf, 42.0, -np.inf, np.nan, np.nan],
            [np.nan, np.nan, np.nan, np.nan, np.nan],
        ])
        df = _make_df(raw)
        out = _vals(ops.rank_gauss(df, method=method))

        nd = NormalDist()
        for i, row in enumerate(raw):
            finite_mask = np.isfinite(row)
            n = int(finite_mask.sum())
            assert np.array_equal(np.isnan(out[i]), ~finite_mask)
            if n == 0:
                continue
            if n == 1:
                assert out[i, finite_mask][0] == 0.0
                continue
            r = rankdata(row[finite_mask], method="average")
            p = (r - 0.375) / (n + 0.25) if method == "blom" else r / (n + 1.0)
            expected = np.array([nd.inv_cdf(float(pi)) for pi in p])
            np.testing.assert_allclose(out[i, finite_mask], expected, rtol=2e-8, atol=2e-9)

        # Row 0: tied zeros all identical
        assert out[0, 0] == out[0, 1] == out[0, 2]
        # Row 2: all constant -> 0.0
        np.testing.assert_allclose(out[2], np.zeros(5), atol=1e-12)
        # Row 3: single valid entry -> 0.0
        assert out[3, 1] == 0.0

    def test_blom_antisymmetry_and_zero_mean(self) -> None:
        rng = np.random.default_rng(108)
        raw = rng.standard_normal((15, 25))
        df = _make_df(raw)
        pos = _vals(ops.rank_gauss(df, method="blom"))
        neg = _vals(ops.rank_gauss(_make_df(-raw), method="blom"))

        # Blom scores are strictly antisymmetric: rank_gauss(-x) == -rank_gauss(x)
        np.testing.assert_allclose(neg, -pos, rtol=1e-12, atol=1e-12)
        # Every complete row sums to 0 by symmetry
        np.testing.assert_allclose(pos.mean(axis=1), 0.0, atol=1e-12)

    def test_rank_gauss_validation_and_empty(self) -> None:
        df = pl.DataFrame({"date": [1], "A": [1.0], "B": [2.0]})
        with pytest.raises(ValueError, match="Unknown method"):
            ops.rank_gauss(df, method="invalid")

        empty_cols = pl.DataFrame({"date": [1, 2]})
        assert ops.rank_gauss(empty_cols).equals(empty_cols)


# =============================================================================
# 3. robust_zscore(x, limit=3.0) WITH 3-TIER FALLBACK
# =============================================================================


class TestRobustZscore:
    """Tests for cross-sectional MAD robust z-score and 3-tier dispersion fallback."""

    def test_three_tier_fallback_exact(self) -> None:
        # Row 0: Normal MAD > 0 -> scale = 1.4826 * MAD
        #   [1, 2, 3, 4, 100]: med=3, |x-med|=[2,1,0,1,97] -> MAD=1.0 -> scale=1.4826
        #   z = [-2/1.4826, -1/1.4826, 0, 1/1.4826, clip(97/1.4826, 3.0)=3.0]
        # Row 1: MAD == 0, IQR > 0 -> scale = IQR / 1.3489795
        #   [0, 0, 0, 1, nan]: med=0, abs_dev=[0,0,0,1] -> MAD=0; Q25=0, Q75=0.25 -> scale=0.25/1.3489795
        #   z_last = 1.0 / (0.25/1.3489795) = 5.395918 -> clipped to 3.0 (unclipped = 5.395918)
        # Row 2: MAD == 0, IQR == 0, std > 0 -> scale = std (ddof=0)
        #   [0, 0, 0, 0, 1]: med=0, MAD=0, Q25=Q75=0 -> IQR=0; std=0.4
        #   z = [0, 0, 0, 0, 1/0.4 = 2.5]
        # Row 3: MAD == 0, IQR == 0, std == 0 (all constant) -> 0.0
        #   [7, 7, 7, 7, 7] -> [0, 0, 0, 0, 0]
        # Row 4: Single valid element with inf/nan -> 0.0 for valid, NaN for missing
        raw = np.array([
            [1.0, 2.0, 3.0, 4.0, 100.0],
            [0.0, 0.0, 0.0, 1.0, np.nan],
            [0.0, 0.0, 0.0, 0.0, 1.0],
            [7.0, 7.0, 7.0, 7.0, 7.0],
            [np.inf, 9.0, -np.inf, np.nan, np.nan],
        ])
        df = _make_df(raw)

        clipped = _vals(ops.robust_zscore(df, limit=3.0))
        unclipped = _vals(ops.robust_zscore(df, limit=0.0))

        # Row 0: Tier 1 (MAD)
        exp0_unclipped = np.array([-2.0, -1.0, 0.0, 1.0, 97.0]) / 1.4826
        np.testing.assert_allclose(unclipped[0], exp0_unclipped, rtol=1e-12)
        np.testing.assert_allclose(clipped[0], np.clip(exp0_unclipped, -3.0, 3.0), rtol=1e-12)
        assert clipped[0, 4] == 3.0

        # Row 1: Tier 2 (IQR / 1.3489795)
        iqr_scale = 0.25 / 1.3489795
        exp1_unclipped = np.array([0.0, 0.0, 0.0, 1.0 / iqr_scale, np.nan])
        np.testing.assert_allclose(unclipped[1], exp1_unclipped, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(clipped[1], np.array([0.0, 0.0, 0.0, 3.0, np.nan]), rtol=1e-12, equal_nan=True)

        # Row 2: Tier 3 (std)
        exp2 = np.array([0.0, 0.0, 0.0, 0.0, 2.5])
        np.testing.assert_allclose(clipped[2], exp2, rtol=1e-12)
        np.testing.assert_allclose(unclipped[2], exp2, rtol=1e-12)

        # Row 3: Tier 4 (all constant -> 0.0)
        np.testing.assert_allclose(clipped[3], np.zeros(5), atol=1e-12)

        # Row 4: Single valid -> 0.0, inf/nan -> NaN
        assert clipped[4, 1] == 0.0
        assert np.all(np.isnan(clipped[4, [0, 2, 3, 4]]))

    def test_large_level_precision_and_validation(self) -> None:
        base = 1e14
        df = pl.DataFrame({
            "date": [1],
            "A": [base],
            "B": [base],
            "C": [base],
            "D": [base],
            "E": [base + 1.0],
        })
        out = _vals(ops.robust_zscore(df, limit=5.0))[0]
        # Tier 3 fallback: std([0,0,0,0,1]) = 0.4 -> E = 2.5
        np.testing.assert_allclose(out, [0.0, 0.0, 0.0, 0.0, 2.5], rtol=1e-10, atol=1e-10)

        with pytest.raises(ValueError, match="limit must be non-negative"):
            ops.robust_zscore(df, limit=-1.0)


# =============================================================================
# 4. ts_zscore INF-SAFETY + ts_robust_zscore + ts_winsorize
# =============================================================================


class TestTimeSeriesNormalization:
    """Tests for ts_zscore inf-safety, ts_robust_zscore, and ts_winsorize."""

    def test_ts_zscore_ddof1_and_recovery_after_inf(self) -> None:
        df = pl.DataFrame({
            "date": list(range(8)),
            "inf_col": [1.0, 2.0, float("inf"), 4.0, 5.0, 6.0, 7.0, 8.0],
            "clean_col": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        })
        out = ops.ts_zscore(df, 3)

        # Clean window after inf exits recovers cleanly (matching fused Numba PR #85 semantics)
        assert out["inf_col"][5] == pytest.approx(1.0, rel=1e-12)
        assert out["inf_col"][6] == pytest.approx(1.0, rel=1e-12)
        # Clean column preserves Polars ddof=1 contract: [1, 2, 3] -> (3 - 2) / 1.0 = 1.0
        assert out["clean_col"][2] == pytest.approx(1.0, rel=1e-12)
        assert out["clean_col"][1] == pytest.approx(1.0 / math.sqrt(2.0), rel=1e-12)

    def test_ts_robust_zscore_fallbacks_clipping_and_inf_safety(self) -> None:
        df = pl.DataFrame({
            "date": list(range(8)),
            # MAD > 0, then outlier spike clipped at +3.0
            "mad_col": [1.0, 2.0, 3.0, 4.0, 100.0, 3.0, 2.0, 1.0],
            # Constant series -> 0.0 once window has >= 2 observations
            "const_col": [5.0] * 8,
            # MAD==0, IQR==0, std>0 at t=4: window [0,0,0,0,1] -> 2.5
            "std_fallback": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            # Inf at t=2 should not poison t=3..7
            "inf_col": [1.0, 2.0, float("inf"), 4.0, 5.0, 6.0, 7.0, 8.0],
        })
        out = ops.ts_robust_zscore(df, 5, limit=3.0)
        vals = _vals(out)

        # t=0 has only 1 finite observation -> NaN
        assert np.all(np.isnan(vals[0]))

        # mad_col at t=4: window [1,2,3,4,100], med=3, MAD=1 -> z=97/1.4826 -> clipped to 3.0
        assert vals[4, 0] == pytest.approx(3.0, rel=1e-12)
        # const_col at t >= 1 -> 0.0
        np.testing.assert_allclose(vals[1:, 1], 0.0, atol=1e-12)
        # std_fallback at t=4: window [0,0,0,0,1], MAD=0, IQR=0, std=0.4 -> 1/0.4 = 2.5
        assert vals[4, 2] == pytest.approx(2.5, rel=1e-12)
        # inf_col at t=2 is NaN; t=3..7 are all finite!
        assert np.isnan(vals[2, 3])
        assert np.all(np.isfinite(vals[3:, 3]))
        # Check t=3 on inf_col: finite window [1, 2, 4], med=2, abs_dev=[1,0,2] -> MAD=1 -> (4-2)/1.4826
        assert vals[3, 3] == pytest.approx(2.0 / 1.4826, rel=1e-12)

    def test_ts_winsorize_clipping_inf_safety_and_validation(self) -> None:
        df = pl.DataFrame({
            "date": list(range(7)),
            "spike": [1.0, 2.0, 3.0, 4.0, 100.0, 3.0, 2.0],
            "inf_col": [1.0, 2.0, float("inf"), 4.0, 5.0, 6.0, 7.0],
        })
        out = ops.ts_winsorize(df, 5, std=1.0)
        vals = _vals(out)

        # t=0: single value unchanged
        assert vals[0, 0] == pytest.approx(1.0)
        # t=4: window [1, 2, 3, 4, 100], mean=22.0, ddof=0 std=39.012818...
        win4 = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
        expected_upper = float(win4.mean() + 1.0 * win4.std(ddof=0))
        assert vals[4, 0] == pytest.approx(expected_upper, rel=1e-12)
        assert vals[4, 0] < 100.0

        # inf_col: t=2 is NaN; t=3..6 are finite and unpoisoned
        assert np.isnan(vals[2, 1])
        assert np.all(np.isfinite(vals[3:, 1]))

        with pytest.raises(ValueError, match="std must be non-negative"):
            ops.ts_winsorize(df, 5, std=-0.5)
        with pytest.raises(ValueError, match="limit must be non-negative"):
            ops.ts_robust_zscore(df, 5, limit=-1.0)


# =============================================================================
# 5. cs_winsorize_pct & inv_vol_scale
# =============================================================================


class TestCsWinsorizePctAndInvVolScale:
    """Tests for cross-sectional percentile winsorization and inverse-vol scaling."""

    def test_cs_winsorize_pct_beats_samuelson_masking(self) -> None:
        # N=21 with 1 massive outlier: std-based winsorize(std=4) fails to clip at all
        # because max |z| <= sqrt(20) ~ 4.47 (actually z=4.36 at 1e9, or at N=10 max|z|=3.0!),
        # whereas percentile winsorization clips cleanly to Q(0.95) = 20.0 regardless of magnitude.
        row = np.array([float(i) for i in range(1, 21)] + [1e9])
        df = _make_df(row[None, :])

        out_pct = _vals(ops.cs_winsorize_pct(df, low=0.05, high=0.95))[0]
        assert out_pct[0] == pytest.approx(2.0, rel=1e-12)    # Q(0.05) of 1..20,1e9 = index 1 = 2.0
        assert out_pct[-1] == pytest.approx(20.0, rel=1e-12)  # Q(0.95) = index 19 = 20.0

        # Small N=10: winsorize(std=3.0) leaves 1e9 completely unclipped (Samuelson bound sqrt(9)=3),
        # while cs_winsorize_pct(0.10, 0.85) clips it strictly below 10!
        small = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1e9]])
        df_s = _make_df(small)
        std_win = _vals(ops.winsorize(df_s, std=3.0))[0]
        pct_win = _vals(ops.cs_winsorize_pct(df_s, low=0.10, high=0.85))[0]
        assert std_win[-1] == 1e9  # Samuelson masking confirmed
        assert pct_win[-1] < 10.0  # Percentile clipping immune

    def test_cs_winsorize_pct_missing_inf_and_validation(self) -> None:
        raw = np.array([
            [1.0, 2.0, 3.0, float("inf"), float("nan")],
            [float("nan"), 42.0, float("-inf"), float("nan"), float("nan")],
        ])
        df = _make_df(raw)
        out = _vals(ops.cs_winsorize_pct(df, low=0.25, high=0.75))
        # Row 0: finite [1, 2, 3], Q25=1.5, Q75=2.5
        np.testing.assert_allclose(out[0, :3], [1.5, 2.0, 2.5], rtol=1e-12)
        assert np.isnan(out[0, 3]) and np.isnan(out[0, 4])
        # Row 1: single finite unchanged
        assert out[1, 1] == 42.0
        assert np.all(np.isnan(out[1, [0, 2, 3, 4]]))

        with pytest.raises(ValueError, match="low <= high"):
            ops.cs_winsorize_pct(df, low=0.8, high=0.2)
        with pytest.raises(ValueError, match="low <= high"):
            ops.cs_winsorize_pct(df, low=-0.1, high=0.9)

    def test_inv_vol_scale_floor_median_imputation_and_centering(self) -> None:
        x = pl.DataFrame({
            "date": [1, 2, 3],
            "A": [1.0, 2.0, 5.0],
            "B": [-1.0, 4.0, None],
            "C": [1.0, 6.0, float("inf")],
            "D": [-1.0, None, None],
        })
        vol = pl.DataFrame({
            "date": [1, 2, 3],
            # Row 0: vol[0]=0.002 < floor=0.01 -> clamped to 0.01; vol[2]=None -> median([0.002,0.02,0.04])=0.02
            "A": [0.002, None, None],
            "B": [0.02, None, 0.05],
            "C": [None, None, 0.05],
            "D": [0.04, 0.10, 0.05],
        })
        out = _vals(ops.inv_vol_scale(x, vol, floor=0.01))

        # Row 0: eff_vol = [0.01, 0.02, 0.02, 0.04]
        raw0 = np.array([1.0 / 0.01, -1.0 / 0.02, 1.0 / 0.02, -1.0 / 0.04])
        exp0 = raw0 - raw0.mean()
        np.testing.assert_allclose(out[0], exp0, rtol=1e-12)
        assert abs(out[0].mean()) < 1e-12

        # Row 1: valid x are A,B,C (D is None, so D's vol=0.10 must NOT leak into median!)
        # All valid x have missing vol -> fallback to floor=0.01 -> raw = [200, 400, 600], centered = [-200, 0, +200]
        np.testing.assert_allclose(out[1, :3], [-200.0, 0.0, 200.0], rtol=1e-12)
        assert np.isnan(out[1, 3])

        # Row 2: single valid x (A) -> centered = 0.0, others NaN
        assert out[2, 0] == 0.0
        assert np.all(np.isnan(out[2, 1:]))

        with pytest.raises(ValueError, match="floor must be positive"):
            ops.inv_vol_scale(x, vol, floor=0.0)


# =============================================================================
# 6. group_rank_gauss & group_robust_zscore
# =============================================================================


class TestGroupNormalizationOperators:
    """Tests for within-group tie-averaged Blom normal scores and MAD robust z-scores."""

    def test_group_rank_gauss_ties_singletons_strings_and_missing(self) -> None:
        x = pl.DataFrame({
            "date": [1, 2],
            "A": [0.0, 10.0],
            "B": [0.0, 20.0],
            "C": [0.0, float("inf")],
            "D": [1.0, 30.0],
            "E": [99.0, 40.0],
            "F": [5.0, 50.0],
        })
        grp = pl.DataFrame({
            "date": [1, 2],
            "A": ["L1", "L1"],
            "B": ["L1", "L1"],
            "C": ["L1", "L1"],
            "D": ["L1", "L1"],
            "E": ["SOLO", "DEFI"],
            "F": [None, "DEFI"],
        })
        out = _vals(ops.group_rank_gauss(x, grp))
        nd = NormalDist()

        # Row 0, Group L1 = [0, 0, 0, 1]: ties averaged -> r = [2, 2, 2, 4], N=4
        r_l1 = np.array([2.0, 2.0, 2.0, 4.0])
        exp_l1 = np.array([nd.inv_cdf(float((r - 0.375) / 4.25)) for r in r_l1])
        np.testing.assert_allclose(out[0, :4], exp_l1, rtol=2e-8, atol=2e-9)
        assert out[0, 0] == out[0, 1] == out[0, 2]
        # Singleton group SOLO -> 0.0
        assert out[0, 4] == 0.0
        # Missing group label -> NaN
        assert np.isnan(out[0, 5])

        # Row 1: Group L1 finite entries are A=10, B=20, D=30 (C is inf -> NaN)
        assert np.isnan(out[1, 2])
        exp_r1_l1 = np.array([nd.inv_cdf((r - 0.375) / 3.25) for r in (1.0, 2.0, 3.0)])
        np.testing.assert_allclose(out[1, [0, 1, 3]], exp_r1_l1, rtol=2e-8, atol=2e-9)
        # Group DEFI = [40, 50] -> symmetric +-Phi^{-1}(0.625/2.25)
        assert out[1, 4] == pytest.approx(-out[1, 5], rel=1e-12)

        # Van der Waerden method check
        out_vdw = _vals(ops.group_rank_gauss(x, grp, method="vdw"))
        exp_vdw = np.array([nd.inv_cdf(float(r / 5.0)) for r in r_l1])
        np.testing.assert_allclose(out_vdw[0, :4], exp_vdw, rtol=2e-8, atol=2e-9)

    def test_group_robust_zscore_all_tiers_and_high_cardinality(self) -> None:
        # Put 4 distinct groups on the same row hitting all 4 dispersion tiers!
        # G1 (MAD>0): [1, 2, 3, 4, 100] -> med=3, MAD=1
        # G2 (MAD=0, IQR>0): [0, 0, 0, 1] -> IQR=0.25 -> clip to 3.0
        # G3 (MAD=0, IQR=0, std>0): [0, 0, 0, 0, 1] -> std=0.4 -> [0,0,0,0,2.5]
        # G4 (constant): [8, 8, 8] -> [0, 0, 0]
        # G5 (singleton): [42] -> [0]
        vals = np.array([[1.0, 2.0, 3.0, 4.0, 100.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 8.0, 8.0, 8.0, 42.0]])
        gids = np.array([[10, 10, 10, 10, 10, 20, 20, 20, 20, 30, 30, 30, 30, 30, 40, 40, 40, 50]], dtype=np.float64)
        df_x = _make_df(vals)
        df_g = _make_df(gids)

        out = _vals(ops.group_robust_zscore(df_x, df_g, limit=3.0))[0]
        np.testing.assert_allclose(out[0:5], np.clip(np.array([-2.0, -1.0, 0.0, 1.0, 97.0]) / 1.4826, -3.0, 3.0), rtol=1e-12)
        np.testing.assert_allclose(out[5:9], [0.0, 0.0, 0.0, 3.0], rtol=1e-12)
        np.testing.assert_allclose(out[9:14], [0.0, 0.0, 0.0, 0.0, 2.5], rtol=1e-12)
        np.testing.assert_allclose(out[14:17], [0.0, 0.0, 0.0], atol=1e-12)
        assert out[17] == 0.0

        # Also test high-cardinality group path (max_gid >= n_cols across multiple rows)
        n_rows, n_cols = 5, 4
        big_x = _make_df(np.arange(n_rows * n_cols, dtype=float).reshape(n_rows, n_cols))
        big_g = _make_df(np.array([[1000 * i + (j // 2) for j in range(n_cols)] for i in range(n_rows)], dtype=float))
        out_rg = _vals(ops.group_rank_gauss(big_x, big_g))
        out_rz = _vals(ops.group_robust_zscore(big_x, big_g, limit=3.0))
        assert np.all(np.isfinite(out_rg))
        assert np.all(np.isfinite(out_rz))
        # Each 2-element group is strictly antisymmetric
        np.testing.assert_allclose(out_rg[:, 0], -out_rg[:, 1], rtol=1e-12)
        np.testing.assert_allclose(out_rz[:, 0], -out_rz[:, 1], rtol=1e-12)


# =============================================================================
# 7. DSL EXPRESSION PARSER, REGISTRY, AND SIM ENGINE INTEGRATION
# =============================================================================


class TestDslAndSimIntegration:
    """Verify every new operator works in compute(), alpha_eval(), alpha_query(), and sim wiring."""

    def test_dsl_compute_all_new_operators(self) -> None:
        rng = np.random.default_rng(2026)
        n_rows, n_cols = 12, 6
        x = _make_df(rng.standard_normal((n_rows, n_cols)) * 10.0)
        vol = _make_df(np.abs(rng.standard_normal((n_rows, n_cols))) * 0.05 + 0.01)
        sector = _make_df(np.tile(np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0]), (n_rows, 1)))

        cases = [
            ("rank_gauss(x)", ops.rank_gauss(x)),
            ("rank_gauss(x, 'vdw')", ops.rank_gauss(x, method="vdw")),
            ("rank_gauss(x, method='blom')", ops.rank_gauss(x, method="blom")),
            ("robust_zscore(x)", ops.robust_zscore(x)),
            ("robust_zscore(x, 2.5)", ops.robust_zscore(x, limit=2.5)),
            ("cs_winsorize_pct(x, 0.1, 0.9)", ops.cs_winsorize_pct(x, low=0.1, high=0.9)),
            ("inv_vol_scale(x, vol, 0.02)", ops.inv_vol_scale(x, vol, floor=0.02)),
            ("ts_robust_zscore(x, 5, 3.0)", ops.ts_robust_zscore(x, 5, limit=3.0)),
            ("ts_winsorize(x, 5, 2.0)", ops.ts_winsorize(x, 5, std=2.0)),
            ("group_rank_gauss(x, sector)", ops.group_rank_gauss(x, sector)),
            ("group_robust_zscore(x, sector, 2.5)", ops.group_robust_zscore(x, sector, limit=2.5)),
        ]
        for expr, expected in cases:
            got = compute(expr, x=x, vol=vol, sector=sector)
            np.testing.assert_allclose(_vals(got), _vals(expected), rtol=1e-12, atol=1e-12, equal_nan=True, err_msg=expr)

            got_eval = alpha_eval(expr, {"x": x, "vol": vol, "sector": sector}, ops=ops).data
            np.testing.assert_allclose(_vals(got_eval), _vals(expected), rtol=1e-12, atol=1e-12, equal_nan=True)

        # Multi-line chained pipeline via alpha_query / compute
        pipeline = textwrap.dedent("""
        clean = ts_winsorize(x, 5, 2.5)
        tz = ts_robust_zscore(clean, 5, 3.0)
        scaled = inv_vol_scale(tz, vol, 0.01)
        group_rank_gauss(scaled, sector)
        """).strip()
        got_pipe = compute(pipeline, x=x, vol=vol, sector=sector)
        got_query = alpha_query(pipeline, {"x": x, "vol": vol, "sector": sector}, ops=ops).data
        exp_pipe = ops.group_rank_gauss(
            ops.inv_vol_scale(ops.ts_robust_zscore(ops.ts_winsorize(x, 5, 2.5), 5, 3.0), vol, 0.01),
            sector,
        )
        np.testing.assert_allclose(_vals(got_pipe), _vals(exp_pipe), rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(_vals(got_query), _vals(exp_pipe), rtol=1e-12, atol=1e-12, equal_nan=True)

    def test_sim_expr_and_masked_operators_registration(self) -> None:
        new_ops = {
            "rank_gauss",
            "robust_zscore",
            "cs_winsorize_pct",
            "inv_vol_scale",
            "ts_robust_zscore",
            "ts_winsorize",
            "group_rank_gauss",
            "group_robust_zscore",
        }
        assert new_ops.issubset(set(ops.__all__))
        assert new_ops.issubset(set(SIGNATURES))
        assert TIME_PARAMS["ts_robust_zscore"] == {"d": 1}
        assert TIME_PARAMS["ts_winsorize"] == {"d": 1}

        import ast
        from pathlib import Path

        engine_path = Path(__file__).resolve().parents[3] / "src" / "alphalab" / "sim" / "engine.py"
        tree = ast.parse(engine_path.read_text(encoding="utf-8"))
        masked_ops: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "MASKED_OPERATORS" for t in node.targets
            ):
                assert isinstance(node.value, ast.Call) and node.value.args
                masked_ops = set(ast.literal_eval(node.value.args[0]))
        assert {
            "rank_gauss",
            "robust_zscore",
            "cs_winsorize_pct",
            "inv_vol_scale",
            "group_rank_gauss",
            "group_robust_zscore",
        }.issubset(masked_ops)
