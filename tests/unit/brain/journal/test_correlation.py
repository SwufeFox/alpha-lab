"""Tests for correlation check logic."""
import polars as pl
import pytest


def test_check_single_alpha_low_corr_passes():
    """corr < 0.7 passes regardless of sharpe improvement."""
    from alphalab.brain.journal.correlation import check_correlation
    from alphalab.brain.journal.models import Version

    new_pnl = pl.Series([0.01, -0.02, 0.03, 0.01, -0.01])
    new_sharpe = 1.0

    existing = [
        Version(
            id="exist-v1",
            alpha_id="exist",
            version_num=1,
            expression="x",
            sharpe=1.5,
            pnl_data=[
                {"date": "2024-01-01", "ret": 0.05},
                {"date": "2024-01-02", "ret": -0.03},
                {"date": "2024-01-03", "ret": 0.02},
                {"date": "2024-01-04", "ret": -0.01},
                {"date": "2024-01-05", "ret": 0.04},
            ],
        )
    ]

    result = check_correlation(new_pnl, new_sharpe, existing)

    assert result.passed is True
    assert len(result.blocking) == 0


def test_check_high_corr_low_improvement_fails():
    """corr >= 0.7 AND improvement < 10% fails."""
    from alphalab.brain.journal.correlation import check_correlation
    from alphalab.brain.journal.models import Version

    # Same data = corr = 1.0
    pnl_data = [
        {"date": "2024-01-01", "ret": 0.01},
        {"date": "2024-01-02", "ret": -0.02},
        {"date": "2024-01-03", "ret": 0.03},
    ]
    new_pnl = pl.Series([d["ret"] for d in pnl_data])
    new_sharpe = 1.05  # 5% improvement < 10%

    existing = [
        Version(
            id="exist-v1",
            alpha_id="exist",
            version_num=1,
            expression="x",
            sharpe=1.0,
            pnl_data=pnl_data,
        )
    ]

    result = check_correlation(new_pnl, new_sharpe, existing)

    assert result.passed is False
    assert len(result.blocking) == 1
    assert result.blocking[0].exist_alpha_id == "exist-v1"


def test_check_zero_sharpe_positive_new_sharpe():
    """Zero existing sharpe with positive new sharpe gives infinite improvement."""
    from alphalab.brain.journal.correlation import check_correlation
    from alphalab.brain.journal.models import Version

    pnl_data = [
        {"date": "2024-01-01", "ret": 0.01},
        {"date": "2024-01-02", "ret": -0.02},
        {"date": "2024-01-03", "ret": 0.03},
    ]
    new_pnl = pl.Series([d["ret"] for d in pnl_data])
    new_sharpe = 1.0

    existing = [
        Version(
            id="exist-v1",
            alpha_id="exist",
            version_num=1,
            expression="x",
            sharpe=0.0,  # Zero sharpe
            pnl_data=pnl_data,
        )
    ]

    result = check_correlation(new_pnl, new_sharpe, existing)

    # Should pass: improvement is inf >= 10%
    assert result.passed is True
    assert len(result.details) == 1
    assert result.details[0].improvement == float('inf')


def test_check_zero_sharpe_zero_new_sharpe():
    """Zero existing sharpe with zero new sharpe gives zero improvement."""
    from alphalab.brain.journal.correlation import check_correlation
    from alphalab.brain.journal.models import Version

    pnl_data = [
        {"date": "2024-01-01", "ret": 0.01},
        {"date": "2024-01-02", "ret": -0.02},
        {"date": "2024-01-03", "ret": 0.03},
    ]
    new_pnl = pl.Series([d["ret"] for d in pnl_data])
    new_sharpe = 0.0

    existing = [
        Version(
            id="exist-v1",
            alpha_id="exist",
            version_num=1,
            expression="x",
            sharpe=0.0,  # Zero sharpe
            pnl_data=pnl_data,
        )
    ]

    result = check_correlation(new_pnl, new_sharpe, existing)

    # Should fail: corr=1.0 and improvement=0% < 10%
    assert result.passed is False
    assert len(result.details) == 1
    assert result.details[0].improvement == 0.0


def test_check_high_corr_high_improvement_passes():
    """corr >= 0.7 AND improvement >= 10% passes."""
    from alphalab.brain.journal.correlation import check_correlation
    from alphalab.brain.journal.models import Version

    pnl_data = [
        {"date": "2024-01-01", "ret": 0.01},
        {"date": "2024-01-02", "ret": -0.02},
        {"date": "2024-01-03", "ret": 0.03},
    ]
    new_pnl = pl.Series([d["ret"] for d in pnl_data])
    new_sharpe = 1.2  # 20% improvement >= 10%

    existing = [
        Version(
            id="exist-v1",
            alpha_id="exist",
            version_num=1,
            expression="x",
            sharpe=1.0,
            pnl_data=pnl_data,
        )
    ]

    result = check_correlation(new_pnl, new_sharpe, existing)

    assert result.passed is True


def test_check_no_existing_alphas_passes():
    """No submitted alphas = auto-pass."""
    from alphalab.brain.journal.correlation import check_correlation

    new_pnl = pl.Series([0.01, -0.02, 0.03])
    result = check_correlation(new_pnl, 1.5, [])

    assert result.passed is True
    assert len(result.details) == 0


def test_check_multiple_alphas_one_blocks():
    """Multiple existing alphas, one blocks."""
    from alphalab.brain.journal.correlation import check_correlation
    from alphalab.brain.journal.models import Version

    pnl_data = [
        {"date": "2024-01-01", "ret": 0.01},
        {"date": "2024-01-02", "ret": -0.02},
        {"date": "2024-01-03", "ret": 0.03},
    ]
    new_pnl = pl.Series([d["ret"] for d in pnl_data])
    new_sharpe = 1.05

    existing = [
        Version("a-v1", "a", 1, "x", sharpe=1.0, pnl_data=pnl_data),  # blocks
        Version(
            "b-v1",
            "b",
            1,
            "y",
            sharpe=2.0,
            pnl_data=[
                {"date": "2024-01-01", "ret": 0.05},
                {"date": "2024-01-02", "ret": 0.01},
                {"date": "2024-01-03", "ret": -0.04},
            ],
        ),  # different data, low corr
    ]

    result = check_correlation(new_pnl, new_sharpe, existing)

    assert result.passed is False
    assert len(result.blocking) == 1


def test_check_dates_alignment_missing_and_unsorted():
    """Date alignment compares only shared dates regardless of order or missing days."""
    from datetime import date

    from alphalab.brain.journal.correlation import check_correlation
    from alphalab.brain.journal.models import Version

    dates = [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4), date(2024, 1, 5)]
    new_pnl = pl.Series([0.01, -0.02, 0.03, -0.01, 0.04])
    existing = [
        Version(
            id="aligned-v1",
            alpha_id="aligned",
            version_num=1,
            expression="x",
            sharpe=1.0,
            pnl_data=[
                {"date": "2024-01-05", "ret": 0.04},
                {"date": "2024-01-02", "ret": -0.02},
                {"date": "2024-01-04", "ret": -0.01},
                {"date": "2024-01-09", "ret": 99.0},  # unshared date ignored
            ],
        )
    ]
    result = check_correlation(new_pnl, 1.0, existing, dates=dates)
    assert not result.passed
    assert len(result.details) == 1
    assert result.details[0].corr == pytest.approx(1.0, abs=1e-12)


def test_check_skips_zero_variance_nonfinite_and_fewer_than_two_finite_pairs():
    """Zero-variance series and <2 finite overlapping pairs are skipped (matching pl.corr NaN)."""
    from datetime import date

    from alphalab.brain.journal.correlation import check_correlation
    from alphalab.brain.journal.models import Version

    dates = [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
    new_pnl = pl.Series([0.01, float("nan"), 0.03, float("inf")])

    existing = [
        # Constant (zero variance) -> skipped
        Version(
            "const-v1", "const", 1, "x", sharpe=1.0,
            pnl_data=[
                {"date": "2024-01-01", "ret": 0.05},
                {"date": "2024-01-03", "ret": 0.05},
            ],
        ),
        # Only 1 finite pair after dropping NaN/inf/None -> skipped
        Version(
            "one-finite-v1", "one", 1, "x", sharpe=1.0,
            pnl_data=[
                {"date": "2024-01-01", "ret": 0.01},
                {"date": "2024-01-02", "ret": 0.02},
                {"date": "2024-01-03", "ret": None},
                {"date": "2024-01-04", "ret": 0.04},
            ],
        ),
        # Valid 2 finite overlapping pairs (01-01 and 01-03) -> included
        Version(
            "valid-v1", "valid", 1, "x", sharpe=1.0,
            pnl_data=[
                {"date": "2024-01-01", "ret": 0.01},
                {"date": "2024-01-02", "ret": 0.02},
                {"date": "2024-01-03", "ret": 0.03},
            ],
        ),
    ]
    result = check_correlation(new_pnl, 1.0, existing, dates=dates)
    assert [d.exist_alpha_id for d in result.details] == ["valid-v1"]
    assert result.details[0].corr == pytest.approx(1.0, abs=1e-12)


def test_check_mismatched_dates_length_raises():
    """Supplying dates with a different length than new_pnl raises ValueError."""
    from datetime import date

    from alphalab.brain.journal.correlation import check_correlation

    with pytest.raises(ValueError):
        check_correlation(pl.Series([0.01, 0.02, 0.03]), 1.0, [], dates=[date(2024, 1, 1)])


def _assert_check_results_match(actual, expected):
    assert actual.passed == expected.passed
    actual_by_id = {d.exist_alpha_id: d for d in actual.details}
    expected_by_id = {d.exist_alpha_id: d for d in expected.details}
    assert set(actual_by_id) == set(expected_by_id)
    for vid, want in expected_by_id.items():
        got = actual_by_id[vid]
        assert got.corr == pytest.approx(want.corr, abs=1e-12)
        assert got.passed == want.passed
        assert got.new_sharpe == want.new_sharpe
        assert got.exist_sharpe == want.exist_sharpe
        if want.improvement == float("inf"):
            assert got.improvement == float("inf")
        else:
            assert got.improvement == pytest.approx(want.improvement, abs=1e-12)


def test_submitted_correlation_index_matches_check_correlation_across_edge_cases():
    """Vectorized index matches check_correlation on sparse, NaN, zero-var, duplicate-date, zero-Sharpe, and self-exclusion cases."""
    from datetime import date

    from alphalab.brain.journal.correlation import SubmittedCorrelationIndex, check_correlation
    from alphalab.brain.journal.models import Version

    dates = [
        date(2024, 1, 1),
        date(2024, 1, 2),
        date(2024, 1, 3),
        date(2024, 1, 4),
        date(2024, 1, 5),
    ]
    new_pnl = pl.Series([0.01, float("nan"), -0.02, 0.04, 0.03])

    existing = [
        # Normal aligned series
        Version(
            "normal-v1", "normal", 1, "x", sharpe=1.0,
            pnl_data=[
                {"date": "2024-01-01", "ret": 0.02},
                {"date": "2024-01-02", "ret": 0.05},
                {"date": "2024-01-03", "ret": -0.01},
                {"date": "2024-01-04", "ret": 0.03},
                {"date": "2024-01-05", "ret": 0.02},
            ],
        ),
        # Sparse / unsorted with extra unshared date and None
        Version(
            "sparse-v1", "sparse", 1, "x", sharpe=1.5,
            pnl_data=[
                {"date": "2024-01-05", "ret": -0.03},
                {"date": "2024-01-01", "ret": -0.01},
                {"date": "2024-01-03", "ret": None},
                {"date": "2024-01-04", "ret": -0.04},
                {"date": "2024-01-09", "ret": 99.0},
            ],
        ),
        # Duplicate dates: last-entry-wins (both finite->finite and finite->None)
        Version(
            "dup-v1", "dup", 1, "x", sharpe=0.8,
            pnl_data=[
                {"date": "2024-01-01", "ret": 99.0},
                {"date": "2024-01-01", "ret": 0.01},
                {"date": "2024-01-03", "ret": -0.02},
                {"date": "2024-01-04", "ret": 0.04},
                {"date": "2024-01-04", "ret": None},
                {"date": "2024-01-05", "ret": 0.03},
            ],
        ),
        # Zero variance -> skipped
        Version(
            "const-v1", "const", 1, "x", sharpe=1.0,
            pnl_data=[
                {"date": "2024-01-01", "ret": 0.05},
                {"date": "2024-01-03", "ret": 0.05},
                {"date": "2024-01-04", "ret": 0.05},
            ],
        ),
        # Fewer than 2 finite overlapping pairs -> skipped
        Version(
            "one-pair-v1", "one-pair", 1, "x", sharpe=1.0,
            pnl_data=[
                {"date": "2024-01-01", "ret": 0.01},
                {"date": "2024-01-02", "ret": 0.02},
                {"date": "2024-01-03", "ret": float("inf")},
            ],
        ),
        # Zero sharpe
        Version(
            "zero-sharpe-v1", "zero-sharpe", 1, "x", sharpe=0.0,
            pnl_data=[
                {"date": "2024-01-01", "ret": 0.01},
                {"date": "2024-01-03", "ret": -0.02},
                {"date": "2024-01-04", "ret": 0.04},
                {"date": "2024-01-05", "ret": 0.03},
            ],
        ),
        # Non-finite sharpe -> skipped
        Version(
            "nan-sharpe-v1", "nan-sharpe", 1, "x", sharpe=float("nan"),
            pnl_data=[
                {"date": "2024-01-01", "ret": 0.01},
                {"date": "2024-01-03", "ret": -0.02},
            ],
        ),
    ]

    index = SubmittedCorrelationIndex.from_versions(existing)

    # Check without self-exclusion, positive and zero new_sharpe
    for new_sharpe in (1.05, 0.0, -0.5):
        expected = check_correlation(new_pnl, new_sharpe, existing, dates=dates)
        actual = index.check(new_pnl, new_sharpe, dates)
        _assert_check_results_match(actual, expected)

    # Check with self-exclusion
    filtered = [v for v in existing if v.alpha_id != "normal"]
    expected_excl = check_correlation(new_pnl, 1.05, filtered, dates=dates)
    actual_excl = index.check(new_pnl, 1.05, dates, exclude_alpha_id="normal")
    _assert_check_results_match(actual_excl, expected_excl)
    assert "normal-v1" not in {d.exist_alpha_id for d in actual_excl.details}

    # Check all-valid fast path (no NaNs anywhere)
    clean_dates = [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)]
    clean_pnl = pl.Series([0.01, -0.02, 0.03])
    clean_existing = [
        Version(
            "c1-v1", "c1", 1, "x", sharpe=1.0,
            pnl_data=[
                {"date": "2024-01-01", "ret": 0.01},
                {"date": "2024-01-02", "ret": -0.02},
                {"date": "2024-01-03", "ret": 0.03},
            ],
        ),
        Version(
            "c2-v1", "c2", 1, "y", sharpe=0.5,
            pnl_data=[
                {"date": "2024-01-01", "ret": 0.04},
                {"date": "2024-01-02", "ret": 0.01},
                {"date": "2024-01-03", "ret": -0.02},
            ],
        ),
    ]
    clean_index = SubmittedCorrelationIndex.from_versions(clean_existing)
    _assert_check_results_match(
        clean_index.check(clean_pnl, 1.05, clean_dates),
        check_correlation(clean_pnl, 1.05, clean_existing, dates=clean_dates),
    )

    # Check constant candidate in fast path
    const_cand = pl.Series([0.5, 0.5, 0.5])
    _assert_check_results_match(
        clean_index.check(const_cand, 1.0, clean_dates),
        check_correlation(const_cand, 1.0, clean_existing, dates=clean_dates),
    )

    # Mismatched dates raises ValueError even on empty index
    empty_index = SubmittedCorrelationIndex.from_versions([])
    with pytest.raises(ValueError):
        empty_index.check(pl.Series([0.01, 0.02]), 1.0, [date(2024, 1, 1)])
    assert empty_index.check(pl.Series([0.01, 0.02]), 1.0, [date(2024, 1, 1), date(2024, 1, 2)]).details == []


def test_constant_non_binary_exact_float_series_treated_as_zero_variance():
    """Constant float series like [0.1, 0.1, 0.1] must have undefined correlation (not corr=1.0)."""
    from datetime import date
    import numpy as np

    from alphalab.brain.journal.correlation import SubmittedCorrelationIndex, check_correlation
    from alphalab.brain.journal.models import Version

    dates = [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
    const_full = [
        {"date": "2024-01-01", "ret": 0.1},
        {"date": "2024-01-02", "ret": 0.1},
        {"date": "2024-01-03", "ret": 0.1},
    ]
    const_sparse = [
        {"date": "2024-01-01", "ret": 0.1},
        {"date": "2024-01-02", "ret": 0.1},
        {"date": "2024-01-03", "ret": 0.1},
        {"date": "2024-01-04", "ret": None},
    ]
    existing = [
        Version("c-full", "cf", 1, "x", sharpe=1.0, pnl_data=const_full),
        Version("c-sparse", "cs", 1, "y", sharpe=1.0, pnl_data=const_sparse),
    ]
    cand = pl.Series([0.1, 0.1, 0.1, 0.2])

    ref = check_correlation(cand, 1.0, existing, dates=dates)
    idx = SubmittedCorrelationIndex.from_versions(existing)
    got = idx.check(cand, 1.0, dates)
    assert ref.details == [] and ref.passed is True
    assert got.details == [] and got.passed is True

    # Direct index with all-finite constant row and all-finite constant candidate
    full_idx = SubmittedCorrelationIndex.from_versions([existing[0]])
    full_got = full_idx.check(pl.Series([0.1, 0.1, 0.1]), 1.0, dates[:3])
    assert full_got.details == [] and full_got.passed is True

    # Direct index constructed with inf must not mark _all_finite=True
    inf_idx = SubmittedCorrelationIndex(
        version_ids=("v1",),
        alpha_ids=("a1",),
        sharpes=np.array([1.0]),
        dates=("2024-01-01", "2024-01-02", "2024-01-03"),
        matrix=np.array([[1.0, float("inf"), 3.0]]),
    )
    assert inf_idx._all_finite is False
    inf_got = inf_idx.check(pl.Series([1.0, 2.0, 3.0]), 1.0, dates[:3])
    assert len(inf_got.details) == 1
    assert inf_got.details[0].corr == pytest.approx(1.0, abs=1e-12)


from datetime import date as _date, timedelta as _timedelta
from hypothesis import given as _given, settings as _settings, strategies as _st

_PROP_ALL_DATES = [_date(2024, 1, 1) + _timedelta(days=i) for i in range(8)]
_PROP_RET_VAL = _st.one_of(
    _st.none(),
    _st.just(float("nan")),
    _st.sampled_from([0.1, 0.3, -0.1]),
    _st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
_PROP_POINT = _st.fixed_dictionaries({
    "date": _st.sampled_from([d.isoformat() for d in _PROP_ALL_DATES]),
    "ret": _PROP_RET_VAL,
})
_PROP_SHARPE = _st.one_of(
    _st.just(0.0),
    _st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)


@_given(
    cand_vals=_st.lists(
        _st.one_of(
            _st.just(float("nan")),
            _st.sampled_from([0.1, 0.3, -0.1]),
            _st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=len(_PROP_ALL_DATES),
        max_size=len(_PROP_ALL_DATES),
    ),
    cand_sharpe=_PROP_SHARPE,
    alpha_specs=_st.lists(
        _st.tuples(_PROP_SHARPE, _st.lists(_PROP_POINT, min_size=0, max_size=10)),
        min_size=0,
        max_size=6,
    ),
)
@_settings(max_examples=75, deadline=None)
def test_submitted_correlation_index_matches_check_correlation_property(cand_vals, cand_sharpe, alpha_specs):
    """Property test: vectorized index matches check_correlation within 1e-12 on arbitrary panels."""
    from alphalab.brain.journal.correlation import SubmittedCorrelationIndex, check_correlation
    from alphalab.brain.journal.models import Version

    existing = [
        Version(f"a{i}-v1", f"a{i}", 1, "close", sharpe=s, pnl_data=pts)
        for i, (s, pts) in enumerate(alpha_specs)
    ]
    new_pnl = pl.Series("pnl", cand_vals, dtype=pl.Float64)
    expected = check_correlation(new_pnl, cand_sharpe, existing, dates=_PROP_ALL_DATES)
    index = SubmittedCorrelationIndex.from_versions(existing)
    actual = index.check(new_pnl, cand_sharpe, _PROP_ALL_DATES)
    _assert_check_results_match(actual, expected)


def test_incremental_index_updates_match_from_versions_across_operations():
    """with_version and without_alpha match from_versions across insert, resubmit, delete, and date-axis changes."""
    from datetime import date

    from alphalab.brain.journal.correlation import SubmittedCorrelationIndex
    from alphalab.brain.journal.models import Version

    dates = [
        date(2024, 1, 1),
        date(2024, 1, 2),
        date(2024, 1, 3),
        date(2024, 1, 4),
        date(2024, 1, 5),
        date(2024, 1, 6),
    ]
    cand_pnl = pl.Series("pnl", [0.01, -0.02, 0.03, -0.01, 0.04, 0.02], dtype=pl.Float64)

    v_a1 = Version(
        "a-v1", "a", 1, "x", sharpe=1.0,
        pnl_data=[
            {"date": "2024-01-02", "ret": 0.01},
            {"date": "2024-01-03", "ret": -0.02},
            {"date": "2024-01-04", "ret": 0.03},
        ],
    )
    v_b1 = Version(
        "b-v1", "b", 1, "y", sharpe=1.4,
        pnl_data=[
            {"date": "2024-01-02", "ret": -0.01},
            {"date": "2024-01-03", "ret": 0.04},
            {"date": "2024-01-04", "ret": -0.02},
        ],
    )
    # Expands date axis on both ends and includes duplicate date (last-entry-wins) + None
    v_c1 = Version(
        "c-v1", "c", 1, "z", sharpe=0.9,
        pnl_data=[
            {"date": "2024-01-01", "ret": 99.0},
            {"date": "2024-01-01", "ret": 0.02},
            {"date": "2024-01-03", "ret": 0.05},
            {"date": "2024-01-05", "ret": -0.03},
            {"date": "2024-01-06", "ret": 0.01},
            {"date": "2024-01-04", "ret": None},
        ],
    )
    # Resubmit alpha "a" with a new version, sharpe, and returns
    v_a2 = Version(
        "a-v2", "a", 2, "x2", sharpe=1.6,
        pnl_data=[
            {"date": "2024-01-02", "ret": 0.05},
            {"date": "2024-01-03", "ret": 0.01},
            {"date": "2024-01-04", "ret": -0.04},
        ],
    )

    def assert_parity(inc_idx: SubmittedCorrelationIndex, current_versions: list[Version]) -> None:
        rebuilt = SubmittedCorrelationIndex.from_versions(current_versions)
        assert inc_idx.version_to_alpha == rebuilt.version_to_alpha
        for new_sharpe in (1.05, 0.0, 2.0):
            _assert_check_results_match(
                inc_idx.check(cand_pnl, new_sharpe, dates),
                rebuilt.check(cand_pnl, new_sharpe, dates),
            )
        for aid in ("a", "b", "c"):
            _assert_check_results_match(
                inc_idx.check(cand_pnl, 1.05, dates, exclude_alpha_id=aid),
                rebuilt.check(cand_pnl, 1.05, dates, exclude_alpha_id=aid),
            )

    # 1. Start empty -> insert first alpha
    idx0 = SubmittedCorrelationIndex.from_versions([])
    idx1 = idx0.with_version(v_a1)
    assert idx0._version_ids == ()  # immutability
    assert idx1._all_finite is True
    assert_parity(idx1, [v_a1])

    # 2. Same-axis insert
    idx2 = idx1.with_version(v_b1)
    assert idx1._version_ids == ("a-v1",)  # immutability
    assert idx2._all_finite is True
    assert_parity(idx2, [v_a1, v_b1])

    # 3. Date-axis expansion + duplicate dates + None
    idx3 = idx2.with_version(v_c1)
    assert idx3._all_finite is False
    assert idx3._dates == ("2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-06")
    assert_parity(idx3, [v_a1, v_b1, v_c1])

    # 4. Resubmit alpha "a" (replaces a-v1 with a-v2)
    idx4 = idx3.with_version(v_a2)
    assert "a-v1" not in idx4.version_to_alpha
    assert idx4.version_to_alpha["a-v2"] == "a"
    assert_parity(idx4, [v_a2, v_b1, v_c1])

    # 5. Delete alpha "c" (extra dates pruned, _all_finite restored to True)
    idx5 = idx4.without_alpha("c")
    assert idx5._all_finite is True
    assert idx5._dates == ("2024-01-02", "2024-01-03", "2024-01-04")
    assert_parity(idx5, [v_a2, v_b1])

    # 6. Deleting non-existent alpha is a no-op returning self
    assert idx5.without_alpha("missing") is idx5

    # 7. Replacing with invalid version (non-finite sharpe) removes alpha
    idx6 = idx5.with_version(Version("b-v2", "b", 2, "y2", sharpe=float("nan"), pnl_data=v_b1.pnl_data))
    assert_parity(idx6, [v_a2])

    # 8. Deleting last alpha returns empty index
    idx7 = idx6.without_alpha("a")
    assert idx7._version_ids == ()
    assert idx7._dates == ()
    assert idx7._matrix.shape == (0, 0)
    assert_parity(idx7, [])


@_given(
    cand_vals=_st.lists(
        _st.one_of(
            _st.just(float("nan")),
            _st.sampled_from([0.1, 0.3, -0.1]),
            _st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=len(_PROP_ALL_DATES),
        max_size=len(_PROP_ALL_DATES),
    ),
    cand_sharpe=_PROP_SHARPE,
    ops=_st.lists(
        _st.one_of(
            _st.tuples(
                _st.just("upsert"),
                _st.sampled_from(["a0", "a1", "a2", "a3"]),
                _PROP_SHARPE,
                _st.lists(_PROP_POINT, min_size=0, max_size=8),
            ),
            _st.tuples(
                _st.just("delete"),
                _st.sampled_from(["a0", "a1", "a2", "a3"]),
            ),
        ),
        min_size=1,
        max_size=10,
    ),
)
@_settings(max_examples=75, deadline=None)
def test_incremental_index_updates_match_from_versions_property(cand_vals, cand_sharpe, ops):
    """Property test: any sequence of with_version / without_alpha updates matches from_versions."""
    from alphalab.brain.journal.correlation import SubmittedCorrelationIndex
    from alphalab.brain.journal.models import Version

    inc = SubmittedCorrelationIndex.from_versions([])
    state: dict[str, Version] = {}
    ver_counter = 0

    for op in ops:
        if op[0] == "upsert":
            _, aid, sharpe, pts = op
            ver_counter += 1
            version = Version(f"{aid}-v{ver_counter}", aid, ver_counter, "close", sharpe=sharpe, pnl_data=pts)
            inc = inc.with_version(version)
            state[aid] = version
        else:
            _, aid = op
            inc = inc.without_alpha(aid)
            state.pop(aid, None)

    rebuilt = SubmittedCorrelationIndex.from_versions(list(state.values()))
    new_pnl = pl.Series("pnl", cand_vals, dtype=pl.Float64)
    assert inc.version_to_alpha == rebuilt.version_to_alpha
    _assert_check_results_match(
        inc.check(new_pnl, cand_sharpe, _PROP_ALL_DATES),
        rebuilt.check(new_pnl, cand_sharpe, _PROP_ALL_DATES),
    )
    _assert_check_results_match(
        inc.check(new_pnl, cand_sharpe, _PROP_ALL_DATES, exclude_alpha_id="a0"),
        rebuilt.check(new_pnl, cand_sharpe, _PROP_ALL_DATES, exclude_alpha_id="a0"),
    )


