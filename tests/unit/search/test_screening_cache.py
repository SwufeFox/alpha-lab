"""Tests for signal caching and pre-encoded neutralization group codes across screening variants."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from alphalab.search.generation import (
    APPROVED_DECAYS,
    APPROVED_NEUTRALIZATIONS,
    Candidate,
    Generation,
    VariantGrid,
    expand,
)
from alphalab.search.run_state import Hypothesis, RunConfig, RunState
from alphalab.search.screening import screen, screen_generation
from alphalab.search.snapshot import SearchSnapshot
from alphalab.sim import engine as E
from alphalab.sim.engine import simulate
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore
from tests.unit.search.test_snapshot import build, load
from tests.unit.sim.conftest import put_matrix, put_universe, write_calendar


def _make_store(root: Path, n_days: int = 80, n_secs: int = 12, seed: int = 42) -> tuple[FeatureStore, list[date]]:
    rng = np.random.default_rng(seed)
    days: list[date] = []
    d = date(2020, 1, 2)
    while len(days) < n_days:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    secs = tuple(range(1, n_secs + 1))
    write_calendar(root, days)

    def mat(scale: float, positive: bool = False, null: float = 0.08):
        v = rng.standard_normal((n_days, n_secs)) * scale
        v = np.abs(v) + 1.0 if positive else v
        return [[None if j and rng.random() < null else float(x) for j, x in enumerate(row)] for row in v]

    put_matrix(root, "returns", days, mat(0.02), secs)
    put_matrix(root, "close", days, mat(10.0, positive=True), secs)
    put_matrix(root, "vwap", days, mat(10.0, positive=True), secs)
    put_matrix(root, "_vwap_all", days, mat(10.0, positive=True), secs)

    for gname, mod in (("sector", 3), ("industry", 4), ("subindustry", 6)):
        gvals = [
            [None if (i % 13 == 0 and j == n_secs - 1) else int((s + (i // 30)) % mod + 1) for j, s in enumerate(secs)]
            for i in range(n_days)
        ]
        put_matrix(root, gname, days, gvals, secs, pl.Int64)

    for uname, keep_n in (("top3000", n_secs), ("top1000", max(4, n_secs - 3)), ("top500", max(3, n_secs - 6))):
        rows = [(day, s) for day in days for s in secs[:keep_n]]
        put_universe(root, uname, rows)

    return FeatureStore(root), days


def _assert_sim_equivalent(cached, uncached) -> None:
    assert cached.dates == uncached.dates
    np.testing.assert_allclose(
        cached.pnl["pnl"].to_numpy(), uncached.pnl["pnl"].to_numpy(), rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        cached.pnl_extended["pnl"].to_numpy(),
        uncached.pnl_extended["pnl"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        cached.traded.to_numpy(), uncached.traded.to_numpy(), rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        cached.weights.drop("date").to_numpy(),
        uncached.weights.drop("date").to_numpy(),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    assert cached.long_count.to_list() == uncached.long_count.to_list()
    assert cached.short_count.to_list() == uncached.short_count.to_list()


@pytest.mark.parametrize("decay_stage", E.DECAY_STAGES)
@pytest.mark.parametrize("truncation_mode", ("clip_rescale_iter", "clip_once", "clip_before_neutralize"))
@pytest.mark.parametrize("pnl_lag", (0, 1))
def test_simulate_signal_cache_equivalence_across_variants(tmp_path, decay_stage, truncation_mode, pnl_lag):
    """Cached and uncached simulations agree within rtol=1e-12, atol=1e-12 across neutralizations, decays,
    decay_stages, truncation modes, and pnl_lag values."""
    store_cached, days = _make_store(tmp_path / "cached")
    store_uncached, _ = _make_store(tmp_path / "uncached")
    start, end = days[15].isoformat(), days[-5].isoformat()
    conv = Conventions(
        booksize=1_000_000.0,
        excluded_windows=(),
        price_adjustment="raw",
        decay_stage=decay_stage,
        truncation_mode=truncation_mode,
        pnl_lag=pnl_lag,
        pasteurize_scope="operators" if pnl_lag == 0 else "inputs",
    )
    signal_cache: dict[tuple, tuple[list[str], np.ndarray]] = {}
    expr = "rank(-ts_sum(returns, 5))"

    for decay in APPROVED_DECAYS:
        for neut in APPROVED_NEUTRALIZATIONS:
            s = SimSettings(startDate=start, endDate=end, delay=1, decay=decay, neutralization=neut, truncation=0.2)
            for u in (None, "TOP1000", "TOP500"):
                got = simulate(expr, s, store_cached, conv, u, signal_cache=signal_cache)
                want = simulate(expr, s, store_uncached, conv, u, signal_cache=None)
                _assert_sim_equivalent(got, want)

    # 1 expression x 3 universes x (2 windows when pnl_lag == 0 else 1 window)
    expected_keys = 3 * (2 if pnl_lag == 0 else 1)
    assert len(signal_cache) == expected_keys


def test_cached_signal_is_read_only_and_unchanged_across_variants(tmp_path):
    """Cached signal arrays have flags.writeable is False and are never mutated across decay=0 and decay>0."""
    store, days = _make_store(tmp_path)
    start, end = days[15].isoformat(), days[-5].isoformat()
    conv = Conventions(booksize=1_000_000.0, excluded_windows=(), price_adjustment="raw")
    signal_cache: dict[tuple, tuple[list[str], np.ndarray]] = {}
    expr = "rank(-ts_sum(returns, 5))"

    s0 = SimSettings(startDate=start, endDate=end, delay=1, decay=0, neutralization="MARKET")
    simulate(expr, s0, store, conv, signal_cache=signal_cache)
    assert len(signal_cache) == 1
    (_cols, cached_arr) = next(iter(signal_cache.values()))
    assert cached_arr.flags.writeable is False
    snapshot_before = cached_arr.copy()

    with pytest.raises(ValueError, match="read-only"):
        cached_arr[0, 0] = 999.0

    for decay in (0, 4, 8):
        for neut in ("NONE", "MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY"):
            s = SimSettings(startDate=start, endDate=end, delay=1, decay=decay, neutralization=neut)
            simulate(expr, s, store, conv, signal_cache=signal_cache)

    assert np.array_equal(cached_arr, snapshot_before, equal_nan=True)


def test_inspect_output_bypasses_signal_cache(tmp_path):
    """Supplying inspect_output bypasses signal_cache reads and writes."""
    store, days = _make_store(tmp_path)
    start, end = days[15].isoformat(), days[-5].isoformat()
    conv = Conventions(booksize=1_000_000.0, excluded_windows=(), price_adjustment="raw")
    s = SimSettings(startDate=start, endDate=end, delay=1, decay=0, neutralization="MARKET")
    signal_cache: dict[tuple, tuple[list[str], np.ndarray]] = {}
    observed: list[str] = []

    simulate("rank(-returns)", s, store, conv, inspect_output=lambda n, _f, _m: observed.append(n),
             signal_cache=signal_cache)
    assert observed == ["Expression output"]
    assert signal_cache == {}

    # Even when cache is already populated, inspect_output still bypasses it and invokes callback.
    simulate("rank(-returns)", s, store, conv, signal_cache=signal_cache)
    assert len(signal_cache) == 1
    observed.clear()
    simulate("rank(-returns)", s, store, conv, inspect_output=lambda n, _f, _m: observed.append(n),
             signal_cache=signal_cache)
    assert observed == ["Expression output"]


def test_group_codes_invalidation_on_sync_and_derived_capacity(tmp_path):
    """Group encodings live in store.derived, coexist with pnl_returns and fill_ratio without eviction,
    and are cleared by store.sync()."""
    store, days = _make_store(tmp_path)
    start, end = days[15].isoformat(), days[-5].isoformat()
    conv = Conventions(booksize=1_000_000.0, excluded_windows=(), price_adjustment="raw", execution="vwap", pnl_lag=1)

    for neut in ("SECTOR", "INDUSTRY", "SUBINDUSTRY"):
        s = SimSettings(startDate=start, endDate=end, delay=1, decay=0, neutralization=neut)
        simulate("rank(-returns)", s, store, conv)

    keys = set(store._derived.keys())
    kinds = {k[0] for k in keys}
    assert kinds == {"pnl_returns", "fill_ratio", "group_codes"}
    group_keys = [k for k in keys if k[0] == "group_codes"]
    assert {k[1] for k in group_keys} == {"sector", "industry", "subindustry"}
    for k in group_keys:
        codes, n_groups = store._derived[k]
        assert codes.dtype == np.int32
        assert codes.flags.writeable is False
        assert n_groups > 0

    store.sync()
    assert len(store._derived) == 0


def _generation_18(snap: SearchSnapshot) -> Generation:
    """18 candidates: 2 window expressions x 3 decays x 3 neutralizations."""
    grid = VariantGrid(windows=(5, 20), decays=APPROVED_DECAYS, neutralizations=APPROVED_NEUTRALIZATIONS)
    hyp = Hypothesis(
        hypothesis_id="H_CACHE",
        statement="Synthetic caching test.",
        source="Doe (2020)",
        rationale="Test signal and group code caching.",
        expected_sign=1,
        horizon_days=5,
        fields=("returns",),
    )
    base_settings = snap.settings("selection", delay=1, decay=0, neutralization="MARKET")
    ref = snap.ref()
    template = "rank(-ts_sum(returns, WINDOW))"
    cands = tuple(
        Candidate(hyp.hypothesis_id, 0, i, expr, w, s, key, "Synthetic.", 1, 1, hyp.source, "fake")
        for i, (expr, w, s, key) in enumerate(expand(template, 5, hyp, base_settings, ref, grid))
    )
    assert len(cands) == 18
    return Generation(hyp.hypothesis_id, 0, "fake", template, 5, "Synthetic.", 1, grid, cands)


def test_screen_generation_regression_counts_and_exact_equivalence(tmp_path, monkeypatch):
    """Over 18 candidates (2 expressions x 9 variants) and 3 universes:
    - _signal runs 6 times instead of 54,
    - group _matrix conversion does not run at all (0 group _matrix calls) and _group_codes encodes once per group,
    - all ScreenResult outputs match uncached screening,
    - generation-scoped signal_cache is cleared on exit."""
    root_cached = tmp_path / "lake_cached"
    root_uncached = tmp_path / "lake_uncached"
    build(root_cached)
    build(root_uncached)
    snap_cached = load(root_cached)
    snap_uncached = load(root_uncached)
    generation = _generation_18(snap_cached)

    # Run cached screen_generation while counting _signal, _matrix, and store.matrix(group) calls
    signal_calls = 0
    matrix_calls = 0
    group_encode_calls = 0

    orig_signal = E._signal
    orig_matrix = E._matrix
    orig_store_matrix = FeatureStore.matrix

    def counted_signal(*args, **kwargs):
        nonlocal signal_calls
        signal_calls += 1
        return orig_signal(*args, **kwargs)

    def counted_matrix(*args, **kwargs):
        nonlocal matrix_calls
        matrix_calls += 1
        return orig_matrix(*args, **kwargs)

    def counted_store_matrix(self, field, *args, **kwargs):
        nonlocal group_encode_calls
        if field in E.GROUP_FIELDS.values():
            group_encode_calls += 1
        return orig_store_matrix(self, field, *args, **kwargs)

    monkeypatch.setattr(E, "_signal", counted_signal)
    monkeypatch.setattr(E, "_matrix", counted_matrix)
    monkeypatch.setattr(FeatureStore, "matrix", counted_store_matrix)

    hyp = Hypothesis(
        hypothesis_id="H_CACHE",
        statement="Synthetic caching test.",
        source="Doe (2020)",
        rationale="Test signal and group code caching.",
        expected_sign=1,
        horizon_days=5,
        fields=("returns",),
    )
    cfg = RunConfig(
        "cache-regression",
        snap_cached.ref(),
        (hyp,),
        snap_cached.settings(),
        100,
    )
    state = RunState.open(cfg, root=tmp_path / "runs")
    captured_caches: list[dict] = []
    orig_screen = screen

    def spy_screen(*args, **kwargs):
        if "signal_cache" in kwargs and kwargs["signal_cache"] is not None:
            captured_caches.append(kwargs["signal_cache"])
        return orig_screen(*args, **kwargs)

    monkeypatch.setattr("alphalab.search.screening.screen", spy_screen)
    screening = screen_generation(state, generation, snap_cached)

    assert screening.stopped == ""
    assert not screening.failed
    assert len(screening.results) == 18
    # 2 unique expressions x 3 universes (TOP3000, TOP1000, TOP500) = 6 _signal evaluations (down from 54)
    assert signal_calls == 6
    # _matrix is only called inside _signal (6 times), never for group neutralization (0 group _matrix calls)
    assert matrix_calls == 6
    # 2 distinct group fields (industry, subindustry) encoded once each
    assert group_encode_calls == 2
    # Generation-scoped signal_cache was shared across all 18 candidates and cleared on exit
    assert len(captured_caches) == 18
    assert all(c is captured_caches[0] for c in captured_caches)
    assert len(captured_caches[0]) == 0

    # Verify exact equivalence against uncached screening (signal_cache=None)
    monkeypatch.setattr(E, "_signal", orig_signal)
    monkeypatch.setattr(E, "_matrix", orig_matrix)
    monkeypatch.setattr(FeatureStore, "matrix", orig_store_matrix)
    monkeypatch.setattr("alphalab.search.screening.screen", orig_screen)

    for c in generation.candidates:
        uncached = screen(c, snap_uncached, signal_cache=None)
        cached = screening.results[c.trial_key]
        assert cached.to_dict() == uncached.to_dict()


def test_screen_generation_clears_signal_cache_on_budget_stop(tmp_path, monkeypatch):
    """Generation-scoped signal_cache is cleared even when screen_generation stops early on budget exhaustion."""
    root = tmp_path / "lake"
    build(root)
    snap = load(root)
    generation = _generation_18(snap)
    hyp = Hypothesis(
        hypothesis_id="H_CACHE",
        statement="Synthetic caching test.",
        source="Doe (2020)",
        rationale="Test budget stop cleanup.",
        expected_sign=1,
        horizon_days=5,
        fields=("returns",),
    )
    cfg = RunConfig("budget-stop", snap.ref(), (hyp,), snap.settings(), 2)
    state = RunState.open(cfg, root=tmp_path / "runs")

    captured: list[dict] = []
    orig_screen = screen

    def spy_screen(*args, **kwargs):
        captured.append(kwargs["signal_cache"])
        return orig_screen(*args, **kwargs)

    monkeypatch.setattr("alphalab.search.screening.screen", spy_screen)
    screening = screen_generation(state, generation, snap)
    assert screening.stopped != ""
    assert len(screening.results) == 2
    assert len(captured) == 2
    assert captured[0] is captured[1]
    assert len(captured[0]) == 0


def test_signal_cache_isolates_backadjusted_read_until_cutoff(tmp_path):
    """Sharing signal_cache across distinct read_until cutoffs under backadjusted prices must not collide."""
    store, days = _make_store(tmp_path)
    start, end = days[15].isoformat(), days[50].isoformat()
    conv = Conventions(booksize=1_000_000.0, excluded_windows=(), price_adjustment="backadjusted")
    s = SimSettings(startDate=start, endDate=end, delay=1, decay=0, neutralization="MARKET")
    signal_cache: dict[tuple, tuple[list[str], np.ndarray]] = {}

    simulate("rank(-close)", s, store, conv, read_until=days[55], signal_cache=signal_cache)
    simulate("rank(-close)", s, store, conv, read_until=days[70], signal_cache=signal_cache)
    assert len(signal_cache) == 2
    assert {k[7] for k in signal_cache} == {days[55], days[70]}
