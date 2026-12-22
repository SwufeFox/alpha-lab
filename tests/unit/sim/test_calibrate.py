"""Calibration against BRAIN: acceptance thresholds, the grid, evaluation on a synthetic store, outputs."""

import hashlib
import json
import math
import os
import re
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import date, datetime, timedelta
from itertools import accumulate, permutations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from alphalab.build.universe import UniverseRule
from alphalab.dsl import AlphaParseError
from alphalab.sim import calibrate
from alphalab.sim.calibrate import (
    ACCEPTANCE_BATCHES, GRID_BASE, UNIVERSE_RULES, AlphaFit, accept, conv_key, evaluate, finish, grid,
    load_brain, load_checkpoint, rank,
)
from alphalab.sim.calibration_evidence import CalibrationEvidenceError, require_accepted_calibration
from alphalab.sim.engine import simulate
from alphalab.sim.metrics import metrics, yearly
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore, UnreadableInput
from tests.unit.sim.calib_expressions import CALIB_EXPRESSIONS
from tests.unit.sim.conftest import put_field, put_matrix, put_universe, write_calendar

CALIB = Path("configs/brain_calibration")
NAN = math.nan


def F(aid, corr=0.9, s=0.0, t=0.0, f=0.0, y=5, missing=()) -> AlphaFit:
    return AlphaFit(aid, corr, s, t, f, y, missing)


SH = {"A": 1.0, "B": -0.8, "C": 0.5, "L": 0.3, "V": 1.7}  # C sits on the |Sharpe| = 0.5 edge; L is below it
BASE = [F("A", 0.9), F("B", 0.85), F("C", 0.70), F("L", 0.1)]  # median over A, B, C = 0.85; C = 0.70


def _with(aid, **kw) -> list[AlphaFit]:
    return [replace(f, **kw) if f.id == aid else f for f in BASE]


def test_accept_thresholds():
    assert accept(BASE, SH) == (True, [])  # every value on its bound passes; L's corr is not checked
    passing = [
        _with("A", sharpe_err=0.2), _with("A", sharpe_err=-0.2), _with("L", sharpe_err=0.2),
        _with("A", turnover_rel_err=0.15), _with("A", turnover_rel_err=-0.15),
        _with("A", fitness_err=0.2), _with("A", fitness_err=-0.2),
        _with("A", yearly_sign_match=4),
    ]
    for fits in passing:
        assert accept(fits, SH) == (True, []), fits
    failing = [
        (_with("C", pnl_corr=0.69), "C: pnl_corr 0.690"),  # median stays 0.85
        (_with("B", pnl_corr=0.84), "median pnl_corr 0.840"),  # each >= 0.70 still holds
        (_with("A", sharpe_err=0.21), "A: sharpe_err +0.210"),
        (_with("A", sharpe_err=-0.21), "A: sharpe_err -0.210"),
        (_with("L", sharpe_err=0.3), "L: sharpe_err +0.300"),  # Sharpe check covers every alpha
        (_with("A", turnover_rel_err=0.16), "A: turnover_rel_err +16.0%"),
        (_with("A", turnover_rel_err=-0.16), "A: turnover_rel_err -16.0%"),
        (_with("A", fitness_err=0.21), "A: fitness_err +0.210"),
        (_with("A", fitness_err=-0.21), "A: fitness_err -0.210"),
        (_with("A", yearly_sign_match=3), "A: yearly Sharpe sign matches 3"),
        (_with("A", pnl_corr=NAN), "A: pnl_corr nan"),
    ]
    for fits, msg in failing:
        ok, msgs = accept(fits, SH)
        assert not ok and any(m.startswith(msg) for m in msgs), (msg, msgs)


def test_accept_reports_not_evaluable_and_judges_the_rest():
    vwap = F("V", NAN, NAN, NAN, NAN, 0, missing=("vwap",))
    ok, msgs = accept([*BASE, vwap], SH)
    assert ok and msgs == ["V: not evaluable (missing data: vwap)"]
    ok, msgs = accept([vwap], SH)
    assert not ok and msgs[0] == "V: not evaluable (missing data: vwap)"
    assert any(m.startswith("no evaluable alphas") for m in msgs)


def test_grid_size_64():
    g = grid()
    assert len(g) == 64 and len(set(g)) == 64
    assert {c.pnl_lag for c in g} == {0, 1}
    assert {c.price_adjustment for c in g} == {"raw", "backadjusted"}
    assert {c.vwap_source for c in g} == {"rth", "all"}
    assert {c.truncation_mode for c in g} == {"clip_rescale_iter", "clip_once"}
    assert {c.universe_rule.rebalance for c in g} == {"monthly", "quarterly"}
    assert {c.pasteurize_inputs for c in g} == {True, False}
    assert {replace(c, pnl_lag=1, price_adjustment="backadjusted", vwap_source="rth",
                    truncation_mode="clip_rescale_iter", universe_rule=UniverseRule(), pasteurize_inputs=True)
            for c in g} == {Conventions()}


def test_grid_smoke_size_4():
    g = grid("smoke")
    assert [(c.pnl_lag, c.price_adjustment) for c in g] == [
        (0, "raw"), (0, "backadjusted"), (1, "raw"), (1, "backadjusted")]
    assert {replace(c, pnl_lag=1, price_adjustment="backadjusted") for c in g} == {Conventions()}


def test_brain_grid_size_12():
    g = grid("brain-full")
    assert len(g) == 12 and len(set(g)) == 12
    assert {c.vwap_source for c in g} == {"rth", "all"}
    assert {c.price_adjustment for c in g} == {"raw", "backadjusted"}
    assert {c.universe_rule for c in g} == set(UNIVERSE_RULES.values())
    assert UNIVERSE_RULES["adv20_monthly"] == UniverseRule()  # today's lake universes stay a candidate
    # batch 2 settled these: they are fixed, not searched
    assert (GRID_BASE.pnl_lag, GRID_BASE.truncation_mode, GRID_BASE.execution, GRID_BASE.pasteurize_inputs) == (
        1, "clip_once_pre_neutralize", "vwap", True)
    assert {replace(c, vwap_source=GRID_BASE.vwap_source, price_adjustment=GRID_BASE.price_adjustment,
                    universe_rule=GRID_BASE.universe_rule) for c in g} == {GRID_BASE}


def test_brain_grid_smoke_size_2():
    g = grid("brain-smoke")
    assert [c.price_adjustment for c in g] == ["raw", "backadjusted"]
    assert {replace(c, price_adjustment=GRID_BASE.price_adjustment) for c in g} == {GRID_BASE}
    with pytest.raises(ValueError, match="smoke"):
        grid("tiny")


def test_second_batch_grid_preserves_saved_non_probe_conventions():
    base = Conventions(pnl_lag=0, vwap_source="all", decay_stage="after_scale")
    candidates = grid("batch2", base=base)
    assert len(candidates) == len(set(candidates)) == 30
    assert base in candidates
    assert {c.execution_price for c in candidates} == {"close", "vwap"}
    assert {c.truncation_mode for c in candidates} == {"clip_rescale_iter", "clip_once", "clip_before_neutralize"}
    assert {(r.lookback, r.stay_in_buffer) for c in candidates
            if (r := c.universe_rule).metric == "size_liquidity"} == {
                (20, 0.0), (60, 0.0), (20, 0.05), (60, 0.05),
            }
    assert {(c.pnl_lag, c.vwap_source, c.decay_stage) for c in candidates} == {(0, "all", "after_scale")}


def test_batch2_grid_keeps_saved_target_day_baseline_and_replays_lagged_fills():
    saved_rule = UniverseRule(rebalance="daily", lookback=60, buffer=0.03, size_buffers=((3000, 0.05),), confirm=3)
    base = replace(GRID_BASE, pasteurize_scope="operators", universe_rule=saved_rule)
    candidates = grid("batch2", base=base)
    assert len(candidates) == len(set(candidates)) == 31
    assert [c for c in candidates if c.execution == "vwap"] == [base]
    assert {c.execution_price for c in candidates if c.execution == "close"} == {"vwap", "close"}
    assert {c.pasteurize_scope for c in candidates} == {"operators"}
    assert all(not c.universe_rule.size_buffers and c.universe_rule.confirm == 1 for c in candidates
               if c.universe_rule.metric == "size_liquidity")


def test_flat_benchmark_probe_has_zero_turnover_error_only_when_also_flat(synth):
    root, calib, _ = synth
    store = FeatureStore(root)
    probe = replace(load_brain(calib)["A1"], expression="1", sharpe=0.0, turnover=0.0, fitness=0.0,
                    yearly_sharpe={2020: 0.0, 2021: 0.0})
    flat = calibrate._fit(probe, CONV, store)
    assert flat.local_turnover == flat.turnover_rel_err == 0.0
    trade = calibrate._fit(replace(probe, settings=replace(probe.settings, neutralization="NONE")), CONV, store)
    assert trade.local_turnover > 0.0 and trade.turnover_rel_err == math.inf


def _four() -> list[Conventions]:
    """Four distinct conventions for the run_grid tests (task #2 is the third)."""
    return [replace(GRID_BASE, vwap_source=v, price_adjustment=a) for v in ("rth", "all") for a in ("raw", "backadjusted")]


def test_rank_by_median_corr_over_large_sharpe():
    ca, cb, cc, cd = (Conventions(pnl_lag=k) for k in range(4))
    a = [F("A", 0.9), F("B", 0.6), F("L", 0.99)]  # median over A, B = 0.75 (L's 0.99 does not count)
    b = [F("A", 0.8), F("B", 0.8), F("L", 0.0), F("V", NAN, missing=("vwap",))]  # 0.8; V is not evaluable
    c = [F("A", NAN), F("B", NAN)]  # a nan correlation counts as -1
    d = [F("L", 0.99)]  # no alpha with |BRAIN Sharpe| >= 0.5: score nan, last
    ranked = rank([(cd, d), (ca, a), (cc, c), (cb, b)], SH)
    assert [r[0] for r in ranked] == [cb, ca, cc, cd]
    assert [r[2] for r in ranked[:3]] == [pytest.approx(0.8), pytest.approx(0.75), -1.0] and math.isnan(ranked[3][2])


# --- evaluate() on a synthetic store against synthetic "BRAIN" files made from our own simulation ---

DAYS = [date(2020, 12, d) for d in (21, 22, 23, 24, 28, 29, 30, 31)] + [date(2021, 1, d) for d in (4, 5, 6, 7, 8, 11)]
SECS = (1, 2, 3, 4, 5, 6)
SETTINGS = SimSettings(startDate="2020-12-21", endDate="2021-01-08", truncation=0.3)
CONV = Conventions(booksize=1e6, excluded_windows=())


@pytest.fixture
def synth(tmp_path):
    root, calib = tmp_path / "store", tmp_path / "calib"
    rng = np.random.default_rng(7)
    write_calendar(root, DAYS)
    put_matrix(root, "sig", DAYS, rng.normal(size=(len(DAYS), len(SECS))).tolist(), SECS)
    put_matrix(root, "returns", DAYS, (0.02 * rng.normal(size=(len(DAYS), len(SECS)))).tolist(), SECS)
    put_matrix(root, "cap", DAYS, rng.uniform(10, 20, size=(len(DAYS), len(SECS))).tolist(), SECS)
    put_field(root, "vwap", [(d, s, None) for d in DAYS for s in SECS])  # all null, like vwap before TAQ
    put_universe(root, "top3000", [(d, s) for d in DAYS for s in SECS])
    store = FeatureStore(root)
    res = simulate("sig", SETTINGS, store, CONV)
    m, y = metrics(res), yearly(res)
    cum = res.pnl.select("date", pnl=pl.col("pnl").cum_sum())
    # A1: BRAIN = us, with a local that shadows a missing field. A2: perturbed benchmark.
    # A3: all-null VWAP. A4–A8: fundamental inputs missing from this feed.
    brain = {
        "A1": ("assets = sig; assets", m.sharpe, m.turnover, m.fitness, cum, y["sharpe"]),
        "A2": ("sig", m.sharpe + 0.3, m.turnover * 1.25, m.fitness - 0.1, cum.with_columns(-pl.col("pnl")),
               -y["sharpe"]),
        "A3": ("rank(vwap - sig)", 1.0, 0.5, 0.5, cum, y["sharpe"]),
        "A4": ("rank(assets)", 1.0, 0.5, 0.5, cum, y["sharpe"]),
        "A5": ("rank(cashflow_op / equity)", 1.0, 0.5, 0.5, cum, y["sharpe"]),
        "A6": ("income = income / cap; rank(income)", 1.0, 0.5, 0.5, cum, y["sharpe"]),
        "A7": ("ts_std_dev(sales, 5)", 1.0, 0.5, 0.5, cum, y["sharpe"]),
        "A8": ("rank(fnd6_drft)", 1.0, 0.5, 0.5, cum, y["sharpe"]),
    }
    (calib / "pnl").mkdir(parents=True)
    pl.DataFrame([{"id": k, "expression": v[0], "sharpe": v[1], "turnover_pct": 100 * v[2], "fitness": v[3],
                   "returns_pct": 1.0} for k, v in brain.items()]).write_csv(calib / "summary.csv")
    pl.concat([pl.DataFrame({"id": k, "year": y["year"], "sharpe": v[5]}) for k, v in brain.items()]).write_csv(
        calib / "yearly.csv")
    settings = {f"settings.{k}": v for k, v in SETTINGS.to_brain().items()}
    pl.DataFrame([{"id": k, "alpha_id": f"x{k}", **settings} for k in brain]).write_csv(calib / "matched.csv")
    for k, v in brain.items():
        v[4].write_csv(calib / "pnl" / f"{k}.csv")
    return root, calib, res


@pytest.mark.parametrize("legacy_column_order", [False, True])
def test_load_brain_synthetic(synth, legacy_column_order):
    root, calib, res = synth
    if legacy_column_order:
        path = calib / "pnl" / "A2.csv"
        pl.read_csv(path).select("pnl", "date").write_csv(path)
    b = load_brain(calib)
    assert list(b) == [f"A{i}" for i in range(1, 9)] and b["A3"].expression == "rank(vwap - sig)"
    assert b["A1"].settings == SETTINGS
    assert b["A1"].pnl["pnl"].to_list() == pytest.approx(res.pnl["pnl"].to_list())  # cumulative -> daily
    assert b["A2"].pnl["pnl"].to_numpy() == pytest.approx(-res.pnl["pnl"].to_numpy())
    assert b["A1"].yearly_sharpe == dict(zip(*yearly(res).select("year", "sharpe")))


def test_unknown_fields_are_not_evaluable(synth):
    root, calib, res = synth
    b = load_brain(calib)["A1"]
    fit = calibrate._fit(replace(b, id="F", expression="rank(operating_income / sig)"), CONV, FeatureStore(root))
    assert fit.missing == ("operating_income",) and math.isnan(fit.pnl_corr)


@pytest.mark.parametrize("batch", ["batch2", "batch9"])
def test_load_brain_reads_batch_dirs(synth, batch):
    root, calib, res = synth
    cum = res.pnl.select("date", pnl=pl.col("pnl").cum_sum())
    s2 = replace(SETTINGS, decay=2, neutralization="NONE")
    bdir = calib / batch
    for sub in ("pnl", "yearly-stats"):
        (bdir / sub).mkdir(parents=True)
    pl.DataFrame([{"id": "B1", "round": 1, "expression": "rank(sig)"}]).write_csv(calib / f"{batch}.csv")
    pl.DataFrame([{"id": "B1", "alpha_id": "xB1", "is.sharpe": 0.7, "is.fitness": 0.2, "is.turnover": 0.35,
                   **{f"settings.{k}": v for k, v in s2.to_brain().items()}}]).write_csv(bdir / "matched.csv")
    cum.write_csv(bdir / "pnl" / "B1.csv")
    pl.DataFrame({"year": [2020, 2021], "sharpe": [0.5, 0.9], "longCount": [3, 3]}).write_csv(
        bdir / "yearly-stats" / "B1.csv")
    pl.DataFrame({"x": [1]}).write_csv(calib / "notes.csv")  # a csv without a batch dir is not a manifest
    assert "B1" not in load_brain(calib, batches=())
    assert ("B1" in load_brain(calib, batches=ACCEPTANCE_BATCHES)) == (batch == "batch2")
    b = load_brain(calib)
    assert list(b) == [f"A{i}" for i in range(1, 9)] + ["B1"]
    b1 = b["B1"]
    assert (b1.expression, b1.settings, b1.sharpe, b1.fitness, b1.turnover) == ("rank(sig)", s2, 0.7, 0.2, 0.35)
    assert b1.yearly_sharpe == {2020: 0.5, 2021: 0.9}
    assert b1.pnl["pnl"].to_list() == pytest.approx(res.pnl["pnl"].to_list())
    checkpoint_inputs = calibrate._checkpoint_inputs(calib, root)
    cum.with_columns(pl.col("pnl") * 2).write_csv(bdir / "pnl" / "B1.csv")
    assert (calibrate._checkpoint_inputs(calib, root) != checkpoint_inputs) == (batch == "batch2")


def test_calibration_reads_vector_fields_and_reports_null_vectors(synth):
    root, calib, _ = synth
    field = "anl4_ads1detailafv110_estvalue"
    b = replace(load_brain(calib)["A1"], expression=f"rank(vec_avg({field}))")
    assert calibrate._fit(b, CONV, FeatureStore(root)).missing == (field,)

    dtype = pl.List(pl.Float64)
    put_field(root, field, [(d, s, None) for d in DAYS for s in SECS], dtype)
    for path in (root / "features" / field).glob("*.meta.json"):
        path.write_text(json.dumps({"kind": "VECTOR"}), encoding="utf-8")
    assert calibrate._fit(b, CONV, FeatureStore(root)).missing == (field,)
    with pytest.raises(ValueError, match="must be wrapped in vec_avg or vec_sum"):
        calibrate._fit(replace(b, expression=f"rank({field})"), CONV, FeatureStore(root))

    put_field(root, field, [(d, s, [float(s), float(s + 1)]) for d in DAYS for s in SECS], dtype)
    for path in (root / "features" / field).glob("*.meta.json"):
        path.write_text(json.dumps({"kind": "VECTOR"}), encoding="utf-8")
    fit = calibrate._fit(b, CONV, FeatureStore(root))
    assert fit.missing == () and math.isfinite(fit.pnl_corr)


def test_evaluate_synthetic(synth):
    root, calib, res = synth
    fits = {f.id: f for f in evaluate(CONV, FeatureStore(root), calib)}
    assert list(fits) == [f"A{i}" for i in range(1, 9)]
    a1, a2 = fits["A1"], fits["A2"]
    assert a1.missing == () and a1.pnl_corr == pytest.approx(1.0)
    assert (a1.sharpe_err, a1.turnover_rel_err, a1.fitness_err) == (pytest.approx(0, abs=1e-12),) * 3
    assert a1.yearly_sign_match == 2  # both years (2020, 2021)
    assert a2.pnl_corr == pytest.approx(-1.0) and a2.sharpe_err == pytest.approx(-0.3)  # ours - BRAIN
    assert a2.turnover_rel_err == pytest.approx(1 / 1.25 - 1) and a2.fitness_err == pytest.approx(0.1)
    assert a2.yearly_sign_match == 0
    missing = {"A3": ("vwap",), "A4": ("assets",), "A5": ("cashflow_op", "equity"), "A6": ("income",),
               "A7": ("sales",), "A8": ("fnd6_drft",)}
    for aid, fields in missing.items():
        fit = fits[aid]
        assert fit.missing == fields and fit.yearly_sign_match == 0
        assert all(math.isnan(x) for x in (fit.pnl_corr, fit.sharpe_err, fit.turnover_rel_err, fit.fitness_err))
    ok, messages = accept(list(fits.values()), {aid: 1.0 for aid in fits})
    assert not ok and any(line.startswith("A2: pnl_corr") for line in messages)
    assert messages[:len(missing)] == [f"{aid}: not evaluable (missing data: {', '.join(fields)})"
                                      for aid, fields in missing.items()]
    assert [f.id for f in evaluate(CONV, FeatureStore(root), calib, ids=["A2"])] == ["A2"]


def test_calibrating_available_fields_does_not_require_m3_recipes(synth, tmp_path, monkeypatch):
    root, calib, _ = synth
    field_map = tmp_path / "field_map.yaml"
    field_map.write_text("invalid: [", encoding="utf-8")
    monkeypatch.setattr(calibrate, "FIELD_MAP_PATH", field_map)
    fit = evaluate(CONV, FeatureStore(root), calib, ids=["A1"])[0]
    assert fit.missing == () and fit.pnl_corr == pytest.approx(1.0)


def test_evaluate_selects_the_configured_vwap_source(synth):
    root, calib, _ = synth
    vwap_all = replace(CONV, vwap_source="all")
    put_matrix(root, "vwap", DAYS, [[20.0] * len(SECS)] * len(DAYS), SECS)
    assert evaluate(vwap_all, FeatureStore(root), calib, ids=["A3"])[0].missing == ("vwap",)
    put_matrix(root, "_vwap_all", DAYS, [[20.0] * len(SECS)] * len(DAYS), SECS)
    for path in (root / "features" / "vwap").iterdir():
        path.unlink()
    (root / "features" / "vwap").rmdir()
    rth = evaluate(CONV, FeatureStore(root), calib, ids=["A3"])[0]
    alternate = evaluate(vwap_all, FeatureStore(root), calib, ids=["A3"])[0]
    assert rth.missing == ("vwap",)
    assert alternate.missing == () and math.isfinite(alternate.pnl_corr)


@pytest.mark.parametrize(("expression", "error", "message"), [
    ("rank(assets", AlphaParseError, "Invalid expression syntax"),
    ("unknown_op(assets)", AlphaParseError, "Unknown variable: unknown_op"),
    ("rank(assets + misspelled_field)", AlphaParseError, "Unknown variable: misspelled_field"),
    ("assets[0]", AlphaParseError, "Unsupported syntax: Subscript"),
    ("assets // sig", AlphaParseError, "Unsupported operator: FloorDiv"),
    ("ts_std_dev(assets)", TypeError, "missing a required argument"),
    ("add(assets)", ValueError, "add requires at least 2 inputs"),
    ("rank = assets; rank(sig)", AlphaParseError, "Not callable: rank"),
    ("assets; 1", AlphaParseError, "Expression did not return"),
    ("rank(unknown_field)", AlphaParseError, "Unknown variable: unknown_field"),
])
def test_missing_fields_do_not_hide_invalid_expressions(synth, expression, error, message):
    root, calib, _ = synth
    alpha = replace(load_brain(calib)["A1"], expression=expression)
    with pytest.raises(error, match=message):
        calibrate._fit(alpha, CONV, FeatureStore(root))


def test_missing_fields_do_not_hide_invalid_settings_or_feature_errors(synth):
    root, calib, _ = synth
    alpha = replace(load_brain(calib)["A1"], expression="rank(assets + sig)")
    with pytest.raises(NotImplementedError, match="nanHandling"):
        calibrate._fit(replace(alpha, settings=replace(alpha.settings, nanHandling="ON")), CONV, FeatureStore(root))

    sig_files = sorted((root / "features" / "sig").glob("*.parquet"))
    assert sig_files
    # Corrupt latest year first (caught by store.load), then earliest year (caught by store.kind).
    for sig in reversed(sig_files):
        sig.write_bytes(b"corrupt")
        with pytest.raises(UnreadableInput, match=re.escape(sig.relative_to(root).as_posix())) as exc_info:
            calibrate._fit(alpha, CONV, FeatureStore(root))
        assert isinstance(exc_info.value.__cause__, pl.exceptions.ComputeError)


def test_operator_runtime_error_is_not_reported_as_missing_data(synth):
    root, calib, _ = synth
    alpha = replace(load_brain(calib)["A1"], expression="add(sig)")
    with pytest.raises(ValueError, match="add requires at least 2 inputs"):
        calibrate._fit(alpha, CONV, FeatureStore(root))


def test_worker_task_uses_rule_universe_file(synth, tmp_path):
    root, calib, _ = synth
    members = pl.DataFrame({"date": [d for d in DAYS for s in SECS[:4]], "sec_id": [s for _ in DAYS for s in SECS[:4]]},
                           schema={"date": pl.Date, "sec_id": pl.Int64})
    path = tmp_path / "top3000.parquet"
    members.write_parquet(path)
    rule = UniverseRule(rebalance="quarterly")
    conv = replace(CONV, universe_rule=rule)
    calibrate._init_worker(str(root), {rule: {"TOP3000": str(path)}}, str(calib))
    i, ids, fits, (rss_mb, commit_mb), seconds, pid = calibrate._evaluate_task(5, conv, ["A1"])
    assert (i, ids, pid) == (5, ["A1"], os.getpid()) and seconds >= 0
    assert rss_mb is None or rss_mb > 0
    expected = evaluate(conv, FeatureStore(root).with_universes({"TOP3000": members}), calib, ids=["A1"])
    assert fits == expected
    assert fits != evaluate(CONV, FeatureStore(root), calib, ids=["A1"])  # 4-name universe differs from the file
    with pytest.raises(ValueError, match="quarterly"):  # the files record the monthly rule: only views may differ
        evaluate(conv, FeatureStore(root), calib, ids=["A1"])


def test_grouped_replay_matches_independent_simulations_and_checkpoints(synth, tmp_path):
    root, calib, _ = synth
    close = np.arange(len(SECS), dtype=float) + 20
    put_matrix(root, "close", DAYS, [close.tolist()] * len(DAYS), SECS)
    put_matrix(root, "vwap", DAYS, [(close + (i % 3 - 1) * 0.2).tolist() for i in range(len(DAYS))], SECS)
    conv = replace(CONV, pnl_lag=0)
    convs = [conv, replace(conv, execution_price="vwap"), replace(conv, truncation_mode="clip_before_neutralize"),
             replace(conv, pnl_lag=1, execution_price="vwap")]
    convs.extend([
        replace(conv, truncation_mode="clip_once"),
        replace(conv, pnl_lag=1, execution="vwap", truncation_mode="clip_once_pre_neutralize"),
        replace(conv, pasteurize_scope="operators"),
    ])
    ids = ["A1", "A2"]
    brain = load_brain(calib, DAYS)
    membership = root / "universe" / "top3000"
    united = tmp_path / "members.parquet"
    pl.read_parquet(sorted(membership.glob("*.parquet"))).write_parquet(united)
    files = {conv.universe_rule: {"TOP3000": str(united)}}
    store = FeatureStore(root)
    first_fit = evaluate(conv, store, calib, ids=["A1"])[0]
    finished = {(conv_key(conv), "A1"): first_fit}
    jobs = calibrate._grid_jobs(convs, ids, {i: {} for i in range(len(convs))}, 1, grouped=True)
    assert {frozenset(i for i, _, _ in job) for job in jobs} == {frozenset(range(6)), frozenset({6})}
    checkpoint = tmp_path / "run.jsonl"
    actual, _ = calibrate.run_grid(convs, ids, root, files, calib, 1, done=finished, checkpoint=checkpoint,
                                    brain=brain, executor=_threads([]))
    assert [c for c, _ in actual] == convs
    for c, fits in actual:
        assert [fit.id for fit in fits] == ids
        for fit in fits:
            b = brain[fit.id]
            result = simulate(b.expression, b.settings, store, c)
            local = metrics(result)
            paired = result.pnl.join(b.pnl, on="date", suffix="_brain")
            assert fit.missing == ()
            assert fit.pnl_corr == pytest.approx(statistics.correlation(paired["pnl"], paired["pnl_brain"]))
            assert fit.sharpe_err == pytest.approx(local.sharpe - b.sharpe)
            assert fit.turnover_rel_err == pytest.approx(local.turnover / b.turnover - 1)
            assert fit.fitness_err == pytest.approx(local.fitness - b.fitness)
            assert fit.local_turnover == pytest.approx(local.turnover)
            by_year = yearly(result).select("year", "sharpe")
            assert fit.yearly_sign_match == sum(
                np.sign(sharpe) == np.sign(b.yearly_sharpe[year]) for year, sharpe in by_year.iter_rows()
            )
    saved = load_checkpoint(checkpoint)
    assert set(finished).isdisjoint(saved)
    assert finished | saved == {(conv_key(c), fit.id): fit for c, fits in actual for fit in fits}


# --- finish(): ranking, acceptance, conventions yaml (unless dry run), report locally + upload ---


class FakeLake:
    def __init__(self, root: Path):
        self.root, self.puts = root, []

    def local_path(self, key: str) -> Path:
        return self.root / key

    def put_file(self, local: Path, key: str) -> None:
        self.puts.append((Path(local), key))


def _brain_stub():
    s = SimSettings(startDate="2019-01-01", endDate="2023-12-31")
    return {k: calibrate.BrainAlpha(k, "close", s, v, 0.5, 0.4, {}, pl.DataFrame()) for k, v in SH.items()}


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("grid_size", ["full", "brain-full"])
def test_finish_writes_report_and_conventions(tmp_path, dry_run, grid_size):
    yaml_path = tmp_path / "sim_conventions.yaml"
    Conventions().dump(yaml_path)
    before = yaml_path.read_text(encoding="utf-8")
    worse, better = grid("brain-smoke")[::-1] if grid_size == "brain-full" else (
        Conventions(pnl_lag=1), Conventions(pnl_lag=0, price_adjustment="raw"))
    vwap = F("V", NAN, NAN, NAN, NAN, 0, missing=("vwap",))
    results = [(worse, [F("A", 0.5), F("B", 0.5), vwap]), (better, [F("A", 0.9), F("B", 0.6, s=0.25), vwap])]
    lake = FakeLake(tmp_path / "lake")
    key = "alphalab/reports/calibration/2026-12-01-smoke.md"
    code = finish(results, _brain_stub(), dry_run=dry_run, conventions_path=yaml_path, client=lake,
                  report_key=key, meta={"runtime": "1 s"}, grid_size=grid_size)
    assert code == 1  # B: corr 0.6 < 0.70 and sharpe_err 0.25
    if dry_run:
        assert yaml_path.read_text(encoding="utf-8") == before
    else:
        assert Conventions.load(yaml_path) == better
    report = lake.local_path(key)
    assert lake.puts == [(report, key)]
    text = report.read_text(encoding="utf-8")
    assert "Not evaluable" in text and "V | vwap" in text
    assert text.index("Not evaluable") < text.index("Per-alpha")  # listed prominently, before the tables
    assert "B: pnl_corr 0.600" in text and "B: sharpe_err +0.250" in text
    assert ("dry run" in text) == dry_run and "1 s" in text
    if grid_size == "brain-full":
        assert "| rank | vwap_source | price_adjustment | universe | median corr |" in text
        assert "| 1 | rth | raw | adv20_monthly | 0.750 | 0.600 | 3 |" in text
    else:
        assert "| pnl_lag | price_adjustment | vwap_source | truncation_mode | rebalance | pasteurize_inputs |" in text
        assert "| 1 | 0 | raw | rth | clip_rescale_iter | monthly | True | 0.750 | 0.600 | 3 |" in text


def test_second_batch_prefers_a_passing_candidate_and_saves_receipt_locally(tmp_path):
    lake = FakeLake(tmp_path / "lake")
    path = tmp_path / "conventions.yaml"
    passing = next(c for c in grid("batch2") if c.execution_price == "vwap" and c.universe_rule.stay_in_buffer > 0)
    weak = [replace(f, pnl_corr=0.85) for f in BASE]
    strong = [replace(f, pnl_corr=0.92) for f in BASE]
    failing = [replace(f, pnl_corr=0.98, sharpe_err=0.3) for f in BASE]
    candidates = [(Conventions(), failing), (replace(passing, pnl_lag=0), weak), (passing, strong)]
    key = f"{calibrate.REPORT_PREFIX}2026-07-01-batch2.md"
    for order in permutations(candidates):
        assert finish(list(order), _brain_stub(), dry_run=False, conventions_path=path, client=lake,
                      report_key=key, meta={}, grid_size="batch2", upload=False) == 0
        assert Conventions.load(path) == passing
        report = lake.local_path(key)
        text = report.read_text(encoding="utf-8")
        assert "**PASS**" in text and "execution_price=vwap" in text and "stay_in_buffer=0.05" in text
        identity = hashlib.sha256(report.read_bytes()).hexdigest()
        assert require_accepted_calibration(lake.local_path("alphalab"), passing) == identity
    assert lake.puts == []


@pytest.mark.parametrize("grid_size", ["full", "brain-full"])
def test_full_finish_receipt_tracks_report_and_actual_verdict(tmp_path, grid_size):
    lake = FakeLake(tmp_path / "lake")
    root = lake.local_path("alphalab")
    key = f"{calibrate.REPORT_PREFIX}2026-07-01.md"
    report = lake.local_path(key)
    receipt = report.with_name("acceptance.json")
    base = GRID_BASE if grid_size == "brain-full" else Conventions()
    conv = replace(base, universe_rule=UniverseRule(eligible_subtypes=frozenset(("COM", "ADR"))))
    options = dict(dry_run=False, conventions_path=tmp_path / "sim_conventions.yaml", client=lake,
                   report_key=key, meta={}, grid_size=grid_size)

    with pytest.raises(CalibrationEvidenceError, match="missing"):
        require_accepted_calibration(root, conv)

    assert finish([(conv, BASE)], _brain_stub(), **options) == 0
    report_bytes = report.read_bytes()
    identity = hashlib.sha256(report_bytes).hexdigest()
    data = json.loads(receipt.read_text(encoding="utf-8"))
    assert (data["accepted"], data["report"], data["report_sha256"]) == (True, report.name, identity)
    assert lake.puts == [(report, key)]

    from_yaml = Conventions.load(options["conventions_path"])
    assert require_accepted_calibration(root, from_yaml) == identity
    receipt.write_text(json.dumps({**data, "version": 2}), encoding="utf-8")
    with pytest.raises(CalibrationEvidenceError, match="invalid"):
        require_accepted_calibration(root, conv)
    receipt.write_text(json.dumps(data), encoding="utf-8")
    for other in (replace(conv, pnl_lag=0), replace(conv, universe_rule=UniverseRule()),
                  replace(conv, pasteurize_scope="operators")):
        with pytest.raises(CalibrationEvidenceError, match="different simulation conventions"):
            require_accepted_calibration(root, other)

    report.write_bytes(report_bytes + b"\nchanged")
    with pytest.raises(CalibrationEvidenceError, match="stale.*changed"):
        require_accepted_calibration(root, conv)
    report.unlink()
    with pytest.raises(CalibrationEvidenceError, match="stale.*unavailable"):
        require_accepted_calibration(root, conv)

    assert finish([(conv, _with("C", pnl_corr=0.69))], _brain_stub(), **options) == 1
    assert json.loads(receipt.read_text(encoding="utf-8"))["accepted"] is False
    with pytest.raises(CalibrationEvidenceError, match="failed acceptance"):
        require_accepted_calibration(root, conv)


@pytest.mark.parametrize(("grid_size", "dry_run"), [
    ("full", True), ("brain-full", True), ("smoke", False), ("smoke", True), ("brain-smoke", False),
])
def test_dry_and_smoke_finish_do_not_record_receipts(tmp_path, grid_size, dry_run):
    lake = FakeLake(tmp_path / "lake")
    root = lake.local_path("alphalab")
    conv = Conventions()
    conventions_path = tmp_path / "sim_conventions.yaml"
    prefix = "alphalab/reports/calibration/"
    key = f"{prefix}2026-07-01-{grid_size}-{'dry' if dry_run else 'live'}.md"

    assert finish([(conv, BASE)], _brain_stub(), dry_run=dry_run, conventions_path=conventions_path, client=lake,
                  report_key=key, meta={}, grid_size=grid_size) == 0
    assert lake.puts == [(lake.local_path(key), key)]
    with pytest.raises(CalibrationEvidenceError, match="missing"):
        require_accepted_calibration(root, conv)

    assert finish([(conv, BASE)], _brain_stub(), dry_run=False, conventions_path=conventions_path, client=lake,
                  report_key=f"{prefix}2026-07-01.md", meta={}) == 0
    identity = require_accepted_calibration(root, conv)
    assert finish([(conv, _with("C", pnl_corr=0.69))], _brain_stub(), dry_run=dry_run,
                  conventions_path=conventions_path, client=lake, report_key=key, meta={}, grid_size=grid_size) == 1
    assert require_accepted_calibration(root, conv) == identity


@pytest.mark.parametrize("contents", ["{", "[]", '{"version": true, "accepted": true}'])
def test_invalid_calibration_receipt_is_rejected(tmp_path, contents):
    path = tmp_path / "reports" / "calibration" / "acceptance.json"
    path.parent.mkdir(parents=True)
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(CalibrationEvidenceError, match="invalid"):
        require_accepted_calibration(tmp_path, Conventions())


# --- local-only checks: BRAIN calibration files and the lake mirror ---


def test_load_brain_real():
    if not (CALIB / "pnl").is_dir():
        pytest.skip("configs/brain_calibration/ absent (local BRAIN data only)")
    b = load_brain(CALIB, batches=ACCEPTANCE_BATCHES)  # the diagnostic batches (3-5) hold near-empty probes
    b1 = {k: v for k, v in b.items() if k in CALIB_EXPRESSIONS}  # batch 1; later batches come from manifests
    assert sorted(b1) == sorted(CALIB_EXPRESSIONS)
    assert {k: v.expression for k, v in b1.items()} == CALIB_EXPRESSIONS
    for a in b1.values():
        assert a.settings.universe == "TOP3000"
    for a in b.values():
        assert (a.settings.delay, a.settings.startDate, a.settings.endDate) == (1, "2019-01-01", "2023-12-31")
        assert a.pnl.height == 1236 and a.pnl["date"].dtype == pl.Date
        assert a.pnl.filter(pl.col("date").is_between(date(2020, 3, 2), date(2020, 3, 31))).is_empty()
        assert sorted(a.yearly_sharpe) == [2019, 2020, 2021, 2022, 2023]


def _mirror_store() -> FeatureStore:
    from dotenv import dotenv_values  # read .env without changing os.environ for other tests

    base = os.getenv("LOCAL_STORAGE_PATH") or dotenv_values().get("LOCAL_STORAGE_PATH")
    if not base:
        pytest.skip("LOCAL_STORAGE_PATH unset (no lake mirror)")
    store = FeatureStore(Path(os.path.expanduser(base)) / "lake" / "alphalab")
    if not {"close", "adjfactor", "returns"} <= store.fields() or not (store.root / "master").is_dir():
        pytest.skip("lake mirror without features/master")
    return store


@pytest.mark.parametrize("ticker", ["AAPL", "TSLA"])
def test_real_split_continuity(ticker):
    store = _mirror_store()
    before, split = date(2020, 8, 28), date(2020, 8, 31)  # AAPL 4:1 and TSLA 5:1 splits, effective 08-31
    listings = pl.read_parquet(store.root / "master" / "listings.parquet")
    sid = listings.filter((pl.col("ticker") == ticker) & (pl.col("valid_from") <= before)
                          & (pl.col("valid_to").is_null() | (pl.col("valid_to") >= split)))["sec_id"].unique()
    assert sid.len() == 1, sid
    col = str(sid[0])
    lo, hi = date(2020, 8, 3), date(2020, 9, 30)
    adj = store.load("close", lo, hi, adjust="backadjusted").filter(pl.col("date").is_in([before, split]))[col]
    raw = store.load("close", lo, hi).filter(pl.col("date").is_in([before, split]))[col]
    ret = store.load("returns", lo, hi).filter(pl.col("date") == split)[col][0]
    step = math.log(adj[1] / adj[0])
    assert abs(math.log(raw[1] / raw[0])) > 1.0  # the raw series jumps by the split ratio
    assert abs(step - math.log1p(ret)) < 0.01  # back-adjusted step = the day's total return, no split jump
    if ticker == "AAPL":  # TSLA really rose 12.6% on 08-31 (CRSP return 0.1257): |log ratio| 0.118, so no < 0.1
        assert abs(step) < 0.1


def test_cli_sim_calibrate_args():
    from alphalab import cli

    args = cli._build_parser().parse_args(
        ["sim", "calibrate", "--grid-size", "smoke", "--dry-run", "--workers", "2", "--resume"])
    assert (args.grid_size, args.dry_run, args.workers, args.resume) == ("smoke", True, 2, True)
    assert args.handler is cli.SUBCOMMANDS["sim"]["calibrate"][1]
    d = cli._build_parser().parse_args(["sim", "calibrate"])
    assert (d.grid_size, d.dry_run, d.workers, d.resume) == ("full", False, None, False)  # None -> default_workers()
    with pytest.raises(SystemExit):
        cli._build_parser().parse_args(["sim", "calibrate", "--grid-size", "tiny"])
    b = cli._build_parser().parse_args(["sim", "calibrate", "--grid-size", "batch2", "--local-only",
                                       "--calib-dir", "private"])
    assert b.grid_size == "batch2" and b.local_only and b.calib_dir == Path("private")
    for grid_size in ("brain-full", "brain-smoke"):
        args = cli._build_parser().parse_args(["sim", "calibrate", "--grid-size", grid_size])
        assert args.grid_size == grid_size


@pytest.mark.parametrize("avail_gb, expected", [(100.0, 3), (15.0, 2), (14.5, 2), (14.0, 1), (2.0, 1)])
def test_default_workers_fit_budget_and_available_memory(monkeypatch, avail_gb, expected):
    psutil = pytest.importorskip("psutil")
    monkeypatch.setattr(psutil, "virtual_memory", lambda: type("VM", (), {"available": avail_gb * 2**30})())
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    # min(20 GB budget, available - 1.5 GB reserve) // 6.5 GB per worker, at least 1
    assert calibrate.default_workers() == expected


# --- fix round 1: post-gap step guard, psutil fallback, checkpoint / resume / retry ---

WEEKDAYS = [d for d in (date(2021, 3, 1) + timedelta(days=k) for k in range(90)) if d.weekday() < 5][:60]
HOLE = range(30, 40)  # sessions BRAIN omits (like 2020-03); WEEKDAYS[40] = 2021-04-26 follows the hole


def _write_gap_calib(root: Path, accumulate: bool) -> None:
    """One alpha G1 with daily PnL ±100 (+100 inside the hole). ``accumulate``: the cumulative series keeps the
    omitted days' PnL, so the post-gap step is 11 days' worth instead of one."""
    v = [100.0 * (-1) ** k if k not in HOLE else 100.0 for k in range(60)]
    cum = np.cumsum([0.0 if k in HOLE and not accumulate else x for k, x in enumerate(v)])
    kept = [k for k in range(60) if k not in HOLE]
    (root / "pnl").mkdir(parents=True)
    pl.DataFrame([{"id": "G1", "expression": "close", "sharpe": 1.0, "turnover_pct": 50.0, "fitness": 1.0,
                   "returns_pct": 1.0}]).write_csv(root / "summary.csv")
    pl.DataFrame({"id": ["G1"], "year": [2021], "sharpe": [1.0]}).write_csv(root / "yearly.csv")
    pl.DataFrame([{"id": "G1", **{f"settings.{k}": v for k, v in SETTINGS.to_brain().items()}}]).write_csv(
        root / "matched.csv")
    pl.DataFrame({"date": [WEEKDAYS[k] for k in kept], "pnl": cum[kept]}).write_csv(root / "pnl" / "G1.csv")


def test_gap_step_guard_passes_one_day_step(tmp_path):
    _write_gap_calib(tmp_path, accumulate=False)
    pnl = load_brain(tmp_path, sessions=WEEKDAYS)["G1"].pnl
    assert pnl.height == 50 and pnl.filter(pl.col("date") == WEEKDAYS[40])["pnl"].item() == 100.0


def test_gap_step_guard_raises_on_accumulated_step(tmp_path):
    _write_gap_calib(tmp_path, accumulate=True)  # step 1100 on 2021-04-26, ~11 x the daily std
    with pytest.raises(ValueError, match=r"G1: .*2021-04-26.*after 10 missing sessions"):
        load_brain(tmp_path, sessions=WEEKDAYS)


@pytest.mark.parametrize("step", [-6, -5, -4, 0, 4, 5, 6])
def test_gap_guard_uses_sample_std_without_other_post_gap_steps(tmp_path, step):
    _write_gap_calib(tmp_path, accumulate=False)
    kept = [WEEKDAYS[i] for i in (0, 1, 3, 4, 6)]
    # The two gap rows must be excluded from the scale. The independent sample SD of [-1, 0, 1] is 1.
    daily = [-1, 0, -5, 1, step]
    path = tmp_path / "pnl" / "G1.csv"
    pl.DataFrame({"date": kept, "pnl": list(accumulate(daily))}).reverse().write_csv(path)
    limit = 5 * statistics.stdev([daily[i] for i in (0, 1, 3)])
    if abs(step) > limit:
        with pytest.raises(ValueError, match=rf"G1: .*{kept[-1]} after 1 missing sessions"):
            load_brain(tmp_path, sessions=WEEKDAYS[:7])
    else:
        loaded = load_brain(tmp_path, sessions=WEEKDAYS[:7])["G1"].pnl
        assert loaded["date"].to_list() == kept
        assert loaded["pnl"].to_list() == daily
    # The same calendar-day jumps can be exchange holidays, in which case no observation is missing.
    assert load_brain(tmp_path, sessions=kept)["G1"].pnl["pnl"].to_list() == daily


def test_gap_step_guard_non_strict_drops_with_warning_and_keeps_others(tmp_path, caplog):
    _write_gap_calib(tmp_path, accumulate=True)
    b6 = tmp_path / "batch6"
    (b6 / "pnl").mkdir(parents=True)
    (b6 / "yearly-stats").mkdir()
    pl.DataFrame({"id": ["P1", "P2"], "expression": ["close", "close"]}).write_csv(tmp_path / "batch6.csv")
    row = {f"settings.{k}": v for k, v in SETTINGS.to_brain().items()}
    pl.DataFrame([{"id": i, "is.sharpe": 1.0, "is.turnover": 0.5, "is.fitness": 1.0, **row} for i in ("P1", "P2")]
                 ).write_csv(b6 / "matched.csv")
    g = pl.read_csv(tmp_path / "pnl" / "G1.csv")  # accumulated: trips the check
    ok = pl.DataFrame({"date": WEEKDAYS, "pnl": np.cumsum([100.0 * (-1) ** k for k in range(60)])})
    g.write_csv(b6 / "pnl" / "P1.csv")
    ok.write_csv(b6 / "pnl" / "P2.csv")
    for i in ("P1", "P2"):
        pl.DataFrame({"year": [2021], "sharpe": [1.0]}).write_csv(b6 / "yearly-stats" / f"{i}.csv")
    with pytest.raises(ValueError, match="G1"):
        load_brain(tmp_path, sessions=WEEKDAYS, batches=("batch6",))
    dropped: list[str] = []
    with caplog.at_level("WARNING"):
        got = load_brain(tmp_path, sessions=WEEKDAYS, batches=("batch6",), strict=False, dropped=dropped)
    assert "G1" not in got and "P1" not in got and "P2" in got
    assert sorted(dropped) == ["G1", "P1"]
    assert sum("dropping P1" in r.message for r in caplog.records) == 1


def test_default_workers_without_psutil_is_1(monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", None)  # import psutil -> ImportError
    assert calibrate.default_workers() == 1


def test_conv_key_stable_and_distinct(tmp_path):
    candidates = grid("full") + grid("batch2") + grid("brain-full")
    assert len({conv_key(c) for c in candidates}) == len(set(candidates))
    candidate = next(c for c in candidates if c.execution_price == "vwap" and c.universe_rule.stay_in_buffer > 0)
    path = tmp_path / "conventions.yaml"
    candidate.dump(path)
    assert conv_key(Conventions.load(path)) == conv_key(candidate)
    brain_candidate = next(c for c in candidates if c.execution == "vwap" and c.universe_rule.buffer > 0)
    brain_candidate = replace(brain_candidate, pasteurize_scope="operators")
    brain_candidate.dump(path)
    assert conv_key(Conventions.load(path)) == conv_key(brain_candidate)
    assert conv_key(replace(Conventions(), pnl_lag=1)) == conv_key(Conventions())


def _fake_task(i, conv, ids):
    """Stand-in for _evaluate_task. CALIB_TEST_MODE=once: task #2 fails on its first call; always: on every call.
    Each successful call leaves a marker file (calls are visible across processes)."""
    d, mode = Path(os.environ["CALIB_TEST_DIR"]), os.environ.get("CALIB_TEST_MODE", "ok")
    if i == 2 and (mode == "always" or (mode == "once" and not (d / "failed-2").exists())):
        (d / "failed-2").write_text(str(os.getpid()))
        raise RuntimeError("boom")
    (d / f"call-{i}-{'_'.join(ids)}-{os.getpid()}").touch()
    return i, list(ids), [F(a, corr=0.5 + i / 10) for a in ids], (1.0, 2.0), 0.0, os.getpid()


def _calls(d: Path) -> set[tuple[int, str]]:
    return {(int(p.name.split("-")[1]), a) for p in d.glob("call-*") for a in p.name.split("-")[2].split("_")}


def _threads(made: list):
    def factory(**kw):
        made.append(ThreadPoolExecutor(**kw))
        return made[-1]

    return factory


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    d = tmp_path / "markers"
    d.mkdir()
    monkeypatch.setenv("CALIB_TEST_DIR", str(d))
    return d


@pytest.mark.parametrize("crash", ["first_byte", "mid_record", "missing_newline"])
def test_run_grid_resume_skips_finished_pairs(tmp_path, fake_env, crash):
    convs, ids = grid("smoke"), ["A1", "A2"]
    input_key = "test-export"
    run_file = calibrate.open_run_file(tmp_path, "smoke", resume=False, input_key=input_key)
    finished = {(conv_key(convs[0]), "A1"): F("A1", corr=0.11), (conv_key(convs[0]), "A2"): F("A2", corr=0.12),
                (conv_key(convs[1]), "A2"): F("A2", corr=0.13)}
    pending_row = json.dumps({"key": conv_key(convs[1]), "id": "A1", "fit": asdict(F("A1", corr=0.17))})
    cut = {"first_byte": 1, "mid_record": len(pending_row) // 2, "missing_newline": len(pending_row)}[crash]
    with run_file.open("a", encoding="utf-8") as out:
        for (key, aid), fit in finished.items():
            out.write(json.dumps({"key": key, "id": aid, "fit": asdict(fit)}) + "\n")
        out.write(pending_row[:cut])
    assert calibrate.open_run_file(tmp_path, "smoke", resume=True, input_key=input_key) == run_file
    assert load_checkpoint(run_file) == finished
    made: list = []
    results, _ = calibrate.run_grid(convs, ids, tmp_path, {}, tmp_path, 2, done=finished, checkpoint=run_file,
                                    task=_fake_task, executor=_threads(made))
    assert _calls(fake_env) == {(1, "A1"), (2, "A1"), (2, "A2"), (3, "A1"), (3, "A2")}  # 3 finished pairs skipped
    assert [[f.pnl_corr for f in fits] for _, fits in results] == [
        [0.11, 0.12], [pytest.approx(0.6), 0.13], [pytest.approx(0.7)] * 2, [pytest.approx(0.8)] * 2]
    saved = load_checkpoint(run_file)
    assert len(run_file.read_text(encoding="utf-8").splitlines()) == 1 + len(convs) * len(ids)
    assert saved == {(conv_key(c), fit.id): fit for c, fits in results for fit in fits}
    again, _ = calibrate.run_grid(convs, ids, tmp_path, {}, tmp_path, 2, done=saved, checkpoint=run_file,
                                 task=_fake_task, executor=_threads(made))
    assert again == results and len(made) == 1  # everything finished: no pool at all


def test_run_grid_retries_transient_failure_in_fresh_worker(tmp_path, fake_env, monkeypatch):
    monkeypatch.setenv("CALIB_TEST_MODE", "once")
    convs, ids = _four(), ["A1"]
    results, _ = calibrate.run_grid(convs, ids, tmp_path, {}, tmp_path, 1, checkpoint=tmp_path / "run.jsonl",
                                    task=_fake_task)  # real ProcessPoolExecutor
    assert [fits[0].pnl_corr for _, fits in results] == [pytest.approx(0.5 + i / 10) for i in range(4)]
    failed_pid = int((fake_env / "failed-2").read_text())
    retry_pid = int(next(fake_env.glob("call-2-*")).name.split("-")[3])
    assert retry_pid != failed_pid  # the retry ran in a fresh worker process
    assert len(load_checkpoint(tmp_path / "run.jsonl")) == 4


def test_run_grid_two_failures_fail_the_run(tmp_path, fake_env, monkeypatch):
    monkeypatch.setenv("CALIB_TEST_MODE", "always")
    convs, ids, made = _four(), ["A1"], []
    with pytest.raises(RuntimeError, match=r"#2 .*failed twice.*--resume"):
        calibrate.run_grid(convs, ids, tmp_path, {}, tmp_path, 2, checkpoint=tmp_path / "run.jsonl",
                           task=_fake_task, executor=_threads(made))
    assert len(made) == 2  # first round, then one retry round in a fresh pool
    assert {k[0] for k in load_checkpoint(tmp_path / "run.jsonl")} == {conv_key(convs[i]) for i in (0, 1, 3)}


def test_run_file_resume_picks_latest_and_drops_partial_line(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    fresh = calibrate.open_run_file(tmp_path / "a", "smoke", resume=False)
    assert fresh == tmp_path / "a" / f"{date.today().isoformat()}-smoke.jsonl" and fresh.read_text() == ""
    tmp_path = tmp_path / "b"
    old, new = tmp_path / "2026-11-30-smoke.jsonl", tmp_path / "2026-12-01-smoke.jsonl"
    line = json.dumps({"key": "k", "id": "A1", "conventions": {}, "fit": asdict(F("A1"))}) + "\n"
    old.write_text(line)
    new.write_text(line + '{"key": "k", "id": "A2", "fi')  # crash mid-write
    (tmp_path / "2026-12-02-full.jsonl").write_text(line)  # another grid size: ignored
    assert calibrate.open_run_file(tmp_path, "smoke", resume=True) == new
    assert new.read_text() == line and set(load_checkpoint(new)) == {("k", "A1")}


def test_fresh_run_preserves_distinct_checkpoints_at_the_same_timestamp(tmp_path, monkeypatch):
    day = date(2026, 7, 1)
    stamp = datetime(2026, 7, 1, 12, 34, 56)
    monkeypatch.setattr(calibrate, "date", SimpleNamespace(today=lambda: day))
    monkeypatch.setattr(calibrate, "datetime", SimpleNamespace(now=lambda: stamp))
    path = tmp_path / "2026-07-01-smoke.jsonl"
    expected = {}
    for i, inputs in enumerate(("original-export", "revised-export", None)):
        header = json.dumps({"inputs": inputs}) + "\n" if inputs is not None else ""
        aid = f"A{i}"
        row = json.dumps({"key": "k", "id": aid, "conventions": {}, "fit": asdict(F(aid))}) + "\n"
        path.write_text(header + row, encoding="utf-8")
        suffix = "" if i == 0 else f"_{i}"
        expected[f"2026-07-01-smoke.123456{suffix}.jsonl"] = (path.read_bytes(), {("k", aid): F(aid)})
        assert calibrate.open_run_file(tmp_path, "smoke", resume=False, input_key=inputs) == path
        assert path.read_text(encoding="utf-8") == header
        assert calibrate.open_run_file(tmp_path, "smoke", resume=True, input_key=inputs) == path
        assert load_checkpoint(path) == {}

    assert calibrate.open_run_file(tmp_path, "smoke", resume=False) == path  # already empty
    archives = {p.name: (p.read_bytes(), load_checkpoint(p)) for p in tmp_path.glob("*.jsonl") if p != path}
    assert archives == expected


def test_checkpoint_reads_legacy_fits_and_resumes_matching_input_headers(tmp_path):
    path = tmp_path / "2026-12-01-smoke.jsonl"
    fit = F("A1")
    fields = asdict(fit)
    del fields["local_turnover"]
    record = json.dumps({"key": "legacy", "id": fit.id, "fit": fields}) + "\n"
    path.write_text(record, encoding="utf-8")
    assert load_checkpoint(path) == {("legacy", "A1"): fit}
    path.write_text('{"inputs":"matching-export"}\n' + record, encoding="utf-8")
    assert calibrate.open_run_file(tmp_path, "smoke", resume=True, input_key="matching-export") == path
    assert load_checkpoint(path) == {("legacy", "A1"): fit}


@pytest.mark.parametrize("changed", ["brain_pnl", "lake_feature", "feature_meta", "calendar", "universe_meta", "legacy"])
def test_run_file_resume_only_reuses_fits_for_current_inputs(tmp_path, synth, changed):
    root, calib, _ = synth
    run_dir = tmp_path / "reports"
    initial_key = calibrate._checkpoint_inputs(calib, root)
    path = calibrate.open_run_file(run_dir, "smoke", resume=False,
                                   input_key=None if changed == "legacy" else initial_key)
    fit = F("A1")
    calibrate._checkpoint(path, CONV, [fit])
    if changed != "legacy":
        assert calibrate.open_run_file(run_dir, "smoke", resume=True, input_key=initial_key) == path
        assert load_checkpoint(path) == {(conv_key(CONV), "A1"): fit}
    if changed == "brain_pnl":
        pnl = calib / "pnl" / "A1.csv"
        pl.read_csv(pnl).with_columns(pl.col("pnl") * 2).write_csv(pnl)
    elif changed == "lake_feature":
        put_matrix(root, "assets", DAYS, [[1.0] * len(SECS)] * len(DAYS), SECS)
    elif changed == "feature_meta":
        meta = root / "features" / "sig" / "year=2021.meta.json"
        meta.write_text('{"kind": "VECTOR"}', encoding="utf-8")
    elif changed == "calendar":
        write_calendar(root, DAYS[:-1])
    elif changed == "universe_meta":
        meta = root / "universe" / "top3000" / "year=2021.meta.json"
        meta.write_text("{}", encoding="utf-8")
    revised_key = calibrate._checkpoint_inputs(calib, root)
    assert (revised_key == initial_key) == (changed == "legacy")
    assert calibrate.open_run_file(run_dir, "smoke", resume=True, input_key=revised_key) == path
    assert load_checkpoint(path) == {}
    (rotated,) = [p for p in run_dir.glob("*.jsonl") if p != path]
    assert load_checkpoint(rotated) == {(conv_key(CONV), "A1"): fit}


def test_process_pools_use_spawn():
    import inspect

    with calibrate._spawn_pool(max_workers=1) as ex:
        assert ex._mp_context.get_start_method() == "spawn"
        assert ex.submit(os.getpid).result() != os.getpid()
        assert ex.submit(conv_key, GRID_BASE).result() == conv_key(GRID_BASE)
    assert inspect.signature(calibrate.run_grid).parameters["executor"].default is calibrate._spawn_pool
    src = inspect.getsource(calibrate)
    assert src.count("ProcessPoolExecutor(") == 1  # only inside _spawn_pool (run's universe build uses it too)
    assert "_spawn_pool(max_workers=1)" in inspect.getsource(calibrate.run)


def test_empty_brain_pnl_loads_as_an_empty_daily_series(synth):
    _, calib, _ = synth
    (calib / "pnl" / "A1.csv").write_text("date,pnl\n", encoding="utf-8")
    out = load_brain(calib)["A1"].pnl
    assert out.is_empty() and out.schema == {"date": pl.Date, "pnl": pl.Float64}
