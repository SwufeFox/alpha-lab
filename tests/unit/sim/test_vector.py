"""VECTOR fields: store kind / load_vector, the engine guard, vec_avg / vec_sum on lists with nulls."""

import json
from dataclasses import replace
from datetime import date

import polars as pl
import pytest

from alphalab.dsl.operators.vector import vec_avg, vec_sum
from alphalab.sim.engine import simulate
from alphalab.sim.expr import vector_misuse
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore
from tests.unit.sim.conftest import put_matrix, put_universe, write_calendar

D = [date(2021, 1, 4), date(2021, 1, 5), date(2021, 1, 6), date(2021, 1, 7)]
SECS = (1, 2, 3)
CONV = Conventions(booksize=100.0, excluded_windows=())
N = None


def S(**kw) -> SimSettings:
    base = dict(startDate="2021-01-04", endDate="2021-01-07", delay=0, truncation=1.0, neutralization="NONE")
    return SimSettings(**{**base, **kw})


def put_vector(root, field, rows, year=2021, secs=SECS):
    """rows: per date a list (one entry per sec) of lists / None; writes a VECTOR year file + meta."""
    cols = {str(s): pl.Series(str(s), [r[i] for r in rows], dtype=pl.List(pl.Float64)) for i, s in enumerate(secs)}
    d = root / "features" / field
    d.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"date": D[: len(rows)], **cols}).write_parquet(d / f"year={year}.parquet")
    (d / f"year={year}.meta.json").write_text(json.dumps({"field": field, "year": year, "kind": "VECTOR"}))


@pytest.fixture
def store(tmp_path):
    write_calendar(tmp_path, D)
    put_matrix(tmp_path, "returns", D, [[0.0] * 3] * 4, SECS)
    put_matrix(tmp_path, "close", D, [[1.0, 2.0, 3.0]] * 4, SECS)
    put_universe(tmp_path, "top3000", [(d, s) for d in D for s in SECS])
    put_vector(tmp_path, "vf", [
        [[1.0, 3.0], [2.0], [N]],
        [[2.0, 4.0], [], [5.0, N]],
        [[3.0], [6.0, 8.0], [1.0]],
        [[4.0, 6.0], [1.0], [2.0]],
    ])
    return FeatureStore(tmp_path)


def test_vector_field_outside_vec_op_raises(store):
    for e in ("rank(vf)", "vec_avg(vf) + vf", "vec_avg(close) * vf", "vec_avg(x=vf)"):
        with pytest.raises(ValueError, match="VECTOR field vf must be wrapped in vec_avg or vec_sum"):
            simulate(e, S(), store, CONV)
    res = simulate("rank(vec_avg(vf))", S(), store, CONV)
    assert res.weights.height == 4
    assert simulate("rank(ops.vec_avg(vf))", S(), store, CONV).weights.equals(res.weights)
    rebound = simulate("x = vec_sum(vf); vf = close; x + vf", S(), store, CONV)
    assert rebound.weights.equals(simulate("vec_sum(vf) + close", S(), store, CONV).weights)
    assert vector_misuse("vec_sum(vf)", {"vf"}) is None
    assert vector_misuse("rank(vec_avg(vf)) + close", {"vf"}) is None
    assert vector_misuse("rank(vf)", {"vf"}) == "vf"
    assert vector_misuse("rank(vf)", set()) is None


def test_vec_avg_and_vec_sum_on_lists_with_nulls():
    import math

    nan = float("nan")
    df = pl.DataFrame({
        "date": list(range(1, 12)),
        "a": pl.Series(
            [
                [1.0, 3.0],
                [],
                [None],
                [None, None],
                None,
                [2.0, None],
                [0.0],
                [1.0, -1.0],
                [nan],
                [1.0, nan],
                [None, nan],
            ],
            dtype=pl.List(pl.Float64),
        ),
        "b": pl.Series(
            [
                [10.0, 20.0],
                [None, None],
                None,
                [],
                [0.0, None],
                [-2.0, 2.0, None],
                [5.0],
                [None, 4.0],
                [2.0, 4.0],
                [nan, 3.0],
                [0.0, 0.0],
            ],
            dtype=pl.List(pl.Float64),
        ),
    })

    avg = vec_avg(df)
    total = vec_sum(df)
    assert avg.columns == ["date", "a", "b"]
    assert total.columns == ["date", "a", "b"]
    assert avg.schema["a"] == pl.Float64 and avg.schema["b"] == pl.Float64
    assert total.schema["a"] == pl.Float64 and total.schema["b"] == pl.Float64

    assert avg["a"].to_list()[:8] == [2.0, None, None, None, None, 2.0, 0.0, 0.0]
    assert all(math.isnan(v) for v in avg["a"].to_list()[8:])
    assert total["a"].to_list()[:8] == [4.0, None, None, None, None, 2.0, 0.0, 0.0]
    assert all(math.isnan(v) for v in total["a"].to_list()[8:])

    assert avg["b"].to_list()[:9] == [15.0, None, None, None, 0.0, 0.0, 5.0, 4.0, 3.0]
    assert math.isnan(avg["b"][9]) and avg["b"][10] == 0.0
    assert total["b"].to_list()[:9] == [30.0, None, None, None, 0.0, 0.0, 5.0, 4.0, 6.0]
    assert math.isnan(total["b"][9]) and total["b"][10] == 0.0

    int_df = pl.DataFrame({
        "date": [1, 2, 3, 4, 5, 6],
        "i": pl.Series([[1, 3], [], [None, None], None, [2, None], [1, -1]], dtype=pl.List(pl.Int64)),
    })
    int_avg = vec_avg(int_df)
    int_sum = vec_sum(int_df)
    assert int_avg.schema["i"] == pl.Float64
    assert int_sum.schema["i"] == pl.Int64
    assert int_avg["i"].to_list() == [2.0, None, None, None, 2.0, 0.0]
    assert int_sum["i"].to_list() == [4, None, None, None, 2, 0]


def test_load_vector_aligns_like_load_and_load_rejects_vector(store):
    start, end = D[0], D[-1]
    v = store.load_vector("vf", start, end)
    m = store.load("close", start, end)
    assert v.columns == m.columns and v["date"].to_list() == m["date"].to_list()
    assert v.schema["1"] == pl.List(pl.Float64)
    assert v["1"].to_list() == [[1.0, 3.0], [2.0, 4.0], [3.0], [4.0, 6.0]]
    assert store.kind("vf") == "VECTOR" and store.kind("close") == "MATRIX"
    with pytest.raises(TypeError, match="VECTOR"):
        store.load("vf", start, end)
    # Align to the sessions requested within a partition.
    sub = store.load_vector("vf", D[1], D[2])
    assert sub["date"].to_list() == D[1:3] and sub["2"].to_list() == [[], [6.0, 8.0]]

    next_day = date(2022, 1, 3)
    write_calendar(store.root, [*D, next_day])
    put_universe(store.root, "top3000", [(next_day, 1), (next_day, 4)])
    missing = FeatureStore(store.root).load_vector("vf", D[-1], next_day)
    assert missing.columns == ["date", "1", "2", "3", "4"]
    assert missing["date"].to_list() == [D[-1], next_day]
    assert missing["1"].to_list() == [[4.0, 6.0], None]
    assert missing["4"].dtype == pl.List(pl.Float64) and missing["4"].to_list() == [None, None]


def test_vector_inputs_shift_and_mask(tmp_path):
    write_calendar(tmp_path, D)
    put_matrix(tmp_path, "returns", D, [[0.0] * 3] * 4, SECS)
    put_universe(tmp_path, "top3000", [(d, s) for d in D for s in SECS if not (s == 3 and d == D[2])])
    put_vector(tmp_path, "vf", [[[1.0], [2.0], [3.0]], [[1.0], [2.0], [4.0]], [[1.0], [2.0], [5.0]], [[1.0], [2.0], [6.0]]])
    store = FeatureStore(tmp_path)
    # delay 1: row i sees vec_sum of row i-1; no masking effects at row 2 for sec 3 (member False there)
    res = simulate("vec_sum(vf)", S(delay=1, truncation=0.0), store, CONV)
    assert res.weights["3"].to_list() == [0.0, pytest.approx(3 / 6 * 100), 0.0, pytest.approx(5 / 8 * 100)]

    expr = "ts_delay(vec_sum(vf), 1)"
    masked_input = simulate(expr, S(truncation=0.0), store, CONV)
    masked_operator = simulate(expr, S(truncation=0.0), store, replace(CONV, pasteurize_scope="operators"))
    # Sec 3 rejoins on the last day. Its previous vector remains available under operator scope.
    assert masked_input.weights["3"][-1] == 0.0
    assert masked_operator.weights["3"][-1] == pytest.approx(5 / 8 * 100)


def test_fit_scores_a_vector_probe(tmp_path):
    """``_fit`` (``alab fields score``) on a VECTOR probe: the missing-data check reads the field with load_vector
    (``load`` raises TypeError for VECTOR fields); a field whose lists are all null is missing."""
    import numpy as np

    from alphalab.sim import calibrate
    from alphalab.sim.metrics import metrics, yearly

    rng = np.random.default_rng(3)
    write_calendar(tmp_path, D)
    put_matrix(tmp_path, "returns", D, (0.02 * rng.normal(size=(4, 3))).tolist(), SECS)
    put_universe(tmp_path, "top3000", [(d, s) for d in D for s in SECS])
    put_vector(tmp_path, "vf", [[[1.0, 3.0], [2.0], [5.0]], [[2.0], [6.0, 1.0], [5.0]], [[9.0], [1.0], [2.0]],
                                [[4.0, 6.0], [1.0], [8.0]]])
    put_vector(tmp_path, "vnull", [[N, N, N]] * 4)
    store = FeatureStore(tmp_path)
    settings = S(truncation=0.0)
    res = simulate("rank(vec_avg(vf))", settings, store, CONV)
    m, y = metrics(res), yearly(res)
    b = calibrate.BrainAlpha("F001", "rank(vec_avg(vf))", settings, m.sharpe, m.turnover, m.fitness,
                             dict(zip(y["year"], y["sharpe"])), res.pnl.select("date", "pnl"))
    fit = calibrate._fit(b, CONV, store)
    assert fit.missing == () and fit.pnl_corr == pytest.approx(1.0)
    empty = calibrate._fit(calibrate.BrainAlpha("F002", "rank(vec_avg(vnull))", settings, 0.0, 0.0, 0.0, {},
                                                res.pnl.select("date", "pnl")), CONV, store)
    assert empty.missing == ("vnull",)
