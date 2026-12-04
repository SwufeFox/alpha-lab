from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import date
from itertools import product

import polars as pl
import pytest

from alphalab.brain.checks import CheckLine, CheckReport
from alphalab.brain.pool.registry import Pool, PoolEntry, PoolStateError
from alphalab.sim.metrics import Metrics
from alphalab.sim.settings import SimSettings


def _m(sharpe: float = 2.0) -> Metrics:
    return Metrics(sharpe=sharpe, returns=0.1, turnover=0.3, fitness=1.5, drawdown=0.05, margin_bps=12.0,
                   long_count=900.0, short_count=880.0, days=2500)


def _pnl(n: int = 5) -> pl.DataFrame:
    return pl.DataFrame({"date": [date(2020, 1, d + 1) for d in range(n)], "pnl": [float(i) * 1.5 for i in range(n)]})


def _checks() -> CheckReport:
    return CheckReport(lines=[CheckLine("sharpe", True, 2.0, 1.58, "ok"), CheckLine("ladder", False, None, None, "bad")],
                       passed=False, status="bad")


def _add(pool: Pool, expr: str = "rank(close)", settings: SimSettings | None = None) -> str:
    return pool.add_candidate(expr, settings or SimSettings(), "why", ["close"], "card1", _pnl(), _pnl(3),
                              _m(2.0), _m(1.0), _checks(), 17)


def test_add_and_get_roundtrip(tmp_path):
    pool = Pool(tmp_path)
    s = SimSettings(decay=4, neutralization="SECTOR")
    pid = _add(pool, "rank(close)", s)
    assert pid == "P000001"
    e = pool.get(pid)
    assert isinstance(e, PoolEntry)
    assert (e.expression, e.rationale, e.fields, e.card_id) == ("rank(close)", "why", ["close"], "card1")
    assert e.settings == s and isinstance(e.settings, SimSettings)
    assert e.status == "candidate" and e.trial_count == 17
    assert e.is_metrics == _m(2.0) and e.os_metrics == _m(1.0)
    assert e.checks == _checks()
    assert e.max_corr is None and e.max_corr_id is None and e.feedback is None
    assert e.created_at
    assert _add(pool, "rank(open)") == "P000002"
    with pytest.raises(KeyError):
        pool.get("P999999")


def test_persists_across_instances(tmp_path):
    pid = _add(Pool(tmp_path))
    assert Pool(tmp_path).get(pid).expression == "rank(close)"


def test_dedup_same_expr_settings(tmp_path):
    pool = Pool(tmp_path)
    a = _add(pool, "rank(close)")
    assert _add(pool, " rank( close )\n") == a
    assert _add(pool, "rank(close)", SimSettings(decay=3)) != a
    assert len(pool.members({"candidate"})) == 2


def test_dedup_ignores_only_date_settings_and_expression_spacing(tmp_path):
    pool = Pool(tmp_path)
    original = SimSettings()
    pid = _add(pool, settings=original)
    for start, end, expression in product(
        ("2014-01-01", "2019-01-01"), ("2023-12-31", "2020-12-31"), ("rank(close)", " rank( close )\n")
    ):
        assert _add(pool, expression, replace(original, startDate=start, endDate=end)) == pid

    changes = {"region": "EUR", "universe": "TOP1000", "delay": 0, "decay": 2, "neutralization": "INDUSTRY",
               "truncation": 0.1, "pasteurization": "OFF", "nanHandling": "ON", "unitHandling": "OFF"}
    different = [_add(pool, settings=replace(original, startDate="2019-01-01", **{key: value}))
                 for key, value in changes.items()]
    different.append(_add(pool, "rank(open)"))
    assert len(set([pid, *different])) == len(changes) + 2
    assert pool.get(pid).settings == original


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Pre-e9eee03 keys still include the simulation dates")
def test_dedup_reuses_a_readable_legacy_pool_row(tmp_path):
    pool = Pool(tmp_path)
    settings = SimSettings(startDate="2019-01-01", endDate="2020-12-31")
    pid = _add(pool, settings=settings)
    # Restore the exact pre-e9eee03 key on an otherwise unchanged, readable pool row.
    settings_hash = hashlib.sha1(json.dumps(settings.to_brain(), sort_keys=True).encode()).hexdigest()
    legacy = hashlib.sha1(f"rank(close){settings_hash}".encode()).hexdigest()
    with closing(sqlite3.connect(pool.db_path)) as conn, conn:
        conn.execute("UPDATE alphas SET dedup_key = ?", (legacy,))
    reopened = Pool(tmp_path)
    if reopened.get(pid).settings != settings or not reopened.pnl(pid, "IS").equals(_pnl()):
        pytest.fail("The pre-fix row must remain readable")
    assert _add(reopened, settings=SimSettings()) == pid


def test_illegal_transition_raises(tmp_path):
    pool = Pool(tmp_path)
    pid = _add(pool)
    with pytest.raises(PoolStateError):
        pool.set_status(pid, "handed_off")
    with pytest.raises(PoolStateError):
        pool.set_status(pid, "bogus")
    for st in ("pooled", "handed_off", "brain_checked", "submitted"):
        pool.set_status(pid, st)
        assert pool.get(pid).status == st
    pool.set_status(pid, "rejected")  # any -> rejected
    with pytest.raises(PoolStateError):
        pool.set_status(pid, "pooled")


def test_pnl_roundtrip(tmp_path):
    pool = Pool(tmp_path)
    pid = _add(pool)
    assert pool.pnl(pid, "IS").equals(_pnl())
    assert pool.pnl(pid, "OS").equals(_pnl(3))
    assert (tmp_path / "pnl" / f"{pid}_IS.parquet").exists()


def test_members_filter(tmp_path):
    pool = Pool(tmp_path)
    a, b, c = _add(pool, "a"), _add(pool, "b"), _add(pool, "c")
    pool.set_status(a, "pooled")
    pool.set_status(b, "rejected")
    assert [e.pool_id for e in pool.members({"pooled"})] == [a]
    assert [e.pool_id for e in pool.members({"pooled", "candidate"})] == [a, c]
    assert pool.members(set()) == []


def test_record_feedback(tmp_path):
    pool = Pool(tmp_path)
    pid = _add(pool)
    pool.record_feedback(pid, "abc", 1.7, 1.1, 0.3, {"X": "PASS"}, True, "manual")
    fb = pool.get(pid).feedback
    assert fb["brain_alpha_id"] == "abc" and fb["sharpe"] == 1.7 and fb["source"] == "manual"
    assert fb["checks"] == {"X": "PASS"} and fb["prod_corr_passed"] is True
    with pytest.raises(KeyError):
        pool.record_feedback("P999999", None, None, None, None, None, None, "api")


def test_default_root_and_backup(tmp_path):
    class FakeLake:
        def __init__(self):
            self.puts: dict[str, bytes] = {}

        def local_path(self, key):
            return tmp_path / "store" / "lake" / key

        def put_file(self, local, key):
            self.puts[key] = local.read_bytes()

    lake = FakeLake()
    pool = Pool(client=lake)
    assert pool.root == tmp_path / "store" / "lake" / "alphalab" / "pool"
    pid = _add(pool)
    pool.backup(lake)
    assert set(lake.puts) == {"alphalab/pool/pool.db", f"alphalab/pool/pnl/{pid}_IS.parquet",
                              f"alphalab/pool/pnl/{pid}_OS.parquet"}
    # uploaded DB is a consistent, openable copy
    copy = tmp_path / "copy.db"
    copy.write_bytes(lake.puts["alphalab/pool/pool.db"])
    assert sqlite3.connect(copy).execute("select count(*) from alphas").fetchone()[0] == 1


def test_set_correlation_roundtrip(tmp_path):
    pool = Pool(tmp_path)
    pid = _add(pool)
    pool.set_correlation(pid, 0.42, "P000007")
    e = pool.get(pid)
    assert (e.max_corr, e.max_corr_id) == (0.42, "P000007")
    pool.set_correlation(pid, None, None)
    e = pool.get(pid)
    assert e.max_corr is None and e.max_corr_id is None
    with pytest.raises(KeyError):
        pool.set_correlation("P999999", 0.1, None)
