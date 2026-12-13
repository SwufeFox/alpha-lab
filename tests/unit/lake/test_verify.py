import json
from datetime import date, timedelta
from itertools import product
from types import SimpleNamespace

import polars as pl
import pytest

from alphalab.lake import verify
from alphalab.lake.sessions import DSF_PREFIX
from alphalab.lake.verify import (
    check_taq,
    check_theta,
    check_wrds,
    extend_sessions,
    spot_check_volume,
)


def _days(start: date, n: int) -> list[date]:
    return [start + timedelta(days=i) for i in range(n)]


def _fails(checks):
    return [c for c in checks if c.status == "FAIL"]


def test_wrds_missing_manifest_fails():
    plans = {"plan": {"tasks": [{"schema": "a", "table": "b"}, {"schema": "a", "table": "c"}]}}
    keys = {"data/wrds_us/a/b/_manifest.json"}
    fails = _fails(check_wrds(plans, keys, set()))
    assert len(fails) == 1
    assert "a.c" in fails[0].detail
    assert "a.b" not in fails[0].detail


def test_wrds_known_denied_is_warn():
    plans = {"plan": {"tasks": [{"schema": "x", "table": "y"}]}}
    checks = check_wrds(plans, set(), {"x.y"})
    assert not _fails(checks)
    assert any(c.status == "WARN" and "x.y" in c.detail for c in checks)


def test_taq_gap_reported_as_ranges():
    sessions = _days(date(2015, 3, 1), 10)
    missing = set(_days(date(2015, 3, 2), 3))
    fails = _fails(check_taq(sessions, set(sessions) - missing))
    assert len(fails) == 1
    assert "2015-03-02→2015-03-04" in fails[0].detail


def test_taq_complete_passes():
    sessions = _days(date(2015, 3, 1), 3)
    checks = check_taq(sessions, set(sessions))
    assert checks and all(c.status == "PASS" for c in checks)


def test_theta_requires_both_tables_all_tiers():
    sessions = _days(date(2025, 10, 1), 2)
    full = {(t, d, k) for t in ("greeks_eod", "open_interest") for d in sessions for k in (1, 2, 3)}
    assert not _fails(check_theta(sessions, full))
    # drop one tier of one table on one day
    partial = full - {("open_interest", sessions[1], 2)}
    fails = _fails(check_theta(sessions, partial))
    assert len(fails) == 1
    assert "open_interest" in fails[0].detail and "tier=2" in fails[0].detail
    assert "greeks_eod" not in fails[0].detail
    # a whole table missing
    only_greeks = {u for u in full if u[0] == "greeks_eod"}
    assert _fails(check_theta(sessions, only_greeks))


def test_spot_check_tolerance():
    d = date(2010, 1, 4)
    crsp = {("AAPL", d): 1_000_000}
    assert not _fails(spot_check_volume({("AAPL", d): 1_029_000}, crsp))
    assert _fails(spot_check_volume({("AAPL", d): 1_031_000}, crsp))


def test_spot_check_missing_taq_daily_warns():
    d = date(2010, 1, 4)
    checks = spot_check_volume({}, {("AAPL", d): 1})
    assert [c.status for c in checks] == ["WARN"]
    assert "taq_daily not built" in checks[0].detail


def test_extend_sessions_tail_skips_holidays():
    out = extend_sessions([date(2026, 11, 19), date(2026, 11, 20)])
    tail = [d for d in out if d > date(2026, 11, 20)]
    expected = [date(2026, 11, d) for d in (23, 24, 25, 27, 30)] + [
        date(2026, 12, d) for d in (1, 2, 3, 4, 7, 8)
    ]
    assert tail == expected
    assert date(2026, 11, 26) not in out


def test_empty_sessions_fail():
    assert [c.status for c in check_taq([], set())] == ["FAIL"]
    assert {c.status for c in check_theta([], set())} == {"FAIL"}


def test_post_crsp_gap_detected_by_taq_tail():
    crsp = [date(2026, 10, 29), date(2026, 10, 30)]
    manifests = set(crsp) | {date(2026, 11, 4), date(2026, 11, 5)}
    expected = extend_sessions(crsp, end=max(manifests))
    fails = _fails(check_taq(expected, manifests))
    assert len(fails) == 1
    assert "2026-11-02→2026-11-03" in fails[0].detail


def _plan(n: int) -> list:
    return [("AAPL", date(2010 + i, 1, 4)) for i in range(n)]


def test_spot_check_reports_evaluated_and_skipped_counts():
    plan = _plan(10)
    crsp = {k: 1_000 for k in plan}
    taq = {k: 1_000 for k in plan[:9]}  # one point without TAQ: 9/10 = 90% evaluable
    [c] = spot_check_volume(taq, crsp, planned=plan)
    assert c.status == "PASS" and "9/10 planned points evaluated, 1 skipped" in c.detail
    assert "AAPL 2019-01-04" in c.detail  # the skipped point is named


def test_spot_check_fails_when_under_80pct_evaluable():
    plan = _plan(10)
    crsp = {k: 1_000 for k in plan[:7]}  # CRSP could not resolve 3 points: they are skipped, not ignored
    taq = {k: 1_000 for k in plan}
    [c] = spot_check_volume(taq, crsp, planned=plan)
    assert c.status == "FAIL" and "7/10 planned points evaluated, 3 skipped" in c.detail and "80%" in c.detail
    [ok] = spot_check_volume(taq, {k: 1_000 for k in plan[:8]}, planned=plan)
    assert ok.status == "PASS"  # exactly 80% is enough
    [zero] = spot_check_volume(taq, {k: 0 for k in plan}, planned=plan)  # zero CRSP volume is not evaluable
    assert zero.status == "FAIL"


@pytest.mark.parametrize("have_calendar", [False, True])
def test_local_report_checks_post_crsp_tails_and_empty_calendar(tmp_path, monkeypatch, capsys, have_calendar):
    day = date(2026, 10, 30)
    next_manifest = date(2026, 11, 4)
    symbols = {(symbol, day): 100 for symbol in verify.SPOT_SYMBOLS}
    if have_calendar:
        nested = tmp_path / DSF_PREFIX / "year=2026"
        nested.mkdir(parents=True)
        pl.DataFrame({"dlycaldt": [day, day]}).write_parquet(nested / "part-0.parquet")

    class Lake:
        def read_json(self, key):
            return {"tasks": [{"schema": "test", "table": "bars"}]}

        def list_keys(self, prefix):
            if prefix == verify.TAQ_MANIFEST_PREFIX:
                keys = [f"{prefix}date={session}.json" for session in (day, next_manifest)]
            elif prefix == verify.THETA_MANIFEST_PREFIX:
                keys = [f"{prefix}{table}/date={session}/tier={tier}.json"
                        for session in extend_sessions([day]) for table in verify.THETA_TABLES
                        for tier in verify.THETA_TIERS
                        if (table, session, tier) != ("open_interest", verify.THETA_END, 3)]
            else:
                keys = ["data/wrds_us/test/bars/_manifest.json"]
            return [SimpleNamespace(key=key) for key in keys]

        def mirror(self, prefix, suffixes):
            assert prefix == DSF_PREFIX and suffixes == (".parquet",)
            return tmp_path / prefix

        def local_path(self, key):
            return tmp_path / key

    monkeypatch.setattr(verify.LakeClient, "from_env", Lake)
    monkeypatch.setattr(verify, "_load_taq_daily_vol", lambda client, dates: symbols)
    monkeypatch.setattr(verify, "_load_crsp_vol", lambda client, dates: symbols)
    assert verify.cli_verify(upload=False) == 1
    path, = (tmp_path / verify.REPORT_PREFIX).glob("verify_*.json")
    failed = [row for row in json.loads(path.read_bytes()) if row["status"] == "FAIL"]
    by_name = {row["name"]: row["detail"] for row in failed}
    if have_calendar:
        assert set(by_name) == {"taq:bars_1m", "theta:open_interest"}
        assert "2026-11-02→2026-11-03" in by_name["taq:bars_1m"]
        assert str(verify.THETA_END) in by_name["theta:open_interest"] and "tier=3" in by_name["theta:open_interest"]
    else:
        assert set(by_name) == {"crsp:sessions", "taq:bars_1m", "theta:greeks_eod", "theta:open_interest"}
        assert all("no expected sessions" in detail for name, detail in by_name.items() if name != "crsp:sessions")
    assert "[FAIL] taq:bars_1m" in capsys.readouterr().out

    (tmp_path / ".git").mkdir()
    with pytest.raises(ValueError, match="inside the git checkout"):
        verify.run_verify(Lake(), upload=False)


def test_spot_check_counts_and_threshold_for_every_five_point_plan():
    plan = _plan(5)
    # 5**5 assignments of (TAQ, CRSP) volume, including the exact tolerance boundary.
    values = ((103, 100), (104, 100), (None, 100), (100, None), (100, 0))
    outside = ("NOT_PLANNED", plan[0][1])
    for states in product(values, repeat=len(plan)):
        taq = {point: t for point, (t, _) in zip(plan, states, strict=True) if t is not None}
        crsp = {point: c for point, (_, c) in zip(plan, states, strict=True) if c is not None}
        taq[outside], crsp[outside] = 0, 100
        evaluated = sum(pair in values[:2] for pair in states)
        should_pass = evaluated >= 4 and values[1] not in states
        [check] = spot_check_volume(taq, crsp, planned=[*reversed(plan), plan[0]])
        assert check.status == ("PASS" if should_pass else "FAIL"), states
        assert f"{evaluated}/5 planned points evaluated, {5 - evaluated} skipped" in check.detail, states
