from datetime import date

import polars as pl
import pytest

from alphalab.build.vwap_coverage import check_vwap

DAY = date(2024, 1, 2)
NEXT_DAY = date(2024, 1, 3)
PANEL_SCHEMA = {
    "date": pl.Date, "sec_id": pl.Int64, "close": pl.Float64, "volume": pl.Float64,
    "vwap_rth": pl.Float64, "vwap_all": pl.Float64,
}


def _write(root, source, frame, year=2024):
    path = root / source / f"year={year}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)


def _members(root, rows):
    _write(root, "universe/top3000", pl.DataFrame(rows, schema={"date": pl.Date, "sec_id": pl.Int64}, orient="row"))


def _panel(root, rows, year=2024):
    _write(root, "panel/equity_daily", pl.DataFrame(rows, schema=PANEL_SCHEMA, orient="row"), year)


def _feature(root, dates, **values):
    _write(root, "features/vwap", pl.DataFrame({"date": dates, **values}, schema_overrides=dict.fromkeys(values, pl.Float64)))


def _checks(root, years=None):
    return {check.name: check for check in check_vwap(root, years)}


def test_reports_normal_trade_and_all_member_denominators(tmp_path):
    _members(tmp_path, [(DAY, sec_id) for sec_id in range(1, 8)])
    _panel(tmp_path, [
        (DAY, 1, 10, 100, 11, 12),
        (DAY, 2, 10, 100, float("inf"), None),
        (DAY, 3, None, 100, None, None),
        (DAY, 4, 10, 0, None, None),
        (DAY, 6, float("nan"), 100, None, None),
        (DAY, 7, 10, 100, 0, None),
    ])
    _feature(tmp_path, [DAY], **{
        "1": [11], "2": [float("inf")], "3": [None], "4": [None], "6": [None], "7": [0],
    })
    _panel(tmp_path, [], year=2009)

    checks = _checks(tmp_path)
    assert set(checks) == {"vwap:2024:coverage", "vwap:2024:null_close", "vwap:2024:pv1"}
    assert all(check.status == "PASS" for check in checks.values())
    detail = checks["vwap:2024:coverage"].detail
    assert "panel 1/3 (33.33%) and pv1 1/3 (33.33%)" in detail
    assert "1 have no panel row and 1 have a null close" in detail
    assert "1/7 (14.29%)" in detail


@pytest.mark.parametrize("panel_rows, feature_value, expected", [
    ([], None, "0/0 (no observations)"),
    ([(DAY, 1, 10, 100, None, None)], None, "0/1 (0.00%)"),
])
def test_absent_observations_and_zero_coverage_fail(tmp_path, panel_rows, feature_value, expected):
    _members(tmp_path, [(DAY, 1)])
    _panel(tmp_path, panel_rows)
    _feature(tmp_path, [DAY], **{"1": [feature_value]})

    coverage = _checks(tmp_path)["vwap:2024:coverage"]
    assert coverage.status == "FAIL"
    assert expected in coverage.detail


def test_missing_partitions_and_empty_discovery_fail(tmp_path):
    assert _checks(tmp_path)["vwap:years"].status == "FAIL"
    _members(tmp_path, [(DAY, 1)])
    _panel(tmp_path, [(DAY, 1, 10, 100, 11, 12)])

    checks = _checks(tmp_path, iter([2025, 2024, 2024]))
    assert list(checks) == ["vwap:2024:partitions", "vwap:2025:partitions"]
    assert all(check.status == "FAIL" for check in checks.values())
    assert "features/vwap/year=2024.parquet" in checks["vwap:2024:partitions"].detail
    assert "universe/top3000/year=2025.parquet" in checks["vwap:2025:partitions"].detail


def test_stale_pv1_and_null_close_leak_outside_top3000_fail(tmp_path):
    _members(tmp_path, [(DAY, 1), (DAY, 3)])
    _panel(tmp_path, [(DAY, 1, 10, 100, 11, 12), (DAY, 2, None, None, None, 12)])
    _feature(tmp_path, [DAY], **{"1": [12], "3": [13]})

    checks = _checks(tmp_path)
    assert checks["vwap:2024:coverage"].status == "PASS"
    assert checks["vwap:2024:null_close"].status == "FAIL"
    assert "1/1 null-close rows" in checks["vwap:2024:null_close"].detail
    assert checks["vwap:2024:pv1"].status == "FAIL"
    assert "2/2 TOP3000 rows differ" in checks["vwap:2024:pv1"].detail


@pytest.mark.parametrize("dates", [[DAY], [DAY, NEXT_DAY]])
def test_missing_feature_axes_fail_even_if_expected_value_is_null(tmp_path, dates):
    _members(tmp_path, [(DAY, 1), (NEXT_DAY, 1), (DAY, 2)])
    _panel(tmp_path, [(DAY, 1, 10, 100, 11, 12), (NEXT_DAY, 1, 10, 100, None, None),
                      (DAY, 2, 10, 100, None, None)])
    _feature(tmp_path, dates, **{"1": [11] + [None] * (len(dates) - 1)})

    parity = _checks(tmp_path)["vwap:2024:pv1"]
    assert parity.status == "FAIL"
    assert f"{3 - len(dates)} missing feature cells" in parity.detail
