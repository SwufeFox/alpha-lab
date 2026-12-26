import datetime as dt
import json
from zoneinfo import ZoneInfo

import polars as pl

from alphalab.build import features_anl4 as f
from alphalab.fields.field_map import FieldSpec

D = dt.date
NY, UTC = ZoneInfo("America/New_York"), dt.timezone.utc


def _cal(start=D(2019, 1, 1), end=D(2021, 12, 31)) -> list[dt.date]:
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


CAL = _cal()


def avail(key: dt.date) -> dt.datetime:
    d = key + dt.timedelta(days=1)
    while d.weekday() >= 5:
        d += dt.timedelta(days=1)
    return dt.datetime(d.year, d.month, d.day, tzinfo=NY).astimezone(UTC)


def frame(rows, schema, key):
    rows = [{**r, "source": "ibes", "available_at": avail(r[key])} for r in rows]
    full = {**schema, "source": pl.String, "available_at": pl.Datetime("us", "UTC")}
    return pl.DataFrame(rows, schema=full).lazy()


def cons(*rows):
    schema = {"sec_id": pl.Int64, "measure": pl.String, "fpi": pl.String, "statpers": pl.Date, "fpedats": pl.Date,
              "meanest": pl.Float64, "medest": pl.Float64, "highest": pl.Float64, "lowest": pl.Float64,
              "stdev": pl.Float64, "numest": pl.Int64, "numup": pl.Int64, "numdown": pl.Int64}
    return frame([{"sec_id": 1, "measure": "EPS", **r} for r in rows], schema, "statpers")


def acts(*rows):
    schema = {"sec_id": pl.Int64, "measure": pl.String, "pdicity": pl.String, "pends": pl.Date,
              "anndats": pl.Date, "value": pl.Float64}
    return frame([{"sec_id": 1, "measure": "EPS", "pdicity": "ANN", **r} for r in rows], schema, "anndats")


def guid(*rows):
    schema = {"sec_id": pl.Int64, "measure": pl.String, "pdicity": pl.String, "prd_yr": pl.Int64,
              "prd_mon": pl.Int64, "anndats": pl.Date, "val_1": pl.Float64, "val_2": pl.Float64}
    return frame([{"sec_id": 1, "measure": "EPS", "pdicity": "ANN", "val_2": None, **r} for r in rows], schema, "anndats")


def det(*rows):
    schema = {"sec_id": pl.Int64, "measure": pl.String, "fpi": pl.String, "analys": pl.String,
              "estimator": pl.String, "anndats": pl.Date, "fpedats": pl.Date, "value": pl.Float64}
    return frame([{"sec_id": 1, "measure": "EPS", "fpi": "1", "estimator": "BRK", "fpedats": D(2020, 12, 31), **r}
                  for r in rows], schema, "anndats")


def empty(name):
    return {"consensus": cons, "actuals": acts, "guidance": guid, "detail": det}[name]()


def est(**tables):
    return {n: tables.get(n, empty(n)) for n in ("consensus", "actuals", "guidance", "detail")}


def spec(fid, family, **params):
    return FieldSpec(fid, "analyst4", "MATRIX", family, params, ("unvalidated",))


def build(tmp_path, e, specs, years=range(2020, 2022)):
    return f.build_anl4(e, specs, CAL, tmp_path, years)


def read(tmp_path, field, year) -> pl.DataFrame:
    return pl.read_parquet(tmp_path / field / f"year={year}.parquet")


def at(df, d, sec=1):
    return df.filter(pl.col("date") == d)[str(sec)].item()


def test_consensus_carries_forward_and_goes_stale(tmp_path):
    e = est(consensus=cons(
        {"fpi": "1", "statpers": D(2020, 3, 19), "fpedats": D(2020, 12, 31), "meanest": 1.5, "numest": 4},
        {"fpi": "1", "statpers": D(2020, 5, 21), "fpedats": D(2020, 12, 31), "meanest": 1.7, "numest": 5},
    ))
    out = build(tmp_path, e, [spec("est_eps", "ibes_stat", measure="EPS", fpi=1, stat="mean"),
                              spec("est_n", "ibes_stat", measure="EPS", fpi=1, stat="number")], years=range(2020, 2021))
    assert out == ["est_eps", "est_n"]
    df = read(tmp_path, "est_eps", 2020)
    assert at(df, D(2020, 3, 19)) is None  # usable from the next session
    assert at(df, D(2020, 3, 20)) == 1.5
    assert at(df, D(2020, 5, 21)) == 1.5
    assert at(df, D(2020, 5, 22)) == 1.7
    # statpers 2020-05-21 + 120 days = 2020-09-18 (a Friday): last day shown
    assert at(df, D(2020, 9, 18)) == 1.7
    assert at(df, D(2020, 9, 21)) is None
    assert at(read(tmp_path, "est_n", 2020), D(2020, 6, 1)) == 5.0
    meta = json.loads((tmp_path / "est_eps" / "year=2020.meta.json").read_text())
    assert meta["kind"] == "MATRIX" and meta["dataset"] == "analyst4" and "rule" in meta


def test_fy1_rolls_after_actual(tmp_path):
    e = est(
        consensus=cons(
            {"fpi": "1", "statpers": D(2020, 12, 17), "fpedats": D(2020, 12, 31), "meanest": 1.0},
            {"fpi": "2", "statpers": D(2020, 12, 17), "fpedats": D(2021, 12, 31), "meanest": 2.0},
            # security 2: no actual; FY1 rolls at fpedats + 120 days (2021-04-30)
            {"sec_id": 2, "fpi": "1", "statpers": D(2021, 2, 1), "fpedats": D(2020, 12, 31), "meanest": 3.0},
            {"sec_id": 2, "fpi": "2", "statpers": D(2021, 2, 1), "fpedats": D(2021, 12, 31), "meanest": 4.0},
        ),
        actuals=acts({"pends": D(2020, 12, 31), "anndats": D(2021, 2, 10), "value": 0.9}),
    )
    build(tmp_path, e, [spec("est_eps", "ibes_stat", measure="EPS", fpi="1", stat="mean")], years=range(2021, 2022))
    df = read(tmp_path, "est_eps", 2021)
    assert at(df, D(2021, 2, 10)) == 1.0
    assert at(df, D(2021, 2, 11)) == 2.0  # actual announced 2021-02-10, usable 2021-02-11
    assert at(df, D(2021, 3, 1), sec=2) == 3.0
    assert at(df, D(2021, 4, 29), sec=2) == 3.0
    assert at(df, D(2021, 4, 30), sec=2) == 4.0


def test_actual_carries_until_400_days(tmp_path):
    e = est(actuals=acts({"pends": D(2019, 12, 31), "anndats": D(2020, 2, 10), "value": 0.9},
                         {"pends": D(2020, 12, 31), "anndats": D(2021, 2, 9), "value": 1.2}))
    build(tmp_path, e, [spec("act_eps", "ibes_actual", measure="EPS", pdicity="ANN")])
    assert at(read(tmp_path, "act_eps", 2020), D(2020, 6, 1)) == 0.9
    assert at(read(tmp_path, "act_eps", 2021), D(2021, 2, 9)) == 0.9
    assert at(read(tmp_path, "act_eps", 2021), D(2021, 2, 10)) == 1.2
    assert at(read(tmp_path, "act_eps", 2021), D(2021, 12, 31)) == 1.2


def test_actual_expires_after_400_days(tmp_path):
    e = est(actuals=acts({"pends": D(2019, 12, 31), "anndats": D(2020, 2, 10), "value": 0.9}))
    build(tmp_path, e, [spec("act_eps", "ibes_actual", measure="EPS", pdicity="ANN")])
    # anndats 2020-02-10 + 400 days = 2021-03-16 (2020 is a leap year)
    assert at(read(tmp_path, "act_eps", 2021), D(2021, 3, 16)) == 0.9
    assert at(read(tmp_path, "act_eps", 2021), D(2021, 3, 17)) is None


def test_guidance_mid_min_max(tmp_path):
    e = est(
        guidance=guid(
            {"prd_yr": 2020, "prd_mon": 12, "anndats": D(2020, 2, 10), "val_1": 1.0, "val_2": 2.0},
            {"sec_id": 2, "prd_yr": 2020, "prd_mon": 12, "anndats": D(2020, 2, 10), "val_1": 1.0},
            # security 3: nearest period wins although the later one was announced afterwards
            {"sec_id": 3, "prd_yr": 2020, "prd_mon": 12, "anndats": D(2020, 2, 10), "val_1": 5.0},
            {"sec_id": 3, "prd_yr": 2021, "prd_mon": 12, "anndats": D(2020, 6, 10), "val_1": 7.0},
        ),
        actuals=acts({"pends": D(2020, 12, 31), "anndats": D(2021, 2, 10), "value": 0.9},
                     {"sec_id": 3, "pends": D(2020, 12, 31), "anndats": D(2021, 2, 10), "value": 0.9}),
    )
    out = build(tmp_path, e, [spec("g_mid", "ibes_guidance", measure="EPS", pdicity="ANN", stat="mid"),
                              spec("g_min", "ibes_guidance", measure="EPS", pdicity="ANN", stat="min"),
                              spec("g_max", "ibes_guidance", measure="EPS", pdicity="ANN", stat="max")])
    assert out == ["g_mid", "g_min", "g_max"]
    d = D(2020, 6, 1)
    assert (at(read(tmp_path, "g_mid", 2020), d), at(read(tmp_path, "g_min", 2020), d),
            at(read(tmp_path, "g_max", 2020), d)) == (1.5, 1.0, 2.0)
    assert (at(read(tmp_path, "g_mid", 2020), d, 2), at(read(tmp_path, "g_min", 2020), d, 2),
            at(read(tmp_path, "g_max", 2020), d, 2)) == (1.0, 1.0, 1.0)
    assert at(read(tmp_path, "g_mid", 2020), D(2020, 6, 1), 3) == 5.0
    g21 = read(tmp_path, "g_mid", 2021)
    assert at(g21, D(2021, 2, 10)) == 1.5
    assert at(g21, D(2021, 2, 11)) is None  # the period's actual is announced
    assert at(g21, D(2021, 2, 11), 3) == 7.0  # carried on to the next period's guidance


def test_flag_codes_new_revision_reiteration(tmp_path):
    e = est(detail=det(
        {"analys": "A", "anndats": D(2020, 2, 3), "value": 1.0},
        {"analys": "A", "anndats": D(2020, 3, 2), "value": 1.1},
        {"analys": "A", "anndats": D(2020, 4, 1), "value": 1.1},
        # security 2: the analyst's first estimate was made as FY2 in 2019 -> same value as FY1 is a reiteration
        {"sec_id": 2, "fpi": "2", "analys": "B", "anndats": D(2019, 11, 4), "value": 2.0},
        {"sec_id": 2, "analys": "B", "anndats": D(2020, 2, 3), "value": 2.0},
    ))
    out = build(tmp_path, e, [spec("flag", "ibes_flag", measure="EPS", fpi=1)], years=range(2020, 2021))
    assert out == ["flag"]
    df = read(tmp_path, "flag", 2020)
    assert at(df, D(2020, 2, 3)) is None
    assert at(df, D(2020, 2, 4)) == 1.0
    assert at(df, D(2020, 3, 3)) == 2.0
    assert at(df, D(2020, 4, 2)) == 3.0
    # event 2020-04-01 + 90 days = 2020-06-30
    assert at(df, D(2020, 6, 30)) == 3.0
    assert at(df, D(2020, 7, 1)) is None
    assert at(df, D(2020, 2, 4), sec=2) == 3.0


def test_family_without_table_files_is_skipped_with_one_warning(tmp_path, caplog):
    e = est(consensus=cons(
        {"fpi": "1", "statpers": D(2020, 3, 19), "fpedats": D(2020, 12, 31), "meanest": 1.5, "numest": 4},
    ))
    del e["detail"]
    specs = [spec("flag1", "ibes_flag", measure="EPS", fpi=1), spec("flag2", "ibes_flag", measure="EPS", fpi=2),
             spec("est_eps", "ibes_stat", measure="EPS", fpi=1, stat="mean")]
    with caplog.at_level("WARNING"):
        out = build(tmp_path, e, specs, years=range(2020, 2022))
    assert out == ["est_eps"]
    assert [r for r in caplog.records if "ibes_flag" in r.getMessage()].__len__() == 1
    assert not (tmp_path / "flag1").exists()


def test_no_rows_year_writes_nothing(tmp_path):
    out = build(tmp_path, est(), [spec("est_eps", "ibes_stat", measure="EPS", fpi="1", stat="mean")],
                years=range(2020, 2021))
    assert out == []
    assert not (tmp_path / "est_eps").exists()


def test_new_fy1_row_replaces_bridged_fy2_and_bridge_goes_stale(tmp_path):
    fy1 = {"fpi": "1", "statpers": D(2020, 12, 17), "fpedats": D(2020, 12, 31), "meanest": 1.0}
    fy2 = {"fpi": "2", "statpers": D(2020, 12, 17), "fpedats": D(2021, 12, 31), "meanest": 2.0}
    actual = {"pends": D(2020, 12, 31), "anndats": D(2021, 2, 10), "value": 0.9}
    e = est(
        consensus=cons(
            fy1, fy2,
            # the next fiscal year's own FY1 row arrives later (security 1 only)
            {"fpi": "1", "statpers": D(2021, 3, 18), "fpedats": D(2021, 12, 31), "meanest": 5.0},
            {**fy1, "sec_id": 2}, {**fy2, "sec_id": 2},
        ),
        actuals=acts(actual, {**actual, "sec_id": 2}),
    )
    build(tmp_path, e, [spec("est_eps", "ibes_stat", measure="EPS", fpi="1", stat="mean")], years=range(2021, 2022))
    df = read(tmp_path, "est_eps", 2021)
    assert at(df, D(2021, 2, 11)) == 2.0  # bridged FY2 value after the roll
    assert at(df, D(2021, 3, 18)) == 2.0
    assert at(df, D(2021, 3, 19)) == 5.0  # the new FY1 row (usable from the session after statpers) takes over
    assert at(df, D(2021, 6, 1)) == 5.0
    # security 2 never gets a new FY1 row: the bridged value lasts until its statpers + 120 days (2021-04-16)
    assert at(df, D(2021, 4, 16), sec=2) == 2.0
    assert at(df, D(2021, 4, 19), sec=2) is None


def test_guidance_without_actual_ends_400_days_after_period_end(tmp_path):
    e = est(guidance=guid(
        # period 2019-12 never gets an actual: ends 2019-12-31 + 400 days = 2021-02-03 (exclusive)
        {"prd_yr": 2019, "prd_mon": 12, "anndats": D(2019, 6, 10), "val_1": 1.0},
        # security 2: a live past period, then a future period announced later wins while both are live
        {"sec_id": 2, "prd_yr": 2019, "prd_mon": 12, "anndats": D(2019, 6, 10), "val_1": 1.0},
        {"sec_id": 2, "prd_yr": 2020, "prd_mon": 12, "anndats": D(2020, 3, 2), "val_1": 9.0},
    ))
    build(tmp_path, e, [spec("g_mid", "ibes_guidance", measure="EPS", pdicity="ANN", stat="mid")])
    g20, g21 = read(tmp_path, "g_mid", 2020), read(tmp_path, "g_mid", 2021)
    assert at(g20, D(2020, 6, 1)) == 1.0  # past period, still live
    assert at(g21, D(2021, 2, 2)) == 1.0
    assert at(g21, D(2021, 2, 3)) is None
    assert at(g20, D(2020, 3, 3), sec=2) == 9.0  # future period beats the past one
    assert at(g20, D(2020, 3, 2), sec=2) == 1.0  # before the future guidance is usable
    assert at(g20, D(2020, 6, 1), sec=2) == 9.0
    # in 2021 both are past periods: the most recent one wins, the 2019 one still being live on 2021-02-02
    assert at(g21, D(2021, 2, 2), sec=2) == 9.0 and at(g21, D(2021, 2, 3), sec=2) == 9.0


def test_quarterly_fpi_and_other_stat_columns(tmp_path):
    e = est(consensus=cons(
        {"fpi": "6", "statpers": D(2020, 3, 19), "fpedats": D(2020, 6, 30), "meanest": 0.4, "stdev": 0.3, "numest": 7},
        {"fpi": "1", "statpers": D(2020, 3, 19), "fpedats": D(2020, 12, 31), "meanest": 1.5, "stdev": 0.9, "numest": 4},
    ))
    out = build(tmp_path, e, [spec("q_n", "ibes_stat", measure="EPS", fpi=6, stat="number"),
                              spec("q_std", "ibes_stat", measure="EPS", fpi="6", stat="std"),
                              spec("fy_std", "ibes_stat", measure="EPS", fpi=1, stat="std")], years=range(2020, 2021))
    assert out == ["q_n", "q_std", "fy_std"]
    assert at(read(tmp_path, "q_n", 2020), D(2020, 3, 20)) == 7.0
    assert at(read(tmp_path, "q_std", 2020), D(2020, 3, 20)) == 0.3
    assert at(read(tmp_path, "fy_std", 2020), D(2020, 3, 20)) == 0.9
    # no roll for quarters: only the 120-day staleness (2020-03-19 + 120 = 2020-07-17)
    assert at(read(tmp_path, "q_n", 2020), D(2020, 7, 17)) == 7.0
    assert at(read(tmp_path, "q_n", 2020), D(2020, 7, 20)) is None


def test_grouped_matches_per_spec_parity(tmp_path, monkeypatch):
    monkeypatch.setattr(f, "SEC_BATCH", 2)
    e = est(
        consensus=cons(
            # fpi=1 & fpi=2 for sec 1 (rolls on actual), sec 2 (rolls on fpedats+120d), sec 3 (bridged FY2 goes stale)
            {"sec_id": 1, "fpi": "1", "statpers": D(2020, 12, 17), "fpedats": D(2020, 12, 31),
             "meanest": 1.0, "medest": 1.1, "highest": 1.4, "lowest": 0.8, "stdev": 0.2, "numest": 5, "numup": 2, "numdown": 1},
            {"sec_id": 1, "fpi": "2", "statpers": D(2020, 12, 17), "fpedats": D(2021, 12, 31),
             "meanest": 2.0, "medest": 2.1, "highest": 2.5, "lowest": 1.7, "stdev": 0.3, "numest": 6, "numup": 3, "numdown": 0},
            {"sec_id": 1, "fpi": "1", "statpers": D(2021, 3, 18), "fpedats": D(2021, 12, 31),
             "meanest": 5.0, "medest": 5.1, "highest": 5.5, "lowest": 4.7, "stdev": 0.4, "numest": 7, "numup": 4, "numdown": 1},
            {"sec_id": 2, "fpi": "1", "statpers": D(2021, 2, 1), "fpedats": D(2020, 12, 31),
             "meanest": 3.0, "medest": 3.0, "highest": 3.5, "lowest": 2.5, "stdev": 0.5, "numest": 4, "numup": 1, "numdown": 2},
            {"sec_id": 2, "fpi": "2", "statpers": D(2021, 2, 1), "fpedats": D(2021, 12, 31),
             "meanest": 4.0, "medest": 4.1, "highest": 4.4, "lowest": 3.6, "stdev": 0.25, "numest": 5, "numup": 2, "numdown": 1},
            {"sec_id": 3, "fpi": "1", "statpers": D(2020, 12, 17), "fpedats": D(2020, 12, 31),
             "meanest": 1.2, "medest": 1.2, "highest": 1.5, "lowest": 0.9, "stdev": 0.15, "numest": 3, "numup": 0, "numdown": 1},
            {"sec_id": 3, "fpi": "2", "statpers": D(2020, 12, 17), "fpedats": D(2021, 12, 31),
             "meanest": 2.2, "medest": 2.3, "highest": 2.6, "lowest": 1.8, "stdev": 0.2, "numest": 4, "numup": 1, "numdown": 0},
            # quarterly fpi=6
            {"sec_id": 1, "fpi": "6", "statpers": D(2021, 3, 19), "fpedats": D(2021, 6, 30),
             "meanest": 0.4, "medest": 0.45, "stdev": 0.1, "numest": 7},
            {"sec_id": 2, "fpi": "6", "statpers": D(2021, 4, 15), "fpedats": D(2021, 6, 30),
             "meanest": 0.8, "medest": 0.75, "stdev": 0.2, "numest": 5},
        ),
        actuals=acts(
            {"sec_id": 1, "pends": D(2020, 12, 31), "anndats": D(2021, 2, 10), "value": 0.9},
            {"sec_id": 3, "pends": D(2020, 12, 31), "anndats": D(2021, 2, 10), "value": 1.1},
        ),
        guidance=guid(
            {"sec_id": 1, "prd_yr": 2020, "prd_mon": 12, "anndats": D(2020, 2, 10), "val_1": 1.0, "val_2": 2.0},
            {"sec_id": 2, "prd_yr": 2020, "prd_mon": 12, "anndats": D(2020, 2, 10), "val_1": 1.5},
            {"sec_id": 3, "prd_yr": 2020, "prd_mon": 12, "anndats": D(2020, 2, 10), "val_1": 5.0, "val_2": 6.0},
            {"sec_id": 3, "prd_yr": 2021, "prd_mon": 12, "anndats": D(2020, 6, 10), "val_1": 7.0, "val_2": 9.0},
            {"sec_id": 4, "prd_yr": 2021, "prd_mon": 12, "anndats": D(2021, 1, 15), "val_1": 3.0, "val_2": 4.0},
        ),
        detail=det(
            {"sec_id": 1, "analys": "A", "fpedats": D(2021, 12, 31), "anndats": D(2021, 2, 3), "value": 1.0},
            {"sec_id": 1, "analys": "A", "fpedats": D(2021, 12, 31), "anndats": D(2021, 3, 2), "value": 1.2},
        ),
    )
    specs = [
        spec("g_max", "ibes_guidance", measure="EPS", pdicity="ANN", stat="max"),
        spec("fy1_mean_int", "ibes_stat", measure="EPS", fpi=1, stat="mean"),
        spec("fy1_mean_str", "ibes_stat", measure="EPS", fpi="1", stat="mean"),
        spec("fy1_med", "ibes_stat", measure="EPS", fpi=1, stat="median"),
        spec("fy1_high", "ibes_stat", measure="EPS", fpi="1", stat="high"),
        spec("fy1_low", "ibes_stat", measure="EPS", fpi=1, stat="low"),
        spec("fy1_std", "ibes_stat", measure="EPS", fpi=1, stat="std"),
        spec("fy1_num", "ibes_stat", measure="EPS", fpi=1, stat="number"),
        spec("fy1_up", "ibes_stat", measure="EPS", fpi="1", stat="up"),
        spec("fy1_down", "ibes_stat", measure="EPS", fpi=1, stat="down"),
        spec("act_eps", "ibes_actual", measure="EPS", pdicity="ANN"),
        spec("q1_mean_int", "ibes_stat", measure="EPS", fpi=6, stat="mean"),
        spec("q1_mean_str", "ibes_stat", measure="EPS", fpi="6", stat="mean"),
        spec("q1_std", "ibes_stat", measure="EPS", fpi="6", stat="std"),
        spec("g_mid", "ibes_guidance", measure="EPS", pdicity="ANN", stat="mid"),
        spec("g_mid_dup", "ibes_guidance", measure="EPS", pdicity="ANN", stat="mid"),
        spec("g_min", "ibes_guidance", measure="EPS", pdicity="ANN", stat="min"),
        spec("flag_eps", "ibes_flag", measure="EPS", fpi=1),
    ]
    grouped_dir = tmp_path / "grouped"
    single_dir = tmp_path / "single"
    years = range(2021, 2022)

    grouped_out = build(grouped_dir, e, specs, years=years)
    single_out = []
    for s in specs:
        single_out.extend(build(single_dir, e, [s], years=years))

    assert grouped_out == single_out == [s.id for s in specs]
    for s in specs:
        g_df = read(grouped_dir, s.id, 2021)
        s_df = read(single_dir, s.id, 2021)
        assert g_df.schema == s_df.schema
        assert g_df.equals(s_df), f"DataFrame mismatch for {s.id}"
        g_meta = json.loads((grouped_dir / s.id / "year=2021.meta.json").read_text())
        s_meta = json.loads((single_dir / s.id / "year=2021.meta.json").read_text())
        g_meta.pop("built_at")
        s_meta.pop("built_at")
        assert g_meta == s_meta, f"Metadata mismatch for {s.id}"


def test_grouped_scans_and_joins_once_per_slice(tmp_path, monkeypatch):
    e = est(
        consensus=cons(
            {"fpi": "1", "statpers": D(2020, 3, 19), "fpedats": D(2020, 12, 31),
             "meanest": 1.5, "medest": 1.6, "stdev": 0.2, "numest": 4},
            {"fpi": "2", "statpers": D(2020, 3, 19), "fpedats": D(2021, 12, 31),
             "meanest": 2.0, "medest": 2.1, "stdev": 0.3, "numest": 5},
            {"fpi": "6", "statpers": D(2020, 3, 19), "fpedats": D(2020, 6, 30),
             "meanest": 0.4, "stdev": 0.1, "numest": 6},
        ),
        actuals=acts({"pends": D(2020, 12, 31), "anndats": D(2020, 5, 10), "value": 1.4}),
        guidance=guid(
            {"prd_yr": 2020, "prd_mon": 12, "anndats": D(2020, 2, 10), "val_1": 1.0, "val_2": 2.0},
            {"sec_id": 2, "prd_yr": 2020, "prd_mon": 12, "anndats": D(2020, 2, 10), "val_1": 3.0, "val_2": 4.0},
        ),
    )

    counts = {"collect": 0, "consensus": 0, "actual_avail": 0, "join_asof": 0, "grid": 0}
    orig_collect = pl.LazyFrame.collect
    orig_join_asof = pl.DataFrame.join_asof
    orig_consensus = f._consensus
    orig_actual_avail = f._actual_avail
    orig_grid = f._grid

    def counted_collect(self, *args, **kwargs):
        counts["collect"] += 1
        return orig_collect(self, *args, **kwargs)

    def counted_join_asof(self, *args, **kwargs):
        counts["join_asof"] += 1
        return orig_join_asof(self, *args, **kwargs)

    def counted_consensus(*args, **kwargs):
        counts["consensus"] += 1
        return orig_consensus(*args, **kwargs)

    def counted_actual_avail(*args, **kwargs):
        counts["actual_avail"] += 1
        return orig_actual_avail(*args, **kwargs)

    def counted_grid(*args, **kwargs):
        counts["grid"] += 1
        return orig_grid(*args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", counted_collect)
    monkeypatch.setattr(pl.DataFrame, "join_asof", counted_join_asof)
    monkeypatch.setattr(f, "_consensus", counted_consensus)
    monkeypatch.setattr(f, "_actual_avail", counted_actual_avail)
    monkeypatch.setattr(f, "_grid", counted_grid)

    # 1) FY1 ibes_stat group: 4 specs (mixed int/str fpi + duplicate stat="mean")
    # Collects consensus once (for both fpi=1 and fpi=2) + actuals once = 2 collects
    fy1_specs = [
        spec("s_mean1", "ibes_stat", measure="EPS", fpi=1, stat="mean"),
        spec("s_mean2", "ibes_stat", measure="EPS", fpi="1", stat="mean"),
        spec("s_med", "ibes_stat", measure="EPS", fpi=1, stat="median"),
        spec("s_num", "ibes_stat", measure="EPS", fpi="1", stat="number"),
    ]
    out = build(tmp_path / "fy1", e, fy1_specs, years=range(2020, 2021))
    assert out == ["s_mean1", "s_mean2", "s_med", "s_num"]
    assert counts == {"collect": 2, "consensus": 2, "actual_avail": 1, "join_asof": 2, "grid": 1}

    # 2) Quarterly fpi=6 ibes_stat group: 3 specs (mixed int/str fpi + duplicate stat="std")
    # Only consensus is needed (no actuals collect)
    for k in counts:
        counts[k] = 0
    q_specs = [
        spec("q_mean", "ibes_stat", measure="EPS", fpi=6, stat="mean"),
        spec("q_std1", "ibes_stat", measure="EPS", fpi=6, stat="std"),
        spec("q_std2", "ibes_stat", measure="EPS", fpi="6", stat="std"),
    ]
    out = build(tmp_path / "q", e, q_specs, years=range(2020, 2021))
    assert out == ["q_mean", "q_std1", "q_std2"]
    assert counts == {"collect": 1, "consensus": 1, "actual_avail": 0, "join_asof": 1, "grid": 1}

    # 3) Guidance group: 4 specs (mid, min, max, duplicate mid) in same (measure, pdicity)
    # Collects actuals once + guidance once = 2 collects
    for k in counts:
        counts[k] = 0
    g_specs = [
        spec("g_mid1", "ibes_guidance", measure="EPS", pdicity="ANN", stat="mid"),
        spec("g_min", "ibes_guidance", measure="EPS", pdicity="ANN", stat="min"),
        spec("g_max", "ibes_guidance", measure="EPS", pdicity="ANN", stat="max"),
        spec("g_mid2", "ibes_guidance", measure="EPS", pdicity="ANN", stat="mid"),
    ]
    out = build(tmp_path / "g", e, g_specs, years=range(2020, 2021))
    assert out == ["g_mid1", "g_min", "g_max", "g_mid2"]
    assert counts == {"collect": 2, "consensus": 0, "actual_avail": 1, "join_asof": 0, "grid": 1}


def test_build_anl4_collects_at_most_once_per_table_across_all_specs(tmp_path, monkeypatch):
    from alphalab.fields.field_map import load_field_map

    all_specs = [
        s for s in load_field_map().values()
        if s.dataset == f.DATASET and s.family in f.FAMILIES
    ]
    assert len(all_specs) == 292

    e = est(
        consensus=cons(
            {"measure": "EPS", "fpi": "1", "statpers": D(2020, 3, 19), "fpedats": D(2020, 12, 31),
             "meanest": 1.5, "medest": 1.6, "highest": 1.9, "lowest": 1.2, "stdev": 0.2,
             "numest": 4, "numup": 2, "numdown": 1},
            {"measure": "EPS", "fpi": "2", "statpers": D(2020, 3, 19), "fpedats": D(2021, 12, 31),
             "meanest": 2.0, "medest": 2.1, "highest": 2.4, "lowest": 1.7, "stdev": 0.3,
             "numest": 5, "numup": 2, "numdown": 0},
            {"measure": "SAL", "fpi": "1", "statpers": D(2020, 3, 19), "fpedats": D(2020, 12, 31),
             "meanest": 100.0, "medest": 101.0, "highest": 110.0, "lowest": 90.0, "stdev": 5.0,
             "numest": 8, "numup": 3, "numdown": 1},
            {"measure": "EPS", "fpi": "6", "statpers": D(2020, 3, 19), "fpedats": D(2020, 6, 30),
             "meanest": 0.4, "medest": 0.4, "highest": 0.5, "lowest": 0.3, "stdev": 0.1,
             "numest": 6, "numup": 1, "numdown": 1},
        ),
        actuals=acts(
            {"measure": "EPS", "pdicity": "ANN", "pends": D(2020, 12, 31), "anndats": D(2020, 5, 10), "value": 1.4},
            {"measure": "EPS", "pdicity": "QTR", "pends": D(2020, 3, 31), "anndats": D(2020, 5, 10), "value": 0.35},
            {"measure": "SAL", "pdicity": "ANN", "pends": D(2020, 12, 31), "anndats": D(2020, 5, 10), "value": 99.0},
        ),
        guidance=guid(
            {"measure": "EPS", "pdicity": "ANN", "prd_yr": 2020, "prd_mon": 12,
             "anndats": D(2020, 2, 10), "val_1": 1.0, "val_2": 2.0},
            {"measure": "SAL", "pdicity": "ANN", "prd_yr": 2020, "prd_mon": 12,
             "anndats": D(2020, 2, 10), "val_1": 95.0, "val_2": 105.0},
        ),
        detail=det(
            {"measure": "EPS", "analys": "A", "anndats": D(2020, 2, 3), "value": 1.0},
            {"measure": "NET", "analys": "A", "anndats": D(2020, 2, 3), "value": 50.0},
        ),
    )

    collect_calls = 0
    actual_avail_calls = 0
    orig_collect = pl.LazyFrame.collect
    orig_actual_avail = f._actual_avail

    def counted_collect(self, *args, **kwargs):
        nonlocal collect_calls
        collect_calls += 1
        return orig_collect(self, *args, **kwargs)

    def counted_actual_avail(*args, **kwargs):
        nonlocal actual_avail_calls
        actual_avail_calls += 1
        return orig_actual_avail(*args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", counted_collect)
    monkeypatch.setattr(f, "_actual_avail", counted_actual_avail)

    out = build(tmp_path, e, all_specs, years=range(2020, 2021))
    assert len(out) > 0
    assert collect_calls == 4  # at most 1 per IBES table (consensus, actuals, guidance, detail)
    # Only (EPS, ANN) and (SAL, ANN) have non-empty consensus/guidance groups; each computed once and shared
    assert actual_avail_calls == 2


def test_build_features_anl4_prunes_year_files_and_skips_unneeded_tables(tmp_path, monkeypatch):
    class _FakeClient:
        def __init__(self, root):
            self.root = root
            self.uploads = []

        def local_path(self, key: str):
            return self.root / key

        def mirror(self, prefix: str):
            return self.root / prefix.rstrip("/")

        def put_files(self, pairs):
            self.uploads.append(list(pairs))

    est_root = tmp_path / f.EST_PREFIX.rstrip("/")
    cal_path = tmp_path / f.CALENDAR_KEY
    cal_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"date": _cal(D(2018, 1, 1), D(2021, 12, 31))}).write_parquet(cal_path)

    # Write year=2018..2021 parquet files for all 4 IBES tables
    for y in range(2018, 2022):
        for tbl, lf in [
            ("consensus", cons({"fpi": "1", "statpers": D(y, 6, 15), "fpedats": D(y, 12, 31), "meanest": float(y)})),
            ("actuals", acts({"pends": D(y, 12, 31), "anndats": D(y, 5, 10), "value": float(y)})),
            ("guidance", guid({"prd_yr": y, "prd_mon": 12, "anndats": D(y, 2, 10), "val_1": float(y)})),
            ("detail", det({"measure": "NET", "analys": "A", "anndats": D(y, 3, 2),
                            "fpedats": D(y, 12, 31), "value": float(y)})),
        ]:
            d = est_root / tbl
            d.mkdir(parents=True, exist_ok=True)
            lf.collect().write_parquet(d / f"year={y}.parquet")

    scanned: dict[str, list[str]] = {}
    orig_scan_parquet = pl.scan_parquet

    def tracking_scan_parquet(source, *args, **kwargs):
        paths = [source] if isinstance(source, str) else list(source)
        table_name = tmp_path.joinpath(paths[0]).parent.name
        scanned[table_name] = [tmp_path.joinpath(p).name for p in paths]
        return orig_scan_parquet(source, *args, **kwargs)

    monkeypatch.setattr(pl, "scan_parquet", tracking_scan_parquet)

    client = _FakeClient(tmp_path)
    # Full build for target year 2020
    f.build_features_anl4(client, years=range(2020, 2021))
    assert scanned["consensus"] == ["year=2019.parquet", "year=2020.parquet"]
    assert scanned["actuals"] == ["year=2018.parquet", "year=2019.parquet", "year=2020.parquet"]
    assert scanned["guidance"] == ["year=2018.parquet", "year=2019.parquet", "year=2020.parquet"]
    assert scanned["detail"] == ["year=2018.parquet", "year=2019.parquet", "year=2020.parquet"]
    assert len(client.uploads) == 1 and len(client.uploads[0]) > 0

    # Targeted subset: single ibes_flag field -> skips consensus, actuals, guidance
    from alphalab.fields.field_map import load_field_map

    flag_id = next(s.id for s in load_field_map().values() if s.dataset == f.DATASET and s.family == "ibes_flag")
    scanned.clear()
    f.build_features_anl4(client, years=range(2020, 2021), fields={flag_id})
    assert list(scanned.keys()) == ["detail"]
    assert scanned["detail"] == ["year=2018.parquet", "year=2019.parquet", "year=2020.parquet"]

    # Edge case: actuals only has future year=2021.parquet while building year=2020 ->
    # ibes_stat should still build using consensus (not falsely skip due to empty pruned actuals)
    for y in (2018, 2019, 2020):
        (est_root / "actuals" / f"year={y}.parquet").unlink()
    stat_id = next(
        s.id for s in load_field_map().values()
        if s.dataset == f.DATASET and s.family == "ibes_stat"
        and s.params["measure"] == "EPS" and str(s.params["fpi"]) == "1"
    )
    out = f.build_features_anl4(client, years=range(2020, 2021), fields={stat_id})
    assert out == [stat_id]


def test_multi_year_guidance_and_cross_year_detail_pruned_parity(tmp_path):
    """Pruned year-file scanning matches unpruned scanning for multi-year guidance and cross-year detail history."""
    est_root = tmp_path / "estimates"
    cal = _cal(D(2018, 1, 1), D(2021, 12, 31))

    # Write multi-year parquet files (2018..2021)
    by_year = {
        "consensus": {
            2018: cons({"fpi": "1", "statpers": D(2018, 6, 15), "fpedats": D(2018, 12, 31), "meanest": 0.5}),
            2019: cons(
                {"fpi": "1", "statpers": D(2019, 11, 15), "fpedats": D(2019, 12, 31), "meanest": 1.0},
                {"fpi": "2", "statpers": D(2019, 11, 15), "fpedats": D(2020, 12, 31), "meanest": 1.8},
            ),
            2020: cons({"fpi": "1", "statpers": D(2020, 3, 19), "fpedats": D(2020, 12, 31), "meanest": 2.1}),
            2021: cons({"fpi": "1", "statpers": D(2021, 2, 1), "fpedats": D(2021, 12, 31), "meanest": 3.0}),
        },
        "actuals": {
            2019: acts({"pends": D(2018, 12, 31), "anndats": D(2019, 2, 10), "value": 0.6}),
            2020: acts({"pends": D(2019, 12, 31), "anndats": D(2020, 2, 10), "value": 1.1}),
            2021: acts({"pends": D(2020, 12, 31), "anndats": D(2021, 2, 10), "value": 2.2}),
        },
        "guidance": {
            # Multi-year-ahead guidance announced in 2018 for FY 2020!
            2018: guid({"prd_yr": 2020, "prd_mon": 12, "anndats": D(2018, 5, 10), "val_1": 2.0, "val_2": 2.5}),
            2021: guid({"prd_yr": 2021, "prd_mon": 12, "anndats": D(2021, 2, 10), "val_1": 3.0, "val_2": 3.5}),
        },
        "detail": {
            # Cross-year detail: analyst A's first estimate for fpedats=2020-12-31 was made as FY3 in 2018
            2018: det({"fpi": "3", "analys": "A", "anndats": D(2018, 10, 1), "fpedats": D(2020, 12, 31), "value": 2.0}),
            # Same value as FY1 in 2020 -> must be coded 3.0 (reiteration), NOT 1.0 (new)
            2020: det({"fpi": "1", "analys": "A", "anndats": D(2020, 2, 3), "fpedats": D(2020, 12, 31), "value": 2.0}),
            2021: det({"fpi": "1", "analys": "A", "anndats": D(2021, 2, 3), "fpedats": D(2021, 12, 31), "value": 3.0}),
        },
    }
    for tbl, year_map in by_year.items():
        d = est_root / tbl
        d.mkdir(parents=True, exist_ok=True)
        for y, lf in year_map.items():
            lf.collect().write_parquet(d / f"year={y}.parquet")

    specs = [
        spec("s_mean", "ibes_stat", measure="EPS", fpi=1, stat="mean"),
        spec("a_ann", "ibes_actual", measure="EPS", pdicity="ANN"),
        spec("g_mid", "ibes_guidance", measure="EPS", pdicity="ANN", stat="mid"),
        spec("f_eps", "ibes_flag", measure="EPS", fpi=1),
    ]

    # Unpruned scan across all years
    unpruned_est = {
        tbl: pl.scan_parquet(str(est_root / tbl / "year=*.parquet"), hive_partitioning=False)
        for tbl in f.TABLES
    }
    unpruned_dir = tmp_path / "unpruned"
    f.build_anl4(unpruned_est, specs, cal, unpruned_dir, range(2020, 2021))

    # Pruned scan for 2020
    pruned_est = {
        tbl: pl.scan_parquet([str(p) for p in f._prune_table_files(tbl, f._table_files(est_root, tbl), 2020)],
                             hive_partitioning=False)
        for tbl in f.TABLES
    }
    pruned_dir = tmp_path / "pruned"
    f.build_anl4(pruned_est, specs, cal, pruned_dir, range(2020, 2021))

    for s in specs:
        u_df = read(unpruned_dir, s.id, 2020)
        p_df = read(pruned_dir, s.id, 2020)
        assert u_df.schema == p_df.schema
        assert u_df.equals(p_df), f"Pruned vs unpruned mismatch for {s.id}"

    # Explicitly verify multi-year guidance and cross-year detail semantics
    assert at(read(pruned_dir, "g_mid", 2020), D(2020, 6, 1)) == 2.25
    assert at(read(pruned_dir, "f_eps", 2020), D(2020, 2, 4)) == 3.0


def test_grouped_empty_year_logs_warning_per_spec(tmp_path, caplog):
    specs = [
        spec("s1", "ibes_stat", measure="EPS", fpi=1, stat="mean"),
        spec("s2", "ibes_stat", measure="EPS", fpi="1", stat="median"),
        spec("g1", "ibes_guidance", measure="EPS", pdicity="ANN", stat="mid"),
        spec("g2", "ibes_guidance", measure="EPS", pdicity="ANN", stat="max"),
    ]
    with caplog.at_level("WARNING"):
        out = build(tmp_path, est(), specs, years=range(2020, 2021))
    assert out == []
    warn_msgs = [r.getMessage() for r in caplog.records if "no estimates rows for 2020" in r.getMessage()]
    assert len(warn_msgs) == 4
    for s in specs:
        assert any(s.id in msg for msg in warn_msgs)
        assert not (tmp_path / s.id).exists()
