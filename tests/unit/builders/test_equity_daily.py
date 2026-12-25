import datetime as dt

import polars as pl
import pytest

from alphalab.build import equity_daily as ed

D = dt.date


def dsf(**over):
    base = dict(
        permno=10, dlycaldt=D(2015, 3, 2), dlyopen=9.0, dlyhigh=11.0, dlylow=8.5, dlyclose=10.0, dlyprc=10.0, dlyprcflg="TR",
        dlyvol=1000, dlyret=0.01, shrout=5000, dlycap=50000.0, dlycumfacpr=1.0, dlycumfacshr=1.0,
        dlyorddivamt=0.0, dlyfacprc=1.0, primaryexch="Q", securitytype="EQTY", securitysubtype="COM",
    )
    base.update(over)
    return pl.DataFrame([base]) if not isinstance(base["permno"], list) else pl.DataFrame(base)


def rows(*rs):
    return pl.concat([dsf(**r) for r in rs], how="vertical_relaxed")


def idm(*entries):
    """(sec_id, id_type, id_value, valid_from, valid_to)"""
    return pl.DataFrame(
        {
            "sec_id": [e[0] for e in entries],
            "id_type": [e[1] for e in entries],
            "id_value": [e[2] for e in entries],
            "valid_from": [e[3] for e in entries],
            "valid_to": [e[4] for e in entries],
        },
        schema={"sec_id": pl.Int64, "id_type": pl.String, "id_value": pl.String, "valid_from": pl.Date, "valid_to": pl.Date},
    )


def taq(*rs):
    """(date, sym_root, sym_suffix, vwap_rth, vwap_all)"""
    return pl.DataFrame(
        {
            "date": [r[0] for r in rs],
            "sym_root": [r[1] for r in rs],
            "sym_suffix": [r[2] for r in rs],
            "vwap_rth": [r[3] for r in rs],
            "vwap_all": [r[4] for r in rs],
        },
        schema={"date": pl.Date, "sym_root": pl.String, "sym_suffix": pl.String, "vwap_rth": pl.Float64, "vwap_all": pl.Float64},
    )


PERMNO = idm((7, "permno", "10", D(2009, 1, 1), None))


def build(d, ids=PERMNO, t=None, listings=None):
    out, stats = ed.build_year(d.lazy(), ids, None if t is None else t.lazy(), listings)
    return out, stats


def test_units_cap_sharesout():
    out, _ = build(dsf(shrout=5000, dlycap=50000.0))
    r = out.row(0, named=True)
    assert r["sharesout"] == 5.0 and r["cap"] == 50.0
    assert r["sec_id"] == 7 and r["date"] == D(2015, 3, 2)
    assert r["volume"] == 1000 and r["returns"] == 0.01
    assert r["source"] == "crsp_ciz" and r["vwap_rth"] is None
    # 2015-03-02 18:00 EST = 23:00 UTC
    assert r["available_at"] == dt.datetime(2015, 3, 2, 23, tzinfo=dt.timezone.utc)
    assert out.schema["available_at"] == pl.Datetime("us", "UTC")


def test_split_is_factor_when_event():
    out, _ = build(rows({"dlyfacprc": 1.0}, {"dlycaldt": D(2015, 3, 3), "dlyfacprc": 7.0}))
    assert out.sort("date")["split"].to_list() == [1.0, 7.0]


def test_vwap_join_uses_symbol_valid_on_date():
    ids = idm(
        (7, "permno", "10", D(2009, 1, 1), None),
        (7, "taq_symbol", "OLD", D(2009, 1, 1), D(2015, 3, 2)),
        (7, "taq_symbol", "NEW", D(2015, 3, 3), None),
        (8, "taq_symbol", "OLD", D(2015, 3, 3), None),  # symbol recycled by another security later
    )
    d = rows({}, {"dlycaldt": D(2015, 3, 3)})
    t = taq(
        (D(2015, 3, 2), "OLD", None, 10.1, 10.2),
        (D(2015, 3, 3), "NEW", "", 10.9, 11.2),
        (D(2015, 3, 3), "OLD", None, 99.0, 99.0),  # belongs to sec 8, not in the panel
    )
    out, _ = build(d, ids, t)
    out = out.sort("date")
    assert out["vwap_rth"].to_list() == [10.1, 10.9]
    assert out["vwap_all"].to_list() == [10.2, 11.2]
    assert out["source"].to_list() == ["crsp_ciz+taq"] * 2


def test_vwap_null_when_symbol_ambiguous_on_date():
    ids = idm(
        (7, "permno", "10", D(2009, 1, 1), None),
        (7, "taq_symbol", "AB", D(2009, 1, 1), None),
        (9, "taq_symbol", "AB", D(2009, 1, 1), None),
    )
    out, _ = build(dsf(), ids, taq((D(2015, 3, 2), "AB", None, 5.0, 5.0)))
    r = out.row(0, named=True)
    assert r["vwap_rth"] is None and r["vwap_all"] is None and r["source"] == "crsp_ciz"


def test_vwap_null_when_sec_gets_two_taq_rows():
    ids = idm(
        (7, "permno", "10", D(2009, 1, 1), None),
        (7, "taq_symbol", "AB", D(2009, 1, 1), None),
        (7, "taq_symbol", "AB C", D(2009, 1, 1), None),
    )
    t = taq((D(2015, 3, 2), "AB", None, 5.0, 5.0), (D(2015, 3, 2), "AB", "C", 6.0, 6.0))
    out, _ = build(dsf(), ids, t)
    assert out.height == 1 and out["vwap_rth"][0] is None and out["source"][0] == "crsp_ciz"


VWAP_IDS = idm((7, "permno", "10", D(2009, 1, 1), None), (7, "taq_symbol", "AB", D(2009, 1, 1), None))
VWAP_TAQ = taq((D(2015, 3, 2), "AB", None, 10.0, 10.1))  # inside the dsf() day range 8.5..11.0


@pytest.mark.parametrize("flag", ["DA", "DP", "DM"])
def test_vwap_null_on_delisting_pseudo_row(flag):
    # a TAQ row under a recycled/stale symbol must not price a delisting pseudo-row
    # Supply both volume and close so this isolates the pseudo-row flag.
    out, _ = build(dsf(dlyprcflg=flag, dlyret=-0.3), VWAP_IDS, VWAP_TAQ)
    r = out.row(0, named=True)
    assert r["vwap_rth"] is None and r["vwap_all"] is None and r["source"] == "crsp_ciz"
    assert r["returns"] == -0.3


def test_vwap_null_when_crsp_volume_null():
    # IGT 2015-04-07 case: CRSP has no volume for the security, TAQ quotes the symbol for another issuer
    out, _ = build(dsf(dlyvol=None), VWAP_IDS, VWAP_TAQ)
    r = out.row(0, named=True)
    assert r["vwap_rth"] is None and r["vwap_all"] is None and r["source"] == "crsp_ciz"


def test_vwap_null_when_crsp_close_null():
    # CIZ 'MP' (missing price) rows: volume 0, no close; a TAQ print under the symbol is not this security's
    out, _ = build(dsf(dlyclose=None, dlyprc=None, dlyprcflg="MP", dlyvol=0), VWAP_IDS, VWAP_TAQ)
    r = out.row(0, named=True)
    assert r["vwap_rth"] is None and r["vwap_all"] is None and r["source"] == "crsp_ciz"


def test_vwap_null_when_outside_crsp_day_range():
    # day range 8.5..11.0; a vwap of 30 means the TAQ symbol is another security (or bad prints): drop both
    t = taq((D(2015, 3, 2), "AB", None, 30.0, 29.0))
    out, _ = build(dsf(), VWAP_IDS, t)
    r = out.row(0, named=True)
    assert r["vwap_rth"] is None and r["vwap_all"] is None and r["source"] == "crsp_ciz"


@pytest.mark.parametrize("v", [11.05, 8.46])  # within 0.5% of high 11.0 / low 8.5
def test_vwap_kept_within_range_tolerance(v):
    out, _ = build(dsf(), VWAP_IDS, taq((D(2015, 3, 2), "AB", None, v, 9.0)))
    assert out["vwap_rth"][0] == v and out["vwap_all"][0] == 9.0


def test_vwap_kept_on_trading_row():
    out, _ = build(dsf(), VWAP_IDS, VWAP_TAQ)
    r = out.row(0, named=True)
    assert (r["vwap_rth"], r["vwap_all"], r["source"]) == (10.0, 10.1, "crsp_ciz+taq")


def test_dm_pseudo_row_never_beats_real_row_in_dedup():
    ids = idm((7, "permno", "10", D(2009, 1, 1), None), (7, "permno", "11", D(2009, 1, 1), None))
    d = rows({"permno": 10, "dlyclose": None, "dlyprc": None, "dlyprcflg": "DM", "dlyret": -0.9}, {"permno": 11})
    out, _ = build(d, ids)
    assert out.height == 1 and out["close"][0] == 10.0 and out["returns"][0] == 0.01


def test_null_volume_row_never_beats_traded_row_in_dedup():
    ids = idm((7, "permno", "10", D(2009, 1, 1), None), (7, "permno", "11", D(2009, 1, 1), None))
    d = rows({"permno": 10, "dlyvol": None, "dlyclose": 3.0}, {"permno": 11})
    out, _ = build(d, ids)
    assert out.height == 1 and out["close"][0] == 10.0 and out["volume"][0] == 1000


def test_no_duplicate_keys():
    # two permnos of one security (predecessor) both report on the same date
    ids = idm((7, "permno", "10", D(2009, 1, 1), None), (7, "permno", "11", D(2009, 1, 1), None))
    out, stats = build(rows({}, {"permno": 11}), ids)
    assert out.select(["sec_id", "date"]).is_duplicated().sum() == 0
    assert out.height == 1 and stats["duplicate_keys_dropped"] == 1


def test_delisting_return_kept():
    d = rows({}, {"dlycaldt": D(2015, 3, 3), "dlyret": -0.35, "dlyclose": None, "dlyprc": -2.0})
    ids = idm((7, "permno", "10", D(2009, 1, 1), D(2015, 3, 3)))
    out, _ = build(d, ids)
    assert out.sort("date")["returns"].to_list() == [0.01, -0.35]


def test_close_fallback_only_for_positive_bid_ask_midpoint():
    out, _ = build(dsf(dlyclose=None, dlyprc=12.5, dlyprcflg="BA"))
    assert out["close"][0] == 12.5
    out2, _ = build(dsf(dlyclose=10.0, dlyprc=12.5, dlyprcflg="BA"))
    assert out2["close"][0] == 10.0
    out3, _ = build(dsf(dlyclose=None, dlyprc=None, dlyprcflg="BA"))
    assert out3["close"][0] is None


def test_delisting_pseudo_row_close_null_returns_kept():
    ids = idm((7, "permno", "10", D(2009, 1, 1), None), (7, "taq_symbol", "AB", D(2009, 1, 1), None))
    t = taq((D(2015, 3, 2), "AB", None, 10.0, 11.0))
    out, _ = build(dsf(dlyclose=None, dlyprc=0.0, dlyprcflg="DA", dlyret=-0.4), ids, t)
    assert out["close"][0] is None and out["returns"][0] == -0.4
    assert out["vwap_rth"][0] is None and out["vwap_all"][0] is None
    assert out["source"][0] == "crsp_ciz"


def test_pseudo_row_never_beats_real_row_in_dedup():
    ids = idm((7, "permno", "10", D(2009, 1, 1), None), (7, "permno", "11", D(2009, 1, 1), None))
    d = rows({"dlyclose": None, "dlyprc": 0.0, "dlyprcflg": "DA", "dlyret": -0.9}, {"permno": 11})
    out, stats = build(d, ids)
    assert out.height == 1 and out["close"][0] == 10.0 and out["returns"][0] == 0.01
    assert stats["duplicate_keys_dropped"] == 1


def test_predecessor_handoff_merges_delisting_return():
    # predecessor permno 10 range ends 03-02; its delisting row lands on 03-03, the successor's
    # first date, where the successor (permno 11) has no return
    ids = idm(
        (7, "permno", "10", D(2009, 1, 1), D(2015, 3, 2)),
        (7, "permno", "11", D(2015, 3, 3), None),
    )
    d = rows(
        {},
        {"dlycaldt": D(2015, 3, 3), "dlyclose": None, "dlyprc": 0.0, "dlyprcflg": "DA", "dlyret": -0.35},
        {"permno": 11, "dlycaldt": D(2015, 3, 3), "dlyret": None, "dlyclose": 8.0},
    )
    out, stats = build(d, ids)
    out = out.sort("date")
    assert out["returns"].to_list() == [0.01, -0.35]
    assert out["close"].to_list() == [10.0, 8.0]
    assert stats["handoff_merged"] == 1 and stats["dropped_unmapped"] == 0


def test_successor_return_wins_over_predecessor():
    ids = idm((7, "permno", "10", D(2009, 1, 1), D(2015, 3, 2)), (7, "permno", "11", D(2015, 3, 3), None))
    d = rows(
        {},
        {"dlycaldt": D(2015, 3, 3), "dlyprcflg": "DA", "dlyret": -0.35},
        {"permno": 11, "dlycaldt": D(2015, 3, 3), "dlyret": 0.02},
    )
    out, _ = build(d, ids)
    assert out.sort("date")["returns"].to_list() == [0.01, 0.02]


def test_unmapped_not_adjacent_to_range_end_is_dropped():
    # range ended 03-02 but a session (03-03) lies between it and the unmapped row on 03-04
    ids = idm((7, "permno", "10", D(2009, 1, 1), D(2015, 3, 2)), (7, "permno", "11", D(2015, 3, 3), None))
    d = rows({}, {"permno": 11, "dlycaldt": D(2015, 3, 3)}, {"dlycaldt": D(2015, 3, 4), "dlyret": -0.5},
             {"permno": 11, "dlycaldt": D(2015, 3, 4), "dlyret": 0.02})
    out, stats = build(d, ids)
    assert stats["handoff_merged"] == 0 and stats["dropped_unmapped"] == 1
    assert out.sort("date")["returns"].to_list() == [0.01, 0.01, 0.02]


def _vwap_setup():
    d = dsf()
    t = taq((D(2015, 3, 2), "AB", None, 9.5, 9.6))  # inside the dsf() day range 8.5..11.0
    return d, t


def test_listings_fallback_fills_symbol_without_link_row():
    d, t = _vwap_setup()
    lst = pl.DataFrame({"sec_id": [7], "ticker": ["AB"], "valid_from": [D(2009, 1, 1)], "valid_to": [None]},
                       schema={"sec_id": pl.Int64, "ticker": pl.String, "valid_from": pl.Date, "valid_to": pl.Date})
    out, _ = build(d, PERMNO, t, lst)
    assert out["vwap_rth"][0] == 9.5 and out["source"][0] == "crsp_ciz+taq"
    out2, _ = build(d, PERMNO, t, None)
    assert out2["vwap_rth"][0] is None


def test_link_row_beats_conflicting_listings_row():
    d, t = _vwap_setup()
    ids = idm((7, "permno", "10", D(2009, 1, 1), None), (7, "taq_symbol", "AB", D(2009, 1, 1), None))
    lst = pl.DataFrame({"sec_id": [9], "ticker": ["AB"], "valid_from": [D(2009, 1, 1)], "valid_to": [None]},
                       schema={"sec_id": pl.Int64, "ticker": pl.String, "valid_from": pl.Date, "valid_to": pl.Date})
    out, _ = build(d, ids, t, lst)
    assert out["vwap_all"][0] == 9.6


def test_ambiguity_within_chosen_priority_gives_null():
    d, t = _vwap_setup()
    lst = pl.DataFrame({"sec_id": [7, 9], "ticker": ["AB", "AB"], "valid_from": [D(2009, 1, 1)] * 2, "valid_to": [None, None]},
                       schema={"sec_id": pl.Int64, "ticker": pl.String, "valid_from": pl.Date, "valid_to": pl.Date})
    out, _ = build(d, PERMNO, t, lst)
    assert out["vwap_rth"][0] is None


def test_unmapped_permno_dropped_and_counted():
    ids = idm((7, "permno", "10", D(2015, 3, 3), None))  # valid only from the 3rd
    out, stats = build(rows({}, {"dlycaldt": D(2015, 3, 3)}, {"permno": 99}), ids)
    assert out["date"].to_list() == [D(2015, 3, 3)]
    assert stats["dropped_unmapped"] == 2


@pytest.mark.parametrize("successor_return", [None, 0.0, 0.02])
@pytest.mark.parametrize("adjacent", [False, True])
def test_handoff_only_fills_missing_return_on_next_session(successor_return, adjacent):
    last, intervening, handoff = D(2015, 3, 6), D(2015, 3, 9), D(2015, 3, 10)
    ids = idm(
        (7, "permno", "10", D(2009, 1, 1), last),
        (7, "permno", "11", handoff, None),
        (8, "permno", "12", intervening, None),
    )
    source = [
        {"permno": 11, "dlycaldt": handoff, "dlyclose": 8.0, "dlyret": successor_return},
        {"dlycaldt": handoff, "dlyclose": None, "dlyprc": 0.0, "dlyprcflg": "DP", "dlyret": -0.35},
        {"dlycaldt": last},
    ]
    if not adjacent:
        source.append({"permno": 12, "dlycaldt": intervening})
    out, stats = build(rows(*source), ids)
    same_security = out.filter(pl.col("sec_id") == 7).select("date", "close", "returns")
    expected = -0.35 if adjacent and successor_return is None else successor_return
    assert same_security.rows() == [(last, 10.0, 0.01), (handoff, 8.0, expected)]
    assert stats["handoff_merged"] == int(adjacent)
    assert stats["dropped_unmapped"] == int(not adjacent)


def test_taq_resolution_uses_only_the_candidates_valid_each_day():
    dates = [D(2015, 3, day) for day in range(2, 7)]
    ids = idm(
        (7, "permno", "10", dates[0], None),
        (8, "permno", "11", dates[0], None),
        (8, "taq_symbol", "AB", dates[1], dates[3]),
        (7, "taq_symbol", "AB", dates[2], dates[2]),
    )
    listings = pl.DataFrame({"sec_id": [7], "ticker": ["AB"], "valid_from": [dates[0]], "valid_to": [dates[4]]})
    trades = rows(*({"permno": p, "dlycaldt": day} for day in dates for p in (10, 11)))
    daily_taq = taq(*((day, "AB", None, 9.0, 9.1) for day in dates))
    out, _ = build(trades, ids, daily_taq, listings)
    assert out.filter(pl.col("vwap_all").is_not_null()).select("sec_id", "date", "vwap_rth", "vwap_all").rows() == [
        (7, dates[0], 9.0, 9.1), (7, dates[4], 9.0, 9.1), (8, dates[1], 9.0, 9.1), (8, dates[3], 9.0, 9.1),
    ]


def test_build_equity_daily_uploads_via_put_files_with_valid_etags(tmp_path, monkeypatch):
    import hashlib
    import threading
    from unittest.mock import MagicMock

    from alphalab.lake.client import LakeClient, mirror_etag

    s3 = MagicMock()
    uploaded: dict[str, bytes] = {}
    lock = threading.Lock()

    def put_object(*, Bucket, Key, Body):
        data = Body.read() if hasattr(Body, "read") else Body
        etag = hashlib.md5(data).hexdigest()
        with lock:
            uploaded[Key] = data
        return {"ETag": f'"{etag}"'}

    s3.put_object.side_effect = put_object
    s3.get_paginator.return_value.paginate.return_value = [{"Contents": []}]
    monkeypatch.setattr("alphalab.lake.client.boto3.Session", MagicMock(return_value=MagicMock(client=MagicMock(return_value=s3))))

    client = LakeClient(bucket="b", profile="p", endpoint="http://e", mirror_root=tmp_path)
    monkeypatch.setattr(client, "put_file", lambda *a, **kw: pytest.fail("build_equity_daily must use put_files"))
    batches: list[list[str]] = []
    real_put_files = client.put_files

    def spy_put_files(items, max_workers=None):
        pairs = list(items)
        batches.append([key for _, key in pairs])
        return real_put_files(pairs, max_workers=max_workers)

    monkeypatch.setattr(client, "put_files", spy_put_files)

    master_dir = client.local_path(ed.MASTER_PREFIX.rstrip("/"))
    master_dir.mkdir(parents=True, exist_ok=True)
    PERMNO.write_parquet(master_dir / "id_map.parquet")
    pl.DataFrame(
        {"sec_id": [7], "ticker": ["AB"], "valid_from": [D(2009, 1, 1)], "valid_to": [None]},
        schema={"sec_id": pl.Int64, "ticker": pl.String, "valid_from": pl.Date, "valid_to": pl.Date},
    ).write_parquet(master_dir / "listings.parquet")
    dsf_dir = client.local_path(ed.DSF_KEY.rstrip("/"))
    dsf_dir.mkdir(parents=True, exist_ok=True)
    rows({"dlycaldt": D(2015, 3, 2)}, {"dlycaldt": D(2016, 3, 2)}).write_parquet(dsf_dir / "part-0.parquet")

    paths = ed.build_equity_daily(client, years=range(2015, 2017))
    assert [p.name for p in paths] == ["year=2015.parquet", "year=2016.parquet"]
    assert len(batches) == 1
    expected_keys = {
        f"{ed.UPLOAD_PREFIX}year={year}.{suf}"
        for year in (2015, 2016)
        for suf in ("parquet", "meta.json")
    }
    assert set(uploaded) == expected_keys
    s3.head_object.assert_not_called()
    for key, payload in uploaded.items():
        local = client.local_path(key)
        assert local.read_bytes() == payload
        assert mirror_etag(local) == hashlib.md5(payload).hexdigest()
