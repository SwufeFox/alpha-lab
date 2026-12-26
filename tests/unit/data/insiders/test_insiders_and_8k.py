"""Unit tests for SEC EDGAR Form 4 insider trading & Form 8-K corporate event PIT collector."""

from __future__ import annotations

import datetime as dt
from unittest.mock import Mock

import polars as pl
import pytest

from alphalab.data.insiders import (
    EVENT_8K_FIELDS,
    INSIDER_FIELDS,
    EdgarSubmissionsClient,
    build_8k_features,
    build_insider_features,
    extract_8k_events,
    parse_8k_items,
    parse_form4_xml,
    resolve_raw_form4_url,
)
from alphalab.data.insiders.client import transactions_to_df

SAMPLE_FORM4_XML_MIXED = """<?xml version="1.0"?>
<ownershipDocument>
  <documentType>4</documentType>
  <periodOfReport>2026-12-22</periodOfReport>
  <issuer>
    <issuerCik>0000320193</issuerCik>
    <issuerName>Apple Inc.</issuerName>
    <issuerTradingSymbol>AAPL</issuerTradingSymbol>
  </issuer>
  <reportingOwner>
    <reportingOwnerId>
      <rptOwnerCik>0001780525</rptOwnerCik>
      <rptOwnerName>Jane Officer</rptOwnerName>
    </reportingOwnerId>
    <reportingOwnerRelationship>
      <isDirector>false</isDirector>
      <isOfficer>true</isOfficer>
      <isTenPercentOwner>0</isTenPercentOwner>
      <officerTitle>CFO</officerTitle>
    </reportingOwnerRelationship>
  </reportingOwner>
  <aff10b5One>true</aff10b5One>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <transactionDate><value>2026-12-20</value></transactionDate>
      <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>1000</value></transactionShares>
        <transactionPricePerShare><value>250.50</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
      </transactionAmounts>
    </nonDerivativeTransaction>
    <nonDerivativeTransaction>
      <transactionDate><value>2026-12-21</value></transactionDate>
      <transactionCoding><transactionCode>S</transactionCode></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>400</value></transactionShares>
        <transactionPricePerShare><value>255.00</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>D</value></transactionAcquiredDisposedCode>
      </transactionAmounts>
    </nonDerivativeTransaction>
    <nonDerivativeTransaction>
      <transactionDate><value>2026-12-21</value></transactionDate>
      <transactionCoding><transactionCode>M</transactionCode></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>5000</value></transactionShares>
        <transactionPricePerShare><footnoteId id="F1"/></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
      </transactionAmounts>
    </nonDerivativeTransaction>
    <nonDerivativeTransaction>
      <transactionDate><value>2026-12-21</value></transactionDate>
      <transactionCoding><transactionCode>F</transactionCode></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>200</value></transactionShares>
        <transactionPricePerShare><value>255.00</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>D</value></transactionAcquiredDisposedCode>
      </transactionAmounts>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
</ownershipDocument>
"""

SAMPLE_FORM4_XML_DIRECTOR_INT_FLAGS = """<?xml version="1.0"?>
<ownershipDocument>
  <issuer><issuerTradingSymbol>NVDA</issuerTradingSymbol></issuer>
  <reportingOwner>
    <reportingOwnerId><rptOwnerName>Director One</rptOwnerName></reportingOwnerId>
    <reportingOwnerRelationship>
      <isDirector>1</isDirector>
      <isOfficer>0</isOfficer>
      <isTenPercentOwner>1</isTenPercentOwner>
    </reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <transactionDate><value>2026-12-10</value></transactionDate>
      <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>2000</value></transactionShares>
        <transactionPricePerShare><value>130.00</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
      </transactionAmounts>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
</ownershipDocument>
"""


class TestForm4XmlParsing:
    def test_resolve_raw_form4_url_strips_xsl_prefix(self):
        url = resolve_raw_form4_url(
            "0000320193",
            "0001140361-26-049485",
            "xslF345X06/form4.xml",
        )
        assert url == "https://www.sec.gov/Archives/edgar/data/320193/000114036126049485/form4.xml"

        direct = resolve_raw_form4_url("320193", "0001140361-26-049485", "wf-form4.xml")
        assert direct == "https://www.sec.gov/Archives/edgar/data/320193/000114036126049485/wf-form4.xml"

    def test_parse_form4_open_market_p_and_s_only(self):
        txs = parse_form4_xml(
            SAMPLE_FORM4_XML_MIXED,
            filing_date=dt.date(2026, 12, 23),
            accn="0001140361-26-049485",
            cik="320193",
        )
        # M (RSU vest) and F (tax withholding) excluded; only P and S kept
        assert len(txs) == 2
        buy, sell = txs
        assert buy.transaction_code == "P"
        assert buy.filing_date == dt.date(2026, 12, 23)
        assert buy.transaction_date == dt.date(2026, 12, 20)
        assert buy.usd_value == pytest.approx(250_500.0)
        assert buy.is_officer is True
        assert buy.is_director is False
        assert buy.is_10b5_1 is True

        assert sell.transaction_code == "S"
        assert sell.usd_value == pytest.approx(102_000.0)

    def test_parse_form4_numeric_bool_flags(self):
        txs = parse_form4_xml(
            SAMPLE_FORM4_XML_DIRECTOR_INT_FLAGS,
            filing_date="2026-12-12",
            accn="0001-26-000001",
            cik="1045810",
        )
        assert len(txs) == 1
        assert txs[0].is_director is True
        assert txs[0].is_officer is False
        assert txs[0].is_ten_percent_owner is True
        assert txs[0].usd_value == pytest.approx(260_000.0)

    def test_parse_form4_blocks_xxe_doctype_and_entity(self):
        xxe = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            '<ownershipDocument><issuer><issuerTradingSymbol>&xxe;</issuerTradingSymbol></issuer></ownershipDocument>'
        )
        with pytest.raises(ValueError, match="Unsafe XML"):
            parse_form4_xml(xxe, filing_date="2026-12-23", accn="0001", cik="320193")


class TestForm8KExtraction:
    def test_parse_8k_items_handles_strings_and_lists(self):
        assert parse_8k_items("2.02,9.01") == {"2.02", "9.01"}
        assert parse_8k_items(["1.01", "5.02", "2.05"]) == {"1.01", "5.02", "2.05"}
        assert parse_8k_items("2.02; 5.02") == {"2.02", "5.02"}
        assert parse_8k_items(None) == set()

    def test_extract_8k_events_all_target_items_and_dedup(self):
        payload = {
            "tickers": ["AAPL"],
            "filings": {
                "recent": {
                    "form": ["8-K", "4", "8-K", "8-K/A"],
                    "filingDate": ["2026-11-02", "2026-11-03", "2026-09-15", "2026-08-01"],
                    "reportDate": ["2026-11-01", "2026-11-01", "2026-09-14", "2026-07-30"],
                    "accessionNumber": ["0001", "0002", "0003", "0004"],
                    "items": ["2.02,9.01", "", ["1.01", "5.02"], "2.05"],
                }
            },
        }
        df = extract_8k_events(payload, cik="320193")
        assert len(df) == 3
        assert df["accn"].to_list() == ["0004", "0003", "0001"]  # sorted by filing_date
        by_accn = {row["accn"]: row for row in df.iter_rows(named=True)}
        assert by_accn["0001"]["item_2_02"] is True
        assert by_accn["0001"]["item_5_02"] is False
        assert by_accn["0003"]["item_1_01"] is True
        assert by_accn["0003"]["item_5_02"] is True
        assert by_accn["0004"]["item_2_05"] is True


class TestEdgarSubmissionsClient:
    def test_rejects_rate_limit_above_8_rps(self):
        with pytest.raises(ValueError, match="8.0"):
            EdgarSubmissionsClient(max_rate=10.0)

    def test_collects_form4_and_8k_with_caching_and_headers(self, tmp_path):
        mock_session = Mock()
        subs_payload = {
            "tickers": ["AAPL"],
            "filings": {
                "recent": {
                    "form": ["4", "8-K"],
                    "filingDate": ["2026-12-23", "2026-11-02"],
                    "reportDate": ["2026-12-22", "2026-11-01"],
                    "accessionNumber": ["0001140361-26-049485", "0000320193-26-000024"],
                    "primaryDocument": ["xslF345X06/form4.xml", "aapl-8k.htm"],
                    "items": ["", "2.02,9.01"],
                },
                "files": [],
            },
        }

        def fake_get(url, headers, timeout):
            assert "User-Agent" in headers and "TestAgent" in headers["User-Agent"]
            resp = Mock(status_code=200)
            resp.raise_for_status = Mock()
            if "submissions/CIK0000320193.json" in url:
                import json
                resp.text = json.dumps(subs_payload)
                resp.json.return_value = subs_payload
            else:
                assert url.endswith("/000114036126049485/form4.xml")
                resp.text = SAMPLE_FORM4_XML_MIXED
            return resp

        mock_session.get.side_effect = fake_get
        limiter = Mock()

        client = EdgarSubmissionsClient(
            user_agent="TestAgent test@example.com",
            cache_dir=tmp_path,
            rate_limiter=limiter,
            session=mock_session,
        )
        f4 = client.collect_form4_transactions("320193")
        f8 = client.collect_8k_events("320193")
        assert len(f4) == 2
        assert len(f8) == 1
        assert mock_session.get.call_count == 2  # submissions once (cached for f8!) + 1 form4 xml

        # Second call hits disk cache completely -> 0 additional HTTP requests
        calls_before = mock_session.get.call_count
        f4_cached = client.collect_form4_transactions("320193")
        assert len(f4_cached) == 2
        assert mock_session.get.call_count == calls_before


class TestInsiderAnd8kPitFeatures:
    def test_insider_strict_pit_alignment_weekend_roll_and_60d_ratio(self):
        # Mon Jan 8 .. Fri Jan 12, then Mon Jan 15 .. Tue Jan 16
        days = [
            dt.date(2024, 1, 5),   # Fri (idx 0)
            dt.date(2024, 1, 8),   # Mon (idx 1)
            dt.date(2024, 1, 9),   # Tue (idx 2)
            dt.date(2024, 1, 10),  # Wed (idx 3)
            dt.date(2024, 1, 11),  # Thu (idx 4)
        ]
        # tx1: trade date Jan 2, FILED Saturday Jan 6 -> MUST appear on Mon Jan 8 (NOT Fri Jan 5!)
        # tx2: pre-window filing Dec 1, 2023 -> MUST NOT pile up on Fri Jan 5!
        # tx3: director (non-officer) buy filed Tue Jan 9 -> officer_buy_flag MUST remain 0.0
        # tx4: officer sell filed Wed Jan 10 -> officer_buy_flag MUST remain 0.0
        txs = parse_form4_xml(
            SAMPLE_FORM4_XML_MIXED, filing_date=dt.date(2024, 1, 6), accn="a1", cik="320193", security_id="AAPL"
        )
        dir_txs = parse_form4_xml(
            SAMPLE_FORM4_XML_DIRECTOR_INT_FLAGS, filing_date=dt.date(2024, 1, 9), accn="a2", cik="320193", security_id="AAPL"
        )
        old_txs = parse_form4_xml(
            SAMPLE_FORM4_XML_DIRECTOR_INT_FLAGS, filing_date=dt.date(2023, 12, 1), accn="a0", cik="320193", security_id="AAPL"
        )
        tx_df = transactions_to_df([*old_txs, *txs, *dir_txs])

        feats = build_insider_features(tx_df, trading_days=days, security_ids=["AAPL", "MSFT"])
        assert set(feats.keys()) == set(INSIDER_FIELDS)

        # Fri Jan 5 (idx 0): 0 (neither old Dec 1 nor Sat Jan 6 leaks onto Fri Jan 5!)
        assert feats["insider_buy_usd"]["AAPL"][0] == 0.0
        assert feats["insider_sell_usd"]["AAPL"][0] == 0.0
        assert feats["insider_net_ratio_60d"]["AAPL"][0] is None

        # Mon Jan 8 (idx 1): receives Saturday Jan 6 filing (buy=250500, sell=102000, officer buy=1.0)
        assert feats["insider_buy_usd"]["AAPL"][1] == pytest.approx(250_500.0)
        assert feats["insider_sell_usd"]["AAPL"][1] == pytest.approx(102_000.0)
        assert feats["insider_net_usd"]["AAPL"][1] == pytest.approx(148_500.0)
        assert feats["insider_buy_count"]["AAPL"][1] == 1.0
        assert feats["insider_sell_count"]["AAPL"][1] == 1.0
        assert feats["insider_officer_buy_flag"]["AAPL"][1] == 1.0
        assert feats["insider_net_ratio_60d"]["AAPL"][1] == pytest.approx(
            (250_500.0 - 102_000.0) / (250_500.0 + 102_000.0)
        )

        # Tue Jan 9 (idx 2): non-officer director buy 260,000 -> officer_buy_flag == 0.0
        assert feats["insider_buy_usd"]["AAPL"][2] == pytest.approx(260_000.0)
        assert feats["insider_officer_buy_flag"]["AAPL"][2] == 0.0
        # 60d ratio accumulates Mon + Tue causally
        assert feats["insider_net_ratio_60d"]["AAPL"][2] == pytest.approx(
            (510_500.0 - 102_000.0) / (510_500.0 + 102_000.0)
        )

        # Inactive security MSFT has zeros & None 60d ratio
        assert feats["insider_buy_usd"]["MSFT"].to_list() == [0.0] * 5
        assert feats["insider_net_ratio_60d"]["MSFT"].null_count() == 5

    def test_8k_strict_pit_and_days_since_8k_with_prewindow_event(self):
        days = [
            dt.date(2024, 1, 5),   # Fri (idx 0)
            dt.date(2024, 1, 8),   # Mon (idx 1)
            dt.date(2024, 1, 9),   # Tue (idx 2)
            dt.date(2024, 1, 10),  # Wed (idx 3)
        ]
        events = pl.DataFrame({
            "security_id": ["AAPL", "AAPL", "AAPL"],
            "filing_date": [dt.date(2024, 1, 1), dt.date(2024, 1, 6), dt.date(2024, 1, 10)],
            "item_2_02": [False, True, False],
            "item_5_02": [False, False, True],
        })
        feats = build_8k_features(events, trading_days=days, security_ids=["AAPL", "MSFT"])
        assert set(feats.keys()) == set(EVENT_8K_FIELDS)

        # Pre-window Jan 1 does NOT set event_8k_any on Fri Jan 5,
        # but DOES anchor days_since_8k on Fri Jan 5 to 4.0 days!
        assert feats["event_8k_any"]["AAPL"].to_list() == [0.0, 1.0, 0.0, 1.0]
        assert feats["event_8k_earnings"]["AAPL"].to_list() == [0.0, 1.0, 0.0, 0.0]
        assert feats["event_8k_exec_chg"]["AAPL"].to_list() == [0.0, 0.0, 0.0, 1.0]
        # days_since_8k:
        #   Fri Jan 5 -> Jan 5 - Jan 1 = 4.0
        #   Mon Jan 8 -> Jan 8 - Jan 6 = 2.0 (Saturday filing observed Monday)
        #   Tue Jan 9 -> Jan 9 - Jan 6 = 3.0
        #   Wed Jan 10 -> Jan 10 - Jan 10 = 0.0
        assert feats["days_since_8k"]["AAPL"].to_list() == [4.0, 2.0, 3.0, 0.0]
        assert feats["days_since_8k"]["MSFT"].null_count() == 4
