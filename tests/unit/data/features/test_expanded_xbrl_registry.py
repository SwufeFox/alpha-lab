"""Tests for expanded SEC EDGAR XBRL fundamental registry, mappings, and derived factors."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from alphalab.data.features.builders.fundamental import FundamentalFeatureBuilder
from alphalab.data.features.registry import (
    ALL_FIELDS,
    VALID_FIELD_NAMES,
    FieldCategory,
    FieldSource,
    _DERIVED_FORMULAS,
    get_build_order,
)
from alphalab.data.fundamental.client import (
    DURATION_CONCEPTS,
    EDGARDataSource,
    MAPPINGS,
)

EXPECTED_NEW_RAW_XBRL = (
    "rd_expense",
    "stock_based_comp",
    "share_buybacks",
    "debt_issuance",
    "debt_repayment",
    "intangibles",
    "accounts_payable",
    "interest_expense",
    "lease_liab_curr",
    "lease_liab_lt",
    "deferred_tax_liab",
    "deferred_tax_asset",
    "eps_diluted",
    "shares_diluted",
    "preferred_stock",
    "minority_interest",
    "other_curr_assets",
    "other_curr_liab",
    "short_term_investments",
    "restricted_cash",
    "accrued_liabilities",
    "unearned_revenue",
    "amortization",
    "impairment",
)

EXPECTED_NEW_DERIVED = (
    "free_cashflow",
    "net_debt",
    "total_payout",
    "payout_yield",
    "buyback_yield",
    "rd_to_sales",
    "rd_to_assets",
    "sbc_to_sales",
    "sbc_to_fcf",
    "gross_profitability",
    "operating_profitability",
    "sloan_accruals",
    "cash_conversion",
    "roic",
    "ev_to_ebitda",
    "ev_to_sales",
    "fcf_yield",
    "earnings_yield",
    "book_to_market",
    "debt_to_equity",
    "debt_to_ebitda",
    "interest_coverage",
    "asset_turnover",
    "net_margin",
    "gross_margin",
    "operating_margin",
    "capex_to_sales",
    "capex_to_depre",
    "cash_to_assets",
    "working_cap_to_assets",
)


class TestExpandedXbrlRegistry:
    def test_all_24_new_raw_xbrl_fields_registered_and_mapped(self):
        for field_name in EXPECTED_NEW_RAW_XBRL:
            assert field_name in ALL_FIELDS, f"Missing raw XBRL field: {field_name}"
            assert field_name in VALID_FIELD_NAMES
            spec = ALL_FIELDS[field_name]
            assert spec.category == FieldCategory.FUNDAMENTAL
            assert spec.source == FieldSource.FUNDAMENTAL_RAW
            assert spec.concept in MAPPINGS, f"Concept '{spec.concept}' missing in sec_mapping.yaml"
            tags = MAPPINGS[spec.concept]
            assert isinstance(tags, list) and len(tags) >= 1
            for tag in tags:
                assert ":" in tag, f"Malformed XBRL tag without namespace prefix: {tag}"

    def test_all_30_new_derived_factors_registered_and_dag_ordered(self):
        order = get_build_order()
        pos = {name: idx for idx, name in enumerate(order)}
        for field_name in EXPECTED_NEW_DERIVED:
            assert field_name in ALL_FIELDS, f"Missing derived factor: {field_name}"
            assert field_name in _DERIVED_FORMULAS
            spec = ALL_FIELDS[field_name]
            assert spec.category == FieldCategory.DERIVED
            assert spec.source == FieldSource.COMPUTED
            assert len(spec.depends_on) >= 2
            for dep in spec.depends_on:
                assert dep in ALL_FIELDS
                assert pos[dep] < pos[field_name], f"{dep} must precede {field_name}"

    def test_duration_concepts_classification_excludes_non_additive_shares_diluted(self):
        expected_duration = {
            "rd_expense",
            "stock_based_comp",
            "share_buybacks",
            "debt_issuance",
            "debt_repayment",
            "interest_expense",
            "eps_diluted",
            "amortization",
            "impairment",
        }
        for c in expected_duration:
            assert c in DURATION_CONCEPTS, f"Flow concept {c} must be in DURATION_CONCEPTS"

        expected_non_duration = {
            "shares_diluted",  # weighted average, MUST NOT be YTD-differenced
            "intangibles",
            "accounts_payable",
            "lease_liab_curr",
            "lease_liab_lt",
            "deferred_tax_liab",
            "deferred_tax_asset",
            "preferred_stock",
            "minority_interest",
            "other_curr_assets",
            "other_curr_liab",
            "short_term_investments",
            "restricted_cash",
            "accrued_liabilities",
            "unearned_revenue",
        }
        for c in expected_non_duration:
            assert c not in DURATION_CONCEPTS, f"Instant/average concept {c} must NOT be in DURATION_CONCEPTS"

    def test_eps_diluted_unit_selection_and_shares_diluted_no_differencing(self):
        mock_response = {
            "cik": 320193,
            "facts": {
                "us-gaap": {
                    "EarningsPerShareDiluted": {
                        "label": "Diluted EPS",
                        "units": {
                            "USD/shares": [
                                {"val": 1.5, "start": "2024-01-01", "end": "2024-03-31", "filed": "2024-05-01", "form": "10-Q"},
                                {"val": 3.2, "start": "2024-01-01", "end": "2024-06-30", "filed": "2024-08-01", "form": "10-Q"},
                            ]
                        },
                    },
                    "WeightedAverageNumberOfDilutedSharesOutstanding": {
                        "label": "Diluted Shares",
                        "units": {
                            "shares": [
                                {"val": 15_000_000_000.0, "start": "2024-01-01", "end": "2024-03-31", "filed": "2024-05-01", "form": "10-Q"},
                                {"val": 14_900_000_000.0, "start": "2024-01-01", "end": "2024-06-30", "filed": "2024-08-01", "form": "10-Q"},
                            ]
                        },
                    },
                }
            },
        }
        src = EDGARDataSource(cik="0000320193", response=mock_response)

        eps_pts = src.extract_concept("eps_diluted")
        assert eps_pts is not None and len(eps_pts) == 2
        # Q2 standalone EPS = 3.2 - 1.5 = 1.7 (duration normalized)
        assert eps_pts[0].value == pytest.approx(1.5)
        assert eps_pts[1].value == pytest.approx(1.7)
        assert eps_pts[1].timestamp == date(2024, 8, 1)

        sh_pts = src.extract_concept("shares_diluted")
        assert sh_pts is not None and len(sh_pts) == 2
        # Weighted average shares must NOT be differenced to -100M
        assert sh_pts[0].value == pytest.approx(15_000_000_000.0)
        assert sh_pts[1].value == pytest.approx(14_900_000_000.0)

    def test_all_30_derived_quant_factors_numerical_accuracy(self):
        days = [date(2024, 1, 2), date(2024, 1, 3)]
        sids = ["A", "B"]

        def _wide(va: float, vb: float) -> pl.DataFrame:
            return pl.DataFrame({"Date": days, "A": [va, va], "B": [vb, vb]})

        # Provide exact synthetic values for all upstream inputs
        built: dict[str, pl.DataFrame] = {
            "assets": _wide(1000.0, 2000.0),
            "equity": _wide(500.0, 1000.0),
            "cash": _wide(100.0, 200.0),
            "assets_curr": _wide(300.0, 600.0),
            "liabilities_curr": _wide(150.0, 200.0),
            "debt_lt": _wide(200.0, 300.0),
            "debt_st": _wide(50.0, 100.0),
            "sales": _wide(800.0, 1600.0),
            "gross_profit": _wide(400.0, 640.0),
            "operating_income": _wide(200.0, 320.0),
            "income": _wide(150.0, 240.0),
            "depre_amort": _wide(50.0, 80.0),
            "cashflow_op": _wide(220.0, 300.0),
            "capex": _wide(70.0, 100.0),
            "dividend": _wide(20.0, 40.0),
            "share_buybacks": _wide(80.0, 60.0),
            "rd_expense": _wide(100.0, 160.0),
            "stock_based_comp": _wide(30.0, 40.0),
            "interest_expense": _wide(10.0, 0.0),  # B has 0 interest_expense -> None coverage
            "cap": _wide(2000.0, 4000.0),
        }
        builder = FundamentalFeatureBuilder(".")
        for name in get_build_order():
            if name in _DERIVED_FORMULAS and all(d in built for d in _DERIVED_FORMULAS[name][0]):
                built[name] = builder.build_derived(name, built, days, sids)

        # Verify all 30 new derived factors built with exact expected values for security A
        expected_a = {
            "free_cashflow": 150.0,              # 220 - 70
            "net_debt": 150.0,                   # (200 + 50) - 100
            "total_payout": 100.0,               # 20 + 80
            "payout_yield": 100.0 / 2000.0,      # 0.05
            "buyback_yield": 80.0 / 2000.0,      # 0.04
            "rd_to_sales": 100.0 / 800.0,        # 0.125
            "rd_to_assets": 100.0 / 1000.0,      # 0.10
            "sbc_to_sales": 30.0 / 800.0,        # 0.0375
            "sbc_to_fcf": 30.0 / 150.0,          # 0.20
            "gross_profitability": 400.0 / 1000.0,
            "operating_profitability": 200.0 / 500.0,
            "sloan_accruals": (150.0 - 220.0) / 1000.0,  # -0.07
            "cash_conversion": 220.0 / 250.0,    # 220 / (200 + 50)
            "roic": 200.0 / 600.0,               # 200 / (500 + 200 - 100)
            "ev_to_ebitda": 2100.0 / 250.0,      # (2000 + 200 - 100) / 250
            "ev_to_sales": 2100.0 / 800.0,
            "fcf_yield": 150.0 / 2000.0,
            "earnings_yield": 150.0 / 2000.0,
            "book_to_market": 500.0 / 2000.0,
            "debt_to_equity": 250.0 / 500.0,
            "debt_to_ebitda": 250.0 / 250.0,
            "interest_coverage": 200.0 / 10.0,
            "asset_turnover": 800.0 / 1000.0,
            "net_margin": 150.0 / 800.0,
            "gross_margin": 400.0 / 800.0,
            "operating_margin": 200.0 / 800.0,
            "capex_to_sales": 70.0 / 800.0,
            "capex_to_depre": 70.0 / 50.0,
            "cash_to_assets": 100.0 / 1000.0,
            "working_cap_to_assets": 150.0 / 1000.0,
        }
        assert set(expected_a.keys()) == set(EXPECTED_NEW_DERIVED)
        for name, expected_val in expected_a.items():
            assert name in built, f"{name} was not built"
            actual = built[name]["A"][0]
            assert actual == pytest.approx(expected_val), f"{name}: {actual} != {expected_val}"

        # Safe division by zero for security B interest_coverage
        assert built["interest_coverage"]["B"][0] is None

    def test_feature_builder_integrates_all_new_sources_end_to_end(self, raw_data_dir, trading_days, security_ids):
        from unittest.mock import Mock
        from alphalab.data.features.builder import FeatureBuilder

        # Add raw FINRA, Form 4, Form 8-K, and FRED parquet files
        sv_dir = raw_data_dir / "data" / "raw" / "short_volume"
        sv_dir.mkdir(parents=True)
        pl.DataFrame({
            "date": trading_days,
            "security_id": ["SEC001"] * len(trading_days),
            "short_vol": [500.0 + i * 10.0 for i in range(len(trading_days))],
            "short_exempt_vol": [10.0] * len(trading_days),
            "total_vol": [1000.0] * len(trading_days),
        }).write_parquet(sv_dir / "short_volume.parquet")

        ins_dir = raw_data_dir / "data" / "raw" / "insiders"
        ins_dir.mkdir(parents=True)
        pl.DataFrame({
            "security_id": ["SEC001"],
            "filing_date": [trading_days[3]],
            "transaction_code": ["P"],
            "usd_value": [250_000.0],
            "is_officer": [True],
        }).write_parquet(ins_dir / "form4.parquet")
        pl.DataFrame({
            "security_id": ["SEC001"],
            "filing_date": [trading_days[2]],
            "item_2_02": [True],
            "item_5_02": [False],
        }).write_parquet(ins_dir / "form8k.parquet")

        macro_dir = raw_data_dir / "data" / "raw" / "macro"
        macro_dir.mkdir(parents=True)
        pl.DataFrame({
            "observation_date": [date(2024, 1, 2)] * 3,
            "as_of_date": [date(2024, 1, 3), date(2024, 1, 4), date(2024, 1, 4)],
            "series_id": ["RRPONTSYD", "WALCL", "WTREGEN"],
            "field_name": ["fred_rrp", "fred_walcl", "fred_tga"],
            "value": [500.0, 7_500_000.0, 700_000.0],
        }).write_parquet(macro_dir / "fred.parquet")

        mock_sm = Mock()
        mock_sm.master_tb = pl.DataFrame({
            "security_id": ["SEC001", "SEC002"],
            "symbol": ["AAPL", "MSFT"],
            "sector": ["IT", "IT"],
            "industry": ["HW", "SW"],
            "subindustry": ["CE", "SS"],
            "exchange": ["NASDAQ", "NASDAQ"],
        })

        builder = FeatureBuilder(str(raw_data_dir), mock_sm)
        written = builder.build_all(trading_days, security_ids, overwrite=True)

        assert set(written.keys()) == set(ALL_FIELDS.keys())
        assert builder._built == {}

        # Verify actual values written into Arrow IPC wide matrices
        sr = pl.read_ipc(written["finra_short_ratio"])
        assert sr["SEC001"][0] == pytest.approx(0.5)

        ins_buy = pl.read_ipc(written["insider_buy_usd"])
        assert ins_buy["SEC001"][2] == 0.0
        assert ins_buy["SEC001"][3] == pytest.approx(250_000.0)

        e8k = pl.read_ipc(written["event_8k_earnings"])
        assert e8k["SEC001"][2] == 1.0
        assert e8k["SEC001"][3] == 0.0

        net_liq = pl.read_ipc(written["fred_net_usd_liq"])
        # On trading_days[0] (Jan 2) and [1] (Jan 3): WALCL/TGA (+2d -> Jan 4) not yet available -> None
        assert net_liq["SEC001"][0] is None
        assert net_liq["SEC001"][1] is None
        # On trading_days[2] (Jan 4): (7500000 - 700000)/1000 - 500 = 6300.0
        assert net_liq["SEC001"][2] == pytest.approx(6300.0)
