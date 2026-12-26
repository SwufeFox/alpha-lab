"""Central field registry mapping WQ field names to data sources and build metadata."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from graphlib import TopologicalSorter


class FieldCategory(Enum):
    PRICE_VOLUME = auto()
    FUNDAMENTAL = auto()
    DERIVED = auto()
    GROUP = auto()
    SHORT_VOLUME = auto()
    INSIDER = auto()
    EVENT = auto()
    MACRO = auto()


class FieldSource(Enum):
    TICKS = auto()
    FUNDAMENTAL_RAW = auto()
    COMPUTED = auto()
    METADATA = auto()
    FINRA_SHORT_VOLUME = auto()
    SEC_FORM4 = auto()
    SEC_FORM8K = auto()
    FRED_MACRO = auto()


@dataclass(frozen=True, slots=True)
class FieldSpec:
    wq_name: str
    category: FieldCategory
    source: FieldSource
    concept: str | None = None
    ticks_column: str | None = None
    depends_on: tuple[str, ...] = ()


_DERIVED_FORMULAS = {
    "debt":                    (("debt_lt", "debt_st"), ("+",)),
    "invested_capital":        (("equity", "debt_lt", "cash"), ("+", "-")),
    "enterprise_value":        (("cap", "debt_lt", "cash"), ("+", "-")),
    "ebitda":                  (("operating_income", "depre_amort"), ("+",)),
    "eps":                     (("income", "sharesout"), ("/",)),
    "bookvalue_ps":            (("equity", "sharesout"), ("/",)),
    "operating_expense":       (("cogs", "sga_expense", "depre_amort"), ("+", "+")),
    "current_ratio":           (("assets_curr", "liabilities_curr"), ("/",)),
    "return_equity":           (("income", "equity"), ("/",)),
    "return_assets":           (("income", "assets"), ("/",)),
    "sales_ps":                (("sales", "sharesout"), ("/",)),
    "inventory_turnover":      (("cogs", "inventory"), ("/",)),
    "working_capital":         (("assets_curr", "liabilities_curr"), ("-",)),
    # ── Expanded institutional quant derived factors ──
    "free_cashflow":           (("cashflow_op", "capex"), ("-",)),
    "net_debt":                (("debt", "cash"), ("-",)),
    "total_payout":            (("dividend", "share_buybacks"), ("+",)),
    "payout_yield":            (("total_payout", "cap"), ("/",)),
    "buyback_yield":           (("share_buybacks", "cap"), ("/",)),
    "rd_to_sales":             (("rd_expense", "sales"), ("/",)),
    "rd_to_assets":            (("rd_expense", "assets"), ("/",)),
    "sbc_to_sales":            (("stock_based_comp", "sales"), ("/",)),
    "sbc_to_fcf":              (("stock_based_comp", "free_cashflow"), ("/",)),
    "gross_profitability":     (("gross_profit", "assets"), ("/",)),
    "operating_profitability": (("operating_income", "equity"), ("/",)),
    "sloan_accruals":          (("income", "cashflow_op", "assets"), ("-", "/")),
    "cash_conversion":         (("cashflow_op", "ebitda"), ("/",)),
    "roic":                    (("operating_income", "invested_capital"), ("/",)),
    "ev_to_ebitda":            (("enterprise_value", "ebitda"), ("/",)),
    "ev_to_sales":             (("enterprise_value", "sales"), ("/",)),
    "fcf_yield":               (("free_cashflow", "cap"), ("/",)),
    "earnings_yield":          (("income", "cap"), ("/",)),
    "book_to_market":          (("equity", "cap"), ("/",)),
    "debt_to_equity":          (("debt", "equity"), ("/",)),
    "debt_to_ebitda":          (("debt", "ebitda"), ("/",)),
    "interest_coverage":       (("operating_income", "interest_expense"), ("/",)),
    "asset_turnover":          (("sales", "assets"), ("/",)),
    "net_margin":              (("income", "sales"), ("/",)),
    "gross_margin":            (("gross_profit", "sales"), ("/",)),
    "operating_margin":        (("operating_income", "sales"), ("/",)),
    "capex_to_sales":          (("capex", "sales"), ("/",)),
    "capex_to_depre":          (("capex", "depre_amort"), ("/",)),
    "cash_to_assets":          (("cash", "assets"), ("/",)),
    "working_cap_to_assets":   (("working_capital", "assets"), ("/",)),
}


def _build_registry() -> dict[str, FieldSpec]:
    fields: dict[str, FieldSpec] = {}

    def _pv(name: str, col: str) -> None:
        fields[name] = FieldSpec(
            wq_name=name,
            category=FieldCategory.PRICE_VOLUME,
            source=FieldSource.TICKS,
            ticks_column=col,
        )

    def _pv_computed(name: str, deps: tuple[str, ...]) -> None:
        fields[name] = FieldSpec(
            wq_name=name,
            category=FieldCategory.PRICE_VOLUME,
            source=FieldSource.COMPUTED,
            depends_on=deps,
        )

    def _fnd(name: str, concept: str | None = None) -> None:
        fields[name] = FieldSpec(
            wq_name=name,
            category=FieldCategory.FUNDAMENTAL,
            source=FieldSource.FUNDAMENTAL_RAW,
            concept=concept or name,
        )

    def _derived(name: str, deps: tuple[str, ...]) -> None:
        fields[name] = FieldSpec(
            wq_name=name,
            category=FieldCategory.DERIVED,
            source=FieldSource.COMPUTED,
            depends_on=deps,
        )

    def _group(name: str) -> None:
        fields[name] = FieldSpec(
            wq_name=name,
            category=FieldCategory.GROUP,
            source=FieldSource.METADATA,
        )

    def _ext(name: str, category: FieldCategory, source: FieldSource) -> None:
        fields[name] = FieldSpec(
            wq_name=name,
            category=category,
            source=source,
        )

    # ── Price / Volume (direct ticks columns) ──
    _pv("close", "close")
    _pv("open", "open")
    _pv("high", "high")
    _pv("low", "low")
    _pv("volume", "volume")
    _pv("vwap", "vwap")

    # ── Price / Volume (computed) ──
    _pv_computed("returns", ("close",))
    _pv_computed("adv20", ("volume",))
    _pv_computed("cap", ("close", "sharesout"))
    _pv_computed("split", ())  # stub: 1.0

    # ── Fundamental (raw concepts from sec_mapping.yaml) ──
    _fnd("sharesout")
    _fnd("dividend")
    _fnd("assets")
    _fnd("liabilities")
    _fnd("operating_income")
    _fnd("sales")
    _fnd("capex")
    _fnd("gross_profit")
    _fnd("dividends_common_stock")
    _fnd("equity")
    _fnd("debt_lt")
    _fnd("assets_curr")
    _fnd("goodwill")
    _fnd("income")
    _fnd("revenue")  # alias → same XBRL tags as sales
    _fnd("cashflow_op")
    _fnd("cash")
    _fnd("cogs")
    _fnd("liabilities_curr")
    _fnd("debt_st")
    _fnd("ppent")
    _fnd("cashflow", "cashflow")  # alias of cashflow_op
    _fnd("inventory")
    _fnd("cash_st", "cash_st")  # alias of cash
    _fnd("receivable")
    _fnd("sga_expense")
    _fnd("retained_earnings")
    _fnd("cashflow_fin")
    _fnd("income_tax")
    _fnd("pretax_income")
    _fnd("cashflow_invest", "cashflow_invest")
    _fnd("cashflow_dividends", "cashflow_dividends")  # alias of dividend
    _fnd("depre_amort")

    # ── Fundamental (new sec_mapping concepts) ──
    _fnd("fnd6_drft", "dr_lt")
    _fnd("fnd6_drc", "dr_st")
    _fnd("fnd6_ivaco", "invest_activity_other")
    _fnd("income_beforeextra", "income_before_extra")
    _fnd("fnd6_acdo", "assets_discontinued")
    _fnd("fnd6_clother", "other_income_nt")
    _fnd("fnd6_xrent", "rental_expense")

    # ── Fundamental (expanded institutional XBRL raw concepts) ──
    for raw_concept in (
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
    ):
        _fnd(raw_concept)

    # ── Derived (arithmetic on dependencies) ──
    for name, (deps, _) in _DERIVED_FORMULAS.items():
        _derived(name, deps)
    _derived("sales_growth", ("sales",))

    # ── Group masks ──
    _group("sector")
    _group("industry")
    _group("subindustry")
    _group("exchange")

    # ── FINRA RegSHO Daily Short Sale Volume ──
    for name in (
        "finra_short_vol",
        "finra_short_exempt_vol",
        "finra_total_vol",
        "finra_short_ratio",
        "finra_short_exempt_ratio",
        "finra_short_ratio_z20",
        "finra_short_ratio_chg5",
    ):
        _ext(name, FieldCategory.SHORT_VOLUME, FieldSource.FINRA_SHORT_VOLUME)

    # ── SEC EDGAR Form 4 Insider Trading (strictly PIT by filingDate) ──
    for name in (
        "insider_buy_usd",
        "insider_sell_usd",
        "insider_net_usd",
        "insider_buy_count",
        "insider_sell_count",
        "insider_net_ratio_60d",
        "insider_officer_buy_flag",
    ):
        _ext(name, FieldCategory.INSIDER, FieldSource.SEC_FORM4)

    # ── SEC EDGAR Form 8-K Corporate Events (strictly PIT by filingDate) ──
    for name in (
        "event_8k_any",
        "event_8k_earnings",
        "event_8k_exec_chg",
        "days_since_8k",
    ):
        _ext(name, FieldCategory.EVENT, FieldSource.SEC_FORM8K)

    # ── FRED Macro & Liquidity Regime (strictly PIT lagged) ──
    for name in (
        "fred_hy_oas",
        "fred_ig_oas",
        "fred_t10y2y",
        "fred_t10y3m",
        "fred_dff",
        "fred_t10yie",
        "fred_dtwexbgs",
        "fred_walcl",
        "fred_tga",
        "fred_rrp",
        "fred_net_usd_liq",
        "fred_nfci",
    ):
        _ext(name, FieldCategory.MACRO, FieldSource.FRED_MACRO)

    return fields


ALL_FIELDS: dict[str, FieldSpec] = _build_registry()
VALID_FIELD_NAMES: frozenset[str] = frozenset(ALL_FIELDS)


def get_build_order() -> list[str]:
    """Return field names in dependency-safe build order (topological sort)."""
    graph: dict[str, set[str]] = {}
    for name, spec in ALL_FIELDS.items():
        graph[name] = set(spec.depends_on)
    sorter = TopologicalSorter(graph)
    return list(sorter.static_order())
