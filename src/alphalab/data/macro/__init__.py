"""FRED Macro & Liquidity Regime PIT collector and feature builder."""

from alphalab.data.macro.client import (
    FRED_CSV_URL,
    FRED_RAW_SCHEMA,
    FRED_SERIES_BY_FIELD,
    FRED_SERIES_SPECS,
    FredMacroClient,
    FredSeriesSpec,
    parse_fred_csv,
)
from alphalab.data.macro.features import (
    MACRO_FIELDS,
    MacroFeatureBuilder,
    build_macro_table,
    build_macro_wide_features,
)

__all__ = [
    "FRED_CSV_URL",
    "FRED_RAW_SCHEMA",
    "FRED_SERIES_SPECS",
    "FRED_SERIES_BY_FIELD",
    "MACRO_FIELDS",
    "FredSeriesSpec",
    "FredMacroClient",
    "MacroFeatureBuilder",
    "parse_fred_csv",
    "build_macro_table",
    "build_macro_wide_features",
]
