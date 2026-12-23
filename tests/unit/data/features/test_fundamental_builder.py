"""Tests for fundamental feature builder."""

import pytest
import polars as pl
from datetime import date


class TestFundamentalBuilderRaw:
    def test_build_raw_assets(self, raw_data_dir, trading_days, security_ids):
        from alphalab.data.features.builders.fundamental import FundamentalFeatureBuilder
        builder = FundamentalFeatureBuilder(str(raw_data_dir))
        result = builder.build_raw("assets", "assets", trading_days, security_ids)

        assert "Date" in result.columns
        assert len(result) == len(trading_days)
        for sid in security_ids:
            assert sid in result.columns

    def test_forward_fill_works(self, raw_data_dir, trading_days, security_ids):
        from alphalab.data.features.builders.fundamental import FundamentalFeatureBuilder
        builder = FundamentalFeatureBuilder(str(raw_data_dir))
        result = builder.build_raw("assets", "assets", trading_days, security_ids)

        # Data is at date(2024,1,5) which is index 3 in trading_days
        # Days 0-2 should be null (before filing), days 3-9 should be filled
        vals = result["SEC001"].to_list()
        assert vals[0] is None  # before filing date
        assert vals[3] == 1e9  # on filing date
        assert vals[9] == 1e9  # forward-filled

    def test_missing_concept_returns_nulls(self, raw_data_dir, trading_days, security_ids):
        from alphalab.data.features.builders.fundamental import FundamentalFeatureBuilder
        builder = FundamentalFeatureBuilder(str(raw_data_dir))
        result = builder.build_raw("nonexistent", "nonexistent_concept", trading_days, security_ids)

        # Should return calendar-only with no value columns added
        assert "Date" in result.columns
        assert len(result) == len(trading_days)

    def test_weekend_filing_and_late_comparative_report(self, tmp_path):
        from alphalab.data.features.builders.fundamental import FundamentalFeatureBuilder

        path = tmp_path / "data" / "raw" / "fundamental" / "SEC001" / "fundamental.parquet"
        path.parent.mkdir(parents=True)
        pl.DataFrame({
            "as_of_date": ["2024-02-03", "2024-02-03", "2024-02-07", "2024-02-08"],
            "end": ["2023-12-31", "2023-09-30", "2023-09-30", "2023-12-31"],
            "concept": ["income"] * 4,
            "value": [4.0, 2.0, 3.0, 5.0],
        }).write_parquet(path)
        sessions = [date(2024, 2, day) for day in (2, 5, 7, 8)]

        result = FundamentalFeatureBuilder(str(tmp_path)).build_raw("income", "income", sessions, ["SEC001"])

        assert result["SEC001"].to_list() == [None, 4.0, 4.0, 5.0]


class TestFundamentalBuilderDerived:
    @pytest.fixture
    def built_deps(self, raw_data_dir, trading_days, security_ids):
        """Pre-build fundamental dependencies."""
        from alphalab.data.features.builders.fundamental import FundamentalFeatureBuilder
        builder = FundamentalFeatureBuilder(str(raw_data_dir))
        deps = {}
        for concept in ["assets", "liabilities", "income", "equity", "sharesout",
                        "debt_lt", "debt_st", "cash", "assets_curr", "liabilities_curr",
                        "sales", "cogs", "operating_income", "depre_amort",
                        "sga_expense", "inventory"]:
            deps[concept] = builder.build_raw(concept, concept, trading_days, security_ids)
        return deps, builder

    def test_debt_is_sum(self, built_deps, trading_days, security_ids):
        deps, builder = built_deps
        result = builder.build_derived("debt", deps, trading_days, security_ids)
        # debt = debt_lt + debt_st, both are 1e9 for SEC001
        vals = result["SEC001"].to_list()
        assert vals[3] == 2e9

    def test_eps_safe_division(self, built_deps, trading_days, security_ids):
        deps, builder = built_deps
        result = builder.build_derived("eps", deps, trading_days, security_ids)
        # eps = income / sharesout = 1e9 / 1e9 = 1.0 for SEC001
        vals = result["SEC001"].to_list()
        assert vals[3] == 1.0

    def test_ebitda(self, built_deps, trading_days, security_ids):
        deps, builder = built_deps
        result = builder.build_derived("ebitda", deps, trading_days, security_ids)
        # ebitda = operating_income + depre_amort = 1e9 + 1e9 = 2e9
        vals = result["SEC001"].to_list()
        assert vals[3] == 2e9

    def test_working_capital(self, built_deps, trading_days, security_ids):
        deps, builder = built_deps
        result = builder.build_derived("working_capital", deps, trading_days, security_ids)
        # working_capital = assets_curr - liabilities_curr = 1e9 - 1e9 = 0
        vals = result["SEC001"].to_list()
        assert vals[3] == 0.0

    def test_current_ratio(self, built_deps, trading_days, security_ids):
        deps, builder = built_deps
        result = builder.build_derived("current_ratio", deps, trading_days, security_ids)
        # current_ratio = assets_curr / liabilities_curr = 1
        vals = result["SEC001"].to_list()
        assert vals[3] == 1.0

    def test_division_by_zero_returns_none(self, trading_days, security_ids):
        """Test that division by zero in derived fields produces None."""
        from alphalab.data.features.builders.fundamental import FundamentalFeatureBuilder
        builder = FundamentalFeatureBuilder(".")

        # Create deps with zero denominator
        calendar = pl.DataFrame({"Date": trading_days})
        income = calendar.clone()
        equity_zero = calendar.clone()
        for sid in security_ids:
            income = income.with_columns(pl.lit(100.0).alias(sid))
            equity_zero = equity_zero.with_columns(pl.lit(0.0).alias(sid))

        deps = {"income": income, "equity": equity_zero}
        result = builder.build_derived("return_equity", deps, trading_days, security_ids)
        # All values should be None (division by zero)
        assert result["SEC001"].null_count() == len(trading_days)

    def test_unknown_derived_raises(self, trading_days, security_ids):
        from alphalab.data.features.builders.fundamental import FundamentalFeatureBuilder
        builder = FundamentalFeatureBuilder(".")
        with pytest.raises(ValueError, match="Unknown derived"):
            builder.build_derived("nonexistent_metric", {}, trading_days, security_ids)

    def test_sales_growth(self, built_deps, trading_days, security_ids):
        deps, builder = built_deps
        result = builder.build_derived("sales_growth", deps, trading_days, security_ids)
        # With only 10 trading days, shift(63) should produce all nulls
        assert result["SEC001"].null_count() == len(trading_days)

    def test_invested_capital(self, built_deps, trading_days, security_ids):
        deps, builder = built_deps
        result = builder.build_derived("invested_capital", deps, trading_days, security_ids)
        # invested_capital = equity + debt_lt - cash = 1e9 + 1e9 - 1e9 = 1e9
        vals = result["SEC001"].to_list()
        assert vals[3] == 1e9

    def test_enterprise_value_requires_cap(self, built_deps, trading_days, security_ids):
        deps, builder = built_deps
        # enterprise_value needs "cap" which is not in built_deps
        # Add a mock cap
        calendar = pl.DataFrame({"Date": trading_days})
        cap = calendar.clone()
        for sid in security_ids:
            cap = cap.with_columns(pl.lit(5e9).alias(sid))
        deps["cap"] = cap
        result = builder.build_derived("enterprise_value", deps, trading_days, security_ids)
        # ev = cap + debt_lt - cash = 5e9 + 1e9 - 1e9 = 5e9
        vals = result["SEC001"].to_list()
        assert vals[3] == 5e9

    def test_operating_expense(self, built_deps, trading_days, security_ids):
        deps, builder = built_deps
        result = builder.build_derived("operating_expense", deps, trading_days, security_ids)
        # op_exp = cogs + sga_expense + depre_amort = 3e9
        vals = result["SEC001"].to_list()
        assert vals[3] == 3e9

    def test_derived_empty_wide_no_common_sids(self, trading_days):
        """Derived field returns empty wide table when no common sids."""
        from alphalab.data.features.builders.fundamental import FundamentalFeatureBuilder
        builder = FundamentalFeatureBuilder(".")
        calendar = pl.DataFrame({"Date": trading_days})
        deps = {
            "income": calendar.with_columns(pl.lit(1.0).alias("A")),
            "equity": calendar.with_columns(pl.lit(1.0).alias("B")),
        }
        result = builder.build_derived("return_equity", deps, trading_days, ["C"])
        assert result.columns == ["Date"]

    def test_sales_growth_empty_cols(self, trading_days):
        """sales_growth returns empty wide when no matching sids in sales."""
        from alphalab.data.features.builders.fundamental import FundamentalFeatureBuilder
        builder = FundamentalFeatureBuilder(".")
        calendar = pl.DataFrame({"Date": trading_days})
        deps = {"sales": calendar.with_columns(pl.lit(1.0).alias("X"))}
        result = builder.build_derived("sales_growth", deps, trading_days, ["Y"])
        assert result.columns == ["Date"]


class TestFundamentalEdgeCases:
    def test_missing_file_returns_none(self, tmp_path, trading_days):
        """Security without parquet file returns no data."""
        from alphalab.data.features.builders.fundamental import FundamentalFeatureBuilder
        builder = FundamentalFeatureBuilder(str(tmp_path))
        result = builder.build_raw("assets", "assets", trading_days, ["NOSID"])
        assert "Date" in result.columns
        assert "NOSID" not in result.columns

    def test_string_as_of_date_cast(self, tmp_path, trading_days):
        """String as_of_date column is auto-cast to Date."""
        from alphalab.data.features.builders.fundamental import FundamentalFeatureBuilder
        fnd_dir = tmp_path / "data" / "raw" / "fundamental" / "STRDATE"
        fnd_dir.mkdir(parents=True)
        df = pl.DataFrame({
            "as_of_date": ["2024-01-05"],
            "concept": ["assets"],
            "value": [42.0],
        })
        df.write_parquet(str(fnd_dir / "fundamental.parquet"))

        builder = FundamentalFeatureBuilder(str(tmp_path))
        result = builder.build_raw("assets", "assets", trading_days, ["STRDATE"])
        assert "STRDATE" in result.columns

    def test_corrupted_file_returns_none(self, tmp_path, trading_days):
        """Corrupted parquet is handled gracefully."""
        from alphalab.data.features.builders.fundamental import FundamentalFeatureBuilder
        fnd_dir = tmp_path / "data" / "raw" / "fundamental" / "BAD"
        fnd_dir.mkdir(parents=True)
        (fnd_dir / "fundamental.parquet").write_text("corrupted")

        builder = FundamentalFeatureBuilder(str(tmp_path))
        result = builder.build_raw("assets", "assets", trading_days, ["BAD"])
        assert "BAD" not in result.columns


class TestFundamentalBuilderBatch:
    def test_batch_matches_single_across_edge_cases(self, tmp_path):
        """Batch and single-field paths produce identical wide tables across all edge cases."""
        from polars.testing import assert_frame_equal
        from alphalab.data.features.builders.fundamental import FundamentalFeatureBuilder

        base = tmp_path / "data" / "raw" / "fundamental"

        # SEC_END: with `end` column, string dates, weekend filing, late comparative amendment,
        # future `end`, null `end`, non-finite values, and extra unused columns.
        (base / "SEC_END").mkdir(parents=True)
        pl.DataFrame({
            "as_of_date": [
                "2024-02-03", "2024-02-03", "2024-02-07", "2024-02-08",
                "2024-02-05", "2024-02-06", "2024-02-07", "2024-02-08",
            ],
            "end": [
                "2023-12-31", "2023-09-30", "2023-09-30", "2023-12-31",
                None, "2024-12-31", "2024-02-07", "2024-02-08",
            ],
            "concept": [
                "income", "income", "income", "income",
                "assets", "assets", "assets", "assets",
            ],
            "value": [4.0, 2.0, 3.0, 5.0, 100.0, 999.0, float("nan"), float("inf")],
            "accn": ["0001"] * 8,
            "form": ["10-K"] * 8,
            "frame": ["CY2023"] * 8,
        }).write_parquet(base / "SEC_END" / "fundamental.parquet")

        # SEC_NO_END: no `end` column, string `as_of_date`, duplicate filing dates, extra columns.
        (base / "SEC_NO_END").mkdir(parents=True)
        pl.DataFrame({
            "as_of_date": ["2024-02-02", "2024-02-02", "2024-02-07", "2024-02-05"],
            "concept": ["income", "income", "income", "sales"],
            "value": [10.0, 11.0, 12.0, 50.0],
            "accn": ["0002"] * 4,
            "form": ["10-Q"] * 4,
        }).write_parquet(base / "SEC_NO_END" / "fundamental.parquet")

        # SEC_CORRUPT: corrupted parquet file.
        (base / "SEC_CORRUPT").mkdir(parents=True)
        (base / "SEC_CORRUPT" / "fundamental.parquet").write_text("not a parquet file")

        # SEC_MISSING: intentionally no file on disk.
        sids = ["SEC_NO_END", "SEC_END", "SEC_MISSING", "SEC_CORRUPT"]
        sessions = [date(2024, 2, day) for day in (2, 5, 7, 8)]
        field_concepts = [
            ("income", "income"),
            ("assets", "assets"),
            ("sales", "sales"),
            ("revenue", "sales"),  # shared concept alias
            ("nonexistent", "nonexistent_concept"),
        ]

        builder = FundamentalFeatureBuilder(str(tmp_path))
        batch_results = builder.build_raw_batch(field_concepts, sessions, sids)

        assert set(batch_results.keys()) == {f for f, _ in field_concepts}
        for field_name, concept in field_concepts:
            single = builder.build_raw(field_name, concept, sessions, sids)
            assert_frame_equal(batch_results[field_name], single)

        # Spot-check weekend filing + late comparative amendment and future/non-finite filtering.
        assert batch_results["income"]["SEC_END"].to_list() == [None, 4.0, 4.0, 5.0]
        assert batch_results["assets"]["SEC_END"].to_list() == [None, 100.0, 100.0, 100.0]
        assert batch_results["income"]["SEC_NO_END"].to_list() == [11.0, 11.0, 12.0, 12.0]
        assert "SEC_MISSING" not in batch_results["income"].columns
        assert "SEC_CORRUPT" not in batch_results["income"].columns

    def test_column_projection_limits_read_columns(self, tmp_path, monkeypatch):
        """Both build_raw and build_raw_batch read only required columns from Parquet."""
        from alphalab.data.features.builders.fundamental import FundamentalFeatureBuilder

        base = tmp_path / "data" / "raw" / "fundamental"
        (base / "WITH_END").mkdir(parents=True)
        pl.DataFrame({
            "as_of_date": [date(2024, 1, 5)],
            "end": [date(2023, 12, 31)],
            "concept": ["assets"],
            "value": [10.0],
            "accn": ["0001"],
            "form": ["10-K"],
            "frame": ["CY2023"],
            "unit": ["USD"],
        }).write_parquet(base / "WITH_END" / "fundamental.parquet")

        (base / "NO_END").mkdir(parents=True)
        pl.DataFrame({
            "as_of_date": [date(2024, 1, 5)],
            "concept": ["assets"],
            "value": [20.0],
            "accn": ["0002"],
            "form": ["10-K"],
        }).write_parquet(base / "NO_END" / "fundamental.parquet")

        recorded_columns: list[tuple[str, list[str] | None]] = []
        orig_read_parquet = pl.read_parquet

        def spy_read_parquet(source, *args, **kwargs):
            recorded_columns.append((str(source), kwargs.get("columns")))
            return orig_read_parquet(source, *args, **kwargs)

        monkeypatch.setattr(pl, "read_parquet", spy_read_parquet)

        builder = FundamentalFeatureBuilder(str(tmp_path))
        sessions = [date(2024, 1, 5)]

        builder.build_raw_batch(
            [("assets", "assets"), ("income", "income")], sessions, ["WITH_END", "NO_END"]
        )
        assert len(recorded_columns) == 2
        cols_by_sid = {
            ("WITH_END" if "WITH_END" in src else "NO_END"): cols
            for src, cols in recorded_columns
        }
        assert cols_by_sid["WITH_END"] == ["as_of_date", "concept", "value", "end"]
        assert cols_by_sid["NO_END"] == ["as_of_date", "concept", "value"]

        recorded_columns.clear()
        builder.build_raw("assets", "assets", sessions, ["WITH_END"])
        assert len(recorded_columns) == 1
        assert recorded_columns[0][1] == ["as_of_date", "concept", "value", "end"]

    def test_empty_requests_reads_nothing(self, raw_data_dir, trading_days, security_ids, monkeypatch):
        """Empty field_concepts list returns empty dict without reading Parquet files."""
        from alphalab.data.features.builders.fundamental import FundamentalFeatureBuilder

        def fail_read(*args, **kwargs):
            raise AssertionError("pl.read_parquet should not be called")

        monkeypatch.setattr(pl, "read_parquet", fail_read)
        builder = FundamentalFeatureBuilder(str(raw_data_dir))
        assert builder.build_raw_batch([], trading_days, security_ids) == {}

