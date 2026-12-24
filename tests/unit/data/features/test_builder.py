"""Tests for FeatureBuilder orchestrator."""

import pytest
import polars as pl
from datetime import date
from pathlib import Path
from unittest.mock import Mock


class TestFeatureBuilder:
    @pytest.fixture
    def mock_security_master(self):
        mock = Mock()
        mock.master_tb = pl.DataFrame({
            "security_id": [1, 2],
            "symbol": ["AAPL", "MSFT"],
            "sector": ["IT", "IT"],
            "industry": ["HW", "SW"],
            "subindustry": ["CE", "SS"],
            "exchange": ["NASDAQ", "NASDAQ"],
        })
        return mock

    def test_build_all_writes_arrow_files(self, raw_data_dir, trading_days, security_ids, mock_security_master):
        from alphalab.data.features.builder import FeatureBuilder
        builder = FeatureBuilder(str(raw_data_dir), mock_security_master)
        written = builder.build_all(trading_days, security_ids)

        assert len(written) > 0
        for field_name, path in written.items():
            assert Path(path).exists()
            assert path.endswith(".arrow")

    def test_build_all_creates_close(self, raw_data_dir, trading_days, security_ids, mock_security_master):
        from alphalab.data.features.builder import FeatureBuilder
        builder = FeatureBuilder(str(raw_data_dir), mock_security_master)
        written = builder.build_all(trading_days, security_ids)

        assert "close" in written
        df = pl.read_ipc(written["close"])
        assert "Date" in df.columns
        assert len(df) == len(trading_days)

    def test_skip_existing(self, raw_data_dir, trading_days, security_ids, mock_security_master):
        from alphalab.data.features.builder import FeatureBuilder

        # Build once
        builder = FeatureBuilder(str(raw_data_dir), mock_security_master)
        written1 = builder.build_all(trading_days, security_ids, overwrite=False)

        # Build again (should skip)
        builder2 = FeatureBuilder(str(raw_data_dir), mock_security_master)
        written2 = builder2.build_all(trading_days, security_ids, overwrite=False)

        assert set(written1.keys()) == set(written2.keys())

    def test_overwrite_rebuilds(self, raw_data_dir, trading_days, security_ids, mock_security_master):
        from alphalab.data.features.builder import FeatureBuilder

        builder = FeatureBuilder(str(raw_data_dir), mock_security_master)
        builder.build_all(trading_days, security_ids, overwrite=False)

        # Overwrite should rebuild
        builder2 = FeatureBuilder(str(raw_data_dir), mock_security_master)
        written2 = builder2.build_all(trading_days, security_ids, overwrite=True)
        assert len(written2) > 0

    def test_dependencies_built_first(self, raw_data_dir, trading_days, security_ids, mock_security_master):
        from alphalab.data.features.builder import FeatureBuilder
        builder = FeatureBuilder(str(raw_data_dir), mock_security_master)
        written = builder.build_all(trading_days, security_ids)

        # Returns depends on close; both should be built
        assert "close" in written
        assert "returns" in written

    def test_derived_fields_built(self, raw_data_dir, trading_days, security_ids, mock_security_master):
        from alphalab.data.features.builder import FeatureBuilder
        builder = FeatureBuilder(str(raw_data_dir), mock_security_master)
        written = builder.build_all(trading_days, security_ids)

        # Derived fields should all be present
        for field in ["debt", "ebitda", "eps", "working_capital"]:
            assert field in written

    def test_group_fields_built(self, raw_data_dir, trading_days, security_ids, mock_security_master):
        from alphalab.data.features.builder import FeatureBuilder
        builder = FeatureBuilder(str(raw_data_dir), mock_security_master)
        written = builder.build_all(trading_days, security_ids)

        for field in ["sector", "industry", "subindustry", "exchange"]:
            assert field in written

    def test_build_all_reads_each_fundamental_parquet_once(
        self, raw_data_dir, trading_days, security_ids, mock_security_master, monkeypatch
    ):
        """Regression test: build_all reads each security's fundamental.parquet once across all raw fields."""
        from alphalab.data.features.builder import FeatureBuilder

        fundamental_reads = 0
        orig_read_parquet = pl.read_parquet

        def counting_read_parquet(source, *args, **kwargs):
            nonlocal fundamental_reads
            if str(source).endswith("fundamental.parquet"):
                fundamental_reads += 1
            return orig_read_parquet(source, *args, **kwargs)

        monkeypatch.setattr(pl, "read_parquet", counting_read_parquet)

        builder = FeatureBuilder(str(raw_data_dir), mock_security_master)
        written = builder.build_all(trading_days, security_ids, overwrite=True)

        assert fundamental_reads == len(security_ids)
        for field in ["sharesout", "cap", "debt", "ebitda", "eps", "sales_growth"]:
            assert field in written

    def test_build_all_incremental_skips_parquet_reads(
        self, raw_data_dir, trading_days, security_ids, mock_security_master, monkeypatch
    ):
        """overwrite=False performs zero Parquet reads when all raw fundamental .arrow files exist,
        and only requests missing raw fundamental fields in a single pass when partially present."""
        from alphalab.data.features.builder import FeatureBuilder

        # Initial full build
        builder = FeatureBuilder(str(raw_data_dir), mock_security_master)
        builder.build_all(trading_days, security_ids, overwrite=True)

        fundamental_reads = 0
        orig_read_parquet = pl.read_parquet

        def counting_read_parquet(source, *args, **kwargs):
            nonlocal fundamental_reads
            if str(source).endswith("fundamental.parquet"):
                fundamental_reads += 1
            return orig_read_parquet(source, *args, **kwargs)

        monkeypatch.setattr(pl, "read_parquet", counting_read_parquet)

        # All .arrow files exist -> zero fundamental Parquet reads
        builder2 = FeatureBuilder(str(raw_data_dir), mock_security_master)
        builder2.build_all(trading_days, security_ids, overwrite=False)
        assert fundamental_reads == 0

        # Remove two raw fundamental .arrow files -> single pass for only those two
        features_dir = raw_data_dir / "data" / "features"
        (features_dir / "assets.arrow").unlink()
        (features_dir / "income.arrow").unlink()

        requested_batches: list[list[tuple[str, str]]] = []
        builder3 = FeatureBuilder(str(raw_data_dir), mock_security_master)
        orig_batch = builder3._fundamental.build_raw_batch

        def spy_batch(field_concepts, tdays, sids):
            requested_batches.append(list(field_concepts))
            return orig_batch(field_concepts, tdays, sids)

        monkeypatch.setattr(builder3._fundamental, "build_raw_batch", spy_batch)

        builder3.build_all(trading_days, security_ids, overwrite=False)
        assert fundamental_reads == len(security_ids)
        assert len(requested_batches) == 1
        assert set(requested_batches[0]) == {("assets", "assets"), ("income", "income")}

    def test_build_all_evicts_built_cache_and_skips_unneeded_reads(
        self, raw_data_dir, trading_days, security_ids, mock_security_master, monkeypatch
    ):
        """Finished dependencies are evicted from _built and unreferenced existing files are not read."""
        from alphalab.data.features.builder import FeatureBuilder

        builder = FeatureBuilder(str(raw_data_dir), mock_security_master)
        builder.build_all(trading_days, security_ids, overwrite=True)
        # All upstream dependencies have been consumed and freed.
        assert builder._built == {}

        ipc_reads: list[str] = []
        orig_read_ipc = pl.read_ipc

        def spy_read_ipc(source, *args, **kwargs):
            ipc_reads.append(str(source))
            return orig_read_ipc(source, *args, **kwargs)

        monkeypatch.setattr(pl, "read_ipc", spy_read_ipc)

        # With everything existing and overwrite=False, zero .arrow files need to be loaded into memory.
        builder2 = FeatureBuilder(str(raw_data_dir), mock_security_master)
        builder2.build_all(trading_days, security_ids, overwrite=False)
        assert ipc_reads == []
        assert builder2._built == {}

    def test_build_all_reads_each_ticks_parquet_once(
        self, raw_data_dir, trading_days, security_ids, mock_security_master, monkeypatch
    ):
        """Regression test: build_all reads each security's ticks.parquet once across all six direct fields."""
        from alphalab.data.features.builder import FeatureBuilder

        ticks_reads = 0
        orig_read_parquet = pl.read_parquet

        def counting_read_parquet(source, *args, **kwargs):
            nonlocal ticks_reads
            if str(source).endswith("ticks.parquet"):
                ticks_reads += 1
            return orig_read_parquet(source, *args, **kwargs)

        monkeypatch.setattr(pl, "read_parquet", counting_read_parquet)

        builder = FeatureBuilder(str(raw_data_dir), mock_security_master)
        written = builder.build_all(trading_days, security_ids, overwrite=True)

        assert ticks_reads == len(security_ids)
        for field in ["close", "open", "high", "low", "volume", "vwap", "returns", "adv20", "cap"]:
            assert field in written
        assert builder._built == {}

    def test_build_all_incremental_skips_ticks_parquet_reads(
        self, raw_data_dir, trading_days, security_ids, mock_security_master, monkeypatch
    ):
        """overwrite=False performs zero ticks Parquet reads when all six .arrow files exist,
        and reads only missing direct tick fields in one pass when a subset is removed."""
        from alphalab.data.features.builder import FeatureBuilder

        # Initial full build
        builder = FeatureBuilder(str(raw_data_dir), mock_security_master)
        builder.build_all(trading_days, security_ids, overwrite=True)

        ticks_reads = 0
        orig_read_parquet = pl.read_parquet

        def counting_read_parquet(source, *args, **kwargs):
            nonlocal ticks_reads
            if str(source).endswith("ticks.parquet"):
                ticks_reads += 1
            return orig_read_parquet(source, *args, **kwargs)

        monkeypatch.setattr(pl, "read_parquet", counting_read_parquet)

        # All .arrow files exist -> zero ticks Parquet reads
        builder2 = FeatureBuilder(str(raw_data_dir), mock_security_master)
        builder2.build_all(trading_days, security_ids, overwrite=False)
        assert ticks_reads == 0

        # Remove two direct tick .arrow files -> single pass for only those two
        features_dir = raw_data_dir / "data" / "features"
        (features_dir / "open.arrow").unlink()
        (features_dir / "vwap.arrow").unlink()

        requested_batches: list[list[tuple[str, str]]] = []
        builder3 = FeatureBuilder(str(raw_data_dir), mock_security_master)
        orig_batch = builder3._ticks.build_direct_batch

        def spy_batch(field_columns, tdays, sids):
            requested_batches.append(list(field_columns))
            return orig_batch(field_columns, tdays, sids)

        monkeypatch.setattr(builder3._ticks, "build_direct_batch", spy_batch)

        builder3.build_all(trading_days, security_ids, overwrite=False)
        assert ticks_reads == len(security_ids)
        assert len(requested_batches) == 1
        assert set(requested_batches[0]) == {("open", "open"), ("vwap", "vwap")}


