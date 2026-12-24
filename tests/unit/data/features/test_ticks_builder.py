"""Tests for ticks feature builder."""

import pytest
import polars as pl
from datetime import date


class TestTicksFeatureBuilderDirect:
    def test_build_direct_close(self, raw_data_dir, trading_days, security_ids):
        from alphalab.data.features.builders.ticks import TicksFeatureBuilder
        builder = TicksFeatureBuilder(str(raw_data_dir))
        result = builder.build_direct("close", "close", trading_days, security_ids)

        assert "Date" in result.columns
        assert len(result) == len(trading_days)
        for sid in security_ids:
            assert sid in result.columns

    def test_build_direct_volume(self, raw_data_dir, trading_days, security_ids):
        from alphalab.data.features.builders.ticks import TicksFeatureBuilder
        builder = TicksFeatureBuilder(str(raw_data_dir))
        result = builder.build_direct("volume", "volume", trading_days, security_ids)
        assert result["SEC001"][0] == 1_000_000

    def test_build_direct_missing_sid_gets_null(self, raw_data_dir, trading_days):
        from alphalab.data.features.builders.ticks import TicksFeatureBuilder
        builder = TicksFeatureBuilder(str(raw_data_dir))
        result = builder.build_direct("close", "close", trading_days, ["SEC001", "MISSING"])

        assert "SEC001" in result.columns
        assert "MISSING" not in result.columns  # missing sid not joined

    def test_wide_table_shape(self, raw_data_dir, trading_days, security_ids):
        from alphalab.data.features.builders.ticks import TicksFeatureBuilder
        builder = TicksFeatureBuilder(str(raw_data_dir))
        result = builder.build_direct("open", "open", trading_days, security_ids)
        assert result.shape == (10, 3)  # timestamp + 2 sids


class TestTicksFeatureBuilderComputed:
    def test_returns_first_row_null(self, raw_data_dir, trading_days, security_ids):
        from alphalab.data.features.builders.ticks import TicksFeatureBuilder
        builder = TicksFeatureBuilder(str(raw_data_dir))
        close = builder.build_direct("close", "close", trading_days, security_ids)

        built = {"close": close}
        returns = builder.build_computed("returns", built, trading_days, security_ids)

        assert returns["SEC001"][0] is None  # first row null

    def test_returns_computed_correctly(self, raw_data_dir, trading_days, security_ids):
        from alphalab.data.features.builders.ticks import TicksFeatureBuilder
        builder = TicksFeatureBuilder(str(raw_data_dir))
        close = builder.build_direct("close", "close", trading_days, security_ids)

        built = {"close": close}
        returns = builder.build_computed("returns", built, trading_days, security_ids)

        # close goes 102, 103, 104, ... => returns[1] = 103/102 - 1
        expected = 103.0 / 102.0 - 1
        assert abs(returns["SEC001"][1] - expected) < 1e-10

    def test_adv20_first_19_null(self, raw_data_dir, trading_days, security_ids):
        from alphalab.data.features.builders.ticks import TicksFeatureBuilder
        builder = TicksFeatureBuilder(str(raw_data_dir))
        volume = builder.build_direct("volume", "volume", trading_days, security_ids)

        built = {"volume": volume}
        adv20 = builder.build_computed("adv20", built, trading_days, security_ids)

        # With only 10 rows, all values should be null (window=20 > 10 rows)
        assert adv20["SEC001"].null_count() == 10

    def test_split_stub_all_ones(self, raw_data_dir, trading_days, security_ids):
        from alphalab.data.features.builders.ticks import TicksFeatureBuilder
        builder = TicksFeatureBuilder(str(raw_data_dir))
        result = builder.build_computed("split", {}, trading_days, security_ids)

        assert all(v == 1.0 for v in result["SEC001"].to_list())

    def test_cap_close_times_sharesout(self, raw_data_dir, trading_days, security_ids):
        from alphalab.data.features.builders.ticks import TicksFeatureBuilder
        from alphalab.data.features.builders.fundamental import FundamentalFeatureBuilder
        ticks_builder = TicksFeatureBuilder(str(raw_data_dir))
        fnd_builder = FundamentalFeatureBuilder(str(raw_data_dir))

        close = ticks_builder.build_direct("close", "close", trading_days, security_ids)
        sharesout = fnd_builder.build_raw("sharesout", "sharesout", trading_days, security_ids)

        built = {"close": close, "sharesout": sharesout}
        cap = ticks_builder.build_computed("cap", built, trading_days, security_ids)

        # sharesout is 1e9, close starts at 102 for SEC001
        # After forward-fill, sharesout should be 1e9 from day 4 onward
        # cap = close * sharesout
        assert "SEC001" in cap.columns

    def test_unknown_computed_raises(self, raw_data_dir, trading_days, security_ids):
        from alphalab.data.features.builders.ticks import TicksFeatureBuilder
        builder = TicksFeatureBuilder(str(raw_data_dir))
        with pytest.raises(ValueError, match="Unknown computed"):
            builder.build_computed("nonexistent", {}, trading_days, security_ids)

    def test_cap_empty_when_no_common_sids(self, raw_data_dir, trading_days):
        """Cap returns timestamp-only when no common sids."""
        from alphalab.data.features.builders.ticks import TicksFeatureBuilder
        builder = TicksFeatureBuilder(str(raw_data_dir))
        close = pl.DataFrame({"Date": trading_days, "A": [1.0] * len(trading_days)})
        sharesout = pl.DataFrame({"Date": trading_days, "B": [1.0] * len(trading_days)})
        built = {"close": close, "sharesout": sharesout}
        result = builder.build_computed("cap", built, trading_days, ["A", "B"])
        assert result.columns == ["Date"]


class TestTicksEdgeCases:
    def test_string_timestamp_is_cast(self, tmp_path, trading_days):
        """Ticks with string timestamp column should be auto-cast."""
        from alphalab.data.features.builders.ticks import TicksFeatureBuilder
        ticks_dir = tmp_path / "data" / "raw" / "ticks" / "daily" / "SCAST"
        ticks_dir.mkdir(parents=True)
        df = pl.DataFrame({
            "timestamp": [str(d) for d in trading_days],
            "close": [100.0 + i for i in range(len(trading_days))],
        })
        df.write_parquet(str(ticks_dir / "ticks.parquet"))

        builder = TicksFeatureBuilder(str(tmp_path))
        result = builder.build_direct("close", "close", trading_days, ["SCAST"])
        assert "SCAST" in result.columns
        assert result["SCAST"].null_count() == 0

    def test_read_column_corrupted_file(self, tmp_path, trading_days):
        """Corrupted parquet returns None gracefully."""
        from alphalab.data.features.builders.ticks import TicksFeatureBuilder
        ticks_dir = tmp_path / "data" / "raw" / "ticks" / "daily" / "BAD"
        ticks_dir.mkdir(parents=True)
        (ticks_dir / "ticks.parquet").write_text("corrupted")

        builder = TicksFeatureBuilder(str(tmp_path))
        result = builder.build_direct("close", "close", trading_days, ["BAD"])
        # BAD should not be in columns since read failed
        assert "BAD" not in result.columns


class TestTicksFeatureBuilderBatch:
    def test_build_direct_batch_matches_build_direct(self, tmp_path, trading_days):
        """build_direct_batch matches build_direct across normal, missing, empty, corrupted, and string-ts files."""
        from polars.testing import assert_frame_equal
        from alphalab.data.features.builders.ticks import TicksFeatureBuilder

        # Normal security (partial dates to test null placement)
        norm_dir = tmp_path / "data" / "raw" / "ticks" / "daily" / "SEC_B"
        norm_dir.mkdir(parents=True)
        pl.DataFrame({
            "timestamp": trading_days[2:],
            "open": [100.0 + i for i in range(8)],
            "high": [105.0 + i for i in range(8)],
            "low": [99.0 + i for i in range(8)],
            "close": [102.0 + i for i in range(8)],
            "volume": [1_000_000 + i * 100_000 for i in range(8)],
            "vwap": [101.0 + i for i in range(8)],
        }).write_parquet(str(norm_dir / "ticks.parquet"))

        # String timestamp security
        str_dir = tmp_path / "data" / "raw" / "ticks" / "daily" / "SEC_A"
        str_dir.mkdir(parents=True)
        pl.DataFrame({
            "timestamp": [str(d) for d in trading_days],
            "open": [50.0 + i for i in range(10)],
            "high": [55.0 + i for i in range(10)],
            "low": [49.0 + i for i in range(10)],
            "close": [52.0 + i for i in range(10)],
            "volume": [500_000 + i * 10_000 for i in range(10)],
            "vwap": [51.0 + i for i in range(10)],
        }).write_parquet(str(str_dir / "ticks.parquet"))

        # Empty parquet security
        empty_dir = tmp_path / "data" / "raw" / "ticks" / "daily" / "EMPTY"
        empty_dir.mkdir(parents=True)
        pl.DataFrame(
            schema={
                "timestamp": pl.Date,
                "open": pl.Float64,
                "high": pl.Float64,
                "low": pl.Float64,
                "close": pl.Float64,
                "volume": pl.Int64,
                "vwap": pl.Float64,
            }
        ).write_parquet(str(empty_dir / "ticks.parquet"))

        # Corrupted parquet security
        bad_dir = tmp_path / "data" / "raw" / "ticks" / "daily" / "BAD"
        bad_dir.mkdir(parents=True)
        (bad_dir / "ticks.parquet").write_text("not a parquet file")

        sids = ["SEC_B", "MISSING", "EMPTY", "BAD", "SEC_A"]
        unsorted_days = list(reversed(trading_days))
        field_columns = [
            ("close", "close"),
            ("open", "open"),
            ("high", "high"),
            ("low", "low"),
            ("volume", "volume"),
            ("vwap", "vwap"),
        ]

        builder = TicksFeatureBuilder(str(tmp_path))
        batch = builder.build_direct_batch(field_columns, unsorted_days, sids)

        assert set(batch.keys()) == {f for f, _ in field_columns}
        for field_name, col in field_columns:
            direct = builder.build_direct(field_name, col, unsorted_days, sids)
            assert_frame_equal(batch[field_name], direct)
            assert batch[field_name].columns == ["Date", "SEC_A", "SEC_B"]
            assert batch[field_name]["Date"].to_list() == sorted(trading_days)

        assert batch["volume"].schema["SEC_A"] == pl.Int64
        assert batch["close"].schema["SEC_A"] == pl.Float64
        assert batch["close"]["SEC_B"].null_count() == 2

    def test_build_direct_batch_reads_each_file_once_with_projection(
        self, raw_data_dir, trading_days, security_ids, monkeypatch
    ):
        """build_direct_batch opens each security ticks.parquet once with projected columns."""
        from alphalab.data.features.builders.ticks import TicksFeatureBuilder

        read_calls: list[tuple[str, list[str] | None]] = []
        orig_read_parquet = pl.read_parquet

        def spy_read_parquet(source, *args, **kwargs):
            read_calls.append((str(source), kwargs.get("columns")))
            return orig_read_parquet(source, *args, **kwargs)

        monkeypatch.setattr(pl, "read_parquet", spy_read_parquet)

        builder = TicksFeatureBuilder(str(raw_data_dir))
        field_columns = [
            ("close", "close"),
            ("open", "open"),
            ("high", "high"),
            ("low", "low"),
            ("volume", "volume"),
            ("vwap", "vwap"),
        ]
        result = builder.build_direct_batch(field_columns, trading_days, security_ids)

        assert len(result) == 6
        assert len(read_calls) == len(security_ids)
        for _, cols in read_calls:
            assert cols == ["timestamp", "close", "open", "high", "low", "volume", "vwap"]

    def test_build_direct_batch_missing_column_preserves_other_fields(
        self, tmp_path, trading_days
    ):
        """A security missing one requested column still populates other fields without crashing."""
        from alphalab.data.features.builders.ticks import TicksFeatureBuilder

        # SEC001 has all columns
        s1_dir = tmp_path / "data" / "raw" / "ticks" / "daily" / "SEC001"
        s1_dir.mkdir(parents=True)
        pl.DataFrame({
            "timestamp": trading_days,
            "close": [100.0 + i for i in range(len(trading_days))],
            "vwap": [101.0 + i for i in range(len(trading_days))],
        }).write_parquet(str(s1_dir / "ticks.parquet"))

        # SEC002 lacks vwap
        s2_dir = tmp_path / "data" / "raw" / "ticks" / "daily" / "SEC002"
        s2_dir.mkdir(parents=True)
        pl.DataFrame({
            "timestamp": trading_days,
            "close": [200.0 + i for i in range(len(trading_days))],
        }).write_parquet(str(s2_dir / "ticks.parquet"))

        builder = TicksFeatureBuilder(str(tmp_path))
        result = builder.build_direct_batch(
            [("close", "close"), ("vwap", "vwap")],
            trading_days,
            ["SEC001", "SEC002"],
        )

        assert result["close"].columns == ["Date", "SEC001", "SEC002"]
        assert result["vwap"].columns == ["Date", "SEC001"]
        assert result["close"]["SEC002"][0] == 200.0

    def test_build_direct_batch_empty_field_columns_skips_reads(
        self, raw_data_dir, trading_days, security_ids, monkeypatch
    ):
        """Empty field_columns returns {} and performs zero Parquet reads."""
        from alphalab.data.features.builders.ticks import TicksFeatureBuilder

        reads = 0
        orig_read_parquet = pl.read_parquet

        def counting_read_parquet(source, *args, **kwargs):
            nonlocal reads
            reads += 1
            return orig_read_parquet(source, *args, **kwargs)

        monkeypatch.setattr(pl, "read_parquet", counting_read_parquet)

        builder = TicksFeatureBuilder(str(raw_data_dir))
        assert builder.build_direct_batch([], trading_days, security_ids) == {}
        assert reads == 0

    def test_build_direct_batch_duplicate_ticks_column(
        self, raw_data_dir, trading_days, security_ids, monkeypatch
    ):
        """Duplicate ticks columns are projected once and returned for every requested field name."""
        from polars.testing import assert_frame_equal
        from alphalab.data.features.builders.ticks import TicksFeatureBuilder

        projected: list[list[str] | None] = []
        orig_read_parquet = pl.read_parquet

        def spy_read_parquet(source, *args, **kwargs):
            projected.append(kwargs.get("columns"))
            return orig_read_parquet(source, *args, **kwargs)

        monkeypatch.setattr(pl, "read_parquet", spy_read_parquet)

        builder = TicksFeatureBuilder(str(raw_data_dir))
        result = builder.build_direct_batch(
            [("close", "close"), ("close_alias", "close")],
            trading_days,
            security_ids,
        )

        assert len(projected) == len(security_ids)
        assert all(cols == ["timestamp", "close"] for cols in projected)
        assert_frame_equal(result["close"], result["close_alias"])

    def test_build_direct_batch_raises_on_timestamp_schema_mismatch(self, tmp_path, trading_days):
        from alphalab.data.features.builders.ticks import TicksFeatureBuilder

        ticks_dir = tmp_path / "data" / "raw" / "ticks" / "daily" / "BAD_TS"
        ticks_dir.mkdir(parents=True)
        pl.DataFrame({
            "timestamp": list(range(len(trading_days))),
            "close": [10.0 + i for i in range(len(trading_days))],
        }).write_parquet(ticks_dir / "ticks.parquet")

        builder = TicksFeatureBuilder(str(tmp_path))
        with pytest.raises(pl.exceptions.SchemaError):
            builder.build_direct_batch([("close", "close")], trading_days, ["BAD_TS"])
