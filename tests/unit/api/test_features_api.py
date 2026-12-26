"""Tests for features() API method on AlphaLabClient."""

import pytest
import polars as pl
from collections import OrderedDict
from datetime import date
import threading
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock


class TestFeaturesAPI:
    @pytest.fixture
    def features_dir(self, tmp_path):
        """Create mock feature arrow files."""
        feat_dir = tmp_path / "data" / "features"
        feat_dir.mkdir(parents=True)

        # close.arrow
        df = pl.DataFrame({
            "Date": [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)],
            "100": [150.0, 151.0, 152.0],
            "200": [300.0, 301.0, 302.0],
        })
        df.write_ipc(str(feat_dir / "close.arrow"))

        return tmp_path

    @pytest.fixture
    def client(self, features_dir):
        """Create AlphaLabClient with mock security master."""
        from alphalab.api.types import SecurityInfo
        from alphalab.api.client import AlphaLabClient

        with patch.object(AlphaLabClient, '__init__', lambda self, **kw: None):
            client = AlphaLabClient.__new__(AlphaLabClient)

        # Manually set up internals
        from alphalab.api.backend import StorageBackend
        client._storage = StorageBackend(str(features_dir))

        mock_sm = Mock()

        def resolve_side(ident, as_of=None):
            if ident == "AAPL":
                return SecurityInfo(
                    security_id="100", symbol="AAPL", company="Apple",
                    cik=None,
                    start_date=date(2000, 1, 1), end_date=None,
                )
            if ident == "MSFT":
                return SecurityInfo(
                    security_id="200", symbol="MSFT", company="Microsoft",
                    cik=None,
                    start_date=date(2000, 1, 1), end_date=None,
                )
            return None

        mock_sm.resolve = resolve_side
        client._security_master = mock_sm
        client._calendar_master = Mock()
        client._max_concurrency = 10
        client._cache_lock = threading.Lock()
        client._universe_cache = {}
        client._universe_sid_cache = OrderedDict()

        return client

    def test_features_returns_dataframe(self, client):
        result = client.get("close", symbols=["AAPL"])
        assert isinstance(result, pl.DataFrame)
        assert "Date" in result.columns
        assert "AAPL" in result.columns

    def test_features_multiple_symbols(self, client):
        result = client.get("close", symbols=["AAPL", "MSFT"])
        assert "AAPL" in result.columns
        assert "MSFT" in result.columns
        assert len(result) == 3

    def test_features_date_filter(self, client):
        result = client.get(
            "close",
            symbols=["AAPL"],
            start="2024-01-03",
            end="2024-01-03",
        )
        assert len(result) == 1
        assert result["Date"][0] == date(2024, 1, 3)

    def test_features_invalid_field_raises(self, client):
        from alphalab.api.exceptions import ValidationError
        with pytest.raises(ValidationError, match="Unknown feature field"):
            client.get("totally_fake_field_xyz")

    def test_features_no_matching_symbols_raises(self, client):
        from alphalab.api.exceptions import DataNotFoundError
        with pytest.raises(DataNotFoundError):
            client.get("close", symbols=["ZZZZ"])

    def test_features_renames_sid_to_symbol(self, client):
        result = client.get("close", symbols=["AAPL"])
        # Column should be "AAPL", not "100"
        assert "AAPL" in result.columns
        assert "100" not in result.columns

    def test_features_string_date_cast_and_filter(self, features_dir, client):
        """Date stored as pl.String is cast to pl.Date and filtered lazily."""
        feat_dir = features_dir / "data" / "features"
        df = pl.DataFrame({
            "Date": ["2024-01-04", "2024-01-02", "2024-01-03"],
            "100": [152.0, 150.0, 151.0],
            "200": [302.0, 300.0, 301.0],
        })
        df.write_ipc(str(feat_dir / "open.arrow"))

        result = client.get(
            "open",
            symbols=["AAPL"],
            start="2024-01-02",
            end="2024-01-03",
        )
        assert result.schema["Date"] == pl.Date
        assert result.columns == ["Date", "AAPL"]
        assert result["Date"].to_list() == [date(2024, 1, 2), date(2024, 1, 3)]
        assert result["AAPL"].to_list() == [150.0, 151.0]

    def test_features_all_columns_when_symbols_none(self, client):
        """sid_to_symbol=None returns all columns while still filtering by Date."""
        result = client.get(
            "close",
            symbols=None,
            start="2024-01-03",
            end="2024-01-04",
        )
        assert result.columns == ["Date", "100", "200"]
        assert result["Date"].to_list() == [date(2024, 1, 3), date(2024, 1, 4)]
        assert result["100"].to_list() == [151.0, 152.0]
        assert result["200"].to_list() == [301.0, 302.0]

    def test_features_missing_ipc_file_raises_storage_error(self, client):
        """Missing .arrow file raises StorageError with underlying cause."""
        from alphalab.api.exceptions import StorageError

        with pytest.raises(StorageError, match="data/features/volume.arrow") as exc_info:
            client.get("volume", symbols=["AAPL"])
        assert exc_info.value.cause is not None

    def test_features_corrupt_ipc_file_raises_storage_error(self, features_dir, client):
        """Corrupt .arrow file raises StorageError."""
        from alphalab.api.exceptions import StorageError

        corrupt_path = features_dir / "data" / "features" / "high.arrow"
        corrupt_path.write_bytes(b"not a valid arrow ipc file")

        with pytest.raises(StorageError, match="data/features/high.arrow") as exc_info:
            client.get("high", symbols=["AAPL"])
        assert exc_info.value.cause is not None

    def test_features_uses_scan_ipc_not_read_ipc(self, client):
        """_get_field uses lazy scan_ipc instead of eager unprojected read_ipc."""
        with (
            patch.object(
                client._storage, "scan_ipc", wraps=client._storage.scan_ipc
            ) as scan_spy,
            patch.object(
                client._storage, "read_ipc", side_effect=AssertionError("read_ipc should not be called")
            ),
        ):
            result = client.get(
                "close",
                symbols=["AAPL"],
                start="2024-01-02",
                end="2024-01-03",
            )

        assert scan_spy.call_count == 1
        scan_spy.assert_called_once_with("data/features/close.arrow")
        assert result.columns == ["Date", "AAPL"]
        assert result["Date"].to_list() == [date(2024, 1, 2), date(2024, 1, 3)]

    def test_features_no_matching_sids_does_not_collect(self, client):
        """Zero matching security IDs raises DataNotFoundError before materializing rows."""
        from alphalab.api.exceptions import DataNotFoundError

        real_lf = client._storage.scan_ipc("data/features/close.arrow")
        mock_lf = Mock(wraps=real_lf)
        mock_lf.collect.side_effect = AssertionError("collect() should not be called")

        with patch.object(client._storage, "scan_ipc", return_value=mock_lf):
            with pytest.raises(DataNotFoundError):
                client._get_field(
                    "close",
                    start=date(2024, 1, 2),
                    end=date(2024, 1, 4),
                    sid_to_symbol={"999": "ZZZZ"},
                )

        assert mock_lf.collect_schema.call_count == 1
        assert mock_lf.collect.call_count == 0

    def test_features_missing_date_column_raises_column_not_found(self, features_dir, client):
        """Preserves ColumnNotFoundError when Date column is absent."""
        feat_dir = features_dir / "data" / "features"
        pl.DataFrame({"100": [1.0, 2.0]}).write_ipc(str(feat_dir / "low.arrow"))

        with pytest.raises(pl.exceptions.ColumnNotFoundError):
            client.get("low", symbols=None)

    def test_features_invalid_string_date_raises_compute_error_not_storage_error(self, features_dir, client):
        """Malformed Date string propagates Polars ComputeError rather than StorageError."""
        feat_dir = features_dir / "data" / "features"
        pl.DataFrame({"Date": ["not-a-date"], "100": [1.0]}).write_ipc(str(feat_dir / "low.arrow"))

        with pytest.raises(pl.exceptions.ComputeError):
            client.get("low", symbols=["AAPL"])

    def test_features_sorted_date_skips_sort_and_scans_once(self, client):
        """Sorted pl.Date table slices via search_sorted without calling LazyFrame.sort."""
        orig_sort = pl.LazyFrame.sort
        with (
            patch.object(
                pl.LazyFrame, "sort", autospec=True, side_effect=orig_sort
            ) as sort_spy,
            patch.object(
                client._storage, "scan_ipc", wraps=client._storage.scan_ipc
            ) as scan_spy,
        ):
            result = client.get(
                "close",
                symbols=["AAPL", "MSFT"],
                start="2024-01-03",
                end="2024-01-04",
            )

        assert sort_spy.call_count == 0
        assert scan_spy.call_count == 1
        assert result.columns == ["Date", "AAPL", "MSFT"]
        assert result["Date"].to_list() == [date(2024, 1, 3), date(2024, 1, 4)]
        assert result["AAPL"].to_list() == [151.0, 152.0]
        assert result["MSFT"].to_list() == [301.0, 302.0]

    def test_features_sorted_string_date_skips_sort_and_casts(self, features_dir, client):
        """Sorted pl.String Date table casts to pl.Date, slices without sort, and scans once."""
        feat_dir = features_dir / "data" / "features"
        pl.DataFrame({
            "Date": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "100": [150.0, 151.0, 152.0],
            "200": [300.0, 301.0, 302.0],
        }).write_ipc(str(feat_dir / "open.arrow"))

        orig_sort = pl.LazyFrame.sort
        with (
            patch.object(
                pl.LazyFrame, "sort", autospec=True, side_effect=orig_sort
            ) as sort_spy,
            patch.object(
                client._storage, "scan_ipc", wraps=client._storage.scan_ipc
            ) as scan_spy,
        ):
            result = client.get(
                "open",
                symbols=["AAPL"],
                start="2024-01-03",
                end="2024-01-04",
            )

        assert sort_spy.call_count == 0
        assert scan_spy.call_count == 1
        assert result.schema["Date"] == pl.Date
        assert result.columns == ["Date", "AAPL"]
        assert result["Date"].to_list() == [date(2024, 1, 3), date(2024, 1, 4)]
        assert result["AAPL"].to_list() == [151.0, 152.0]

    def test_features_unsorted_date_falls_back_to_filter_and_sort(self, features_dir, client):
        """Unsorted pl.Date table falls back to filter and sort('Date')."""
        feat_dir = features_dir / "data" / "features"
        pl.DataFrame({
            "Date": [date(2024, 1, 4), date(2024, 1, 2), date(2024, 1, 3)],
            "100": [152.0, 150.0, 151.0],
        }).write_ipc(str(feat_dir / "open.arrow"))

        orig_sort = pl.LazyFrame.sort
        with patch.object(
            pl.LazyFrame, "sort", autospec=True, side_effect=orig_sort
        ) as sort_spy:
            result = client.get(
                "open",
                symbols=["AAPL"],
                start="2024-01-02",
                end="2024-01-03",
            )

        assert sort_spy.call_count == 1
        assert result["Date"].to_list() == [date(2024, 1, 2), date(2024, 1, 3)]
        assert result["AAPL"].to_list() == [150.0, 151.0]

    def test_features_null_date_rows_fall_back_and_exclude_nulls(self, features_dir, client):
        """Tables with null Date entries fall back to filter/sort and exclude null rows."""
        feat_dir = features_dir / "data" / "features"
        pl.DataFrame({
            "Date": [None, date(2024, 1, 2), date(2024, 1, 3), None],
            "100": [999.0, 150.0, 151.0, 888.0],
        }).write_ipc(str(feat_dir / "open.arrow"))

        orig_sort = pl.LazyFrame.sort
        with patch.object(
            pl.LazyFrame, "sort", autospec=True, side_effect=orig_sort
        ) as sort_spy:
            result = client.get(
                "open",
                symbols=["AAPL"],
                start="2024-01-02",
                end="2024-01-04",
            )

        assert sort_spy.call_count == 1
        assert result["Date"].to_list() == [date(2024, 1, 2), date(2024, 1, 3)]
        assert result["AAPL"].to_list() == [150.0, 151.0]

    def test_features_duplicate_dates_preserved_on_sorted_table(self, features_dir, client):
        """Duplicate dates on a sorted table are preserved via left/right search_sorted bounds."""
        feat_dir = features_dir / "data" / "features"
        pl.DataFrame({
            "Date": [
                date(2024, 1, 2),
                date(2024, 1, 3),
                date(2024, 1, 3),
                date(2024, 1, 4),
            ],
            "100": [150.0, 151.0, 151.5, 152.0],
        }).write_ipc(str(feat_dir / "open.arrow"))

        orig_sort = pl.LazyFrame.sort
        with patch.object(
            pl.LazyFrame, "sort", autospec=True, side_effect=orig_sort
        ) as sort_spy:
            result = client.get(
                "open",
                symbols=["AAPL"],
                start="2024-01-03",
                end="2024-01-03",
            )

        assert sort_spy.call_count == 0
        assert result["Date"].to_list() == [date(2024, 1, 3), date(2024, 1, 3)]
        assert result["AAPL"].to_list() == [151.0, 151.5]

    @pytest.mark.parametrize(
        "start,end",
        [
            ("2024-01-04", "2024-01-02"),  # inverted bounds
            ("2023-12-01", "2024-01-01"),  # before first row
            ("2024-01-05", "2024-01-10"),  # after last row
        ],
    )
    def test_features_empty_windows_return_empty_with_schema(self, client, start, end):
        """Inverted or out-of-range windows return an empty DataFrame with expected schema."""
        result = client.get("close", symbols=["AAPL", "MSFT"], start=start, end=end)
        assert len(result) == 0
        assert result.schema == {"Date": pl.Date, "AAPL": pl.Float64, "MSFT": pl.Float64}

    @pytest.mark.parametrize("date_dtype", [pl.Date, pl.String])
    def test_features_empty_table_returns_empty_with_schema(self, features_dir, client, date_dtype):
        """Empty feature tables return an empty DataFrame with pl.Date schema."""
        feat_dir = features_dir / "data" / "features"
        pl.DataFrame(
            schema={"Date": date_dtype, "100": pl.Float64, "200": pl.Float64}
        ).write_ipc(str(feat_dir / "open.arrow"))

        result = client.get(
            "open",
            symbols=["AAPL"],
            start="2024-01-01",
            end="2024-01-10",
        )
        assert len(result) == 0
        assert result.schema == {"Date": pl.Date, "AAPL": pl.Float64}

    def test_features_sorted_slice_matches_fallback_property(self, tmp_path):
        """Property test: sorted slice path matches filter+sort fallback for arbitrary dates and bounds."""
        from hypothesis import given, settings, strategies as st
        from alphalab.api.backend import StorageBackend
        from alphalab.api.client import AlphaLabClient
        from alphalab.api.types import SecurityInfo

        feat_dir = tmp_path / "data" / "features"
        feat_dir.mkdir(parents=True)

        with patch.object(AlphaLabClient, "__init__", lambda self, **kw: None):
            client = AlphaLabClient.__new__(AlphaLabClient)
        client._storage = StorageBackend(str(tmp_path))
        mock_sm = Mock()
        mock_sm.resolve = lambda ident, as_of=None: (
            SecurityInfo(
                security_id="100",
                symbol="AAPL",
                company="Apple",
                cik=None,
                start_date=date(2000, 1, 1),
                end_date=None,
            )
            if ident == "AAPL"
            else None
        )
        client._security_master = mock_sm
        client._calendar_master = Mock()
        client._cache_lock = threading.Lock()
        client._universe_cache = {}
        client._universe_sid_cache = OrderedDict()

        date_st = st.dates(min_value=date(2024, 1, 1), max_value=date(2024, 1, 15))

        @settings(max_examples=40, deadline=None)
        @given(
            dates=st.lists(date_st, min_size=0, max_size=20),
            start=date_st,
            end=date_st,
            as_string=st.booleans(),
        )
        def check(dates, start, end, as_string):
            sorted_dates = sorted(dates)
            vals = [float(i) for i in range(len(sorted_dates))]
            date_col = (
                pl.Series("Date", [d.isoformat() for d in sorted_dates], dtype=pl.String)
                if as_string
                else pl.Series("Date", sorted_dates, dtype=pl.Date)
            )
            df = pl.DataFrame(
                {"Date": date_col, "100": pl.Series("100", vals, dtype=pl.Float64)}
            )
            df.write_ipc(str(feat_dir / "close.arrow"))

            actual = client.get("close", symbols=["AAPL"], start=start, end=end)

            # Reference: filter + sort path
            ref = df
            if as_string:
                ref = ref.with_columns(pl.col("Date").str.to_date())
            expected = (
                ref.filter((pl.col("Date") >= start) & (pl.col("Date") <= end))
                .rename({"100": "AAPL"})
                .sort("Date")
            )

            assert actual.schema == expected.schema
            assert actual.equals(expected)

        check()



class TestQueryAPI:
    @pytest.fixture
    def query_dir(self, tmp_path):
        """Create mock feature arrow files for query tests."""
        feat_dir = tmp_path / "data" / "features"
        feat_dir.mkdir(parents=True)

        dates = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]

        # close.arrow
        close = pl.DataFrame({
            "Date": dates,
            "100": [150.0, 151.0, 152.0],
            "200": [300.0, 301.0, 302.0],
        })
        close.write_ipc(str(feat_dir / "close.arrow"))

        # volume.arrow
        volume = pl.DataFrame({
            "Date": dates,
            "100": [1e6, 1.1e6, 1.2e6],
            "200": [2e6, 2.1e6, 2.2e6],
        })
        volume.write_ipc(str(feat_dir / "volume.arrow"))

        return tmp_path

    @pytest.fixture
    def query_client(self, query_dir):
        """Create AlphaLabClient for query tests."""
        from alphalab.api.types import SecurityInfo
        from alphalab.api.client import AlphaLabClient

        with patch.object(AlphaLabClient, '__init__', lambda self, **kw: None):
            client = AlphaLabClient.__new__(AlphaLabClient)

        from alphalab.api.backend import StorageBackend
        client._storage = StorageBackend(str(query_dir))

        mock_sm = Mock()

        def resolve_side(ident, as_of=None):
            if ident == "AAPL":
                return SecurityInfo(
                    security_id="100", symbol="AAPL", company="Apple",
                    cik=None,
                    start_date=date(2000, 1, 1), end_date=None,
                )
            if ident == "MSFT":
                return SecurityInfo(
                    security_id="200", symbol="MSFT", company="Microsoft",
                    cik=None,
                    start_date=date(2000, 1, 1), end_date=None,
                )
            return None

        mock_sm.resolve = resolve_side
        client._security_master = mock_sm
        client._calendar_master = Mock()
        client._max_concurrency = 10
        client._cache_lock = threading.Lock()
        client._universe_cache = {}
        client._universe_sid_cache = OrderedDict()

        return client

    def test_query_simple_expression(self, query_client):
        result = query_client.query("close + 1", symbols=["AAPL"])
        assert isinstance(result, pl.DataFrame)
        assert result["AAPL"][0] == 151.0  # 150 + 1

    def test_query_auto_loads_fields(self, query_client):
        result = query_client.query("close + volume", symbols=["AAPL"])
        assert result["AAPL"][0] == 150.0 + 1e6

    def test_query_with_operators(self, query_client):
        result = query_client.query(
            "rank(close)",
            symbols=["AAPL", "MSFT"],
        )
        # AAPL < MSFT so AAPL rank = 0, MSFT = 1
        assert result["AAPL"][0] == 0.0
        assert result["MSFT"][0] == 1.0

    def test_query_multi_statement(self, query_client):
        result = query_client.query(
            "x = close + 1; x + 1",
            symbols=["AAPL"],
        )
        assert result["AAPL"][0] == 152.0  # 150 + 1 + 1

    def test_query_variable_not_loaded_as_field(self, query_client):
        """Assigned variables should not be treated as field names."""
        # 'x' is assigned, not a field — should not try to load 'x.arrow'
        result = query_client.query(
            "x = close * 2; x + 1",
            symbols=["AAPL"],
        )
        assert result["AAPL"][0] == 301.0  # 150*2 + 1

    def test_query_shares_universe_and_symbol_resolution_across_fields(
        self, query_dir, query_client
    ):
        """Multi-field query loads universe once and resolves each symbol once."""
        dates = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
        open_df = pl.DataFrame({
            "Date": dates,
            "100": [149.0, 150.0, 151.0],
            "200": [299.0, 300.0, 301.0],
        })
        open_df.write_ipc(str(query_dir / "data" / "features" / "open.arrow"))

        uni_dir = query_dir / "data" / "meta" / "universe"
        uni_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"symbol": ["AAPL", "MSFT"]}).write_parquet(
            uni_dir / "top3000.parquet"
        )

        orig_resolve = query_client._security_master.resolve
        resolve_spy = Mock(side_effect=orig_resolve)
        query_client._security_master.resolve = resolve_spy

        with patch.object(
            query_client, "universe", wraps=query_client.universe
        ) as universe_spy:
            result = query_client.query(
                "close + volume + open",
                universe="top3000",
                start="2024-01-02",
                end="2024-01-04",
            )

        assert universe_spy.call_count == 1
        assert resolve_spy.call_count == 2  # Once per symbol, not 2 * 3 fields
        assert result.columns == ["Date", "AAPL", "MSFT"]
        assert result["AAPL"][0] == 150.0 + 1e6 + 149.0
        assert result["MSFT"][0] == 300.0 + 2e6 + 299.0

    def test_get_and_query_preserve_column_order_and_duplicate_overwrite(
        self, query_client
    ):
        """Duplicate symbols resolving to same security_id overwrite in-place preserving order."""
        from alphalab.api.types import SecurityInfo

        orig_resolve = query_client._security_master.resolve

        def resolve_with_alias(ident, as_of=None):
            if ident == "AAPL_OLD":
                return SecurityInfo(
                    security_id="100", symbol="AAPL", company="Apple",
                    cik=None,
                    start_date=date(2000, 1, 1), end_date=None,
                )
            return orig_resolve(ident, as_of=as_of)

        query_client._security_master.resolve = resolve_with_alias

        syms = ["AAPL_OLD", "MSFT", "AAPL"]
        get_res = query_client.get("close", symbols=syms)
        assert get_res.columns == ["Date", "AAPL", "MSFT"]

        query_res = query_client.query("close + volume", symbols=syms)
        assert query_res.columns == ["Date", "AAPL", "MSFT"]
        assert query_res["AAPL"][0] == 150.0 + 1e6
        assert query_res["MSFT"][0] == 300.0 + 2e6

    def test_query_loads_multiple_fields_concurrently(self, query_dir, query_client):
        """Multi-field query loads fields concurrently (fails if reverted to sequential)."""
        import threading

        dates = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
        open_df = pl.DataFrame({
            "Date": dates,
            "100": [149.0, 150.0, 151.0],
            "200": [299.0, 300.0, 301.0],
        })
        open_df.write_ipc(str(query_dir / "data" / "features" / "open.arrow"))

        barrier = threading.Barrier(3, timeout=5.0)
        orig_get_field = query_client._get_field

        def barrier_get_field(field, **kwargs):
            # Will raise BrokenBarrierError if fields are loaded sequentially
            barrier.wait()
            return orig_get_field(field, **kwargs)

        query_client._max_concurrency = 4
        with patch.object(query_client, "_get_field", side_effect=barrier_get_field):
            result = query_client.query(
                "close + open + volume",
                symbols=["AAPL", "MSFT"],
            )

        assert result.columns == ["Date", "AAPL", "MSFT"]
        assert result["AAPL"][0] == 150.0 + 149.0 + 1e6
        assert result["MSFT"][0] == 300.0 + 299.0 + 2e6

    def test_query_caps_workers_at_min_concurrency_and_field_count(
        self, query_dir, query_client
    ):
        """Worker count never exceeds min(max_concurrency, len(fields))."""
        import threading
        import time
        from concurrent.futures import ThreadPoolExecutor

        dates = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
        for extra in ("open", "high", "low"):
            pl.DataFrame({
                "Date": dates,
                "100": [100.0, 101.0, 102.0],
                "200": [200.0, 201.0, 202.0],
            }).write_ipc(str(query_dir / "data" / "features" / f"{extra}.arrow"))

        lock = threading.Lock()
        active = 0
        max_active = 0
        orig_get_field = query_client._get_field

        def tracked_get_field(field, **kwargs):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            try:
                time.sleep(0.05)
                return orig_get_field(field, **kwargs)
            finally:
                with lock:
                    active -= 1

        observed_max_workers: list[int] = []
        orig_executor = ThreadPoolExecutor

        def spy_executor(*args, **kwargs):
            observed_max_workers.append(kwargs.get("max_workers", args[0] if args else None))
            return orig_executor(*args, **kwargs)

        # Case 1: max_concurrency (2) < len(fields) (5) -> max_workers == 2
        query_client._max_concurrency = 2
        with (
            patch("alphalab.api.client.ThreadPoolExecutor", side_effect=spy_executor),
            patch.object(query_client, "_get_field", side_effect=tracked_get_field),
        ):
            query_client.query("close + open + high + low + volume", symbols=["AAPL"])

        assert observed_max_workers == [2]
        assert max_active == 2

        # Case 2: max_concurrency (10) > len(fields) (2) -> max_workers == 2
        observed_max_workers.clear()
        query_client._max_concurrency = 10
        with patch("alphalab.api.client.ThreadPoolExecutor", side_effect=spy_executor):
            query_client.query("close + volume", symbols=["AAPL"])

        assert observed_max_workers == [2]

    def test_query_skips_thread_pool_for_single_field_zero_fields_or_serial_cap(
        self, query_client
    ):
        """No ThreadPoolExecutor is created for 0 fields, 1 field, or max_concurrency=1."""
        with patch(
            "alphalab.api.client.ThreadPoolExecutor",
            side_effect=AssertionError("ThreadPoolExecutor should not be created"),
        ):
            # Single field
            query_client._max_concurrency = 10
            res_single = query_client.query("close + 1", symbols=["AAPL"])
            assert res_single["AAPL"][0] == 151.0

            # Multi-field with max_concurrency=1
            query_client._max_concurrency = 1
            res_serial = query_client.query("close + volume", symbols=["AAPL"])
            assert res_serial["AAPL"][0] == 150.0 + 1e6

            # Zero fields (constant expression)
            query_client._max_concurrency = 10
            with patch("alphalab.dsl.compute", return_value=pl.DataFrame({"x": [3]})) as mock_compute:
                res_zero = query_client.query("1 + 2", symbols=["AAPL"])
                assert res_zero["x"][0] == 3
                mock_compute.assert_called_once_with("1 + 2")

    def test_query_submits_sorted_order_and_matches_sequential_bit_for_bit(
        self, query_dir, query_client
    ):
        """Concurrent query submits sorted fields and matches sequential output bit-for-bit."""
        dates = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
        for extra, vals in (
            ("open", ([149.0, 150.0, 151.0], [299.0, 300.0, 301.0])),
            ("high", ([155.0, 156.0, 157.0], [305.0, 306.0, 307.0])),
            ("low", ([145.0, 146.0, 147.0], [295.0, 296.0, 297.0])),
        ):
            pl.DataFrame({
                "Date": dates,
                "100": vals[0],
                "200": vals[1],
            }).write_ipc(str(query_dir / "data" / "features" / f"{extra}.arrow"))

        expr = "rank(close / open) + rank(volume) + (high - low)"

        query_client._max_concurrency = 1
        seq_result = query_client.query(expr, symbols=["AAPL", "MSFT"])

        submitted_fields: list[str] = []
        from concurrent.futures import ThreadPoolExecutor

        orig_submit = ThreadPoolExecutor.submit

        def spy_submit(self_exec, fn, *args, **kwargs):
            submitted_fields.append(args[0])
            return orig_submit(self_exec, fn, *args, **kwargs)

        query_client._max_concurrency = 4
        with patch.object(ThreadPoolExecutor, "submit", spy_submit):
            par_result = query_client.query(expr, symbols=["AAPL", "MSFT"])

        assert submitted_fields == ["close", "high", "low", "open", "volume"]
        assert par_result.equals(seq_result)

    def test_query_parallel_propagates_errors_and_cancels_pending_futures(
        self, query_dir, query_client
    ):
        """Worker failure cancels queued futures and propagates the exact exception type."""
        import threading
        from alphalab.api.exceptions import DataNotFoundError, StorageError

        # 1. Missing feature file raises StorageError
        query_client._max_concurrency = 4
        with pytest.raises(StorageError, match="data/features/high.arrow"):
            query_client.query("close + high", symbols=["AAPL"])

        # 2. Corrupt feature file raises StorageError
        corrupt_path = query_dir / "data" / "features" / "low.arrow"
        corrupt_path.write_bytes(b"corrupt arrow bytes")
        with pytest.raises(StorageError, match="data/features/low.arrow"):
            query_client.query("close + low", symbols=["AAPL"])

        # 3. Missing symbols raises DataNotFoundError
        with pytest.raises(DataNotFoundError):
            query_client.query("close + volume", symbols=["ZZZZ"])

        # 4. Queued futures are cancelled when an earlier worker fails
        started: list[str] = []
        fail_started = threading.Event()
        release_slow = threading.Event()
        orig_get_field = query_client._get_field

        def controlled_get_field(field, **kwargs):
            started.append(field)
            if field == "close":
                # Occupy worker 1 until worker 2 raises
                fail_started.wait(timeout=5.0)
                release_slow.wait(timeout=0.2)
                return orig_get_field(field, **kwargs)
            if field == "high":
                fail_started.set()
                raise StorageError("scan_ipc", "data/features/high.arrow")
            return orig_get_field(field, **kwargs)

        # Sorted fields: ["close", "high", "low", "open", "volume"] with 2 workers.
        # "close" and "high" run first; "high" fails immediately, so queued fields
        # ("low", "open", "volume") must be cancelled before starting.
        query_client._max_concurrency = 2
        with patch.object(query_client, "_get_field", side_effect=controlled_get_field):
            with pytest.raises(StorageError, match="data/features/high.arrow"):
                query_client.query(
                    "close + high + low + open + volume",
                    symbols=["AAPL"],
                )

        assert "close" in started
        assert "high" in started
        assert "volume" not in started

    def test_repeated_get_and_query_reuse_universe_and_sid_cache(
        self, query_dir, query_client
    ):
        """Repeated get() and query() calls read universe once and resolve once per (universe, as_of)."""
        uni_dir = query_dir / "data" / "meta" / "universe"
        uni_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({
            "date": [date(2024, 1, 2), date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 3)],
            "symbol": ["MSFT", "AAPL", "AAPL", "MSFT"],
        }).write_parquet(uni_dir / "top3000.parquet")

        orig_resolve = query_client._security_master.resolve
        resolve_spy = Mock(side_effect=orig_resolve)
        query_client._security_master.resolve = resolve_spy

        with patch.object(
            query_client._storage,
            "read_parquet",
            wraps=query_client._storage.read_parquet,
        ) as read_spy:
            r1 = query_client.get(
                "close", universe="top3000", start="2024-01-02", end="2024-01-04"
            )
            r2 = query_client.get(
                "volume", universe="top3000", start="2024-01-02", end="2024-01-04"
            )
            r3 = query_client.query(
                "close + volume", universe="top3000", start="2024-01-02", end="2024-01-04"
            )

        assert read_spy.call_count == 1
        assert resolve_spy.call_count == 2  # Deduplicated ["MSFT", "AAPL"], resolved once
        assert r1.columns == ["Date", "MSFT", "AAPL"]
        assert r2.columns == ["Date", "MSFT", "AAPL"]
        assert r3.columns == ["Date", "MSFT", "AAPL"]

    def test_sid_cache_keys_by_universe_and_as_of_date(
        self, query_dir, query_client
    ):
        """Different start (as_of) dates resolve independently while reusing universe cache."""
        from alphalab.api.types import SecurityInfo

        uni_dir = query_dir / "data" / "meta" / "universe"
        uni_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"symbol": ["AAPL", "MSFT"]}).write_parquet(
            uni_dir / "top3000.parquet"
        )

        # On 2024-01-02 only AAPL resolves; on 2024-01-03 both resolve
        def pit_resolve(ident, as_of=None):
            if ident == "AAPL":
                return SecurityInfo(
                    security_id="100", symbol="AAPL", company="Apple",
                    cik=None, start_date=date(2000, 1, 1), end_date=None,
                )
            if ident == "MSFT" and as_of is not None and as_of >= date(2024, 1, 3):
                return SecurityInfo(
                    security_id="200", symbol="MSFT", company="Microsoft",
                    cik=None, start_date=date(2024, 1, 3), end_date=None,
                )
            return None

        resolve_spy = Mock(side_effect=pit_resolve)
        query_client._security_master.resolve = resolve_spy

        with patch.object(
            query_client._storage,
            "read_parquet",
            wraps=query_client._storage.read_parquet,
        ) as read_spy:
            r_jan2 = query_client.get(
                "close", universe="top3000", start="2024-01-02", end="2024-01-04"
            )
            r_jan3 = query_client.get(
                "close", universe="top3000", start="2024-01-03", end="2024-01-04"
            )
            # Repeat both to verify both keys are cached
            r_jan2_again = query_client.get(
                "close", universe="top3000", start="2024-01-02", end="2024-01-04"
            )
            r_jan3_again = query_client.get(
                "close", universe="top3000", start="2024-01-03", end="2024-01-04"
            )

        assert read_spy.call_count == 1
        assert resolve_spy.call_count == 4  # 2 symbols x 2 distinct as_of dates
        assert r_jan2.columns == ["Date", "AAPL"]
        assert r_jan3.columns == ["Date", "AAPL", "MSFT"]
        assert r_jan2_again.columns == ["Date", "AAPL"]
        assert r_jan3_again.columns == ["Date", "AAPL", "MSFT"]

    def test_resolve_sid_to_symbol_returns_isolated_copy_and_skips_explicit_symbols(
        self, query_dir, query_client
    ):
        """Mutating returned universe sid mapping does not corrupt cache; explicit symbols stay uncached."""
        uni_dir = query_dir / "data" / "meta" / "universe"
        uni_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"symbol": ["AAPL", "MSFT"]}).write_parquet(
            uni_dir / "top3000.parquet"
        )

        m1 = query_client._resolve_sid_to_symbol(None, "top3000", as_of=date(2024, 1, 2))
        assert m1 == {"100": "AAPL", "200": "MSFT"}
        m1["999"] = "MUTATED"

        m2 = query_client._resolve_sid_to_symbol(None, "top3000", as_of=date(2024, 1, 2))
        assert m2 == {"100": "AAPL", "200": "MSFT"}
        assert m2 is not m1

        # Explicit symbols path does not populate _universe_sid_cache
        query_client._universe_sid_cache.clear()
        explicit = query_client._resolve_sid_to_symbol(
            ["AAPL"], None, as_of=date(2024, 1, 2)
        )
        assert explicit == {"100": "AAPL"}
        assert query_client._universe_sid_cache == {}


class TestStorageBackendIPC:
    def test_read_ipc(self, tmp_path):
        from alphalab.api.backend import StorageBackend

        df = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        path = tmp_path / "test.arrow"
        df.write_ipc(str(path))

        backend = StorageBackend(str(tmp_path))
        result = backend.read_ipc("test.arrow")
        assert result.shape == (3, 2)

    def test_read_ipc_with_columns(self, tmp_path):
        from alphalab.api.backend import StorageBackend

        df = pl.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})
        path = tmp_path / "test.arrow"
        df.write_ipc(str(path))

        backend = StorageBackend(str(tmp_path))
        result = backend.read_ipc("test.arrow", columns=["a", "c"])
        assert result.columns == ["a", "c"]

    def test_read_ipc_missing_file_raises(self, tmp_path):
        from alphalab.api.backend import StorageBackend
        from alphalab.api.exceptions import StorageError

        backend = StorageBackend(str(tmp_path))
        with pytest.raises(StorageError):
            backend.read_ipc("nonexistent.arrow")

    def test_scan_ipc(self, tmp_path):
        from alphalab.api.backend import StorageBackend

        df = pl.DataFrame({"x": [10, 20]})
        path = tmp_path / "scan.arrow"
        df.write_ipc(str(path))

        backend = StorageBackend(str(tmp_path))
        lf = backend.scan_ipc("scan.arrow")
        assert isinstance(lf, pl.LazyFrame)
        assert lf.collect().shape == (2, 1)
