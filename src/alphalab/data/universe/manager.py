from bisect import bisect_left, bisect_right
from pathlib import Path
import datetime as dt
import os
import polars as pl
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple
from alphalab.data.price.client import Ticks
from alphalab.data.universe.current import fetch_all_stocks
from alphalab.data.universe.historical import get_hist_universe_local
from alphalab.data.master.security_master import SecurityMaster
from alphalab.utils.logger import setup_logger

if TYPE_CHECKING:
    from alphalab.utils.calendar import TradingCalendar

class UniverseManager:
    def __init__(
        self,
        security_master: Optional[SecurityMaster] = None
    ):
        self.store_dir = Path("data/meta/universe")
        self.store_dir.mkdir(parents=True, exist_ok=True)

        log_dir = Path("data/logs/symbols")
        self.logger = setup_logger("symbols", log_dir, logging.INFO, console_output=True)

        self.alpaca_fetcher = Ticks()

        if security_master is None:
            self.security_master = SecurityMaster()
        else:
            self.security_master = security_master

        # Cache for current symbols to avoid re-reading CSV
        self._current_symbols_cache: Optional[list[str]] = None

        # Cache for historical universe
        self._historical_cache: Dict[int, list[str]] = {}

        # Lazily initialized trading calendar reused across local ADV calculations
        self._calendar: Optional[TradingCalendar] = None

    def get_current_symbols(self, refresh=False) -> list[str]:
        """
        Get the current list of common stocks from Nasdaq Trader.

        :param refresh: If True, fetches fresh data from Nasdaq. If False, reads from cache.
        """
        # If we have cached symbols and not refreshing, return cache
        if not refresh and self._current_symbols_cache is not None:
            return self._current_symbols_cache

        # Otherwise fetch from file/FTP (only one thread will do this)
        pd_df = fetch_all_stocks(refresh=refresh, logger=self.logger)
        if pd_df is not None and not pd_df.empty:
            symbols = pd_df['Ticker'].tolist()
        else:
            raise ValueError("Failed to fetch symbols from Nasdaq Trader.")

        self.logger.debug(f"Market Universe Size: {len(symbols)} tickers")

        # Cache the result
        self._current_symbols_cache = symbols
        return symbols

    def load_symbols_for_year(self, year: int, sym_type: str = "alpaca") -> list[str]:
        """
        Load symbol list for a given year with format support.
        Returns all stocks that were active at any point during the year.

        For year >= 2025: uses current Nasdaq FTP list.
        For year < 2025: uses local security master to filter by date range.

        :param year: Year (e.g., 2024)
        :param sym_type: "sec" or "alpaca" (default: "alpaca")
        :return: List of symbols in the specified format
        """
        try:
            # Check cache first
            cache_key = (year, sym_type)
            if cache_key in self._historical_cache:
                symbols = self._historical_cache[cache_key]
                self.logger.debug(f"Loaded {len(symbols)} symbols for {year} from cache (format={sym_type})")
                return symbols

            if year >= 2025:
                if self._current_symbols_cache is None:
                    df = fetch_all_stocks(with_filter=True, refresh=True, logger=self.logger)
                    self._current_symbols_cache = df['Ticker'].to_list()
                nasdaq_symbols = self._current_symbols_cache
                self.logger.debug(f"Using current ticker list for {year} ({len(nasdaq_symbols)} symbols)")
            else:
                # Use local security master for historical years
                df = get_hist_universe_local(year, security_master=self.security_master)
                nasdaq_symbols = df['Ticker'].to_list()
                self.logger.debug(f"Using local security master for {year} ({len(nasdaq_symbols)} symbols)")

            if sym_type == "alpaca":
                symbols = nasdaq_symbols
            elif sym_type == "sec":
                symbols = [sym.replace('.', '-') for sym in nasdaq_symbols]
            else:
                raise ValueError(f"Expected sym_type: 'sec' or 'alpaca', get {sym_type}")

            # Cache the result
            self._historical_cache[cache_key] = symbols

            self.logger.debug(f"Loaded {len(symbols)} symbols for {year} (format={sym_type})")
            return symbols

        except Exception as e:
            self.logger.error(f"Failed to load symbols for {year}: {e}", exc_info=True)
            return []

    def _get_local_storage_path(self) -> Path:
        """Get LOCAL_STORAGE_PATH from environment."""
        base = os.getenv("LOCAL_STORAGE_PATH", "")
        if not base:
            raise ValueError("LOCAL_STORAGE_PATH environment variable required")
        return Path(os.path.expanduser(base))

    def _verify_ticks_exist(self, sample_size: int = 10) -> bool:
        """
        Verify that local ticks data exists by checking a sample of files.

        :param sample_size: Number of files to check
        :return: True if ticks data exists, False otherwise
        """
        try:
            storage = self._get_local_storage_path()
            ticks_dir = storage / "data" / "raw" / "ticks" / "daily"

            if not ticks_dir.exists():
                return False

            # Check if at least some security directories exist with parquet files
            security_dirs = [d for d in ticks_dir.iterdir() if d.is_dir()][:sample_size]
            if not security_dirs:
                return False

            # Check if parquet files exist in sample directories
            found = 0
            for sec_dir in security_dirs:
                ticks_file = sec_dir / "ticks.parquet"
                if ticks_file.exists():
                    found += 1

            # Require at least 3 files to consider data "exists"
            return found >= 3
        except (ValueError, OSError):
            return False

    def _get_calendar(
        self,
        calendar: Optional["TradingCalendar"] = None,
    ) -> "TradingCalendar":
        """Return provided calendar or lazily create and cache one."""
        if calendar is not None:
            return calendar
        cached = getattr(self, "_calendar", None)
        if cached is None:
            from alphalab.utils.calendar import TradingCalendar
            cached = TradingCalendar()
            self._calendar = cached
        return cached

    def _load_security_ticks(
        self,
        ticks_path: Path,
        min_date: dt.date,
        max_date: dt.date,
    ) -> Optional[pl.DataFrame]:
        """Scan a security's ticks.parquet with column projection and date pushdown."""
        lf = pl.scan_parquet(ticks_path)
        schema = lf.collect_schema()
        ts_dtype = schema.get("timestamp")
        if ts_dtype is None:
            return None

        projected = lf.select(["timestamp", "close", "volume"])
        if ts_dtype == pl.Date:
            return projected.filter(
                pl.col("timestamp").is_between(pl.lit(min_date), pl.lit(max_date))
            ).collect()
        if ts_dtype == pl.String:
            return projected.filter(
                pl.col("timestamp").is_between(
                    pl.lit(min_date.strftime("%Y-%m-%d")),
                    pl.lit(max_date.strftime("%Y-%m-%d")),
                )
            ).collect()
        return (
            projected.with_columns(pl.col("timestamp").cast(pl.Date))
            .filter(pl.col("timestamp").is_between(pl.lit(min_date), pl.lit(max_date)))
            .collect()
        )

    def _calculate_adv_single(
        self,
        args: Tuple[int, str, List[str]]
    ) -> Tuple[int, str, float]:
        """
        Calculate ADV for a single security from local ticks.

        :param args: Tuple of (security_id, symbol, trading_days_str)
        :return: Tuple of (security_id, symbol, avg_dollar_volume)
        """
        security_id, symbol, trading_days_str = args
        if not trading_days_str:
            return (security_id, symbol, 0.0)
        try:
            storage = self._get_local_storage_path()
            ticks_path = storage / "data" / "raw" / "ticks" / "daily" / str(security_id) / "ticks.parquet"

            if not ticks_path.exists():
                return (security_id, symbol, 0.0)

            min_date = dt.date.fromisoformat(min(trading_days_str))
            max_date = dt.date.fromisoformat(max(trading_days_str))
            df = self._load_security_ticks(ticks_path, min_date, max_date)

            if df is None or len(df) == 0:
                return (security_id, symbol, 0.0)

            if df.schema["timestamp"] == pl.String:
                window = trading_days_str
            else:
                window = [dt.date.fromisoformat(d) for d in trading_days_str]

            df = df.filter(pl.col("timestamp").is_in(window))

            if len(df) == 0:
                return (security_id, symbol, 0.0)

            # Calculate ADV = mean(close * volume)
            adv = (df["close"] * df["volume"]).mean()
            return (security_id, symbol, adv if adv is not None else 0.0)

        except Exception as e:
            self.logger.debug(f"Error calculating ADV for {symbol} (sid={security_id}): {e}")
            return (security_id, symbol, 0.0)

    def _calculate_adv_from_local_ticks(
        self,
        symbols: List[str],
        end_date: dt.date,
        lookback_days: int = 60,
        max_workers: int = 8,
        calendar: Optional["TradingCalendar"] = None,
    ) -> Dict[str, float]:
        """
        Calculate average dollar volume from local ticks storage.

        :param symbols: List of ticker symbols
        :param end_date: End date (month-end trading day)
        :param lookback_days: Number of trading days to look back (default 60)
        :param max_workers: Max parallel workers (default 8)
        :param calendar: Optional shared TradingCalendar instance
        :return: Dict mapping symbol -> average dollar volume
        """
        # Reuse trading calendar
        cal = self._get_calendar(calendar)
        start_date = end_date - dt.timedelta(days=90)  # Buffer for ~60 trading days
        trading_days = cal.get_trading_days(start_date, end_date)

        # Take last N trading days
        trading_days = trading_days[-lookback_days:]
        trading_days_str = [d.strftime("%Y-%m-%d") for d in trading_days]

        # Resolve symbols to security IDs
        end_date_str = end_date.strftime("%Y-%m-%d")
        args_list = []
        for sym in symbols:
            try:
                sid = self.security_master.get_security_id(sym, end_date_str)
                args_list.append((sid, sym, trading_days_str))
            except ValueError:
                continue

        # Calculate ADV in parallel
        results: Dict[str, float] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = executor.map(self._calculate_adv_single, args_list)
            for security_id, symbol, adv in futures:
                results[symbol] = adv

        return results

    def _calculate_adv_from_alpaca(
        self,
        day: str,
        symbols: List[str],
    ) -> Dict[str, float]:
        """Calculate ADV from Alpaca API fallback."""
        self.logger.debug(f"Fetching recent data on {day} for {len(symbols)} symbols using alpaca...")
        recent_data = self.alpaca_fetcher.recent_daily_ticks(symbols, end_day=day)
        self.logger.debug(f"Data fetched for {len(recent_data)} symbols, calculating liquidity...")

        adv_map: Dict[str, float] = {}
        for symbol, df in recent_data.items():
            if len(df) > 0:
                adv = (df['close'] * df['volume']).mean()
                if adv is not None:
                    adv_map[symbol] = adv
        return adv_map

    def supports_local_batch(self) -> bool:
        """Return True when local ticks and security_master are available for multi-month batching."""
        return hasattr(self, 'security_master') and self._verify_ticks_exist()

    def _rank_top_3000(
        self,
        adv_map: Dict[str, float],
        ordered_symbols: Optional[List[str]] = None,
    ) -> list[str]:
        """Filter ADV > 1000, rank descending, and return top 3000 symbols."""
        if ordered_symbols is not None:
            liquidity_data = [
                {'symbol': sym, 'avg_dollar_vol': adv_map[sym]}
                for sym in dict.fromkeys(ordered_symbols)
                if sym in adv_map and adv_map[sym] is not None and adv_map[sym] > 0
            ]
        else:
            liquidity_data = [
                {'symbol': sym, 'avg_dollar_vol': adv}
                for sym, adv in adv_map.items()
                if adv is not None and adv > 0
            ]

        if len(liquidity_data) == 0:
            self.logger.error("No symbols passed liquidity filter")
            return []

        liquidity_df = (
            pl.DataFrame(liquidity_data)
            .filter(pl.col('avg_dollar_vol') > 1000)
            .sort('avg_dollar_vol', descending=True, maintain_order=True)
            .head(3000)
        )

        if len(liquidity_df) > 0:
            top_stock = liquidity_df.row(0)
            bottom_stock = liquidity_df.row(-1)
            self.logger.debug(f"Top Liquid Stock: {top_stock[0]} (ADV: ${top_stock[1]:,.0f})")
            self.logger.debug(f"Rank {len(liquidity_df)} Stock: {bottom_stock[0]} (ADV: ${bottom_stock[1]:,.0f})")

        return liquidity_df['symbol'].to_list()

    def get_top_3000_batch(
        self,
        requests: List[Tuple[str, List[str], str]],
        calendar: Optional["TradingCalendar"] = None,
        auto_resolve: bool = True,
        lookback_days: int = 60,
        max_workers: int = 8,
    ) -> List[List[str]]:
        """
        Calculate top 3000 most liquid stocks for multiple month requests in one batch.

        Scans each security's local ticks.parquet at most once across all requested
        months, computing all 60-day ADV windows in a single worker pass.

        :param requests: List of (day, symbols, source) tuples where day is "YYYY-MM-DD"
        :param calendar: Optional shared TradingCalendar instance
        :param auto_resolve: Unused, kept for API compatibility
        :param lookback_days: Number of trading days to look back (default 60)
        :param max_workers: Max parallel workers (default 8)
        :return: List of ranked top-3000 symbol lists aligned with requests
        """
        if not requests:
            return []

        if not self.supports_local_batch():
            return [
                self._rank_top_3000(self._calculate_adv_from_alpaca(day, symbols))
                for day, symbols, _source in requests
            ]

        end_dates = [
            dt.datetime.strptime(day, "%Y-%m-%d").date()
            for day, _, _ in requests
        ]

        cal = self._get_calendar(calendar)
        min_start = min(end_dates) - dt.timedelta(days=90)
        max_end = max(end_dates)
        all_trading_days = sorted(cal.get_trading_days(min_start, max_end))
        day_date_to_idx: Dict[dt.date, int] = {
            d: i for i, d in enumerate(all_trading_days)
        }
        day_str_to_idx: Dict[str, int] = {
            d.strftime("%Y-%m-%d"): i for i, d in enumerate(all_trading_days)
        }

        window_dates_by_req: List[List[dt.date]] = []
        window_idx_bounds_by_req: List[Optional[Tuple[int, int]]] = []
        for end_date in end_dates:
            window_start = end_date - dt.timedelta(days=90)
            left = bisect_left(all_trading_days, window_start)
            right = bisect_right(all_trading_days, end_date)
            if lookback_days > 0 and right > left:
                win_left = max(left, right - lookback_days)
                window_dates = all_trading_days[win_left:right]
                window_dates_by_req.append(window_dates)
                window_idx_bounds_by_req.append((win_left, right - 1))
            else:
                window_dates_by_req.append([])
                window_idx_bounds_by_req.append(None)

        # Group (req_idx, symbol) by security_id so each ticks.parquet is scanned once
        sid_tasks: Dict[int, List[Tuple[int, str]]] = {}
        for req_idx, (_day, symbols, _source) in enumerate(requests):
            if window_idx_bounds_by_req[req_idx] is None:
                continue
            end_date_str = end_dates[req_idx].strftime("%Y-%m-%d")
            for sym in symbols:
                try:
                    sid = self.security_master.get_security_id(sym, end_date_str)
                except ValueError:
                    continue
                sid_tasks.setdefault(sid, []).append((req_idx, sym))

        storage = self._get_local_storage_path()
        ticks_base_dir = storage / "data" / "raw" / "ticks" / "daily"

        def _process_security(
            item: Tuple[int, List[Tuple[int, str]]]
        ) -> List[Tuple[int, str, float]]:
            sid, entries = item
            ticks_path = ticks_base_dir / str(sid) / "ticks.parquet"
            if not ticks_path.exists():
                return [(req_idx, sym, 0.0) for req_idx, sym in entries]

            unique_req_idxs = list(dict.fromkeys(req_idx for req_idx, _ in entries))
            min_date = min(window_dates_by_req[i][0] for i in unique_req_idxs)
            max_date = max(window_dates_by_req[i][-1] for i in unique_req_idxs)

            try:
                df = self._load_security_ticks(ticks_path, min_date, max_date)
                if df is None or len(df) == 0:
                    return [(req_idx, sym, 0.0) for req_idx, sym in entries]

                ts_col = df["timestamp"]
                lookup = day_str_to_idx if ts_col.dtype == pl.String else day_date_to_idx
                dv_list = (df["close"] * df["volume"]).to_list()
                ts_list = ts_col.to_list()

                pairs: List[Tuple[int, float]] = []
                for ts_val, dv_val in zip(ts_list, dv_list):
                    if dv_val is None:
                        continue
                    day_idx = lookup.get(ts_val)
                    if day_idx is not None:
                        pairs.append((day_idx, float(dv_val)))

                if not pairs:
                    return [(req_idx, sym, 0.0) for req_idx, sym in entries]

                # Sort only if needed (daily ticks are typically already chronological)
                if len(pairs) > 1 and any(
                    pairs[i][0] > pairs[i + 1][0] for i in range(len(pairs) - 1)
                ):
                    pairs.sort(key=lambda pair: pair[0])

                idxs = [p[0] for p in pairs]
                dvs = [p[1] for p in pairs]

                adv_by_req: Dict[int, float] = {}
                for req_idx in unique_req_idxs:
                    bounds = window_idx_bounds_by_req[req_idx]
                    if bounds is None:
                        adv_by_req[req_idx] = 0.0
                        continue
                    lo_idx, hi_idx = bounds
                    l_pos = bisect_left(idxs, lo_idx)
                    r_pos = bisect_right(idxs, hi_idx)
                    count = r_pos - l_pos
                    if count == 0:
                        adv_by_req[req_idx] = 0.0
                    else:
                        adv_by_req[req_idx] = sum(dvs[l_pos:r_pos]) / count

                return [(req_idx, sym, adv_by_req[req_idx]) for req_idx, sym in entries]
            except Exception as e:
                self.logger.debug(f"Error calculating ADV for sid={sid}: {e}")
                return [(req_idx, sym, 0.0) for req_idx, sym in entries]

        adv_maps: List[Dict[str, float]] = [{} for _ in requests]
        if sid_tasks:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                for batch in executor.map(_process_security, sid_tasks.items()):
                    for req_idx, sym, adv in batch:
                        adv_maps[req_idx][sym] = adv

        return [
            self._rank_top_3000(adv_maps[req_idx], ordered_symbols=symbols)
            for req_idx, (_day, symbols, _source) in enumerate(requests)
        ]

    def get_top_3000(
        self,
        day: str,
        symbols: list[str],
        source: str = 'alpaca',
        auto_resolve: bool = True
    ) -> list[str]:
        """
        Calculate top 3000 most liquid stocks.

        Prefers local ticks storage when available (faster, no API calls).
        Falls back to Alpaca API for real-time data.

        REQUIRES: For local source, daily ticks must be downloaded first (`alab --ticks`).

        :param day: Date string in format "YYYY-MM-DD"
        :param symbols: List of symbols to analyze
        :param source: 'local' (from ticks storage) or 'alpaca' (real-time API)
        :param auto_resolve: Unused, kept for API compatibility
        :return: List of top 3000 symbols ranked by average dollar volume
        """
        end_date = dt.datetime.strptime(day, "%Y-%m-%d").date()

        # Check if local ticks exist and use them preferentially
        # Also check that security_master is available (needed for symbol resolution)
        use_local = hasattr(self, 'security_master') and self._verify_ticks_exist()

        if use_local:
            self.logger.debug(f"Calculating ADV from local ticks for {len(symbols)} symbols...")
            adv_map = self._calculate_adv_from_local_ticks(symbols, end_date)
        else:
            adv_map = self._calculate_adv_from_alpaca(day, symbols)

        return self._rank_top_3000(adv_map)

    def close(self) -> None:
        """Clean up resources."""
        pass
