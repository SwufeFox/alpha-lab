"""FRED public CSV client and strict PIT parser for macro & liquidity regime series.

Free public endpoint (no API key required):
    https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES_ID>&cosd=<YYYY-MM-DD>

Point-in-time discipline:
    - Daily market / policy series carry an explicit ``+1d`` calendar publication lag
      (``as_of_date = observation_date + 1 day``).
    - Weekly Fed H.4.1 balance-sheet series (``WALCL``, ``WTREGEN``, Wednesday levels
      released Thursday 4:30pm ET) and Chicago Fed ``NFCI`` carry an explicit ``+2d``
      calendar publication lag (``as_of_date = observation_date + 2 days``).
    - ``fred_net_usd_liq`` is computed strictly AFTER individual lagged alignment:
      ``(fred_walcl - fred_tga) / 1000.0 - fred_rrp`` (in Billions USD, accounting
      for ``WALCL`` & ``WTREGEN`` in Millions USD vs ``RRPONTSYD`` in Billions USD).
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import logging
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from alphalab.data._utils.rate_limiter import RateLimiter

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


@dataclass(frozen=True, slots=True)
class FredSeriesSpec:
    field_name: str
    series_id: str
    pit_lag_days: int
    frequency: str
    units: str
    description: str


FRED_SERIES_SPECS: tuple[FredSeriesSpec, ...] = (
    FredSeriesSpec(
        field_name="fred_hy_oas",
        series_id="BAMLH0A0HYM2",
        pit_lag_days=1,
        frequency="daily",
        units="percent",
        description="ICE BofA US High Yield Index Option-Adjusted Spread",
    ),
    FredSeriesSpec(
        field_name="fred_ig_oas",
        series_id="BAMLC0A0CM",
        pit_lag_days=1,
        frequency="daily",
        units="percent",
        description="ICE BofA US Corporate Index Option-Adjusted Spread",
    ),
    FredSeriesSpec(
        field_name="fred_t10y2y",
        series_id="T10Y2Y",
        pit_lag_days=1,
        frequency="daily",
        units="percent",
        description="10-Year Treasury Constant Maturity Minus 2-Year",
    ),
    FredSeriesSpec(
        field_name="fred_t10y3m",
        series_id="T10Y3M",
        pit_lag_days=1,
        frequency="daily",
        units="percent",
        description="10-Year Treasury Constant Maturity Minus 3-Month",
    ),
    FredSeriesSpec(
        field_name="fred_dff",
        series_id="DFF",
        pit_lag_days=1,
        frequency="daily",
        units="percent",
        description="Federal Funds Effective Rate",
    ),
    FredSeriesSpec(
        field_name="fred_t10yie",
        series_id="T10YIE",
        pit_lag_days=1,
        frequency="daily",
        units="percent",
        description="10-Year Breakeven Inflation Rate",
    ),
    FredSeriesSpec(
        field_name="fred_dtwexbgs",
        series_id="DTWEXBGS",
        pit_lag_days=1,
        frequency="daily",
        units="index",
        description="Nominal Broad U.S. Dollar Index",
    ),
    FredSeriesSpec(
        field_name="fred_walcl",
        series_id="WALCL",
        pit_lag_days=2,
        frequency="weekly",
        units="millions_usd",
        description="Federal Reserve Total Assets (H.4.1, Wednesday level)",
    ),
    FredSeriesSpec(
        field_name="fred_tga",
        series_id="WTREGEN",
        pit_lag_days=2,
        frequency="weekly",
        units="millions_usd",
        description="U.S. Treasury General Account (H.4.1, Wednesday level)",
    ),
    FredSeriesSpec(
        field_name="fred_rrp",
        series_id="RRPONTSYD",
        pit_lag_days=1,
        frequency="daily",
        units="billions_usd",
        description="Overnight Reverse Repurchase Agreements Sold by the Fed",
    ),
    FredSeriesSpec(
        field_name="fred_nfci",
        series_id="NFCI",
        pit_lag_days=2,
        frequency="weekly",
        units="index",
        description="Chicago Fed National Financial Conditions Index",
    ),
)

FRED_SERIES_BY_FIELD: dict[str, FredSeriesSpec] = {
    spec.field_name: spec for spec in FRED_SERIES_SPECS
}

FRED_RAW_SCHEMA: dict[str, pl.DataType] = {
    "observation_date": pl.Date,
    "as_of_date": pl.Date,
    "series_id": pl.String,
    "field_name": pl.String,
    "value": pl.Float64,
}


def empty_fred_df() -> pl.DataFrame:
    return pl.DataFrame(schema=FRED_RAW_SCHEMA)


def parse_fred_csv(
    csv_text: str,
    series_id: str,
    field_name: str,
    pit_lag_days: int = 1,
) -> pl.DataFrame:
    """Parse a FRED graph CSV response into a strictly PIT-lagged Polars DataFrame.

    Supports both ``observation_date,<ID>`` and legacy ``DATE,<ID>`` headers.
    Missing observations (``"."``, empty, or non-finite) are dropped so backward
    as-of joins carry forward the latest valid published observation instead of
    overwriting it with null on market holidays.
    """
    if pit_lag_days < 0:
        raise ValueError(f"pit_lag_days must be >= 0, got {pit_lag_days}")
    if not csv_text or not csv_text.strip():
        return empty_fred_df()

    reader = csv.reader(io.StringIO(csv_text))
    header = next(reader, None)
    if not header or len(header) < 2:
        return empty_fred_df()

    date_hdr = header[0].strip().lower()
    if date_hdr not in ("observation_date", "date"):
        raise ValueError(f"Unexpected FRED CSV header for {series_id}: {header}")

    lag = dt.timedelta(days=pit_lag_days)
    rows: list[tuple[dt.date, dt.date, str, str, float]] = []

    for row in reader:
        if len(row) < 2:
            continue
        raw_date = row[0].strip()
        raw_val = row[1].strip()
        if not raw_date or not raw_val or raw_val == ".":
            continue
        try:
            obs_date = dt.date.fromisoformat(raw_date[:10])
            val = float(raw_val)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        rows.append((obs_date, obs_date + lag, series_id, field_name, val))

    if not rows:
        return empty_fred_df()

    return (
        pl.DataFrame(rows, schema=FRED_RAW_SCHEMA, orient="row")
        .unique(subset=["observation_date"], keep="last")
        .sort("observation_date")
    )


class FredMacroClient:
    """HTTP client for public FRED macro and liquidity regime CSV series."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        rate_limiter: RateLimiter | None = None,
        max_rate: float = 4.0,
        timeout: tuple[float, float] = (10.0, 30.0),
        session: requests.Session | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.rate_limiter = rate_limiter if rate_limiter is not None else RateLimiter(max_rate=max_rate)
        self.timeout = timeout
        self.logger = logger or logging.getLogger(__name__)
        self._owns_session = session is None
        self.session = session if session is not None else self._create_session()

    @staticmethod
    def _create_session() -> requests.Session:
        session = requests.Session()
        retry = Retry(
            total=3,
            backoff_factor=1.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=16)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session

    def close(self) -> None:
        if self._owns_session:
            self.session.close()

    def __enter__(self) -> FredMacroClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @staticmethod
    def _fmt_date(val: dt.date | str | None) -> str | None:
        if val is None:
            return None
        if isinstance(val, dt.date) and not isinstance(val, dt.datetime):
            return val.isoformat()
        return dt.date.fromisoformat(str(val)[:10]).isoformat()

    def fetch_series_csv(
        self,
        series_id: str,
        start_date: dt.date | str | None = None,
        end_date: dt.date | str | None = None,
        refresh: bool = False,
    ) -> str:
        """Fetch raw FRED CSV text for ``series_id`` with optional caching."""
        cosd = self._fmt_date(start_date)
        coed = self._fmt_date(end_date)
        suffix = f"_{cosd or 'min'}_{coed or 'max'}"
        cache_path = (
            self.cache_dir / f"{series_id}{suffix}.csv"
            if self.cache_dir is not None
            else None
        )
        if not refresh and cache_path is not None and cache_path.is_file():
            return cache_path.read_text(encoding="utf-8", errors="replace")

        params: dict[str, str] = {"id": series_id}
        if cosd is not None:
            params["cosd"] = cosd
        if coed is not None:
            params["coed"] = coed

        if self.rate_limiter is not None:
            self.rate_limiter.acquire()

        resp = self.session.get(FRED_CSV_URL, params=params, timeout=self.timeout)
        resp.raise_for_status()
        text = resp.text
        if cache_path is not None and text:
            cache_path.write_text(text, encoding="utf-8")
        return text

    def fetch_series(
        self,
        spec: FredSeriesSpec,
        start_date: dt.date | str | None = None,
        end_date: dt.date | str | None = None,
        pit_lag_days: int | None = None,
        refresh: bool = False,
    ) -> pl.DataFrame:
        """Fetch and parse one FRED series with its PIT publication lag."""
        lag = spec.pit_lag_days if pit_lag_days is None else pit_lag_days
        csv_text = self.fetch_series_csv(
            spec.series_id,
            start_date=start_date,
            end_date=end_date,
            refresh=refresh,
        )
        return parse_fred_csv(
            csv_text=csv_text,
            series_id=spec.series_id,
            field_name=spec.field_name,
            pit_lag_days=lag,
        )

    def fetch_all(
        self,
        specs: Iterable[FredSeriesSpec] = FRED_SERIES_SPECS,
        start_date: dt.date | str | None = None,
        end_date: dt.date | str | None = None,
        lag_overrides: Mapping[str, int] | None = None,
        refresh: bool = False,
    ) -> pl.DataFrame:
        """Fetch all configured FRED series and concatenate into a canonical long table."""
        overrides = lag_overrides or {}
        frames: list[pl.DataFrame] = []
        for spec in specs:
            lag = overrides.get(spec.field_name, spec.pit_lag_days)
            df = self.fetch_series(
                spec,
                start_date=start_date,
                end_date=end_date,
                pit_lag_days=lag,
                refresh=refresh,
            )
            if len(df) > 0:
                frames.append(df)
        if not frames:
            return empty_fred_df()
        return pl.concat(frames, how="vertical").sort(["field_name", "as_of_date"])
