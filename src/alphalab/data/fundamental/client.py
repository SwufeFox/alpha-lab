import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from alphalab.models import FndDataPoint, DataSource
import datetime as dt
from typing import List, Optional, Dict
from bisect import bisect_right, insort
from pathlib import Path
from collections import defaultdict
import json
import yaml
import os
import threading
try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False

load_dotenv()

# SEC requires a valid User-Agent header (email or contact info)
# Set via environment variable SEC_USER_AGENT or fallback to placeholder
HEADER = {'User-Agent': os.getenv('SEC_USER_AGENT', 'your_name@example.com')}

FIELD_CONFIG_PATH = Path(__file__).resolve().parents[1] / "_seed" / "sec_mapping.yaml"

with FIELD_CONFIG_PATH.open(encoding="utf-8") as file:
    MAPPINGS = yaml.safe_load(file)

DURATION_CONCEPTS = {
    "sales",
    "revenue",
    "cogs",
    "gross_profit",
    "operating_income",
    "income",
    "pretax_income",
    "income_tax",
    "int_exp",
    "rnd",
    "sga_expense",
    "depre_amort",
    "cashflow_op",
    "cashflow",
    "cashflow_invest",
    "cashflow_fin",
    "capex",
    "dividend",
    "cashflow_dividends",
    "dividends_common_stock",
    "sto_isu",
    "invest_activity_other",
    "income_before_extra",
    "other_income_nt",
    "rental_expense",
    # Expanded institutional XBRL flow concepts (note: shares_diluted is a
    # weighted average, NOT additive, so it is intentionally excluded).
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


def extract_concept(facts: dict, concept: str) -> Optional[dict]:
    """
    Extract a financial concept from SEC XBRL facts using mapping candidates.

    Searches through ALL candidate tags and merges data from all available fields.
    This handles cases where companies switch from deprecated to new XBRL tags
    (e.g., SalesRevenueNet -> Revenues in 2018).

    Mapping format in sec_mapping.yaml:
        concept: [tag1, tag2, ...]

    :param facts: Complete facts dictionary from SEC EDGAR API response
    :param concept: Concept name as defined in MAPPINGS (e.g., 'sales', 'assets')
    :return: Field data with merged units from all matching tags, or None if no tags found
    :raises KeyError: If concept not defined in MAPPINGS
    :raises ValueError: If tag format is invalid
    """
    if concept not in MAPPINGS:
        raise KeyError(f"Concept '{concept}' not defined in MAPPINGS")

    tags = MAPPINGS[concept]

    if not isinstance(tags, list):
        raise ValueError(f"Invalid mapping format for concept '{concept}': expected list of tags")

    # Collect all matching fields' data
    all_field_data = []
    for tag in tags:
        if ':' in tag:
            prefix, local = tag.split(':', 1)  # Use maxsplit=1 in case local name has ':'
        else:
            raise ValueError(f'Tag must include prefix: {tag}')

        # Check if this tag exists
        if prefix in facts and local in facts[prefix]:
            all_field_data.append(facts[prefix][local])

    if not all_field_data:
        return None

    # If only one field found, return it directly
    if len(all_field_data) == 1:
        return all_field_data[0]

    # Merge data from multiple fields (handles deprecated tag transitions)
    # Structure: {label: "...", description: "...", units: {USD: [...], shares: [...]}}
    merged = {
        'label': all_field_data[0].get('label', ''),
        'description': all_field_data[0].get('description', ''),
        'units': {}
    }

    # Merge units from all matching fields
    for field_data in all_field_data:
        if 'units' not in field_data:
            continue
        for unit_type, unit_data in field_data['units'].items():
            if unit_type not in merged['units']:
                merged['units'][unit_type] = []
            merged['units'][unit_type].extend(unit_data)

    # Preserve different reporting periods in the same filing. Keep the first
    # mapped tag when two tags describe the same period in that filing.
    for unit_type in merged['units']:
        seen = {}
        for dp in merged['units'][unit_type]:
            key = (dp.get('accn'), dp.get('start'), dp.get('end'), dp.get('filed'), dp.get('frame'))
            if key not in seen:
                seen[key] = dp
        merged['units'][unit_type] = list(seen.values())

    return merged


class SECClient:
    """Handles HTTP requests to SEC EDGAR API with retry and timeout"""

    def __init__(self, header: Optional[dict] = None, rate_limiter=None):
        self.header = header or HEADER
        self.rate_limiter = rate_limiter

        # Thread-local sessions so each worker thread reuses its own connection pool safely
        self._local = threading.local()
        self._sessions: List[requests.Session] = []
        self._sessions_lock = threading.Lock()
        self._session_generation = 0

        # Timeouts: (connect_timeout, read_timeout)
        self.timeout = (10, 30)

    def _create_session(self) -> requests.Session:
        """Create a configured requests.Session with retry and connection pooling."""
        session = requests.Session()

        retry_strategy = Retry(
            total=3,
            backoff_factor=2,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
            raise_on_status=False  # Let us handle via raise_for_status()
        )

        adapter = HTTPAdapter(
            max_retries=retry_strategy,
            pool_connections=10,
            pool_maxsize=50,
            pool_block=False
        )

        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session

    @property
    def session(self) -> requests.Session:
        """Return the current thread's pooled requests.Session, creating it lazily."""
        session = getattr(self._local, "session", None)
        generation = getattr(self._local, "generation", None)
        if session is None or generation != self._session_generation:
            session = self._create_session()
            with self._sessions_lock:
                current_gen = self._session_generation
                self._sessions.append(session)
            self._local.session = session
            self._local.generation = current_gen
        return session

    def close(self) -> None:
        """Close all tracked thread-local HTTP sessions."""
        with self._sessions_lock:
            sessions = list(self._sessions)
            self._sessions.clear()
            self._session_generation += 1
        for session in sessions:
            session.close()
        if hasattr(self._local, "session"):
            del self._local.session
        if hasattr(self._local, "generation"):
            del self._local.generation

    def fetch_company_facts(self, cik: str) -> dict:
        """
        Fetch company facts from SEC EDGAR API with retry and timeout.

        :param cik: Company CIK number (will be zero-padded to 10 digits)
        :return: Complete SEC EDGAR API response as dictionary
        :raises requests.RequestException: If HTTP request fails or times out
        :raises ValueError: If JSON response is invalid
        """
        cik_padded = str(cik).zfill(10)
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik_padded}.json"

        try:
            # Apply rate limiting before making API request
            if self.rate_limiter:
                self.rate_limiter.acquire()

            response = self.session.get(
                url=url,
                headers=self.header,
                timeout=self.timeout
            )
            response.raise_for_status()
            res = response.json()
        except requests.Timeout as error:
            raise requests.RequestException(
                f"Timeout fetching data for CIK {cik_padded} (unreachable): {error}"
            )
        except requests.RequestException as error:
            raise requests.RequestException(f"Failed to fetch data for CIK {cik_padded}: {error}")
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON response for CIK {cik_padded}: {error}")

        return res


class FundamentalExtractor:
    """Extracts specific fields from SEC EDGAR response data"""

    def _normalize_duration_raw(self, raw_data: List[dict]) -> List[dict]:
        """Emit quarter values using only reports available on each filing date."""
        by_filing: dict[dt.date, dict[dt.date, dict[dt.date, dict]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        for point in raw_data:
            if not all(point.get(key) for key in ("start", "end", "filed")):
                continue
            start, end, filed = (dt.date.fromisoformat(point[key]) for key in ("start", "end", "filed"))
            if start <= end <= filed:
                by_filing[filed][end].setdefault(start, point)

        cumulative: dict[dt.date, dict[dt.date, dict]] = defaultdict(dict)
        quarters: dict[dt.date, tuple[dt.date, dict]] = {}
        quarter_ends: list[dt.date] = []
        normalized = []
        for _, reporting_periods in sorted(by_filing.items()):
            for end, intervals in sorted(reporting_periods.items()):
                for start, point in intervals.items():
                    cumulative[start][end] = point

                # Prefer a directly reported quarter over one derived from YTD values.
                for start in sorted(intervals, reverse=True):
                    point = intervals[start]
                    days = (end - start).days + 1
                    if 70 <= days <= 112:
                        quarter_start, quarter = start, point
                    elif 150 <= days <= 380:
                        prior = self._previous_ytd(start, end, cumulative[start], quarters, quarter_ends)
                        if prior is None:
                            continue
                        prior_end, prior_value = prior
                        quarter_start = prior_end + dt.timedelta(days=1)
                        quarter = dict(point, start=quarter_start.isoformat(), val=point["val"] - prior_value)
                    else:
                        continue

                    if end not in quarters:
                        insort(quarter_ends, end)
                    quarters[end] = quarter_start, quarter
                    normalized.append(quarter)
                    break

        return normalized

    @staticmethod
    def _previous_ytd(
        start: dt.date,
        end: dt.date,
        cumulative: dict[dt.date, dict],
        quarters: dict[dt.date, tuple[dt.date, dict]],
        quarter_ends: list[dt.date],
    ) -> tuple[dt.date, float] | None:
        """Find a prior YTD fact or reconstruct it from contiguous quarters."""
        candidates = [day for day in cumulative if 70 <= (end - day).days <= 112 and day >= start]
        if candidates:
            prior_end = max(candidates)
            return prior_end, cumulative[prior_end]["val"]

        index = bisect_right(quarter_ends, end - dt.timedelta(days=70)) - 1
        if index < 0 or (end - quarter_ends[index]).days > 112:
            return None
        prior_end = cursor = quarter_ends[index]
        value = 0
        while cursor >= start and cursor in quarters:
            quarter_start, point = quarters[cursor]
            value += point["val"]
            if quarter_start == start:
                return prior_end, value
            cursor = quarter_start - dt.timedelta(days=1)
        return None

    def extract_field(self, facts_response: dict, field: str, fact_type: str, cik: str) -> List[dict]:
        """
        Extract raw field data from SEC EDGAR response.

        :param facts_response: Complete SEC EDGAR API response
        :param field: Accounting data to fetch (e.g., 'Assets', 'Revenues')
        :param fact_type: Choose from "us-gaap" or "dei"
        :param cik: CIK number (for error messages)
        :return: List of raw data dictionaries from SEC EDGAR
        :raises KeyError: If field is not available for this company
        """
        # Check if facts and fact_type exist
        if 'facts' not in facts_response:
            raise KeyError(f"No 'facts' data found for CIK {cik}")

        if fact_type not in facts_response['facts']:
            raise KeyError(f"No '{fact_type}' data found for CIK {cik}")

        fact = facts_response['facts'][fact_type]

        # Check if field exists
        if field not in fact:
            available_fields = list(fact.keys())
            raise KeyError(
                f"Field '{field}' not available for CIK {cik}. "
                f"Available fields: {len(available_fields)} total"
            )

        # Check if units exist for this field
        if 'units' not in fact[field]:
            raise KeyError(f"No 'units' data found for field '{field}' in CIK {cik}")

        # Check for USD first, then shares as fallback
        if 'USD' in fact[field]['units']:
            result = fact[field]['units']['USD']
        elif 'shares' in fact[field]['units']:
            result = fact[field]['units']['shares']
        else:
            available_units = list(fact[field]['units'].keys())
            raise KeyError(
                f"Neither USD nor shares units available for field '{field}' in CIK {cik}. "
                f"Available units: {available_units}"
            )

        return result

    def parse_datapoints(
        self,
        raw_data: List[dict],
        normalize_duration: bool = False,
        require_frame: bool = False,
    ) -> List[FndDataPoint]:
        """
        Transform raw SEC data points into FndDataPoint objects.

        :param raw_data: List of raw data dictionaries from SEC EDGAR
        :param normalize_duration: When True, normalize to per-quarter duration values
        :param require_frame: When True, only keep datapoints with a frame
        :return: List of FndDataPoint objects
        """
        if normalize_duration:
            raw_data = self._normalize_duration_raw(raw_data)
        if require_frame:
            raw_data = [dp for dp in raw_data if dp.get("frame")]

        dps = []
        for dp in raw_data:
            # Reveal date
            filed_date = dt.datetime.strptime(dp['filed'], '%Y-%m-%d').date()

            # Fiscal calendar date, avoid look-ahead bias
            end_date = dt.datetime.strptime(dp['end'], '%Y-%m-%d').date()
            start_date = (
                dt.datetime.strptime(dp['start'], '%Y-%m-%d').date()
                if dp.get('start')
                else None
            )

            # Form to track amendment
            form = dp['form']

            dp_obj = FndDataPoint(
                timestamp=filed_date,
                value=dp['val'],
                start_date=start_date,
                end_date=end_date,
                frame=dp.get('frame'),
                is_instant=start_date is None or (dp.get('frame') or '').endswith('I'),
                form=form,
                accn=dp.get('accn')
            )
            dps.append(dp_obj)

        return dps


class EDGARDataSource(DataSource):
    """EDGAR data source (2009+)"""

    def __init__(self, cik: str, response: Optional[dict] = None, extractor: Optional[FundamentalExtractor] = None):
        """
        Initialize EDGAR data source.

        :param cik: Company CIK number
        :param response: Pre-fetched SEC EDGAR response (optional, for efficiency)
        :param extractor: Pre-initialized FundamentalExtractor (optional, for reuse)
        """
        self.cik = cik
        self.extractor = extractor or FundamentalExtractor()

        # Use provided response or fetch new one
        if response:
            self.response = response
        else:
            client = SECClient()
            self.response = client.fetch_company_facts(cik)

    def supports_concept(self, concept: str) -> bool:
        """Check if concept exists in sec_mapping.yaml"""
        return concept in MAPPINGS

    def extract_concept(self, concept: str) -> Optional[List[FndDataPoint]]:
        """Extract using XBRL tag mapping"""
        # Use the global extract_concept function to get field data
        field_data = extract_concept(self.response['facts'], concept)

        if field_data is None:
            return None

        # Unit selection logic (USD > shares > USD/shares > first available)
        units = field_data['units']
        if 'USD' in units:
            raw_data = units['USD']
        elif 'shares' in units:
            raw_data = units['shares']
        elif 'USD/shares' in units:
            raw_data = units['USD/shares']
        else:
            raw_data = units[list(units.keys())[0]]

        normalize_duration = concept in DURATION_CONCEPTS

        # CompanyFacts frames can be assigned only to a later comparative filing.
        # Original filings and amendments remain usable without a frame.
        return self.extractor.parse_datapoints(raw_data, normalize_duration=normalize_duration)

    def get_coverage_period(self) -> tuple[str, str]:
        return ("2009-01-01", "2099-12-31")  # EDGAR coverage
    

class Fundamental:
    """
    Unified fundamental data collector with multi-source support.

    Primary data source: SEC EDGAR (2009+)
    Future: CRSP/Compustat for historical data (pre-2009)

    Supports both:
    - Concept-based extraction: get_concept_data('revenue')
    - Legacy field-based extraction: get_dps('Revenues', 'us-gaap')
    """

    def __init__(
        self,
        cik: str,
        symbol: Optional[str] = None,
        rate_limiter=None,
        client: Optional[SECClient] = None
    ) -> None:
        self.cik = cik
        self.symbol = symbol
        self.log_dir = Path("data/logs/fundamental")
        self.calendar_path = Path("data/calendar/master.parquet")
        self.output_dir = Path("data/fundamental")
        self.fields_df = None

        # Reuse shared SECClient when provided, otherwise create a fallback client
        self.client = client if client is not None else SECClient(rate_limiter=rate_limiter)
        self.extractor = FundamentalExtractor()

        # Mkdir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Fetch company facts from EDGAR
        self.req_response = self.client.fetch_company_facts(self.cik)

        # Initialize data sources
        self._sources: List[DataSource] = []

        # Add EDGAR data source (uses already-fetched response for efficiency)
        self._sources.append(
            EDGARDataSource(cik=self.cik, response=self.req_response, extractor=self.extractor)
        )

    def get_concept_data(
        self,
        concept: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> Optional[List[FndDataPoint]]:
        """
        Extract data for a concept using the multi-source mapping system.

        Tries data sources in priority order:
        1. EDGAR (2009+)
        2. CRSP (historical, pre-2009) - when implemented

        :param concept: Concept name from fundamental.xlsx (e.g., 'revenue', 'total assets')
        :param start_date: Optional start date filter "YYYY-MM-DD" (filters on filing date)
        :param end_date: Optional end date filter "YYYY-MM-DD" (filters on filing date)
        :return: List of FndDataPoint objects, or None if not available
        """
        # Try each data source in priority order
        for source in self._sources:
            # Check if source supports this concept
            if not source.supports_concept(concept):
                continue

            # Check date range compatibility (for future multi-source routing)
            if start_date and end_date:
                src_start, src_end = source.get_coverage_period()
                # Simple overlap check: skip source if no overlap
                if start_date > src_end or end_date < src_start:
                    continue

            # Try to extract data
            data = source.extract_concept(concept)
            if data:
                if start_date or end_date:
                    start_dt = (
                        dt.datetime.strptime(start_date, "%Y-%m-%d").date()
                        if start_date
                        else None
                    )
                    end_dt = (
                        dt.datetime.strptime(end_date, "%Y-%m-%d").date()
                        if end_date
                        else None
                    )
                    data = [
                        dp for dp in data
                        if (start_dt is None or dp.timestamp >= start_dt)
                        and (end_dt is None or dp.timestamp <= end_dt)
                    ]
                return data

        # No source could provide this concept
        return None

