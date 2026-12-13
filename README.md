# AlphaLab

[![Tests](https://github.com/SwufeFox/alpha-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/SwufeFox/alpha-lab/actions/workflows/tests.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

[AlphaLab](https://github.com/SwufeFox/alpha-lab/) is a local-first platform for US equity alpha research. Evaluate WorldQuant BRAIN-style expressions in Python and run backtests against a local market-data mirror.

After building the public-data features, evaluate an expression with the Python API.

```python
from alphalab.api import AlphaLabClient

client = AlphaLabClient(data_path="/path/to/your/data")

alpha = client.query("""
regime = ts_rank(ts_sum(volume, 5)/ts_sum(volume, 60), 60) > 0.5;
fundamental = group_rank(ts_delta(income/sharesout, 21), subindustry);
timing = group_rank(-ts_delta(vwap, 5), subindustry);
trade_when(regime, 2*fundamental + timing, -1)
""")
```

See the [API reference](docs/api/index.qmd) and the [expression guide](docs/guide.qmd) for supported workflows.

## Architecture

![AlphaLab API Architecture](assets/image/dsl-architecture.svg)

## Features

- **79 operators** across time-series, cross-sectional, group, vector, arithmetic, logical, and transformational categories. See the [operator reference](docs/operators.qmd).
- **68 public-data fields in the Python API** including prices, volume, fundamentals, derived ratios, and GICS classifications. The feature tables are indexed by date and security ID. [Field reference](docs/fields.qmd)
- **M3 lake datasets** include point-in-time Compustat `fundamental6`, historical IBES `analyst4`, and SPY-relative `model51`. The field map records each field's recipe and probe status, including `brain_only` and `history_only`. [Field map](configs/field_map.yaml)
- **Local simulations** run individual expressions and the Alpha101 library using CRSP prices, TAQ VWAP, and TOPN universes. [Backtest reference](docs/reference/backtest.qmd)
- **Historical security master** — Tracks 20,000+ securities back to 1986, including delisted stocks, symbol changes, and mergers.

Data is sourced from [Alpaca](https://alpaca.markets/) (daily OHLCV, 2017+), [SEC EDGAR](https://www.sec.gov/edgar) (fundamentals, 2009+), and a bundled security master derived from CRSP, SEC, Nasdaq, and yfinance (1986+). The [storage reference](docs/reference/storage.qmd) describes the local Parquet and Arrow layout.

## Quick Start

### Prerequisites

- Python 3.12+, [uv](https://docs.astral.sh/uv/)

### Install

```bash
git clone https://github.com/SwufeFox/alpha-lab.git
cd alpha-lab
uv sync
cp .env.example .env
```

Set `LOCAL_STORAGE_PATH` in `.env` to the directory where AlphaLab should store data. [Environment variables](.env.example)

### Build public-data features

Set `ALPACA_API_KEY` and `ALPACA_API_SECRET` for prices and the trading calendar, and set `SEC_USER_AGENT` to an email address for SEC EDGAR. [Alpaca signup](https://app.alpaca.markets/signup) · [SEC EDGAR access](https://www.sec.gov/os/webmaster-faq#code-support)

```bash
uv run alab --all --start 2017 --end 2025    # Build the master, download public data, and build feature tables
```

For individual downloads and feature builds, see the [CLI reference](docs/cli.qmd).

### Research

```python
from alphalab import dsl
from alphalab.api import AlphaLabClient

client = AlphaLabClient(data_path="/path/to/your/data")

# Resolve a symbol across ticker changes
client.lookup("AAPL")

# Load pre-built feature tables
client.get("close", symbols=["AAPL", "MSFT"], start="2024-01-01")

# Evaluate a BRAIN-style expression
client.query("rank(-ts_delta(close, 5))")

# Standalone DSL with your own wide Polars DataFrames
result = dsl.compute("rank(x - y)", x=my_close_df, y=my_vwap_df)
```

To translate a local expression before pasting it into BRAIN, run `uv run alab --translate 'rank(revenue / assets)'`.

### Run lake simulations

Set `LOCAL_STORAGE_PATH` to the directory containing `lake/alphalab`. The mirror needs the master calendar, TOPN membership, and `pv1` features for the simulation window, including close, returns, and VWAP.

If the mirrored universe was built with a different rule, use `uv run alab build universe --local-only` to rebuild it from the mirrored `equity_daily` panel and master calendar. The simulator and rebuild both use `configs/sim_conventions.yaml`.

```bash
uv run alab sim alpha101 --smoke    # Three expressions over 2019, reported locally
uv run alab serve
```

Open `http://127.0.0.1:8888` to run expressions, inspect intermediate values, and save versions. [Dashboard guide](docs/reference/dashboard.qmd)

To build the M3 datasets, set `ALPHALAB_S3_PROFILE` to an AWS credential profile with read access to the private source data and write access to the lake's `alphalab/` prefix. The CLI reference lists `build fundamentals`, `build estimates`, `build features`, and the field probe commands. [CLI reference](docs/cli.qmd)

## Documentation

- [API Reference](docs/api/index.qmd)
- [Operators](docs/operators.qmd)
- [Operator Optimization Methodology](docs/reference/operator-optimization.qmd)
- [Data Fields](docs/fields.qmd)
- [Expression Guide](docs/guide.qmd)
- [CLI Reference](docs/cli.qmd)
- [Storage Layout](docs/reference/storage.qmd)
- [Backtest and Alpha101](docs/reference/backtest.qmd)
- [Local Dashboard](docs/reference/dashboard.qmd)
- [Testing](tests/README.md) — Test structure, markers, and fixtures

## Roadmap

This project is under active development toward a full local WorldQuant BRAIN experience.

- [x] **Public-data pipeline** — Build feature tables from Alpaca, SEC EDGAR, and the bundled security master.
- [x] **Alpha engine** — Evaluate FASTEXPR-style expressions with field auto-loading.
- [x] **Local backtests and dashboard** — Run individual expressions or Alpha101 on a lake mirror.
- [x] **WQ field translation** — Translate mapped fields and supply account-specific identifiers when needed.
- [x] **M3 field builders and probes** — Build lake features and score their BRAIN probe results.
- [ ] **Simulator acceptance** — Verify the configured conventions against private BRAIN exports and market data. [Acceptance checks](docs/reference/backtest.qmd)
- [ ] **More operators** — Jump decay and the two turnover-targeted operators need reference results for calibration.
- [ ] **More data fields** — Short interest, ETF holdings, and option-derived fields require source validation.

## Public website

The [Pages frontend](pages/) builds the landing page and searchable reference from the public chapters in [the documentation sidebar](docs/_quarto.yml). The examples use synthetic inputs. The build never runs the Python examples or needs market data, API keys, or a `.env` file. The [research dashboard](docs/reference/dashboard.qmd) runs separately on your machine.

With Node.js 20 or later, run these commands from the repository root.

```bash
cd pages
npm ci
npm run build
npm run preview
```

Open [the local preview](http://127.0.0.1:4173). To deploy on [Cloudflare Pages](https://developers.cloudflare.com/pages/framework-guides/deploy-anything/), connect [SwufeFox/alpha-lab](https://github.com/SwufeFox/alpha-lab/) with the following settings.

| Setting | Value |
| --- | --- |
| Production branch | `main` |
| Framework preset | None |
| Root directory | `pages` |
| Build command | `npm run build` |
| Build output directory | `dist` |

For a direct upload, publish only the contents of `pages/dist/`. Keep the repository root, local data and private reports out of the deployment.

### AlphaLab badge

[![AlphaLab](pages/public/badge.svg)](https://github.com/SwufeFox/alpha-lab/)

Add this link to your README. The badge adapts to light and dark themes.

```markdown
[![AlphaLab](https://raw.githubusercontent.com/SwufeFox/alpha-lab/main/pages/public/badge.svg)](https://github.com/SwufeFox/alpha-lab/)
```

For a smaller badge, set the width in HTML.

```html
<a href="https://github.com/SwufeFox/alpha-lab/">
  <img src="https://raw.githubusercontent.com/SwufeFox/alpha-lab/main/pages/public/badge.svg" width="136" alt="AlphaLab">
</a>
```

## Development

GitHub Actions runs the unit tests on pushes and pull requests. [CI workflow](.github/workflows/tests.yml)

```bash
uv run pytest                    # All tests
uv run pytest tests/unit         # Unit tests only
uv run pytest --cov=src/alphalab  # With coverage
```

<details>
<summary>Rebuilding the security master from WRDS</summary>

The bundled `security_master.parquet` is pre-built from CRSP via WRDS. To rebuild from scratch (requires [WRDS](https://wrds-www.wharton.upenn.edu/) account):

```bash
export WRDS_USERNAME=your_username
export WRDS_PASSWORD=your_password
uv add wrds
uv run python scripts/build_security_master.py
uv remove wrds
```

</details>

## Acknowledgments

[SEC EDGAR](https://www.sec.gov/edgar) · [Alpaca](https://alpaca.markets/) · [Nasdaq](https://www.nasdaqtrader.com/) · [WRDS/CRSP](https://wrds-www.wharton.upenn.edu/) · [WorldQuant BRAIN](https://platform.worldquantbrain.com/) (inspiration)
