# AlphaLab

[![Tests](https://github.com/dafu-zhu/alpha-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/dafu-zhu/alpha-lab/actions/workflows/tests.yml)
[![Coverage](https://codecov.io/gh/dafu-zhu/alpha-lab/branch/main/graph/badge.svg)](https://codecov.io/gh/dafu-zhu/alpha-lab)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

A local-first alpha research platform that brings [WorldQuant BRAIN](https://platform.worldquantbrain.com/)-style development to your own machine — same expression syntax, same operators, no latency, no transfer costs, no platform limits.

The long-term goal is a **full local proxy of WorldQuant BRAIN** — data, operators, simulation, and backtesting — to support rapid alpha research and development.

Get started with `uv sync`:

```python
from alphalab.api.client import AlphaLabClient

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
- **68 data fields** including price and volume, fundamentals, derived ratios, and GICS classifications, stored as wide tables (date × security ID). See the [field reference](docs/fields.qmd).
- **Zero latency** — data lives on disk, not across a wire. Expression evaluation runs in-process on Arrow columnar memory.
- **Local simulations** — Run the simulator against your local copy of lake data without per-simulation API calls.
- **Historical security master** — Tracks 20,000+ securities back to 1986, including delisted stocks, symbol changes, and mergers.

Data is sourced from [Alpaca](https://alpaca.markets/) (daily OHLCV, 2017+), [SEC EDGAR](https://www.sec.gov/edgar) (fundamentals, 2009+), and a bundled security master derived from CRSP, SEC, Nasdaq, and yfinance (1986+). The [storage reference](docs/reference/storage.qmd) describes the local Parquet and Arrow layout.

The market-data simulator uses a private lake mirror with CRSP prices, TAQ VWAP, and TOPN universes. The [backtest reference](docs/reference/backtest.qmd) describes how to run it.

## Quick Start

### Prerequisites

- Python 3.12+, [uv](https://docs.astral.sh/uv/)
- Free [Alpaca](https://app.alpaca.markets/signup) account (prices + calendar)
- Email address (for [SEC EDGAR](https://www.sec.gov/os/webmaster-faq#code-support) User-Agent)

### Install

```bash
git clone https://github.com/dafu-zhu/alpha-lab.git
cd alpha-lab
uv sync
cp .env.example .env   # then fill in credentials
```

Please find more about the environment variables in [`.env.example`](.env.example).

### Build & Download

```bash
uv run alab --master                         # Build security master + calendar
uv run alab --all --start 2017 --end 2025    # Download everything (~45 min first run)
```

For individual downloads and feature builds, see the [CLI reference](docs/cli.qmd).

### Research

```python
from alphalab import dsl
from alphalab.api import AlphaLabClient

client = AlphaLabClient(data_path="/path/to/your/data")

# Look up any symbol (resolves across ticker changes)
client.lookup("AAPL")

# Load pre-built feature tables
client.get("close", symbols=["AAPL", "MSFT"], start="2024-01-01")

# Alpha expressions — same syntax as WorldQuant BRAIN
client.query("rank(-ts_delta(close, 5))")

# Standalone DSL for custom data
result = dsl.compute("rank(x - y)", x=my_close_df, y=my_vwap_df)
```

To translate a local expression before pasting it into BRAIN, run `uv run alab --translate 'rank(revenue / assets)'`.

Run `uv run alab serve` to edit expressions, inspect intermediate values, chart backtest results, and save versions locally. See the [dashboard guide](docs/reference/dashboard.qmd) for the required lake data.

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

- [x] **Data engine** — 68 fields from Alpaca, SEC EDGAR and the security master
- [x] **Alpha engine** — 79 operators, FASTEXPR parsing, and field auto-loading
- [ ] **Backtest engine** — Local simulator and dashboard implemented. [PR #53 acceptance](https://github.com/dafu-zhu/alpha-lab/issues/54) tracks calibration and market-data verification.
- [x] **WQ field translation** — Translate mapped fields and supply account-specific identifiers when needed
- [ ] **More operators** — Jump decay and the two turnover-targeted operators need reference results for their calibration.
- [ ] **More data fields** — The local model51 builder produces SPY-relative risk features. The [M3 plan](docs/superpowers/plans/2026-12-04-alphalab-m3.md) tracks BRAIN validation, point-in-time fundamentals and analyst estimates. Short interest, ETF holdings and option-derived fields require source validation.

## Development

```bash
uv run pytest                    # All tests
uv run pytest -m unit            # Unit tests only (~14s)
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
