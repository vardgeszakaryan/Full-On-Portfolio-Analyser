# AI-Infrostructure — Portfolio Dashboard

A Streamlit dashboard for building equity portfolios with **inverse-volatility** and **equal-weight** allocations, plus full risk/return statistics and a Monte Carlo projection.

## Features

- 📥 Pulls adjusted close prices from Yahoo Finance for any ticker list
- ⚖️ Two allocation methods:
  - **Inverse Volatility** (risk-parity proxy)
  - **Equal Weight** (1/N benchmark)
- 📈 Per-asset statistics: annualized return, volatility, Sharpe ratio, return contribution
- 📊 Portfolio-level metrics with side-by-side comparison
- 🌡️ Correlation heatmap, return distribution, drawdown chart
- 🎲 Monte Carlo simulation with confidence bands and final-value distribution

## Quick start

```bash
# Install dependencies (uses uv; falls back to pip if you prefer)
uv sync
uv run streamlit run src/dashboard/app.py
```

Or use the convenience script entry point defined in `pyproject.toml`:

```bash
uv run portfolio-dashboard
```

## CLI sanity check

You can also run a one-off analysis straight from the terminal:

```bash
uv run python main.py
```

## Project layout

```
src/
├── ingestor/        # yfinance data download
├── manipulator/     # returns & weight calculations
├── statistics/      # portfolio stats + Monte Carlo
├── dashboard/       # Streamlit UI + plots
└── utils/           # (reserved for future helpers)
```

## Notes

- Returns are computed from **adjusted close** prices, which accounts for splits and dividends.
- Past performance is not indicative of future results.
- The Monte Carlo simulation uses a multivariate-normal return model and `np.random.default_rng` for reproducibility.
## Configuration

All operational defaults live in [`config/app.toml`](config/app.toml): application metadata, data-provider options, benchmark, cache TTL, date presets, allocation-rate bounds, Monte Carlo limits, chart behavior, and quick-add universes. Update that file to change the dashboard’s behavior without changing Python code. The included `.streamlit/config.toml` owns the visual theme.

The application supports the declared Python 3.10+ range; its lightweight configuration reader intentionally avoids an additional TOML parsing dependency.
