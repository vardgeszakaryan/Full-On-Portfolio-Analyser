"""Entry point.

Run the Streamlit dashboard:
    uv run streamlit run src/dashboard/app.py

Run a one-off CLI analysis:
    uv run python main.py
"""

from __future__ import annotations

import sys
from datetime import date, timedelta

# Allow running both as a module (uv run python main.py) and as a script.
sys.path.insert(0, "src")

from analytics.standard_statistics import portfolio_covariance, summary_table

from dashboard.config import CONFIG
from dashboard.data_loader import (
    build_returns,
    compute_weights,
    load_prices,
    perf_metrics,
    portfolio_curve,
)

DEFAULT_TICKERS = [
    "NVDA",
    "AAPL",
    "MSFT",
    "AMZN",
    "GOOGL",
    "META",
    "TSLA",
    "AVGO",
    "JPM",
    "V",
    "JNJ",
    "XOM",
    "WMT",
    "AMD",
    "MU",
]


def main() -> None:
    tickers = list(CONFIG.section("quick_add")["Mega-cap tech"])
    end = date.today()
    start = end - timedelta(days=365 * CONFIG.data["default_history_years"])

    print(f"Fetching {len(tickers)} tickers from {start} to {end}…")
    prices = load_prices(tickers, start.isoformat(), end.isoformat())
    returns = build_returns(prices)

    iv = compute_weights(returns, "Inverse Volatility")
    eq = compute_weights(returns, "Equal Weight")

    print("\n=== Inverse-volatility weights ===")
    print((iv * 100).round(2).to_string())

    print("\n=== Equal weights ===")
    print((eq * 100).round(2).to_string())

    print("\n=== Per-asset summary (inverse-vol weights) ===")
    table = summary_table(returns, iv, risk_free_rate=CONFIG.allocation["default_risk_free_rate"])
    print(table.round(4).to_string())

    cov = portfolio_covariance(returns)
    print("\n=== Portfolio metrics ===")
    for label, w in [("Inverse-vol", iv), ("Equal", eq)]:
        m = perf_metrics(returns, w, risk_free_rate=CONFIG.allocation["default_risk_free_rate"])
        print(
            f"{label:>14s}  ret={m['annualized_return']:>7.2%}  "
            f"vol={m['annualized_volatility']:>7.2%}  "
            f"sharpe={m['sharpe_ratio']:>5.2f}"
        )
        print(f"{'':>14s}  curve_end={portfolio_curve(returns, w).iloc[-1]:.3f}")

    print("\nDone.")


if __name__ == "__main__":
    main()


