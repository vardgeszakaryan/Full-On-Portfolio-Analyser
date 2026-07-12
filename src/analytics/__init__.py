"""Analytics package: portfolio statistics and Monte Carlo simulation.

Canonical portfolio-level metrics are in :mod:`analytics.portfolio_metrics`.
Per-asset statistics are in :mod:`analytics.standard_statistics`.
"""

from analytics.monte_carlo import MonteCarloSimulation
from analytics.portfolio_metrics import (
    PortfolioMetrics,
    calculate_portfolio_metrics,
    calculate_real_portfolio_metrics,
    calculate_real_return_metrics,
    calculate_return_metrics,
    portfolio_daily_returns,
)
from analytics.standard_statistics import (
    annual_mean_return,
    annual_portfolio_volatility,
    annual_volatility,
    expected_annual_return,
    expected_return,
    mean_stock_return,
    portfolio_covariance,
    portfolio_volatility,
    summary_table,
)

__all__ = [
    "MonteCarloSimulation",
    "PortfolioMetrics",
    "annual_mean_return",
    "annual_portfolio_volatility",
    "annual_volatility",
    "calculate_portfolio_metrics",
    "calculate_real_portfolio_metrics",
    "calculate_real_return_metrics",
    "calculate_return_metrics",
    "expected_annual_return",
    "expected_return",
    "mean_stock_return",
    "portfolio_covariance",
    "portfolio_daily_returns",
    "portfolio_volatility",
    "summary_table",
]
