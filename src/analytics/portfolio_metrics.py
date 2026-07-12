"""Canonical, validated portfolio performance metrics.

This module deliberately has no Streamlit dependency. Dashboard code supplies runtime
configuration such as trading days per year at the application boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PortfolioMetrics:
    """Annualized arithmetic-return portfolio performance statistics."""

    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    mean_daily_return: float
    std_daily_return: float


def _validated_daily_returns(daily_returns: pd.Series) -> pd.Series:
    if not isinstance(daily_returns, pd.Series):
        raise TypeError("daily_returns must be a pandas Series.")
    cleaned = daily_returns.dropna().astype(float)
    if len(cleaned) < 2:
        raise ValueError("At least two valid daily returns are required.")
    if not np.isfinite(cleaned.to_numpy()).all():
        raise ValueError("Daily returns must contain only finite values.")
    return cleaned


def calculate_return_metrics(
    daily_returns: pd.Series,
    annual_risk_free_rate: float,
    trading_days_per_year: int,
) -> PortfolioMetrics:
    """Calculate annualized return, volatility, and Sharpe on one consistent basis.

    The displayed annualized return is the arithmetic daily mean multiplied by the
    configured trading-day count. Sharpe therefore uses that same annualized return
    and annualized sample volatility: ``(return - risk_free_rate) / volatility``.
    """
    if trading_days_per_year <= 0:
        raise ValueError("trading_days_per_year must be positive.")
    if not np.isfinite(annual_risk_free_rate):
        raise ValueError("annual_risk_free_rate must be finite.")

    cleaned = _validated_daily_returns(daily_returns)
    mean_daily = float(cleaned.mean())
    std_daily = float(cleaned.std(ddof=1))
    annualized_return = mean_daily * trading_days_per_year
    annualized_volatility = std_daily * np.sqrt(trading_days_per_year)
    sharpe = (
        (annualized_return - annual_risk_free_rate) / annualized_volatility
        if annualized_volatility > 0
        else float("nan")
    )
    return PortfolioMetrics(
        annualized_return=annualized_return,
        annualized_volatility=annualized_volatility,
        sharpe_ratio=float(sharpe),
        mean_daily_return=mean_daily,
        std_daily_return=std_daily,
    )


def portfolio_daily_returns(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Validate and combine asset returns into a single daily portfolio return series."""
    if not isinstance(returns, pd.DataFrame) or returns.empty:
        raise ValueError("returns must be a non-empty pandas DataFrame.")
    if not isinstance(weights, pd.Series) or weights.empty:
        raise ValueError("weights must be a non-empty pandas Series.")
    if weights.index.has_duplicates:
        raise ValueError("weights must not contain duplicate asset symbols.")

    missing = weights.index.difference(returns.columns)
    if not missing.empty:
        raise ValueError(f"weights reference unknown assets: {missing.tolist()}")
    aligned_weights = weights.astype(float)
    if not np.isfinite(aligned_weights.to_numpy()).all():
        raise ValueError("weights must contain only finite values.")
    if not np.isclose(aligned_weights.sum(), 1.0, atol=1e-8):
        raise ValueError("weights must sum to one.")

    return returns.loc[:, aligned_weights.index] @ aligned_weights


def calculate_portfolio_metrics(
    returns: pd.DataFrame,
    weights: pd.Series,
    annual_risk_free_rate: float,
    trading_days_per_year: int,
) -> PortfolioMetrics:
    """Calculate nominal metrics from asset returns and portfolio weights."""
    return calculate_return_metrics(
        portfolio_daily_returns(returns, weights),
        annual_risk_free_rate,
        trading_days_per_year,
    )


def calculate_real_return_metrics(
    nominal_daily_returns: pd.Series,
    annual_risk_free_rate: float,
    annual_inflation_rate: float,
    trading_days_per_year: int,
) -> PortfolioMetrics:
    """Calculate purchasing-power metrics using compounding-consistent real returns."""
    if annual_inflation_rate <= -1:
        raise ValueError("annual_inflation_rate must be greater than -100%.")
    daily_inflation = (1 + annual_inflation_rate) ** (1 / trading_days_per_year) - 1
    real_daily_returns = (1 + nominal_daily_returns) / (1 + daily_inflation) - 1
    real_risk_free_rate = (1 + annual_risk_free_rate) / (1 + annual_inflation_rate) - 1
    return calculate_return_metrics(
        real_daily_returns,
        real_risk_free_rate,
        trading_days_per_year,
    )


def calculate_real_portfolio_metrics(
    returns: pd.DataFrame,
    weights: pd.Series,
    annual_risk_free_rate: float,
    annual_inflation_rate: float,
    trading_days_per_year: int,
) -> PortfolioMetrics:
    """Calculate real metrics after forming the weighted nominal portfolio return."""
    return calculate_real_return_metrics(
        portfolio_daily_returns(returns, weights),
        annual_risk_free_rate,
        annual_inflation_rate,
        trading_days_per_year,
    )
