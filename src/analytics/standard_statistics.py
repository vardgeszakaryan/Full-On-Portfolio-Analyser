"""Per-asset portfolio statistics.

This module provides per-asset (not portfolio-level) statistics.
For portfolio-level metrics (return, volatility, Sharpe), use
:mod:`analytics.portfolio_metrics` instead.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from analytics.portfolio_metrics import PortfolioMetrics

Number = int | float | np.number


# ---------------------------------------------------------------------------
# Per-asset statistics
# ---------------------------------------------------------------------------
def mean_stock_return(returns: pd.DataFrame) -> np.ndarray:
    """Mean of periodic returns per asset."""
    return returns.mean().to_numpy(dtype=float)


def annual_mean_return(returns: pd.DataFrame, trading_days: int = 252) -> np.ndarray:
    """Annualized mean return per asset."""
    return mean_stock_return(returns) * trading_days


def annual_volatility(returns: pd.DataFrame, trading_days: int = 252) -> np.ndarray:
    """Annualized volatility per asset (sample std * sqrt(trading_days))."""
    return returns.std().to_numpy(dtype=float) * np.sqrt(trading_days)


# ---------------------------------------------------------------------------
# Portfolio-level statistics (delegated to canonical implementation)
# ---------------------------------------------------------------------------
def portfolio_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """Sample covariance matrix of periodic returns."""
    return returns.cov()


def expected_return(weights: Iterable[Number], mean_stock_returns: np.ndarray) -> float:
    """Portfolio expected periodic return: w @ mu."""
    w = np.asarray(weights, dtype=float)
    mu = np.asarray(mean_stock_returns, dtype=float)
    return float(w @ mu)


def portfolio_volatility(weights: Iterable[Number], covariance: pd.DataFrame) -> float:
    """Portfolio periodic volatility: sqrt(w' Sigma w)."""
    w = np.asarray(weights, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    return float(np.sqrt(w @ cov @ w))


def expected_annual_return(
    weights: Iterable[Number],
    mean_stock_returns: np.ndarray,
    trading_days: int = 252,
) -> float:
    """Annualized portfolio expected return."""
    return expected_return(weights, mean_stock_returns) * trading_days


def annual_portfolio_volatility(
    weights: Iterable[Number],
    covariance: pd.DataFrame,
    trading_days: int = 252,
) -> float:
    """Annualized portfolio volatility."""
    return portfolio_volatility(weights, covariance) * np.sqrt(trading_days)


def summary_table(
    returns: pd.DataFrame,
    weights: Iterable[Number],
    risk_free_rate: float = 0.0,
    trading_days: int = 252,
) -> pd.DataFrame:
    """Return a tidy per-asset stats table augmented with weights and contribution.

    Note: The "Sharpe Ratio" column here is PER-ASSET, not portfolio-level.
    For portfolio-level Sharpe, use :func:`analytics.portfolio_metrics.calculate_portfolio_metrics`.
    """
    w = pd.Series(np.asarray(weights, dtype=float), index=returns.columns)
    ann_ret = pd.Series(
        annual_mean_return(returns, trading_days), index=returns.columns
    )
    ann_vol = pd.Series(annual_volatility(returns, trading_days), index=returns.columns)
    sharpe = (ann_ret - risk_free_rate) / ann_vol.replace(0, np.nan)

    df = pd.DataFrame(
        {
            "Weight": w,
            "Annualized Return": ann_ret,
            "Annualized Volatility": ann_vol,
            "Sharpe Ratio": sharpe,
        }
    )
    df["Return Contribution"] = df["Weight"] * df["Annualized Return"]
    return df
