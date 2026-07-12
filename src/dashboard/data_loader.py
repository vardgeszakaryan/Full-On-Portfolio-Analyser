"""Shared helpers used by the Streamlit dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.portfolio_metrics import (
    calculate_portfolio_metrics,
    calculate_real_portfolio_metrics,
)
from ingestor.data_ingestor import DataImporter
from dashboard.config import CONFIG
from manipulator.data_manipulator import (
    cumulative_returns,
    equal_weights,
    inverse_volatility_weights,
    portfolio_returns,
    prices_to_returns,
)

TRADING_DAYS = CONFIG.data["trading_days_per_year"]
WALK_FORWARD_LOOKBACK = CONFIG.data["walk_forward_lookback_days"]


def _extract_close_prices(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Pull out a (date x ticker) close-price DataFrame from yfinance output.

    `yf.download` returns either a flat frame (single ticker) or a MultiIndex
    frame (multiple tickers). We normalize to a tidy wide DataFrame.
    """
    if isinstance(raw.columns, pd.MultiIndex):
        # Newer yfinance: columns are (field, ticker). Try that first.
        try:
            close = raw.xs("Close", axis=1, level=0)
        except (KeyError, ValueError):
            # Older layout: (ticker, field)
            close = raw.xs("Close", axis=1, level=-1)
    else:
        # Single ticker
        close = raw[["Close"]].copy()
        close.columns = tickers

    # Drop columns that came back fully empty (delisted / no data in range)
    close = close.dropna(axis=1, how="all")
    return close


def _adjust_start_date(start_date: str, lookback_days: int) -> str:
    """Shift start date back by `lookback_days` trading days (approx business days)."""
    start = pd.Timestamp(start_date)
    # Use business day offset
    adjusted = start - pd.tseries.offsets.BDay(lookback_days)
    return adjusted.strftime("%Y-%m-%d")


def load_prices(
    tickers: list[str], start_date: str, end_date: str | None
) -> pd.DataFrame:
    """Download and return close prices for the given tickers/period."""
    ingestor = DataImporter(
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
    )
    raw = ingestor.import_data()
    prices = _extract_close_prices(raw, tickers)

    # Sanity check
    missing = [t for t in tickers if t not in prices.columns]
    if missing:
        # Don't hard-fail; just drop them and warn the caller
        prices.attrs["missing"] = missing
    if prices.shape[1] == 0:
        raise RuntimeError(
            "No usable price data was returned for the selected tickers."
        )
    return prices



def load_lookback_prices(
    tickers: list[str], start_date: str, lookback_days: int = WALK_FORWARD_LOOKBACK
) -> pd.DataFrame:
    """Load prices strictly before an analysis window for out-of-sample weighting."""
    return load_prices(tickers, _adjust_start_date(start_date, lookback_days), start_date)

def load_prices_extended(
    tickers: list[str],
    start_date: str,
    end_date: str | None,
    lookback_days: int = WALK_FORWARD_LOOKBACK,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download prices with extended lookback period.

    Returns:
        (full_prices, extended_prices) where:
        - full_prices: prices from user's start_date to end_date
        - extended_prices: prices from (start_date - lookback_days) to end_date
    """
    # Download extended range
    extended_start = _adjust_start_date(start_date, lookback_days)
    extended = load_prices(tickers, extended_start, end_date)

    # Split into lookback and full periods
    start_ts = pd.Timestamp(start_date)
    lookback_prices = extended.loc[:start_ts].iloc[:-1]  # exclude start_date itself
    full_prices = extended.loc[start_ts:]

    return full_prices, lookback_prices


def load_benchmark(
    benchmark_ticker: str, start_date: str, end_date: str | None
) -> pd.Series:
    """Download benchmark (e.g., SPY) close prices for the given period."""
    prices = load_prices([benchmark_ticker], start_date, end_date)
    if benchmark_ticker in prices.columns:
        return prices[benchmark_ticker]
    return pd.Series(dtype=float)


def build_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill small gaps (e.g. half-trading days), drop fully empty rows, then pct_change."""
    prices = prices.ffill().dropna(how="any")
    return prices_to_returns(prices)


def compute_walk_forward_weights(
    returns: pd.DataFrame,
    method: str,
    lookback_days: int = WALK_FORWARD_LOOKBACK,
) -> tuple[pd.Series, dict]:
    """Compute portfolio weights using walk-forward methodology.

    Uses the first `lookback_days` of returns to estimate weights,
    then returns those weights to be applied to the full period.

    Returns:
        (weights, info_dict) where info_dict contains:
        - "lookback_start": first date of lookback window
        - "lookback_end": last date of lookback window
        - "n_lookback_days": actual number of days used
        - "method": weighting method used
    """
    if len(returns) < lookback_days:
        # Fall back to using all available data
        lookback_returns = returns
        actual_lookback = len(returns)
    else:
        lookback_returns = returns.iloc[:lookback_days]
        actual_lookback = lookback_days

    if method == "Inverse Volatility":
        weights = inverse_volatility_weights(lookback_returns)
    elif method == "Equal Weight":
        weights = equal_weights(lookback_returns)
    else:
        raise ValueError(f"Unknown weighting method: {method!r}")

    info = {
        "lookback_start": lookback_returns.index[0]
        if len(lookback_returns) > 0
        else None,
        "lookback_end": lookback_returns.index[-1]
        if len(lookback_returns) > 0
        else None,
        "n_lookback_days": actual_lookback,
        "method": method,
    }
    return weights, info


def compute_weights(returns: pd.DataFrame, method: str) -> pd.Series:
    """Return a weight series using the chosen allocation method (full-period)."""
    if method == "Inverse Volatility":
        return inverse_volatility_weights(returns)
    if method == "Equal Weight":
        return equal_weights(returns)
    raise ValueError(f"Unknown weighting method: {method!r}")


def portfolio_curve(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Cumulative growth-of-$1 curve for the weighted portfolio."""
    return cumulative_returns(portfolio_returns(returns, weights))


def apply_inflation_adjustment(
    returns: pd.DataFrame, inflation_rate: float
) -> pd.DataFrame:
    """Adjust returns for inflation.

    Given an annualized inflation rate, converts to daily and subtracts from returns.
    """
    if inflation_rate == 0:
        return returns
    daily_inflation = (1 + inflation_rate) ** (1 / TRADING_DAYS) - 1
    return (1 + returns) / (1 + daily_inflation) - 1


def adjust_for_inflation(curve: pd.Series, inflation_rate: float) -> pd.Series:
    """Adjust a cumulative growth curve for inflation."""
    if inflation_rate == 0:
        return curve
    daily_inflation = (1 + inflation_rate) ** (1 / TRADING_DAYS) - 1
    # Create inflation index (growth of $1 in purchasing power)
    inflation_index = (1 + daily_inflation) ** np.arange(len(curve))
    return curve / inflation_index


def _metrics_as_dict(metrics) -> dict[str, float]:
    return {
        "annualized_return": metrics.annualized_return,
        "annualized_volatility": metrics.annualized_volatility,
        "sharpe_ratio": metrics.sharpe_ratio,
        "mean_daily_return": metrics.mean_daily_return,
        "std_daily_return": metrics.std_daily_return,
    }


def perf_metrics(
    returns: pd.DataFrame, weights: pd.Series, risk_free_rate: float
) -> dict[str, float]:
    """Calculate nominal portfolio metrics through the canonical analytics API."""
    return _metrics_as_dict(
        calculate_portfolio_metrics(returns, weights, risk_free_rate, TRADING_DAYS)
    )


def compute_real_metrics(
    returns: pd.DataFrame,
    weights: pd.Series,
    risk_free_rate: float,
    inflation_rate: float,
) -> dict[str, float]:
    """Calculate real portfolio metrics through the canonical analytics API."""
    return _metrics_as_dict(
        calculate_real_portfolio_metrics(
            returns,
            weights,
            risk_free_rate,
            inflation_rate,
            TRADING_DAYS,
        )
    )



