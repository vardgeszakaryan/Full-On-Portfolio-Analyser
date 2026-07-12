"""Ticker search backed by `yfinance.Search`.

Returns a small list of normalized result rows so the UI can render
searchable, clickable suggestions.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import yfinance as yf

# Filter out quote types that don't represent tradeable equities on Yahoo's
# main exchanges. Crypto, futures, options etc. would cause download failures
# in the price-lookup stage.
ALLOWED_QUOTE_TYPES = {"EQUITY", "ETF", "MUTUALFUND", "INDEX", "CURRENCY"}


def search_companies(
    query: str,
    max_results: int = 12,
    include_quote_types: set[str] | None = None,
) -> List[Dict[str, Any]]:
    """Search Yahoo Finance for `query` and return a list of result dicts.

    Each dict has: `symbol`, `name`, `exchange`, `quote_type`, `score`.
    """
    query = (query or "").strip()
    if len(query) < 1:
        return []

    allowed = include_quote_types or ALLOWED_QUOTE_TYPES
    try:
        result = yf.Search(query, max_results=max_results)
        quotes = result.quotes or []
    except Exception:
        return []

    rows: List[Dict[str, Any]] = []
    for q in quotes:
        symbol = (q.get("symbol") or "").strip()
        if not symbol:
            continue
        quote_type = (q.get("quoteType") or "").upper()
        if quote_type not in allowed:
            continue
        rows.append(
            {
                "symbol": symbol,
                "name": q.get("shortname") or q.get("longname") or symbol,
                "exchange": q.get("exchange") or "—",
                "quote_type": quote_type,
            }
        )
    return rows


def results_to_dataframe(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert a list of search results to a small DataFrame for display."""
    if not rows:
        return pd.DataFrame(columns=["symbol", "name", "exchange", "quote_type"])
    return pd.DataFrame(rows)
