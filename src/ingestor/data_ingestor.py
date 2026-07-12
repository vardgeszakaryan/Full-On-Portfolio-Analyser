from typing import List, Optional

import pandas as pd
import yfinance as yf

from dashboard.config import CONFIG


class DataImporter:
    """Downloads and returns price data for a list of tickers via yfinance."""

    def __init__(
        self,
        tickers: List[str],
        start_date: str,
        end_date: Optional[str] = None,
        interval: str | None = None,
        auto_adjust: bool | None = None,
    ):
        if not tickers:
            raise ValueError("`tickers` must contain at least one symbol.")
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date
        self.interval = interval or CONFIG.data["interval"]
        self.auto_adjust = CONFIG.data["auto_adjust"] if auto_adjust is None else auto_adjust

    def import_data(self) -> pd.DataFrame:
        """Return a DataFrame of adjusted close prices for the requested tickers."""
        data = yf.download(
            tickers=self.tickers,
            start=self.start_date,
            end=self.end_date,
            interval=self.interval,
            auto_adjust=self.auto_adjust,
            progress=False,
            group_by="ticker",
        )
        if data.empty:
            raise RuntimeError(
                "yfinance returned no data. Check the tickers and the date range."
            )
        return data

