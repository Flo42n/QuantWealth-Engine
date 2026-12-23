import numpy as np
import pandas as pd
import yfinance as yf
from numpy.typing import NDArray

from ..portfolio.metrics import (
    annualized_returns,
    annualized_volatility,
    covariance_matrix,
    simple_returns,
)


def download_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download historical adjusted closing prices."""

    if (
        isinstance(tickers, str)
        or not tickers
        or any(not isinstance(ticker, str) for ticker in tickers)
    ):
        raise ValueError("Tickers must be a non-empty list of strings.")

    tickers = [ticker.strip().upper() for ticker in tickers]

    if any(not ticker for ticker in tickers) or len(set(tickers)) != len(tickers):
        raise ValueError("Tickers must be unique and non-empty.")

    start_date = pd.to_datetime(start, errors="coerce", format="%Y-%m-%d")
    end_date = pd.to_datetime(end, errors="coerce", format="%Y-%m-%d")

    if pd.isna(start_date) or pd.isna(end_date) or start_date >= end_date:
        raise ValueError("Invalid date format or date range.")

    data = yf.download(
        tickers=tickers,
        start=start_date.strftime("%Y-%m-%d"),
        end=end_date.strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
        group_by="column",
        multi_level_index=True,
    )

    if data is None or data.empty:
        raise ValueError("Failed to download market data.")

    if "Close" not in data.columns:
        raise ValueError("Closing prices are unavailable.")

    prices = data["Close"]

    missing_tickers = set(tickers) - set(prices.columns)

    if missing_tickers:
        raise ValueError(f"Missing tickers: {sorted(missing_tickers)}")

    prices = prices[tickers]

    failed_tickers = prices.columns[prices.isna().all()].tolist()

    if failed_tickers:
        raise ValueError(f"Failed to load tickers: {failed_tickers}")

    return prices


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Clean and align historical asset prices."""

    if prices.empty:
        raise ValueError("Prices must be non-empty.")

    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("Index must contain dates")

    if prices.index.hasnans:
        raise ValueError("Missing dates.")

    if prices.index.has_duplicates or prices.columns.has_duplicates:
        raise ValueError("Duplicate dates or assets.")

    if np.any(np.isinf(prices.to_numpy())):
        raise ValueError("Infinite prices.")

    if (prices <= 0).any().any():
        raise ValueError("Negative or zero prices.")

    prices = prices.sort_index()

    prices = prices.dropna(axis=0, how="any")

    if len(prices) < 3:
        raise ValueError("Not enough observations remaining.")

    return prices


def compute_asset_statistics(
    prices: pd.DataFrame, periods_per_year: int = 252
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute annualized asset returns, covariance and volatility."""

    if (
        isinstance(periods_per_year, bool)
        or not isinstance(periods_per_year, int)
        or periods_per_year <= 0
    ):
        raise ValueError("Periods per year must be a strictly positive integer.")

    cleaned = clean_prices(prices)
    arr_prices = cleaned.to_numpy(dtype=np.float64)

    returns = simple_returns(arr_prices)

    mean_returns = annualized_returns(returns, periods_per_year)
    covariance = np.atleast_2d(covariance_matrix(returns, periods_per_year))
    volatility = annualized_volatility(returns, periods_per_year)

    return mean_returns, covariance, volatility
