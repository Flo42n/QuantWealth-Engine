import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .data.market_data import compute_asset_statistics, download_prices
from .portfolio.analysis import compare_portfolios


def analyze_prices(
    prices: pd.DataFrame,
    risk_free_rate: float,
    periods_per_year: int = 252,
    max_weights: NDArray[np.float64] | None = None,
) -> pd.DataFrame:
    """Compare optimized portfolios from historical prices."""
    expected_returns, covariance, _ = compute_asset_statistics(prices, periods_per_year)
    tickers = prices.columns.to_list()
    return compare_portfolios(
        expected_returns, covariance, tickers, risk_free_rate, max_weights
    )


def analyze_tickers(
    tickers: list[str],
    start: str,
    end: str,
    risk_free_rate: float,
    periods_per_year: int = 252,
    max_weights: NDArray[np.float64] | None = None,
) -> pd.DataFrame:
    """Download prices and compare optimized portfolios."""

    prices = download_prices(tickers, start, end)

    return analyze_prices(
        prices,
        risk_free_rate,
        periods_per_year=periods_per_year,
        max_weights=max_weights,
    )
