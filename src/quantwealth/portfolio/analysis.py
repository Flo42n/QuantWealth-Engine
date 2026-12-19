import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .metrics import portfolio_return, portfolio_volatility, sharpe_ratio
from .optimizer import maximum_sharpe_portfolio, minimum_variance_portfolio
from .risk_profile import risk_based_portfolio


def compare_portfolios(
    expected_returns: NDArray[np.float64],
    covariance: NDArray[np.float64],
    tickers: list[str],
    risk_free_rate: float,
    max_weights: NDArray[np.float64] | None = None,
) -> pd.DataFrame:
    """Compare optimized portfolios and their risk-return metrics.

    Rows are strategies (min_variance, max_sharpe, profile_1 ... profile_5);
    columns are the ticker weights followed by return, volatility and sharpe.
    """

    if len(tickers) != len(expected_returns):
        raise ValueError("Tickers and expected_returns must have the same length.")

    if len(set(tickers)) != len(tickers):
        raise ValueError("Tickers must be unique.")

    strategies = {
        "min_variance": minimum_variance_portfolio(covariance, max_weights),
        "max_sharpe": maximum_sharpe_portfolio(
            expected_returns, covariance, risk_free_rate, max_weights
        ),
    }

    for i in range(1, 6):
        strategies[f"profile_{i}"] = risk_based_portfolio(
            expected_returns, covariance, i, max_weights
        )

    names = []
    rows = []

    for name, weights in strategies.items():

        port_return = portfolio_return(weights, expected_returns)
        volatility = portfolio_volatility(weights, covariance)
        sharpe = sharpe_ratio(port_return, volatility, risk_free_rate)

        row = dict(zip(tickers, weights))
        row["return"] = port_return
        row["volatility"] = volatility
        row["sharpe"] = sharpe

        names.append(name)
        rows.append(row)

    return pd.DataFrame(rows, index=names)
