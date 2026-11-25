import numpy as np
from numpy.typing import NDArray


def simple_returns(
    prices: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Compute percentage price changes between consecutive periods."""
    return prices[1:] / prices[:-1] - 1.0


def log_returns(
    prices: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Compute logarithmic returns between consecutive periods."""
    return np.log(prices[1:] / prices[:-1])


def cumulative_returns(
    returns: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Compute cumulative performance over time for each asset."""
    return np.cumprod(1.0 + returns, axis=0) - 1.0


def annualized_returns(
    returns: NDArray[np.float64], periods_per_year: int = 252
) -> NDArray[np.float64]:
    """Estimate annualized arithmetic returns for each asset."""
    return np.mean(returns, axis=0) * periods_per_year


def covariance_matrix(
    returns: NDArray[np.float64], periods_per_year: int = 252
) -> NDArray[np.float64]:
    """Compute the annualized sample covariance matrix between assets."""
    return np.cov(returns, rowvar=False, ddof=1) * periods_per_year


def annualized_volatility(
    returns: NDArray[np.float64], periods_per_year: int = 252
) -> NDArray[np.float64]:
    """Measure the annualized volatility of each asset."""
    return np.std(returns, axis=0, ddof=1) * np.sqrt(periods_per_year)


def correlation_matrix(
    returns: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Measure linear relationships between asset returns."""
    return np.corrcoef(returns, rowvar=False)


def portfolio_return(
    weights: NDArray[np.float64],
    annualized_returns: NDArray[np.float64]
) -> float:
    """Compute the expected annual return of a weighted portfolio."""
    return float(weights @ annualized_returns)


def portfolio_variance(
    weights: NDArray[np.float64],
    covariance: NDArray[np.float64]
) -> float:
    """Compute portfolio variance using asset weights and covariances."""
    return float(weights @ covariance @ weights)


def portfolio_volatility(
    weights: NDArray[np.float64],
    covariance: NDArray[np.float64]
) -> float:
    """Compute portfolio risk as the standard deviation of returns."""
    return float(np.sqrt(portfolio_variance(weights, covariance)))


def sharpe_ratio(
    expected_return: float,
    volatility: float,
    risk_free_rate: float
) -> float:
    """Compute the excess return per unit of portfolio risk."""
    if volatility <= 0:
        raise ValueError("Volatility must be strictly positive.")
    return (expected_return - risk_free_rate) / volatility