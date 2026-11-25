import numpy as np
import pytest

from quantwealth.portfolio.metrics import (
    simple_returns,
    log_returns,
    cumulative_returns,
    annualized_returns,
    covariance_matrix,
    annualized_volatility,
    correlation_matrix,
    portfolio_return,
    portfolio_variance,
    portfolio_volatility,
    sharpe_ratio,
)


def test_simple_returns():
    prices = np.array([
        [100.0, 200.0],
        [110.0, 180.0],
        [121.0, 198.0]
    ])

    expected = np.array([
        [0.10, -0.10],
        [0.10, 0.10]
    ])

    np.testing.assert_allclose(
        simple_returns(prices), expected, atol=1e-10
    )


def test_simple_returns_shape():
    prices = np.ones((10, 4))

    assert simple_returns(prices).shape == (9, 4)


def test_log_returns():
    prices = np.array([
        [100.0, 200.0],
        [110.0, 180.0]
    ])

    expected = np.array([
        [0.09531018, -0.10536052]
    ])

    np.testing.assert_allclose(
        log_returns(prices), expected, atol=1e-8
    )


def test_cumulative_returns():
    returns = np.array([
        [0.10, -0.10],
        [-0.05, 0.10],
        [0.20, 0.00]
    ])

    expected = np.array([
        [0.10, -0.10],
        [0.045, -0.01],
        [0.254, -0.01]
    ])

    np.testing.assert_allclose(
        cumulative_returns(returns), expected, atol=1e-10
    )


def test_annualized_returns():
    returns = np.array([
        [0.01, 0.002],
        [-0.01, 0.001],
        [0.00, 0.000]
    ])

    expected = np.array([0.0, 0.252])

    np.testing.assert_allclose(
        annualized_returns(returns), expected, atol=1e-10
    )


def test_covariance_matrix():
    returns = np.array([
        [0.01, 0.002],
        [-0.01, 0.000],
        [0.00, 0.001]
    ])

    expected = np.array([
        [0.0252, 0.00252],
        [0.00252, 0.000252]
    ])

    np.testing.assert_allclose(
        covariance_matrix(returns), expected, atol=1e-10
    )


def test_annualized_volatility():
    returns = np.array([
        [0.01, 0.002],
        [-0.01, 0.000],
        [0.00, 0.001]
    ])

    expected = np.array([0.01, 0.001]) * np.sqrt(252)

    np.testing.assert_allclose(
        annualized_volatility(returns), expected, atol=1e-10
    )


def test_correlation_matrix():
    returns = np.array([
        [0.01, -0.01],
        [0.02, -0.02],
        [0.03, -0.03]
    ])

    expected = np.array([
        [1.0, -1.0],
        [-1.0, 1.0]
    ])

    np.testing.assert_allclose(
        correlation_matrix(returns), expected, atol=1e-10
    )


def test_portfolio_return():
    weights = np.array([0.6, 0.4])
    returns = np.array([0.08, 0.04])

    result = portfolio_return(weights, returns)

    assert result == pytest.approx(0.064)


def test_portfolio_variance():
    weights = np.array([0.6, 0.4])

    covariance = np.array([
        [0.04, 0.006],
        [0.006, 0.01]
    ])

    result = portfolio_variance(weights, covariance)

    assert result == pytest.approx(0.01888)


def test_portfolio_volatility():
    weights = np.array([0.6, 0.4])

    covariance = np.array([
        [0.04, 0.006],
        [0.006, 0.01]
    ])

    result = portfolio_volatility(weights, covariance)

    assert result == pytest.approx(np.sqrt(0.01888))


def test_sharpe_ratio():
    result = sharpe_ratio(0.08, 0.12, 0.02)

    assert result == pytest.approx(0.5)


@pytest.mark.parametrize("volatility", [0.0, -0.1])
def test_sharpe_ratio_invalid_volatility(volatility):
    with pytest.raises(ValueError):
        sharpe_ratio(0.08, volatility, 0.02)