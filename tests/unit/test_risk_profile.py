"""Unit tests for risk-tolerance mapping and portfolio allocation."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from quantwealth.portfolio.optimizer import mean_variance_utility_portfolio
from quantwealth.portfolio.risk_profile import (
    risk_based_portfolio,
    risk_tolerance_to_aversion,
)


@pytest.mark.parametrize(
    "tolerance, expected",
    [
        (1, 16.0),
        (2, 8.0),
        (3, 4.0),
        (4, 2.0),
        (5, 1.0),
    ],
)
def test_risk_tolerance_mapping(tolerance, expected):
    aversion = risk_tolerance_to_aversion(tolerance)
    assert aversion == pytest.approx(expected)
    assert isinstance(aversion, float)


@pytest.mark.parametrize("tolerance", [0, 6, -1, 1.5, 3.0, "3", None, True, False])
def test_invalid_risk_tolerance(tolerance):
    with pytest.raises(ValueError):
        risk_tolerance_to_aversion(tolerance)


@pytest.fixture
def market():
    return np.array([0.10, 0.06]), np.array([[0.04, 0.01], [0.01, 0.02]])


@pytest.mark.parametrize("tolerance, aversion", [(1, 16.0), (3, 4.0), (5, 1.0)])
@pytest.mark.parametrize("caps", [None, np.array([0.7, 0.6])])
def test_risk_based_portfolio_matches_optimizer(market, tolerance, aversion, caps):
    returns, covariance = market
    weights = risk_based_portfolio(returns, covariance, tolerance, max_weights=caps)
    expected = mean_variance_utility_portfolio(
        returns, covariance, aversion, max_weights=caps
    )
    assert_allclose(weights, expected, atol=1e-8, rtol=0)
    assert weights.shape == (2,)
    assert np.all(np.isfinite(weights))
    assert np.all(weights >= -1e-8)
    assert np.sum(weights) == pytest.approx(1.0, abs=1e-8, rel=0)
    assert np.all(weights <= (np.ones(2) if caps is None else caps) + 1e-8)


def test_risk_tolerance_changes_allocation(market):
    """For this synthetic market, tolerance increases exposure to the higher-return asset and risk."""
    returns, covariance = market
    conservative = risk_based_portfolio(returns, covariance, 1)
    aggressive = risk_based_portfolio(returns, covariance, 5)
    assert_allclose(conservative, [0.3125, 0.6875], atol=1e-6, rtol=0)
    assert_allclose(aggressive, [1.0, 0.0], atol=1e-6, rtol=0)
    assert aggressive @ returns > conservative @ returns
    assert (
        aggressive @ covariance @ aggressive > conservative @ covariance @ conservative
    )


def test_allocation_caps_propagated(market):
    returns, covariance = market
    caps = np.array([0.55, 0.8])
    weights = risk_based_portfolio(returns, covariance, 5, max_weights=caps)
    assert_allclose(weights, [0.55, 0.45], atol=1e-6, rtol=0)


def test_invalid_tolerance_rejected_by_portfolio(market):
    returns, covariance = market
    with pytest.raises(ValueError):
        risk_based_portfolio(returns, covariance, 0)


def test_invalid_caps_rejected_by_portfolio(market):
    returns, covariance = market
    with pytest.raises(ValueError):
        risk_based_portfolio(returns, covariance, 3, max_weights=np.array([0.3, 0.3]))


def test_invalid_covariance_rejected_by_portfolio(market):
    returns, _ = market
    with pytest.raises(ValueError):
        risk_based_portfolio(returns, np.array([[0.01, 0.02], [0.02, 0.01]]), 3)
