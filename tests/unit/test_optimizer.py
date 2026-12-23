"""Unit tests for long-only portfolio optimization."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from quantwealth.portfolio import optimizer as opt

ATOL = 1e-6


@pytest.fixture
def market():
    """Two assets with analytically tractable optima."""
    return (
        np.array([0.10, 0.06]),
        np.array([[0.04, 0.01], [0.01, 0.02]]),
        np.array([0.7, 0.6]),
    )


def assert_feasible(weights, n_assets, caps=None):
    """Check allocation constraints independently of the optimizer."""
    if caps is None:
        caps = np.ones(n_assets)
    assert weights.shape == (n_assets,)
    assert np.all(np.isfinite(weights))
    assert np.all(weights >= -1e-8)
    assert np.all(weights <= caps + 1e-8)
    assert np.sum(weights) == pytest.approx(1.0, abs=1e-8, rel=0)


@pytest.mark.parametrize(
    "caps, expected",
    [
        (None, [0.25, 0.75]),
        (np.array([0.7, 0.6]), [0.4, 0.6]),
    ],
)
def test_minimum_variance(market, caps, expected):
    _, covariance, _ = market
    weights = opt.minimum_variance_portfolio(covariance, caps)
    assert_feasible(weights, 2, caps)
    assert_allclose(weights, expected, atol=ATOL, rtol=0)


@pytest.mark.parametrize(
    "caps, expected",
    [
        (None, [0.6, 0.4]),
        (np.array([0.7, 0.6]), [0.6, 0.4]),
        (np.array([0.5, 0.8]), [0.5, 0.5]),
    ],
)
def test_maximum_sharpe(market, caps, expected):
    returns, covariance, _ = market
    weights = opt.maximum_sharpe_portfolio(returns, covariance, 0.02, caps)
    assert_feasible(weights, 2, caps)
    assert_allclose(weights, expected, atol=ATOL, rtol=0)
    caps = np.ones(2) if caps is None else caps
    a = np.linspace(1 - caps[1], caps[0], 2001)
    grid = np.column_stack((a, 1 - a))
    grid_sharpe = (grid @ returns - 0.02) / np.sqrt(
        np.einsum("ij,jk,ik->i", grid, covariance, grid)
    )
    achieved = (weights @ returns - 0.02) / np.sqrt(weights @ covariance @ weights)
    assert achieved >= grid_sharpe.max() - 1e-8


@pytest.mark.parametrize(
    "target, expected",
    [
        (0.076, [0.4, 0.6]),
        (0.082, [0.55, 0.45]),
        (0.088, [0.7, 0.3]),
    ],
)
def test_target_return(market, target, expected):
    returns, covariance, caps = market
    weights = opt.target_return_portfolio(returns, covariance, target, caps)
    assert_feasible(weights, 2, caps)
    assert_allclose(weights, expected, atol=ATOL, rtol=0)
    assert weights @ returns == pytest.approx(target, abs=1e-8, rel=0)


def test_target_return_minimizes_variance_with_three_assets():
    returns = np.array([0.04, 0.08, 0.12])
    covariance = np.eye(3) * 0.04
    caps = np.array([0.2, 0.7, 0.5])
    weights = opt.target_return_portfolio(returns, covariance, 0.08, caps)
    assert_feasible(weights, 3, caps)
    assert_allclose(weights, [0.2, 0.6, 0.2], atol=ATOL, rtol=0)
    assert weights @ returns == pytest.approx(0.08, abs=1e-8, rel=0)


@pytest.mark.parametrize("target", [0.06, 0.09, np.nan, np.inf, -np.inf])
def test_invalid_target_return(market, target):
    returns, covariance, caps = market
    with pytest.raises(ValueError):
        opt.target_return_portfolio(returns, covariance, target, caps)


@pytest.mark.parametrize(
    "aversion, expected",
    [
        (0.0, [0.7, 0.3]),
        (4.0, [0.5, 0.5]),
        (16.0, [0.4, 0.6]),
    ],
)
def test_mean_variance_utility(market, aversion, expected):
    returns, covariance, caps = market
    weights = opt.mean_variance_utility_portfolio(returns, covariance, aversion, caps)
    assert_feasible(weights, 2, caps)
    assert_allclose(weights, expected, atol=ATOL, rtol=0)
    grid_a = np.linspace(0.4, 0.7, 2001)
    grid = np.column_stack((grid_a, 1 - grid_a))
    grid_utility = grid @ returns - aversion / 2 * np.einsum(
        "ij,jk,ik->i", grid, covariance, grid
    )
    utility = weights @ returns - aversion / 2 * (weights @ covariance @ weights)
    assert utility >= grid_utility.max() - 1e-8


@pytest.mark.parametrize("aversion", [-1.0, np.nan, np.inf, -np.inf])
def test_invalid_risk_aversion(market, aversion):
    returns, covariance, _ = market
    with pytest.raises(ValueError):
        opt.mean_variance_utility_portfolio(returns, covariance, aversion)


@pytest.mark.parametrize("rate", [np.nan, np.inf, -np.inf])
def test_invalid_risk_free_rate(market, rate):
    returns, covariance, _ = market
    with pytest.raises(ValueError):
        opt.maximum_sharpe_portfolio(returns, covariance, rate)


def test_negative_risk_free_rate(market):
    returns, covariance, caps = market
    assert_feasible(
        opt.maximum_sharpe_portfolio(returns, covariance, -0.01, caps), 2, caps
    )


@pytest.mark.parametrize(
    "returns, caps, expected",
    [
        ([0.10, 0.06], None, (0.06, 0.10)),
        ([0.10, 0.06], [0.7, 0.6], (0.076, 0.088)),
        ([0.10, 0.06, 0.14], [0.7, 0.6, 0.3], (0.076, 0.112)),
        ([0.10, 0.06], [0.5, 0.5], (0.08, 0.08)),
        ([-0.10, -0.05], None, (-0.10, -0.05)),
        ([0.10, 0.10], None, (0.10, 0.10)),
        ([0.10, 0.06], [0.0, 1.0], (0.06, 0.06)),
        ([0.10], None, (0.10, 0.10)),
        ([0.10, 0.20, 0.30], [0.3, 0.6, 0.1], (0.18, 0.18)),
    ],
)
def test_feasible_return_range(returns, caps, expected):
    result = opt._feasible_return_range(
        np.array(returns), None if caps is None else np.array(caps)
    )
    assert result == pytest.approx(expected, abs=1e-12, rel=0)
    assert all(type(value) is float for value in result)


def test_efficient_frontier(market):
    returns, covariance, caps = market
    frontier_returns, volatilities, weights = opt.efficient_frontier(
        returns, covariance, n_points=7, max_weights=caps
    )
    assert frontier_returns.shape == (7,)
    assert volatilities.shape == (7,)
    assert weights.shape == (7, 2)
    assert_allclose(frontier_returns, np.linspace(0.076, 0.088, 7), atol=1e-8, rtol=0)
    assert_allclose(weights @ returns, frontier_returns, atol=1e-8, rtol=0)
    expected_volatilities = np.sqrt(
        np.einsum("ij,jk,ik->i", weights, covariance, weights)
    )
    assert_allclose(volatilities, expected_volatilities, atol=1e-8, rtol=0)
    assert np.all(np.diff(volatilities) >= -1e-8)
    assert_allclose(weights[0], [0.4, 0.6], atol=ATOL, rtol=0)
    assert_allclose(weights[-1], [0.7, 0.3], atol=ATOL, rtol=0)
    for row in weights:
        assert_feasible(row, 2, caps)


@pytest.mark.parametrize("n_points", [0, 1, -3, 2.5, True])
def test_invalid_frontier_points(market, n_points):
    returns, covariance, _ = market
    with pytest.raises(ValueError):
        opt.efficient_frontier(returns, covariance, n_points=n_points)


@pytest.mark.parametrize(
    "caps",
    [
        np.array([0.4, 0.4]),
        np.array([1.1, 0.5]),
        np.array([-0.1, 1.0]),
        np.array([np.nan, 1.0]),
        np.array([np.inf, 1.0]),
        np.array([1.0]),
        np.array([[0.7, 0.6]]),
    ],
)
def test_invalid_allocation_caps(market, caps):
    _, covariance, _ = market
    with pytest.raises(ValueError):
        opt.minimum_variance_portfolio(covariance, caps)


@pytest.mark.parametrize(
    "returns",
    [
        np.array(0.1),
        np.array([]),
        np.array([[0.1, 0.2]]),
        np.array([np.nan, 0.1]),
        np.array([np.inf, 0.1]),
    ],
)
def test_invalid_expected_returns(returns):
    with pytest.raises(ValueError):
        opt._validate_expected_returns(returns)


@pytest.mark.parametrize(
    "covariance",
    [
        np.array([]),
        np.array([0.04, 0.02]),
        np.empty((0, 0)),
        np.ones((2, 3)),
        np.array([[np.nan]]),
        np.array([[np.inf]]),
        np.array([[0.04, 0.01], [0.02, 0.09]]),
        np.array([[-0.04, 0.0], [0.0, 0.09]]),
        np.array([[0.01, 0.02], [0.02, 0.01]]),
    ],
)
def test_invalid_covariance(covariance):
    with pytest.raises(ValueError):
        opt.minimum_variance_portfolio(covariance)


@pytest.mark.parametrize(
    "name, args",
    [
        ("maximum_sharpe_portfolio", (0.02,)),
        ("target_return_portfolio", (0.08,)),
        ("mean_variance_utility_portfolio", (4.0,)),
        ("efficient_frontier", (5,)),
    ],
)
def test_public_optimizers_reject_invalid_dimensions(name, args):
    function = getattr(opt, name)
    with pytest.raises(ValueError):
        function(np.array([0.10, 0.06, 0.08]), np.eye(2), *args)
    with pytest.raises(ValueError):
        function(np.array(0.10), np.eye(2), *args)
    with pytest.raises(ValueError):
        function(np.array([0.10, 0.06]), np.array([[0.01, 0.02], [0.02, 0.01]]), *args)


def test_single_asset():
    returns = np.array([0.10])
    covariance = np.array([[0.04]])
    for weights in (
        opt.minimum_variance_portfolio(covariance),
        opt.maximum_sharpe_portfolio(returns, covariance, 0.02),
        opt.target_return_portfolio(returns, covariance, 0.10),
        opt.mean_variance_utility_portfolio(returns, covariance, 4.0),
    ):
        assert_allclose(weights, [1.0], atol=1e-8, rtol=0)
    r, v, w = opt.efficient_frontier(returns, covariance, n_points=3)
    assert_allclose(r, [0.10] * 3)
    assert_allclose(v, [0.20] * 3)
    assert_allclose(w, np.ones((3, 1)))


def test_fixed_allocation(market):
    returns, covariance, _ = market
    caps = np.array([0.5, 0.5])
    for weights in (
        opt.minimum_variance_portfolio(covariance, caps),
        opt.maximum_sharpe_portfolio(returns, covariance, 0.02, caps),
        opt.target_return_portfolio(returns, covariance, 0.08, caps),
        opt.mean_variance_utility_portfolio(returns, covariance, 4.0, caps),
    ):
        assert_allclose(weights, caps, atol=1e-8, rtol=0)
    r, v, w = opt.efficient_frontier(returns, covariance, 4, caps)
    assert_allclose(r, np.full(4, 0.08))
    assert_allclose(v, np.full(4, np.sqrt(caps @ covariance @ caps)))
    assert_allclose(w, np.tile(caps, (4, 1)))


def test_roundoff_in_fixed_caps():
    caps = np.array([0.3, 0.6, 0.1])
    weights = opt.minimum_variance_portfolio(np.eye(3), caps)
    assert_feasible(weights, 3, caps)
    assert_allclose(weights, caps, atol=1e-12, rtol=0)


def test_identical_expected_returns(market):
    _, covariance, caps = market
    returns = np.array([0.08, 0.08])
    weights = opt.target_return_portfolio(returns, covariance, 0.08, caps)
    assert_allclose(weights, [0.4, 0.6], atol=ATOL, rtol=0)
    r, _, w = opt.efficient_frontier(returns, covariance, 4, caps)
    assert_allclose(r, np.full(4, 0.08))
    assert_allclose(w, np.tile(weights, (4, 1)), atol=ATOL, rtol=0)


def test_singular_frontier_uses_highest_return_minimum_variance(market):
    returns, _, caps = market
    covariance = np.full((2, 2), 0.04)
    r, v, w = opt.efficient_frontier(returns, covariance, 4, caps)
    assert_allclose(r, np.full(4, 0.088), atol=1e-8, rtol=0)
    assert_allclose(v, np.full(4, 0.2), atol=1e-8, rtol=0)
    assert_allclose(w, np.tile([0.7, 0.3], (4, 1)), atol=ATOL, rtol=0)
    assert_feasible(
        opt.maximum_sharpe_portfolio(returns, covariance, 0.02, caps), 2, caps
    )


@pytest.mark.parametrize(
    "covariance", [np.zeros((2, 2)), np.array([[0.04, -0.04], [-0.04, 0.04]])]
)
def test_maximum_sharpe_rejects_feasible_zero_volatility(market, covariance):
    returns, _, _ = market
    with pytest.raises(ValueError, match="volatility"):
        opt.maximum_sharpe_portfolio(returns, covariance, 0.02)


def test_zero_covariance_frontier(market):
    returns, _, caps = market
    r, v, w = opt.efficient_frontier(returns, np.zeros((2, 2)), 3, caps)
    assert_allclose(r, np.full(3, 0.088), atol=1e-8, rtol=0)
    assert_allclose(v, np.zeros(3), atol=1e-8, rtol=0)
    assert_allclose(w, np.tile([0.7, 0.3], (3, 1)), atol=ATOL, rtol=0)


def test_covariance_roundoff_repair():
    original = np.array([[0.04, 0.04 + 1e-13], [0.04, 0.04]])
    before = original.copy()
    repaired = opt._validate_covariance(original)
    assert_allclose(repaired, repaired.T, atol=1e-15, rtol=0)
    assert np.linalg.eigvalsh(repaired).min() >= -1e-15
    assert np.array_equal(original, before)


@pytest.mark.parametrize(
    "weights",
    [
        np.array([1.0]),
        np.array([np.nan, 0.5]),
        np.array([np.inf, 0.0]),
        np.array([-0.1, 1.1]),
        np.array([0.8, 0.2]),
        np.array([0.4, 0.4]),
    ],
)
def test_invalid_optimizer_weights(weights):
    with pytest.raises(RuntimeError):
        opt._validate_optimized_weights(weights, 2, np.array([0.7, 0.6]))


def test_solver_failure_is_reported(monkeypatch, market):
    _, covariance, _ = market
    monkeypatch.setattr(
        opt,
        "minimize",
        lambda **kwargs: SimpleNamespace(
            success=False, message="Synthetic solver failure"
        ),
    )
    with pytest.raises(RuntimeError, match="Synthetic solver failure"):
        opt.minimum_variance_portfolio(covariance)


@pytest.mark.parametrize(
    "kind, residual", [("eq", 0.1), ("ineq", -0.1), ("eq", np.nan)]
)
def test_extra_constraints_checked_after_solver_success(monkeypatch, kind, residual):
    monkeypatch.setattr(
        opt,
        "minimize",
        lambda **kwargs: SimpleNamespace(success=True, x=np.array([0.5, 0.5])),
    )
    with pytest.raises(RuntimeError, match="constraint"):
        opt._optimize_portfolio(
            objective=lambda w: float(w @ w),
            n_assets=2,
            extra_constraints=[{"type": kind, "fun": lambda w: residual}],
        )


def test_invalid_weights_rejected_even_when_solver_reports_success(monkeypatch, market):
    _, covariance, caps = market
    monkeypatch.setattr(
        opt,
        "minimize",
        lambda **kwargs: SimpleNamespace(success=True, x=np.array([0.9, 0.1])),
    )
    with pytest.raises(RuntimeError, match="allocation limits"):
        opt.minimum_variance_portfolio(covariance, caps)
