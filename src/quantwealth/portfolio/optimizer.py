from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog, minimize

from .metrics import (
    portfolio_return,
    portfolio_variance,
    portfolio_volatility,
    sharpe_ratio,
)

_WEIGHT_TOLERANCE = 1e-8
_FEASIBILITY_TOLERANCE = 1e-12
_COVARIANCE_RTOL = 1e-10
_SOLVER_FTOL = 1e-12


def _validate_max_weights(
    n_assets: int,
    max_weights: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    """Validate and return the maximum allowed asset weights."""

    if n_assets <= 0:
        raise ValueError("The number of assets must be positive.")

    if max_weights is None:
        return np.ones(n_assets, dtype=np.float64)

    if max_weights.shape != (n_assets,):
        raise ValueError(f"max_weights must have shape ({n_assets},).")

    if not np.all(np.isfinite(max_weights)):
        raise ValueError("max_weights must be finite.")

    if np.any(max_weights < 0.0) or np.any(max_weights > 1.0):
        raise ValueError("max_weights must be between 0 and 1 inclusive.")

    if np.sum(max_weights) < 1.0 - _FEASIBILITY_TOLERANCE:
        raise ValueError("max_weights must sum to at least 1.")

    return max_weights


def _validate_expected_returns(
    expected_returns: NDArray[np.float64],
) -> None:
    """Validate the expected returns array."""

    if expected_returns.ndim != 1 or expected_returns.size == 0:
        raise ValueError("Expected returns must be a non-empty 1D array.")

    if not np.all(np.isfinite(expected_returns)):
        raise ValueError("Expected returns must be finite.")


def _validate_covariance(
    covariance: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Validate covariance and repair only roundoff-level asymmetry or negativity."""
    if (
        covariance.ndim != 2
        or covariance.size == 0
        or covariance.shape[0] != covariance.shape[1]
    ):
        raise ValueError("Covariance must be a non-empty 2D square matrix.")

    if not np.all(np.isfinite(covariance)):
        raise ValueError("Covariance must be finite.")

    scale = float(np.max(np.abs(covariance)))
    if scale == 0.0:
        return covariance

    scaled = covariance / scale

    if not np.allclose(scaled, scaled.T, rtol=0.0, atol=_COVARIANCE_RTOL):
        raise ValueError("Covariance must be symmetric.")

    if np.any(np.diag(scaled) < -_COVARIANCE_RTOL):
        raise ValueError("Covariance diagonal elements must be non-negative.")

    symmetric = (scaled + scaled.T) / 2.0

    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)

    if np.any(eigenvalues < -_COVARIANCE_RTOL):
        raise ValueError("Covariance must be a positive semidefinite matrix.")

    if np.any(eigenvalues < 0.0):
        symmetric = (eigenvectors * np.maximum(eigenvalues, 0.0)) @ eigenvectors.T
        symmetric = (symmetric + symmetric.T) / 2.0
        return symmetric * scale

    if not np.array_equal(covariance, covariance.T):
        return symmetric * scale

    return covariance


def _validate_optimized_weights(
    weights: NDArray[np.float64],
    n_assets: int,
    max_weights: NDArray[np.float64] | None = None,
) -> None:
    """Validate the weights returned by the optimizer."""

    max_weights = _validate_max_weights(n_assets, max_weights)

    if weights.shape != (n_assets,):
        raise RuntimeError("Invalid optimized weights dimensions.")

    if not np.all(np.isfinite(weights)):
        raise RuntimeError("Optimized weights must be finite.")

    if np.any(weights < -_WEIGHT_TOLERANCE):
        raise RuntimeError("Optimized weights must be non-negative.")

    if np.any(weights > max_weights + _WEIGHT_TOLERANCE):
        raise RuntimeError("Optimized weights exceed allocation limits.")

    if not np.isclose(np.sum(weights), 1.0, rtol=0.0, atol=_WEIGHT_TOLERANCE):
        raise RuntimeError("Optimized weights must sum to 1.")


def _prepare_allocation(
    n_assets: int,
    max_weights: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64], list[tuple[float, float]]]:
    """Prepare feasible initial weights and allocation bounds."""

    max_weights = _validate_max_weights(n_assets, max_weights)

    initial_weights = max_weights / max(1.0, float(np.sum(max_weights)))

    bounds = [(0.0, float(cap)) for cap in max_weights]

    return initial_weights, bounds


def _optimize_portfolio(
    objective: Callable[..., float],
    n_assets: int,
    args: tuple[object, ...] = (),
    max_weights: NDArray[np.float64] | None = None,
    extra_constraints: list[dict[str, object]] | None = None,
) -> NDArray[np.float64]:
    """Solve and independently validate a constrained long-only optimization."""

    max_weights = _validate_max_weights(n_assets, max_weights)

    initial_weights, bounds = _prepare_allocation(n_assets, max_weights)

    constraints = [
        {
            "type": "eq",
            "fun": lambda w: np.sum(w) - 1.0,
            "jac": lambda w: np.ones_like(w),
        }
    ]

    if extra_constraints is not None:
        constraints.extend(extra_constraints)

    for constraint in constraints:
        if constraint.get("type") not in ("eq", "ineq"):
            raise ValueError("Unsupported optimization constraint type.")

        if not callable(constraint.get("fun")):
            raise ValueError("Optimization constraint must be callable.")

    fixed_allocation = (
        np.count_nonzero(max_weights) == 1
        or np.sum(max_weights) <= 1.0 + _FEASIBILITY_TOLERANCE
    )

    if fixed_allocation:
        weights = initial_weights

    else:
        result = minimize(
            fun=objective,
            x0=initial_weights,
            method="SLSQP",
            args=args,
            bounds=bounds,
            constraints=constraints,
            options={"ftol": _SOLVER_FTOL, "maxiter": 500},
        )

        if not result.success:
            raise RuntimeError(f"Optimization failed: {result.message}")

        weights = result.x

    _validate_optimized_weights(weights, n_assets, max_weights)

    if not np.isfinite(objective(weights, *args)):
        raise RuntimeError("Optimized objective value must be finite.")

    for constraint in extra_constraints or []:
        function = constraint["fun"]

        if not callable(function):
            raise ValueError("Optimization constraint must be callable.")

        constraint_args = constraint.get("args", ())

        residual = np.asarray(function(weights, *constraint_args))

        if not np.all(np.isfinite(residual)):
            raise RuntimeError("Optimization constraint residual must be finite.")

        if constraint["type"] == "eq":
            violated = np.any(np.abs(residual) > _WEIGHT_TOLERANCE)

        else:
            violated = np.any(residual < -_WEIGHT_TOLERANCE)

        if violated:
            raise RuntimeError("Optimized weights violate an additional constraint.")

    return weights


def minimum_variance_portfolio(
    covariance: NDArray[np.float64],
    max_weights: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Compute the long-only minimum-variance portfolio weights."""

    covariance = _validate_covariance(covariance)

    scale = float(np.max(np.abs(covariance))) or 1.0

    return _optimize_portfolio(
        objective=portfolio_variance,
        n_assets=covariance.shape[0],
        args=(covariance / scale,),
        max_weights=max_weights,
    )


def _negative_sharpe_ratio(
    weights: NDArray[np.float64],
    expected_returns: NDArray[np.float64],
    covariance: NDArray[np.float64],
    risk_free_rate: float,
) -> float:
    """Compute the negative portfolio Sharpe ratio."""

    expected_return = portfolio_return(weights, expected_returns)

    volatility = portfolio_volatility(weights, covariance)

    if not np.isfinite(volatility) or volatility <= 0.0:
        raise ValueError("Sharpe ratio requires finite, positive volatility.")

    return -sharpe_ratio(expected_return, volatility, risk_free_rate)


def maximum_sharpe_portfolio(
    expected_returns: NDArray[np.float64],
    covariance: NDArray[np.float64],
    risk_free_rate: float,
    max_weights: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Compute a long-only maximum-Sharpe candidate using local SLSQP.
    Portfolios with feasible zero or numerically negligible volatility are
    excluded from this optimization. Global optimality is not guaranteed,
    particularly when no feasible portfolio has positive excess return.
    """

    _validate_expected_returns(expected_returns)

    covariance = _validate_covariance(covariance)

    n_assets = expected_returns.size

    if covariance.shape != (n_assets, n_assets):
        raise ValueError("Covariance matrix dimensions must match expected returns.")

    if not np.isfinite(risk_free_rate):
        raise ValueError("Risk-free rate must be finite.")

    scale = float(np.max(np.abs(covariance)))

    if scale == 0.0:
        raise ValueError("Sharpe optimization requires positive volatility.")

    min_weights = minimum_variance_portfolio(covariance, max_weights)

    min_scaled_variance = portfolio_variance(min_weights, covariance / scale)

    if min_scaled_variance <= _FEASIBILITY_TOLERANCE:
        raise ValueError(
            "Sharpe optimization does not support feasible zero or near-zero volatility."
        )

    return _optimize_portfolio(
        objective=_negative_sharpe_ratio,
        n_assets=n_assets,
        args=(expected_returns, covariance, risk_free_rate),
        max_weights=max_weights,
    )


def _feasible_return_range(
    expected_returns: NDArray[np.float64],
    max_weights: NDArray[np.float64] | None = None,
) -> tuple[float, float]:
    """Compute the minimum and maximum feasible portfolio returns."""

    _validate_expected_returns(expected_returns)

    n_assets = expected_returns.size

    max_weights = _validate_max_weights(n_assets, max_weights)

    min_remaining_capital = 1.0
    min_accumulated_return = 0.0
    max_remaining_capital = 1.0
    max_accumulated_return = 0.0
    sorted_returns_index = np.argsort(expected_returns)

    for min_index, max_index in zip(sorted_returns_index, sorted_returns_index[::-1]):
        if min_remaining_capital <= 0.0 and max_remaining_capital <= 0.0:
            break

        min_allocated_weight = min(min_remaining_capital, max_weights[min_index])
        min_accumulated_return += min_allocated_weight * expected_returns[min_index]
        min_remaining_capital -= min_allocated_weight

        max_allocated_weight = min(max_remaining_capital, max_weights[max_index])
        max_accumulated_return += max_allocated_weight * expected_returns[max_index]
        max_remaining_capital -= max_allocated_weight

    if (
        min_remaining_capital > _FEASIBILITY_TOLERANCE
        or max_remaining_capital > _FEASIBILITY_TOLERANCE
    ):
        raise RuntimeError("Unable to allocate the entire portfolio.")

    return float(min_accumulated_return), float(max_accumulated_return)


def target_return_portfolio(
    expected_returns: NDArray[np.float64],
    covariance: NDArray[np.float64],
    target_return: float,
    max_weights: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Minimize portfolio variance for a given expected return."""

    if not np.isfinite(target_return):
        raise ValueError("Target return must be finite.")

    min_return, max_return = _feasible_return_range(expected_returns, max_weights)

    covariance = _validate_covariance(covariance)

    n_assets = expected_returns.size

    if covariance.shape != (n_assets, n_assets):
        raise ValueError("Covariance matrix dimensions must match expected returns.")

    if (
        target_return < min_return - _FEASIBILITY_TOLERANCE
        or target_return > max_return + _FEASIBILITY_TOLERANCE
    ):
        raise ValueError("Target return is infeasible.")

    if max_return - min_return <= _FEASIBILITY_TOLERANCE:
        weights = minimum_variance_portfolio(covariance, max_weights)

    else:
        feasible_target = float(np.clip(target_return, min_return, max_return))

        scale = float(np.max(np.abs(covariance))) or 1.0

        weights = _optimize_portfolio(
            objective=portfolio_variance,
            n_assets=n_assets,
            args=(covariance / scale,),
            max_weights=max_weights,
            extra_constraints=[
                {
                    "type": "eq",
                    "fun": lambda w: (
                        portfolio_return(w, expected_returns) - feasible_target
                    ),
                    "jac": lambda w: expected_returns,
                }
            ],
        )

    if (
        abs(portfolio_return(weights, expected_returns) - target_return)
        > _WEIGHT_TOLERANCE
    ):
        raise RuntimeError("Optimized portfolio does not achieve the target return.")

    return weights


def efficient_frontier(
    expected_returns: NDArray[np.float64],
    covariance: NDArray[np.float64],
    n_points: int = 50,
    max_weights: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute frontier returns, volatilities and weights in ascending return order.
    A degenerate frontier is returned as n_points copies of the same portfolio.
    """

    if not isinstance(n_points, int) or isinstance(n_points, bool) or n_points < 2:
        raise ValueError("n_points must be an integer greater than or equal to 2.")

    min_return, max_return = _feasible_return_range(expected_returns, max_weights)

    covariance = _validate_covariance(covariance)

    n_assets = expected_returns.size

    if covariance.shape != (n_assets, n_assets):
        raise ValueError("Covariance matrix dimensions must match expected returns.")

    frontier_returns = np.empty(n_points, dtype=np.float64)
    frontier_volatilities = np.empty(n_points, dtype=np.float64)
    frontier_weights = np.empty((n_points, n_assets), dtype=np.float64)

    min_weights = minimum_variance_portfolio(covariance, max_weights=max_weights)

    scale = float(np.max(np.abs(covariance))) or 1.0
    eigenvalues, eigenvectors = np.linalg.eigh(covariance / scale)

    rank_tolerance = (
        np.finfo(np.float64).eps * n_assets * max(1.0, float(np.max(eigenvalues)))
    )

    positive = eigenvalues > rank_tolerance

    if not np.all(positive) and max_return - min_return > _FEASIBILITY_TOLERANCE:
        directions = eigenvectors[:, positive].T
        _, bounds = _prepare_allocation(n_assets, max_weights)
        tie_break = linprog(
            c=-expected_returns,
            A_eq=np.vstack((np.ones(n_assets), directions)),
            b_eq=np.concatenate(([1.0], directions @ min_weights)),
            bounds=bounds,
            method="highs",
            options={
                "primal_feasibility_tolerance": 1e-10,
                "dual_feasibility_tolerance": 1e-10,
            },
        )

        if not tie_break.success:
            raise RuntimeError(f"Frontier tie-break failed: {tie_break.message}")

        _validate_optimized_weights(tie_break.x, n_assets, max_weights)

        if not np.allclose(
            directions @ tie_break.x,
            directions @ min_weights,
            rtol=0.0,
            atol=_WEIGHT_TOLERANCE,
        ):
            raise RuntimeError("Frontier tie-break changed minimum-variance exposure.")

        if (
            portfolio_return(tie_break.x, expected_returns)
            < portfolio_return(min_weights, expected_returns) - _WEIGHT_TOLERANCE
        ):
            raise RuntimeError("Frontier tie-break reduced the expected return.")

        min_weights = tie_break.x

    begin = portfolio_return(min_weights, expected_returns)

    if not min_return - _WEIGHT_TOLERANCE <= begin <= max_return + _WEIGHT_TOLERANCE:
        raise RuntimeError("Minimum-variance return is outside the feasible interval.")

    begin = float(np.clip(begin, min_return, max_return))
    target_returns = np.linspace(begin, max_return, n_points)
    degenerate = max_return - begin <= _FEASIBILITY_TOLERANCE

    for i, target in enumerate(target_returns):
        if i == 0 or degenerate:
            weights = min_weights

        else:
            weights = target_return_portfolio(
                expected_returns, covariance, target, max_weights=max_weights
            )

        frontier_returns[i] = portfolio_return(weights, expected_returns)
        frontier_weights[i] = weights
        variance = portfolio_variance(weights, covariance)
        frontier_volatilities[i] = np.sqrt(max(0.0, variance))

    return frontier_returns, frontier_volatilities, frontier_weights


def _negative_mean_variance_utility(
    weights: NDArray[np.float64],
    expected_returns: NDArray[np.float64],
    covariance: NDArray[np.float64],
    risk_aversion: float,
) -> float:
    """Compute the negative mean-variance utility."""

    expected_return = portfolio_return(weights, expected_returns)
    variance = portfolio_variance(weights, covariance)
    risk_penalty = (risk_aversion / 2.0) * variance
    return risk_penalty - expected_return


def mean_variance_utility_portfolio(
    expected_returns: NDArray[np.float64],
    covariance: NDArray[np.float64],
    risk_aversion: float,
    max_weights: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Compute portfolio weights maximizing mean-variance utility."""

    if not np.isfinite(risk_aversion) or risk_aversion < 0.0:
        raise ValueError("Risk aversion must be finite and nonnegative.")

    _validate_expected_returns(expected_returns)
    covariance = _validate_covariance(covariance)
    n_assets = expected_returns.size

    if covariance.shape != (n_assets, n_assets):
        raise ValueError("Covariance matrix dimensions must match expected returns.")

    return _optimize_portfolio(
        objective=_negative_mean_variance_utility,
        n_assets=n_assets,
        args=(expected_returns, covariance, risk_aversion),
        max_weights=max_weights,
    )
