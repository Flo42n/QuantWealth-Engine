import numpy as np
from numpy.typing import NDArray


def simulate_wealth(
    initial_capital: float,
    monthly_contribution: float,
    expected_return: float,
    volatility: float,
    years: int,
    n_simulations: int = 10_000,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Simulate monthly wealth paths with recurring contributions."""

    for arg in [initial_capital, monthly_contribution, volatility]:
        if not np.isfinite(arg) or arg < 0:
            raise ValueError(
                "initial_capital, monthly_contribution and volatility must be ≥ 0 and finite."
            )

    if not np.isfinite(expected_return):
        raise ValueError("expected_return must be finite.")

    for arg in [years, n_simulations]:
        if isinstance(arg, bool) or not isinstance(arg, int) or arg <= 0:
            raise ValueError(
                "years and n_simulations must be strictly positive int, with bool rejected."
            )

    n_months = years * 12

    rng = np.random.default_rng(seed)

    returns = rng.normal(
        loc=expected_return / 12,
        scale=volatility / np.sqrt(12),
        size=(n_simulations, n_months),
    )

    wealth = np.empty((n_simulations, n_months + 1))
    wealth[:, 0] = initial_capital

    for t in range(n_months):
        wealth[:, t + 1] = wealth[:, t] * (1 + returns[:, t]) + monthly_contribution

    return wealth


def summarize_simulation(
    wealth: NDArray[np.float64], target: float | None = None
) -> dict[str, float]:
    """Summarize final wealth distribution and target probability."""

    if target is not None and (not np.isfinite(target) or target <= 0):
        raise ValueError("If given, target must be finite and positive.")

    wealth = np.asarray(wealth, dtype=np.float64)
    if wealth.ndim != 2 or wealth.shape[0] < 1 or wealth.shape[1] < 2:
        raise ValueError(
            "wealth must be a 2-D array with at least one path and two time steps."
        )
    if not np.all(np.isfinite(wealth)):
        raise ValueError("All values of wealth must be finite.")
    final_capital = wealth[:, -1]

    stat = {}
    stat["mean"] = np.mean(final_capital)
    stat["percentile_5"], stat["median"], stat["percentile_95"] = np.percentile(
        final_capital, [5, 50, 95]
    )

    if target is not None:
        stat["probability_target"] = np.mean(final_capital >= target)

    stat = {key: float(stat[key]) for key in stat}

    return stat
