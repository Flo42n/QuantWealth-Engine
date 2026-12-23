import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .monte_carlo import simulate_wealth, summarize_simulation


def project_strategy(
    table: pd.DataFrame,
    strategy: str,
    initial_capital: float,
    monthly_contribution: float,
    years: int,
    n_simulations: int = 10_000,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Simulate future wealth using a strategy's return and volatility."""

    if strategy not in table.index:
        raise ValueError(
            f"Unknown strategy {strategy!r}. Available: {list(table.index)}"
        )

    expected_return = float(table.loc[strategy, "return"])
    volatility = float(table.loc[strategy, "volatility"])

    return simulate_wealth(
        initial_capital,
        monthly_contribution,
        expected_return,
        volatility,
        years,
        n_simulations,
        seed,
    )


def compare_projections(
    table: pd.DataFrame,
    initial_capital: float,
    monthly_contribution: float,
    years: int,
    target: float,
    n_simulations: int = 10_000,
    seed: int = 0,
) -> pd.DataFrame:
    """Compare simulated wealth outcomes across all strategies."""

    rows = []

    for name in table.index:
        wealth = project_strategy(
            table,
            strategy=name,
            initial_capital=initial_capital,
            monthly_contribution=monthly_contribution,
            years=years,
            n_simulations=n_simulations,
            seed=seed,
        )
        rows.append(summarize_simulation(wealth, target))

    return pd.DataFrame(rows, index=table.index)
