"""Tests for quantwealth.simulation.projection."""

import numpy as np
import pandas as pd
import pytest

from quantwealth.simulation.monte_carlo import simulate_wealth, summarize_simulation
from quantwealth.simulation.projection import compare_projections, project_strategy


@pytest.fixture
def table():
    return pd.DataFrame(
        {
            "return": [0.02, 0.06, 0.10],
            "volatility": [0.0, 0.08, 0.16],
            "sharpe": [0.0, 0.5, 0.5],
        },
        index=["safe", "balanced", "risky"],
    )


# --- project_strategy ---------------------------------------------------------


def test_project_strategy_matches_direct_simulation(table):
    wealth = project_strategy(
        table, "balanced", 10_000, 200, years=5, n_simulations=100, seed=1
    )
    expected = simulate_wealth(
        initial_capital=10_000,
        monthly_contribution=200,
        expected_return=0.06,
        volatility=0.08,
        years=5,
        n_simulations=100,
        seed=1,
    )
    np.testing.assert_array_equal(wealth, expected)


def test_project_strategy_shape_and_start(table):
    wealth = project_strategy(
        table, "risky", 10_000, 200, years=5, n_simulations=100, seed=1
    )
    assert wealth.shape == (100, 61)
    np.testing.assert_allclose(wealth[:, 0], 10_000)


def test_project_strategy_without_risk_is_the_same_in_every_future(table):
    wealth = project_strategy(
        table, "safe", 10_000, 0, years=1, n_simulations=10, seed=1
    )
    np.testing.assert_allclose(wealth[:, -1], 10_000 * (1 + 0.02 / 12) ** 12)


def test_project_strategy_rejects_unknown_name(table):
    with pytest.raises(ValueError):
        project_strategy(table, "profile_9", 10_000, 200, years=5)


# --- compare_projections ------------------------------------------------------


@pytest.fixture
def comparison(table):
    return compare_projections(
        table, 10_000, 200, years=5, target=25_000, n_simulations=500, seed=1
    )


def test_compare_projections_has_one_row_per_strategy(table, comparison):
    assert list(comparison.index) == list(table.index)
    assert set(comparison.columns) == {
        "mean",
        "percentile_5",
        "median",
        "percentile_95",
        "probability_target",
    }


def test_compare_projections_rows_match_single_projection(table, comparison):
    for name in table.index:
        wealth = project_strategy(
            table, name, 10_000, 200, years=5, n_simulations=500, seed=1
        )
        expected = summarize_simulation(wealth, target=25_000)
        for column, value in expected.items():
            assert comparison.loc[name, column] == pytest.approx(value)


def test_compare_projections_is_reproducible_by_default(table):
    first = compare_projections(
        table, 10_000, 200, years=2, target=15_000, n_simulations=100
    )
    second = compare_projections(
        table, 10_000, 200, years=2, target=15_000, n_simulations=100
    )
    pd.testing.assert_frame_equal(first, second)


def test_compare_projections_uses_the_same_draws_for_all_strategies(table):
    twins = table.loc[["balanced", "balanced"]].set_axis(["twin_a", "twin_b"])
    result = compare_projections(
        twins, 10_000, 200, years=2, target=15_000, n_simulations=100, seed=3
    )
    np.testing.assert_array_equal(result.loc["twin_a"], result.loc["twin_b"])


def test_compare_projections_more_risk_widens_the_range(comparison):
    spread = comparison["percentile_95"] - comparison["percentile_5"]
    assert spread["safe"] < spread["balanced"] < spread["risky"]


def test_compare_projections_does_not_modify_table(table):
    before = table.copy()
    compare_projections(table, 10_000, 200, years=1, target=12_000, n_simulations=10)
    pd.testing.assert_frame_equal(table, before)
