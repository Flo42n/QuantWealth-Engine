"""Unit tests for simulate_wealth() and summarize_simulation()."""

import numpy as np
import pytest

from quantwealth.simulation.monte_carlo import simulate_wealth, summarize_simulation

STATS_KEYS = {"mean", "percentile_5", "median", "percentile_95"}


def _compound_value(
    initial: float, contribution: float, annual_return: float, months: int
) -> float:
    """Closed-form wealth with a constant monthly return (no risk)."""
    m = annual_return / 12
    if m == 0:
        return initial + contribution * months
    growth = (1 + m) ** months
    return initial * growth + contribution * (growth - 1) / m


@pytest.fixture
def paths() -> np.ndarray:
    """20 years, 10,000 € + 200 €/month, 9.5% / 11.6% (profile_3), fixed seed."""
    return simulate_wealth(10_000, 200, 0.095, 0.116, years=20,
                           n_simulations=10_000, seed=0)


# =============================================================================
# simulate_wealth
# =============================================================================

# --- Shape and basic structure ---------------------------------------------

@pytest.mark.parametrize("years, n_sims", [(1, 1), (1, 50), (5, 200), (20, 10)])
def test_shape(years: int, n_sims: int) -> None:
    wealth = simulate_wealth(1_000, 100, 0.07, 0.15, years, n_sims, seed=1)
    assert wealth.shape == (n_sims, years * 12 + 1)
    assert wealth.dtype == np.float64


def test_default_number_of_simulations() -> None:
    assert simulate_wealth(1_000, 0, 0.05, 0.1, years=1, seed=0).shape[0] == 10_000


def test_first_column_is_initial_capital(paths: np.ndarray) -> None:
    np.testing.assert_array_equal(paths[:, 0], 10_000.0)


def test_all_values_finite(paths: np.ndarray) -> None:
    assert np.isfinite(paths).all()


# --- Deterministic case (volatility = 0) -----------------------------------

@pytest.mark.parametrize(
    "initial, contribution, annual_return, years",
    [
        (10_000, 200, 0.095, 20),
        (10_000, 300, 0.12, 1),
        (0, 500, 0.06, 10),
        (50_000, 0, 0.04, 30),
        (1_000, 100, 0.0, 5),
        (10_000, 100, -0.03, 10),
    ],
)
def test_zero_volatility_matches_compound_interest(
    initial: float, contribution: float, annual_return: float, years: int
) -> None:
    wealth = simulate_wealth(initial, contribution, annual_return, 0.0, years,
                             n_simulations=3, seed=0)
    expected = _compound_value(initial, contribution, annual_return, years * 12)
    np.testing.assert_allclose(wealth[:, -1], expected, rtol=1e-12)


def test_zero_volatility_whole_path_matches(paths: np.ndarray) -> None:
    wealth = simulate_wealth(10_000, 200, 0.095, 0.0, years=2, n_simulations=2)
    expected = [_compound_value(10_000, 200, 0.095, t) for t in range(25)]
    np.testing.assert_allclose(wealth[0], expected, rtol=1e-12)
    np.testing.assert_array_equal(wealth[0], wealth[1])


def test_known_example_value() -> None:
    wealth = simulate_wealth(10_000, 200, 0.095, 0.0, years=20, n_simulations=1)
    assert wealth[0, -1] == pytest.approx(208_745.32, abs=0.01)


def test_no_return_no_risk_sums_contributions() -> None:
    wealth = simulate_wealth(1_000, 100, 0.0, 0.0, years=2, n_simulations=1)
    np.testing.assert_allclose(wealth[0], 1_000 + 100 * np.arange(25))


def test_nothing_invested_stays_zero() -> None:
    wealth = simulate_wealth(0, 0, 0.08, 0.2, years=5, n_simulations=100, seed=0)
    np.testing.assert_array_equal(wealth, 0.0)


# --- Randomness and reproducibility ----------------------------------------

def test_same_seed_gives_same_paths() -> None:
    a = simulate_wealth(10_000, 200, 0.08, 0.15, 10, 500, seed=123)
    b = simulate_wealth(10_000, 200, 0.08, 0.15, 10, 500, seed=123)
    np.testing.assert_array_equal(a, b)


def test_different_seeds_give_different_paths() -> None:
    a = simulate_wealth(10_000, 200, 0.08, 0.15, 10, 500, seed=1)
    b = simulate_wealth(10_000, 200, 0.08, 0.15, 10, 500, seed=2)
    assert not np.array_equal(a, b)


def test_paths_differ_from_each_other(paths: np.ndarray) -> None:
    assert np.unique(paths[:, -1]).size == paths.shape[0]


# --- Statistical properties ----------------------------------------------

def test_mean_matches_deterministic_value(paths: np.ndarray) -> None:
    # Returns are independent with mean mu/12, so E[W_T] equals the
    # deterministic compound value. 10,000 paths give ~1% precision.
    expected = _compound_value(10_000, 200, 0.095, 240)
    assert paths[:, -1].mean() == pytest.approx(expected, rel=0.02)


def test_median_below_mean(paths: np.ndarray) -> None:
    # Volatility drag: the distribution of final wealth is right-skewed.
    final = paths[:, -1]
    assert np.median(final) < final.mean()


def test_monthly_returns_have_expected_moments() -> None:
    # Without contributions, W[t+1] / W[t] - 1 recovers the drawn returns.
    wealth = simulate_wealth(1_000, 0, 0.12, 0.24, years=50,
                             n_simulations=2_000, seed=7)
    monthly = wealth[:, 1:] / wealth[:, :-1] - 1
    assert monthly.mean() == pytest.approx(0.12 / 12, abs=5e-4)
    assert monthly.std(ddof=1) == pytest.approx(0.24 / np.sqrt(12), rel=0.01)


def test_more_volatility_widens_distribution() -> None:
    low = simulate_wealth(10_000, 200, 0.08, 0.05, 20, 5_000, seed=0)[:, -1]
    high = simulate_wealth(10_000, 200, 0.08, 0.25, 20, 5_000, seed=0)[:, -1]
    spread = lambda x: np.percentile(x, 95) - np.percentile(x, 5)  # noqa: E731
    assert spread(high) > spread(low)


def test_higher_contribution_increases_wealth() -> None:
    low = simulate_wealth(10_000, 100, 0.08, 0.15, 10, 1_000, seed=0)
    high = simulate_wealth(10_000, 300, 0.08, 0.15, 10, 1_000, seed=0)
    assert (high[:, -1] > low[:, -1]).all()


# --- Input validation -------------------------------------------------------

VALID = dict(initial_capital=10_000, monthly_contribution=200,
             expected_return=0.08, volatility=0.15, years=10)


@pytest.mark.parametrize(
    "override",
    [
        {"initial_capital": -1.0},
        {"initial_capital": np.inf},
        {"initial_capital": np.nan},
        {"monthly_contribution": -100},
        {"monthly_contribution": np.inf},
        {"volatility": -0.1},
        {"volatility": np.nan},
        {"expected_return": np.inf},
        {"expected_return": np.nan},
        {"years": 0},
        {"years": -5},
        {"years": 2.5},
        {"years": True},
        {"n_simulations": 0},
        {"n_simulations": 100.0},
        {"n_simulations": False},
    ],
)
def test_invalid_inputs_raise(override: dict) -> None:
    with pytest.raises(ValueError):
        simulate_wealth(**{**VALID, **override})


def test_negative_expected_return_is_allowed() -> None:
    wealth = simulate_wealth(**{**VALID, "expected_return": -0.05}, seed=0)
    assert wealth.shape == (10_000, 121)


# =============================================================================
# summarize_simulation
# =============================================================================

def test_summary_keys_without_target(paths: np.ndarray) -> None:
    assert set(summarize_simulation(paths)) == STATS_KEYS


def test_summary_keys_with_target(paths: np.ndarray) -> None:
    summary = summarize_simulation(paths, target=200_000)
    assert set(summary) == STATS_KEYS | {"probability_target"}


def test_summary_values_are_python_floats(paths: np.ndarray) -> None:
    for value in summarize_simulation(paths, target=200_000).values():
        assert type(value) is float


def test_summary_matches_numpy(paths: np.ndarray) -> None:
    final = paths[:, -1]
    summary = summarize_simulation(paths, target=200_000)
    assert summary["mean"] == pytest.approx(final.mean())
    assert summary["median"] == pytest.approx(np.median(final))
    assert summary["percentile_5"] == pytest.approx(np.percentile(final, 5))
    assert summary["percentile_95"] == pytest.approx(np.percentile(final, 95))
    assert summary["probability_target"] == pytest.approx((final >= 200_000).mean())


def test_summary_reference_values(paths: np.ndarray) -> None:
    summary = summarize_simulation(paths, target=200_000)
    assert summary["median"] == pytest.approx(192_190, rel=1e-3)
    assert summary["percentile_5"] == pytest.approx(101_697, rel=1e-3)
    assert summary["percentile_95"] == pytest.approx(375_196, rel=1e-3)
    assert summary["probability_target"] == pytest.approx(0.459, abs=0.005)


def test_percentiles_are_ordered(paths: np.ndarray) -> None:
    s = summarize_simulation(paths)
    assert s["percentile_5"] <= s["median"] <= s["percentile_95"]


def test_hand_computed_summary() -> None:
    wealth = np.array([[100.0, 110.0], [100.0, 90.0], [100.0, 130.0], [100.0, 70.0]])
    s = summarize_simulation(wealth, target=100.0)
    assert s["mean"] == pytest.approx(100.0)
    assert s["median"] == pytest.approx(100.0)
    assert s["probability_target"] == pytest.approx(0.5)


def test_only_last_column_is_used() -> None:
    wealth = np.array([[1e9, 10.0], [-1e9, 20.0]])
    s = summarize_simulation(wealth, target=15.0)
    assert s["mean"] == pytest.approx(15.0)
    assert s["probability_target"] == pytest.approx(0.5)


@pytest.mark.parametrize("target, expected", [(1.0, 1.0), (1e12, 0.0)])
def test_probability_bounds(paths: np.ndarray, target: float, expected: float) -> None:
    assert summarize_simulation(paths, target)["probability_target"] == expected


def test_probability_decreases_with_target(paths: np.ndarray) -> None:
    probs = [summarize_simulation(paths, t)["probability_target"]
             for t in (100_000, 200_000, 300_000, 400_000)]
    assert probs == sorted(probs, reverse=True)


def test_target_reached_exactly_counts() -> None:
    wealth = np.array([[1.0, 50.0], [1.0, 100.0]])
    assert summarize_simulation(wealth, target=100.0)["probability_target"] == 0.5


def test_single_path() -> None:
    wealth = np.array([[100.0, 105.0, 120.0]])
    s = summarize_simulation(wealth)
    assert s["mean"] == s["median"] == s["percentile_5"] == s["percentile_95"] == 120.0


def test_accepts_nested_list() -> None:
    s = summarize_simulation([[100.0, 110.0], [100.0, 130.0]])
    assert s["mean"] == pytest.approx(120.0)


def test_input_is_not_modified(paths: np.ndarray) -> None:
    original = paths.copy()
    summarize_simulation(paths, target=200_000)
    np.testing.assert_array_equal(paths, original)


@pytest.mark.parametrize("target", [0.0, -1.0, np.inf, -np.inf, np.nan])
def test_invalid_target_raises(paths: np.ndarray, target: float) -> None:
    with pytest.raises(ValueError):
        summarize_simulation(paths, target)


@pytest.mark.parametrize(
    "wealth",
    [
        np.array([100.0, 110.0, 120.0]),     # 1-D
        np.zeros((0, 5)),                     # no path
        np.zeros((5, 1)),                     # no simulated month
        np.zeros((2, 3, 4)),                  # 3-D
    ],
)
def test_invalid_wealth_shape_raises(wealth: np.ndarray) -> None:
    with pytest.raises(ValueError):
        summarize_simulation(wealth)

@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_wealth_raises(bad: float) -> None:
    wealth = np.array([[10_000.0, 20_000.0], [10_000.0, bad]])
    with pytest.raises(ValueError):
        summarize_simulation(wealth, target=15_000)