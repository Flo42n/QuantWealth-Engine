"""Unit tests for backtest_portfolio()."""

import numpy as np
import pandas as pd
import pytest

from quantwealth.backtest.backtest import (
    backtest_portfolio,
    out_of_sample_backtest,
    performance_metrics,
)
from quantwealth.pipeline import analyze_prices

TICKERS = ["VT", "IEF", "GLD"]
WEIGHTS = np.array([0.5, 0.3, 0.2])
CAPITAL = 10_000.0


@pytest.fixture
def prices() -> pd.DataFrame:
    """300 business days of reproducible synthetic prices for three assets."""
    rng = np.random.default_rng(0)
    returns = rng.normal(0.0004, [0.010, 0.004, 0.008], size=(300, 3))
    index = pd.bdate_range("2020-01-01", periods=300)
    return pd.DataFrame(
        100.0 * np.cumprod(1.0 + returns, axis=0), index=index, columns=TICKERS
    )


@pytest.fixture
def small_prices() -> pd.DataFrame:
    """Hand-checkable prices: A doubles then stays, B stays then doubles."""
    index = pd.bdate_range("2024-01-01", periods=3)
    return pd.DataFrame(
        {"A": [100.0, 200.0, 200.0], "B": [100.0, 100.0, 200.0]}, index=index
    )


# --- Output format --------------------------------------------------------------


def test_returns_series_on_price_dates(prices: pd.DataFrame) -> None:
    values = backtest_portfolio(prices, WEIGHTS)
    assert isinstance(values, pd.Series)
    assert values.name == "portfolio_value"
    pd.testing.assert_index_equal(values.index, prices.index)


def test_starts_at_initial_capital(prices: pd.DataFrame) -> None:
    values = backtest_portfolio(prices, WEIGHTS, initial_capital=CAPITAL)
    assert values.iloc[0] == CAPITAL


def test_values_are_finite_and_positive(prices: pd.DataFrame) -> None:
    values = backtest_portfolio(prices, WEIGHTS, transaction_cost=0.001)
    assert np.isfinite(values).all()
    assert (values > 0).all()


def test_accepts_list_weights(prices: pd.DataFrame) -> None:
    from_list = backtest_portfolio(prices, [0.5, 0.3, 0.2])
    pd.testing.assert_series_equal(from_list, backtest_portfolio(prices, WEIGHTS))


# --- Exact values ---------------------------------------------------------------


@pytest.mark.parametrize("rebalance_every", [None, 1, 21])
def test_single_asset_follows_its_price(prices: pd.DataFrame, rebalance_every) -> None:
    values = backtest_portfolio(
        prices, [1.0, 0.0, 0.0], rebalance_every=rebalance_every, transaction_cost=0.01
    )
    expected = CAPITAL * prices["VT"] / prices["VT"].iloc[0]
    np.testing.assert_allclose(values, expected, rtol=1e-12)


def test_buy_and_hold_is_sum_of_asset_growth(prices: pd.DataFrame) -> None:
    values = backtest_portfolio(prices, WEIGHTS, rebalance_every=None)
    expected = (CAPITAL * WEIGHTS * prices / prices.iloc[0]).sum(axis=1)
    np.testing.assert_allclose(values, expected, rtol=1e-12)


def test_daily_rebalancing_compounds_weighted_return(prices: pd.DataFrame) -> None:
    values = backtest_portfolio(prices, WEIGHTS, rebalance_every=1)
    portfolio_returns = prices.pct_change().iloc[1:].to_numpy() @ WEIGHTS
    expected = CAPITAL * np.concatenate(([1.0], np.cumprod(1.0 + portfolio_returns)))
    np.testing.assert_allclose(values, expected, rtol=1e-12)


def test_hand_computed_buy_and_hold(small_prices: pd.DataFrame) -> None:
    # 50/50, no rebalancing: day 1 = 5000*2 + 5000 = 15000; day 2 = 10000 + 10000.
    values = backtest_portfolio(
        small_prices, [0.5, 0.5], initial_capital=10_000, rebalance_every=None
    )
    np.testing.assert_allclose(values, [10_000.0, 15_000.0, 20_000.0])


def test_hand_computed_rebalancing(small_prices: pd.DataFrame) -> None:
    # Rebalanced after day 1 to 7500/7500, then B doubles: 7500 + 15000 = 22500.
    values = backtest_portfolio(
        small_prices, [0.5, 0.5], initial_capital=10_000, rebalance_every=1
    )
    np.testing.assert_allclose(values, [10_000.0, 15_000.0, 22_500.0])


def test_hand_computed_transaction_cost(small_prices: pd.DataFrame) -> None:
    # Day 1: holdings 10000/5000 -> target 7500/7500, traded 2500 + 2500 = 5000.
    # Cost 1% of 5000 = 50, so 14950 is reinvested 50/50 (7475/7475).
    # Day 2: B doubles -> 7475/14950 (22425), then rebalancing again trades
    # 3737.5 + 3737.5 = 7475, cost 74.75 -> 22350.25.
    values = backtest_portfolio(
        small_prices,
        [0.5, 0.5],
        initial_capital=10_000,
        rebalance_every=1,
        transaction_cost=0.01,
    )
    np.testing.assert_allclose(values, [10_000.0, 14_950.0, 22_350.25])


# --- Rebalancing and costs -------------------------------------------------------


def test_no_rebalancing_before_first_period(prices: pd.DataFrame) -> None:
    rebalanced = backtest_portfolio(prices, WEIGHTS, rebalance_every=21)
    hold = backtest_portfolio(prices, WEIGHTS, rebalance_every=None)
    np.testing.assert_allclose(rebalanced.iloc[:22], hold.iloc[:22], rtol=1e-12)
    assert not np.isclose(rebalanced.iloc[-1], hold.iloc[-1])


def test_rebalance_period_longer_than_history_is_buy_and_hold(
    prices: pd.DataFrame,
) -> None:
    long_period = backtest_portfolio(prices, WEIGHTS, rebalance_every=10_000)
    hold = backtest_portfolio(prices, WEIGHTS, rebalance_every=None)
    pd.testing.assert_series_equal(long_period, hold)


def test_transaction_cost_lowers_final_value(prices: pd.DataFrame) -> None:
    free = backtest_portfolio(prices, WEIGHTS, rebalance_every=21)
    costly = backtest_portfolio(
        prices, WEIGHTS, rebalance_every=21, transaction_cost=0.001
    )
    assert costly.iloc[-1] < free.iloc[-1]


def test_cost_ignored_without_rebalancing(prices: pd.DataFrame) -> None:
    free = backtest_portfolio(prices, WEIGHTS, rebalance_every=None)
    costly = backtest_portfolio(
        prices, WEIGHTS, rebalance_every=None, transaction_cost=0.05
    )
    pd.testing.assert_series_equal(free, costly)


def test_value_scales_with_initial_capital(prices: pd.DataFrame) -> None:
    one = backtest_portfolio(
        prices, WEIGHTS, initial_capital=1.0, transaction_cost=0.001
    )
    many = backtest_portfolio(
        prices, WEIGHTS, initial_capital=CAPITAL, transaction_cost=0.001
    )
    np.testing.assert_allclose(many, CAPITAL * one, rtol=1e-12)


# --- Cleaning and weights tolerance ---------------------------------------------


def test_prices_are_cleaned(prices: pd.DataFrame) -> None:
    messy = prices.iloc[::-1].copy()
    messy.iloc[5, 1] = np.nan
    values = backtest_portfolio(messy, WEIGHTS)
    assert values.index.is_monotonic_increasing
    assert len(values) == len(prices) - 1


def test_input_prices_not_modified(prices: pd.DataFrame) -> None:
    original = prices.copy()
    backtest_portfolio(prices, WEIGHTS, transaction_cost=0.001)
    pd.testing.assert_frame_equal(prices, original)


def test_optimizer_dust_is_accepted(prices: pd.DataFrame) -> None:
    dusty = backtest_portfolio(prices, [0.5, -1e-17, 0.5 + 1e-16])
    clean = backtest_portfolio(prices, [0.5, 0.0, 0.5])
    np.testing.assert_allclose(dusty, clean, rtol=1e-12)


# --- Invalid inputs --------------------------------------------------------------


@pytest.mark.parametrize(
    "weights",
    [
        [[0.5, 0.3, 0.2]],  # 2-D
        [0.5, 0.5],  # too short
        [0.25, 0.25, 0.25, 0.25],  # too long
        [0.5, np.nan, 0.5],  # nan
        [0.5, np.inf, 0.5],  # inf
        [0.6, -0.1, 0.5],  # negative
        [0.5, 0.0, 0.3],  # sums to 0.8
        [0.5, 0.5, 0.5],  # sums to 1.5
    ],
)
def test_invalid_weights_raise(prices: pd.DataFrame, weights) -> None:
    with pytest.raises(ValueError):
        backtest_portfolio(prices, weights)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"initial_capital": 0.0},
        {"initial_capital": -100.0},
        {"initial_capital": np.inf},
        {"initial_capital": np.nan},
        {"transaction_cost": -0.01},
        {"transaction_cost": 1.0},
        {"transaction_cost": np.nan},
        {"rebalance_every": 0},
        {"rebalance_every": -21},
        {"rebalance_every": 21.0},
        {"rebalance_every": True},
    ],
)
def test_invalid_parameters_raise(prices: pd.DataFrame, kwargs: dict) -> None:
    with pytest.raises(ValueError):
        backtest_portfolio(prices, WEIGHTS, **kwargs)


def test_invalid_prices_raise(prices: pd.DataFrame) -> None:
    bad = prices.copy()
    bad.iloc[10, 0] = -1.0
    with pytest.raises(ValueError):
        backtest_portfolio(bad, WEIGHTS)


# --- Second hand example: A 100 -> 110 -> 121, B flat, 50/50 ----------------------


@pytest.fixture
def growth_prices() -> pd.DataFrame:
    index = pd.bdate_range("2024-01-01", periods=3)
    return pd.DataFrame(
        {"A": [100.0, 110.0, 121.0], "B": [100.0, 100.0, 100.0]}, index=index
    )


@pytest.mark.parametrize(
    "rebalance_every, cost, expected",
    [
        (None, 0.0, [10_000.0, 10_500.0, 11_050.0]),
        (1, 0.0, [10_000.0, 10_500.0, 11_025.0]),
        (1, 0.01, [10_000.0, 10_495.0, 11_014.5025]),
    ],
)
def test_growth_hand_example(
    growth_prices: pd.DataFrame, rebalance_every, cost, expected
) -> None:
    values = backtest_portfolio(
        growth_prices,
        [0.5, 0.5],
        initial_capital=10_000,
        rebalance_every=rebalance_every,
        transaction_cost=cost,
    )
    np.testing.assert_allclose(values, expected, rtol=1e-12)


# =============================================================================
# performance_metrics
# =============================================================================


def _series(values: list[float]) -> pd.Series:
    return pd.Series(values, index=pd.bdate_range("2024-01-01", periods=len(values)))


def test_metrics_keys_and_types() -> None:
    metrics = performance_metrics(_series([100.0, 101.0, 99.0, 102.0]))
    assert set(metrics) == {
        "total_return",
        "annualized_return",
        "volatility",
        "sharpe",
        "max_drawdown",
    }
    assert all(type(value) is float for value in metrics.values())


def test_total_return() -> None:
    assert performance_metrics(_series([100.0, 120.0, 90.0, 150.0]))[
        "total_return"
    ] == pytest.approx(0.5)


def test_annualized_return_doubling_in_one_year() -> None:
    values = _series(list(100.0 * 2.0 ** (np.arange(253) / 252)))
    assert performance_metrics(values)["annualized_return"] == pytest.approx(1.0)


def test_annualized_return_two_years() -> None:
    # 1.21x over 2 * 12 monthly periods -> 10% per year.
    values = _series(list(100.0 * 1.21 ** (np.arange(25) / 24)))
    metrics = performance_metrics(values, periods_per_year=12)
    assert metrics["annualized_return"] == pytest.approx(0.10)


def test_max_drawdown_hand_example() -> None:
    assert performance_metrics(_series([100.0, 120.0, 90.0, 110.0]))[
        "max_drawdown"
    ] == pytest.approx(-0.25)


def test_max_drawdown_zero_when_always_rising() -> None:
    assert (
        performance_metrics(_series([100.0, 101.0, 105.0, 110.0]))["max_drawdown"]
        == 0.0
    )


def test_constant_series_has_zero_volatility_and_nan_sharpe() -> None:
    metrics = performance_metrics(_series([100.0, 100.0, 100.0]))
    assert metrics["volatility"] == 0.0
    assert np.isnan(metrics["sharpe"])
    assert metrics["total_return"] == 0.0
    assert metrics["max_drawdown"] == 0.0


def test_volatility_and_sharpe_formulas() -> None:
    v = np.array([100.0, 102.0, 101.0, 104.0, 103.0])
    returns = v[1:] / v[:-1] - 1
    vol = returns.std(ddof=1) * np.sqrt(252)
    metrics = performance_metrics(_series(list(v)), risk_free_rate=0.02)
    assert metrics["volatility"] == pytest.approx(vol)
    assert metrics["sharpe"] == pytest.approx((returns.mean() * 252 - 0.02) / vol)


def test_metrics_on_backtest_output(prices: pd.DataFrame) -> None:
    values = backtest_portfolio(prices, WEIGHTS)
    metrics = performance_metrics(values)
    assert metrics["total_return"] == pytest.approx(values.iloc[-1] / CAPITAL - 1)
    assert -1.0 < metrics["max_drawdown"] <= 0.0
    assert metrics["volatility"] > 0


@pytest.mark.parametrize(
    "values",
    [
        [100.0, 101.0, 102.0],  # plain list, not a Series
        _series([100.0, 101.0]),  # too short
        _series([100.0, np.nan, 102.0]),  # nan
        _series([100.0, np.inf, 102.0]),  # inf
        _series([100.0, 0.0, 102.0]),  # zero
        _series([100.0, -5.0, 102.0]),  # negative
    ],
)
def test_metrics_invalid_values_raise(values) -> None:
    with pytest.raises(ValueError):
        performance_metrics(values)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"risk_free_rate": np.nan},
        {"risk_free_rate": np.inf},
        {"periods_per_year": 0},
        {"periods_per_year": -12},
        {"periods_per_year": 252.0},
        {"periods_per_year": True},
    ],
)
def test_metrics_invalid_parameters_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        performance_metrics(_series([100.0, 101.0, 102.0]), **kwargs)


# =============================================================================
# out_of_sample_backtest
# =============================================================================

SPLIT = "2020-09-01"  # roughly in the middle of the 300-day fixture
STRATEGIES = ["min_variance", "max_sharpe"] + [f"profile_{i}" for i in range(1, 6)]
OOS_COLUMNS = [
    "expected_return",
    "expected_volatility",
    "total_return",
    "annualized_return",
    "volatility",
    "sharpe",
    "max_drawdown",
]


def test_oos_table_structure(prices: pd.DataFrame) -> None:
    table = out_of_sample_backtest(prices, SPLIT, 0.01)
    assert list(table.index) == STRATEGIES
    assert list(table.columns) == OOS_COLUMNS
    assert all(dtype == np.float64 for dtype in table.dtypes)


def test_oos_expected_values_come_from_training_only(prices: pd.DataFrame) -> None:
    train = prices.loc[prices.index < pd.Timestamp(SPLIT)]
    expected = analyze_prices(train, 0.01)
    table = out_of_sample_backtest(prices, SPLIT, 0.01)
    np.testing.assert_allclose(table["expected_return"], expected["return"], rtol=1e-12)
    np.testing.assert_allclose(
        table["expected_volatility"], expected["volatility"], rtol=1e-12
    )


def test_oos_realized_values_come_from_test_only(prices: pd.DataFrame) -> None:
    split = pd.Timestamp(SPLIT)
    train = prices.loc[prices.index < split]
    test = prices.loc[prices.index >= split]
    weights = analyze_prices(train, 0.01).loc["profile_3", TICKERS].to_numpy()
    values = backtest_portfolio(
        test, weights, rebalance_every=21, transaction_cost=0.002
    )
    expected = performance_metrics(values, 0.01)

    table = out_of_sample_backtest(prices, SPLIT, 0.01, transaction_cost=0.002)

    for key, value in expected.items():
        assert table.loc["profile_3", key] == pytest.approx(value, rel=1e-12)


def test_oos_test_period_does_not_influence_weights(prices: pd.DataFrame) -> None:
    # Changing prices after the split must not change the "expected" columns.
    shocked = prices.copy()
    after = shocked.index >= pd.Timestamp(SPLIT)
    # A steady slide (not a constant factor, which would leave returns unchanged).
    shocked.loc[after, "VT"] = shocked.loc[after, "VT"] * np.linspace(
        1.0, 0.5, after.sum()
    )
    base = out_of_sample_backtest(prices, SPLIT, 0.01)
    moved = out_of_sample_backtest(shocked, SPLIT, 0.01)
    pd.testing.assert_series_equal(base["expected_return"], moved["expected_return"])
    assert not np.allclose(base["total_return"], moved["total_return"])


def test_oos_passes_max_weights(prices: pd.DataFrame) -> None:
    capped = out_of_sample_backtest(prices, SPLIT, 0.01, max_weights=np.full(3, 0.5))
    uncapped = out_of_sample_backtest(prices, SPLIT, 0.01)
    train = prices.loc[prices.index < pd.Timestamp(SPLIT)]
    expected = analyze_prices(train, 0.01, max_weights=np.full(3, 0.5))
    np.testing.assert_allclose(
        capped["expected_return"], expected["return"], rtol=1e-12
    )
    assert not np.allclose(capped["expected_return"], uncapped["expected_return"])


def test_oos_split_is_applied_after_cleaning(prices: pd.DataFrame) -> None:
    shuffled = prices.sample(frac=1.0, random_state=0)
    pd.testing.assert_frame_equal(
        out_of_sample_backtest(shuffled, SPLIT, 0.01),
        out_of_sample_backtest(prices, SPLIT, 0.01),
    )


@pytest.mark.parametrize(
    "split_date", ["2019-01-01", "2030-01-01", "2020-01-02", "2021-02-24"]
)
def test_oos_split_leaving_too_few_dates_raises(
    prices: pd.DataFrame, split_date: str
) -> None:
    with pytest.raises(ValueError):
        out_of_sample_backtest(prices, split_date, 0.01)
