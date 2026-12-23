"""Unit tests for compare_portfolios()."""

import numpy as np
import pandas as pd
import pytest

from quantwealth.portfolio.analysis import compare_portfolios
from quantwealth.portfolio.metrics import (
    portfolio_return,
    portfolio_volatility,
    sharpe_ratio,
)

TICKERS = ["A", "B", "C"]
RISK_FREE_RATE = 0.02
STRATEGIES = [
    "min_variance",
    "max_sharpe",
    "profile_1",
    "profile_2",
    "profile_3",
    "profile_4",
    "profile_5",
]
METRICS = ["return", "volatility", "sharpe"]


@pytest.fixture
def expected_returns() -> np.ndarray:
    return np.array([0.10, 0.03, 0.07])


@pytest.fixture
def covariance() -> np.ndarray:
    vol = np.array([0.18, 0.06, 0.15])
    corr = np.array(
        [
            [1.0, -0.2, 0.1],
            [-0.2, 1.0, 0.3],
            [0.1, 0.3, 1.0],
        ]
    )
    return corr * np.outer(vol, vol)


@pytest.fixture
def table(expected_returns: np.ndarray, covariance: np.ndarray) -> pd.DataFrame:
    return compare_portfolios(expected_returns, covariance, TICKERS, RISK_FREE_RATE)


# --- Structure ---------------------------------------------------------------


def test_returns_dataframe(table: pd.DataFrame) -> None:
    assert isinstance(table, pd.DataFrame)


def test_rows_are_strategies_in_order(table: pd.DataFrame) -> None:
    assert table.index.tolist() == STRATEGIES


def test_columns_are_tickers_then_metrics(table: pd.DataFrame) -> None:
    assert table.columns.tolist() == TICKERS + METRICS


def test_shape(table: pd.DataFrame) -> None:
    assert table.shape == (len(STRATEGIES), len(TICKERS) + len(METRICS))


def test_all_values_are_finite_floats(table: pd.DataFrame) -> None:
    values = table.to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(values))


# --- Weights -----------------------------------------------------------------


def test_weights_sum_to_one(table: pd.DataFrame) -> None:
    np.testing.assert_allclose(table[TICKERS].sum(axis=1), 1.0, atol=1e-8)


def test_weights_are_long_only(table: pd.DataFrame) -> None:
    assert (table[TICKERS] >= -1e-8).all().all()


def test_max_weights_are_respected(
    expected_returns: np.ndarray, covariance: np.ndarray
) -> None:
    caps = np.full(3, 0.5)
    table = compare_portfolios(
        expected_returns, covariance, TICKERS, RISK_FREE_RATE, max_weights=caps
    )
    assert (table[TICKERS] <= 0.5 + 1e-8).all().all()
    np.testing.assert_allclose(table[TICKERS].sum(axis=1), 1.0, atol=1e-8)


# --- Metrics -----------------------------------------------------------------


def test_metrics_match_metrics_module(
    table: pd.DataFrame, expected_returns: np.ndarray, covariance: np.ndarray
) -> None:
    for name in STRATEGIES:
        weights = table.loc[name, TICKERS].to_numpy(dtype=np.float64)
        ret = portfolio_return(weights, expected_returns)
        vol = portfolio_volatility(weights, covariance)
        assert table.loc[name, "return"] == pytest.approx(ret, rel=1e-12)
        assert table.loc[name, "volatility"] == pytest.approx(vol, rel=1e-12)
        assert table.loc[name, "sharpe"] == pytest.approx(
            sharpe_ratio(ret, vol, RISK_FREE_RATE), rel=1e-12
        )


def test_max_sharpe_has_highest_sharpe(table: pd.DataFrame) -> None:
    assert table["sharpe"].max() == pytest.approx(
        table.loc["max_sharpe", "sharpe"], abs=1e-6
    )


def test_min_variance_has_lowest_volatility(table: pd.DataFrame) -> None:
    assert table["volatility"].min() == pytest.approx(
        table.loc["min_variance", "volatility"], abs=1e-6
    )


def test_higher_profile_takes_more_risk_for_more_return(table: pd.DataFrame) -> None:
    profiles = table.loc[[f"profile_{i}" for i in range(1, 6)]]
    assert np.all(np.diff(profiles["volatility"]) >= -1e-8)
    assert np.all(np.diff(profiles["return"]) >= -1e-8)


# --- Inputs ------------------------------------------------------------------


def test_inputs_are_not_modified(
    expected_returns: np.ndarray, covariance: np.ndarray
) -> None:
    mu_copy, cov_copy, tickers_copy = (
        expected_returns.copy(),
        covariance.copy(),
        TICKERS.copy(),
    )
    compare_portfolios(expected_returns, covariance, TICKERS, RISK_FREE_RATE)
    np.testing.assert_array_equal(expected_returns, mu_copy)
    np.testing.assert_array_equal(covariance, cov_copy)
    assert TICKERS == tickers_copy


@pytest.mark.parametrize("tickers", [["A", "B"], ["A", "B", "C", "D"], []])
def test_ticker_count_mismatch_raises(
    expected_returns: np.ndarray, covariance: np.ndarray, tickers: list[str]
) -> None:
    with pytest.raises(ValueError):
        compare_portfolios(expected_returns, covariance, tickers, RISK_FREE_RATE)


def test_duplicate_tickers_raise(
    expected_returns: np.ndarray, covariance: np.ndarray
) -> None:
    with pytest.raises(ValueError):
        compare_portfolios(
            expected_returns, covariance, ["A", "A", "C"], RISK_FREE_RATE
        )


def test_wrong_max_weights_shape_raises(
    expected_returns: np.ndarray, covariance: np.ndarray
) -> None:
    with pytest.raises(ValueError):
        compare_portfolios(
            expected_returns,
            covariance,
            TICKERS,
            RISK_FREE_RATE,
            max_weights=np.ones(2),
        )
