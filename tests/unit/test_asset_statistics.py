"""Unit tests for compute_asset_statistics()."""

import numpy as np
import pandas as pd
import pytest

from quantwealth.data.market_data import compute_asset_statistics


@pytest.fixture
def prices() -> pd.DataFrame:
    """Five business days of prices for three assets."""
    index = pd.date_range("2024-01-01", periods=5, freq="B")
    return pd.DataFrame(
        {
            "VT": [100.0, 101.0, 102.0, 101.0, 103.0],
            "IEF": [50.0, 51.0, 50.0, 52.0, 53.0],
            "GLD": [200.0, 198.0, 202.0, 204.0, 203.0],
        },
        index=index,
    )


def _expected_statistics(
    prices: pd.DataFrame, periods_per_year: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference computation written independently with NumPy."""
    values = prices.to_numpy(dtype=np.float64)
    returns = values[1:] / values[:-1] - 1.0
    mean = returns.mean(axis=0) * periods_per_year
    cov = np.atleast_2d(np.cov(returns, rowvar=False, ddof=1)) * periods_per_year
    vol = returns.std(axis=0, ddof=1) * np.sqrt(periods_per_year)
    return mean, cov, vol


# --- Shapes and types -------------------------------------------------------

def test_output_shapes(prices: pd.DataFrame) -> None:
    mean, cov, vol = compute_asset_statistics(prices)
    assert mean.shape == (3,)
    assert cov.shape == (3, 3)
    assert vol.shape == (3,)


def test_output_dtypes(prices: pd.DataFrame) -> None:
    for output in compute_asset_statistics(prices):
        assert isinstance(output, np.ndarray)
        assert output.dtype == np.float64


def test_integer_prices_are_accepted(prices: pd.DataFrame) -> None:
    int_prices = (prices * 10).round().astype(np.int64)
    mean, cov, vol = compute_asset_statistics(int_prices)
    assert mean.dtype == cov.dtype == vol.dtype == np.float64


# --- Numerical correctness ---------------------------------------------------

def test_hand_computed_two_asset_example() -> None:
    index = pd.date_range("2024-01-01", periods=3, freq="B")
    prices = pd.DataFrame({"A": [100.0, 110.0, 99.0], "B": [50.0, 50.0, 55.0]},
                          index=index)
    # Returns: A = [0.10, -0.10], B = [0.00, 0.10]
    mean, cov, vol = compute_asset_statistics(prices, periods_per_year=1)
    np.testing.assert_allclose(mean, [0.0, 0.05], atol=1e-12)
    # var(A) = 0.02, var(B) = 0.005, cov(A, B) = -0.01  (ddof=1)
    np.testing.assert_allclose(cov, [[0.02, -0.01], [-0.01, 0.005]], atol=1e-12)
    np.testing.assert_allclose(vol, [np.sqrt(0.02), np.sqrt(0.005)], atol=1e-12)


@pytest.mark.parametrize("periods_per_year", [1, 12, 52, 252])
def test_matches_reference_computation(
    prices: pd.DataFrame, periods_per_year: int
) -> None:
    result = compute_asset_statistics(prices, periods_per_year)
    for actual, expected in zip(result, _expected_statistics(prices, periods_per_year)):
        np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_annualization_scales_linearly_for_mean_and_covariance(
    prices: pd.DataFrame,
) -> None:
    mean_1, cov_1, vol_1 = compute_asset_statistics(prices, periods_per_year=1)
    mean_252, cov_252, vol_252 = compute_asset_statistics(prices, periods_per_year=252)
    np.testing.assert_allclose(mean_252, 252 * mean_1, rtol=1e-12)
    np.testing.assert_allclose(cov_252, 252 * cov_1, rtol=1e-12)
    np.testing.assert_allclose(vol_252, np.sqrt(252) * vol_1, rtol=1e-12)


def test_volatility_matches_covariance_diagonal(prices: pd.DataFrame) -> None:
    _, cov, vol = compute_asset_statistics(prices)
    np.testing.assert_allclose(np.sqrt(np.diag(cov)), vol, rtol=1e-12)


def test_covariance_is_symmetric_psd(prices: pd.DataFrame) -> None:
    _, cov, _ = compute_asset_statistics(prices)
    np.testing.assert_allclose(cov, cov.T, atol=1e-15)
    assert np.linalg.eigvalsh(cov).min() >= -1e-12


def test_constant_price_asset_has_zero_risk(prices: pd.DataFrame) -> None:
    prices = prices.assign(BIL=100.0)
    mean, cov, vol = compute_asset_statistics(prices)
    assert mean[-1] == 0.0
    assert vol[-1] == 0.0
    np.testing.assert_allclose(cov[-1, :], 0.0, atol=1e-15)


def test_column_order_is_preserved(prices: pd.DataFrame) -> None:
    reordered = prices[["GLD", "VT", "IEF"]]
    mean, cov, vol = compute_asset_statistics(prices)
    mean_r, cov_r, vol_r = compute_asset_statistics(reordered)
    order = [2, 0, 1]
    np.testing.assert_allclose(mean_r, mean[order], rtol=1e-12)
    np.testing.assert_allclose(vol_r, vol[order], rtol=1e-12)
    np.testing.assert_allclose(cov_r, cov[np.ix_(order, order)], rtol=1e-12)


# --- Single asset ------------------------------------------------------------

def test_single_asset_covariance_is_2d(prices: pd.DataFrame) -> None:
    mean, cov, vol = compute_asset_statistics(prices[["VT"]])
    assert mean.shape == (1,)
    assert cov.shape == (1, 1)
    assert vol.shape == (1,)
    np.testing.assert_allclose(np.sqrt(cov[0, 0]), vol[0], rtol=1e-12)


# --- Cleaning is applied -----------------------------------------------------

def test_unsorted_dates_give_same_result(prices: pd.DataFrame) -> None:
    shuffled = prices.iloc[[3, 0, 4, 1, 2]]
    for actual, expected in zip(compute_asset_statistics(shuffled),
                                compute_asset_statistics(prices)):
        np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_rows_with_nan_are_dropped(prices: pd.DataFrame) -> None:
    with_nan = prices.copy()
    with_nan.iloc[0, 1] = np.nan
    expected = compute_asset_statistics(prices.iloc[1:])
    for actual, exp in zip(compute_asset_statistics(with_nan), expected):
        np.testing.assert_allclose(actual, exp, rtol=1e-12)


def test_input_dataframe_is_not_modified(prices: pd.DataFrame) -> None:
    original = prices.copy()
    compute_asset_statistics(prices.iloc[::-1])
    compute_asset_statistics(prices)
    pd.testing.assert_frame_equal(prices, original)


def test_too_few_observations_raise(prices: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        compute_asset_statistics(prices.iloc[:2])


def test_negative_price_raises(prices: pd.DataFrame) -> None:
    bad = prices.copy()
    bad.iloc[2, 0] = -1.0
    with pytest.raises(ValueError):
        compute_asset_statistics(bad)


# --- periods_per_year validation --------------------------------------------

@pytest.mark.parametrize("periods_per_year", [0, -1, -252])
def test_non_positive_periods_raise(
    prices: pd.DataFrame, periods_per_year: int
) -> None:
    with pytest.raises(ValueError):
        compute_asset_statistics(prices, periods_per_year)


@pytest.mark.parametrize("periods_per_year", [True, False, 252.0, 252.5, "252", None])
def test_invalid_periods_type_raise(
    prices: pd.DataFrame, periods_per_year: object
) -> None:
    with pytest.raises(ValueError):
        compute_asset_statistics(prices, periods_per_year)  # type: ignore[arg-type]
