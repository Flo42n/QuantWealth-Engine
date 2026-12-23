"""Unit tests for the pipeline: analyze_prices() and analyze_tickers()."""

import numpy as np
import pandas as pd
import pytest

from quantwealth.pipeline import analyze_prices, analyze_tickers

TICKERS = ["VT", "IEF", "GLD"]
STRATEGIES = ["min_variance", "max_sharpe"] + [f"profile_{i}" for i in range(1, 6)]
METRICS = ["return", "volatility", "sharpe"]
RISK_FREE_RATE = 0.02


@pytest.fixture
def prices() -> pd.DataFrame:
    """One year of reproducible synthetic daily prices for three assets."""
    rng = np.random.default_rng(42)
    index = pd.bdate_range("2023-01-02", periods=252)
    returns = rng.normal(
        loc=[0.0004, 0.0001, 0.0003], scale=[0.010, 0.004, 0.008], size=(252, 3)
    )
    return pd.DataFrame(
        100.0 * np.cumprod(1.0 + returns, axis=0), index=index, columns=TICKERS
    )


# --- analyze_prices ----------------------------------------------------------


def test_analyze_prices_returns_full_table(prices: pd.DataFrame) -> None:
    table = analyze_prices(prices, RISK_FREE_RATE)
    assert isinstance(table, pd.DataFrame)
    assert list(table.index) == STRATEGIES
    assert list(table.columns) == TICKERS + METRICS


def test_analyze_prices_weights_sum_to_one(prices: pd.DataFrame) -> None:
    table = analyze_prices(prices, RISK_FREE_RATE)
    np.testing.assert_allclose(table[TICKERS].sum(axis=1), 1.0, atol=1e-6)


def test_analyze_prices_uses_price_column_order(prices: pd.DataFrame) -> None:
    reordered = prices[["GLD", "VT", "IEF"]]
    table = analyze_prices(reordered, RISK_FREE_RATE)
    assert list(table.columns[:3]) == ["GLD", "VT", "IEF"]


def test_analyze_prices_passes_periods_per_year(prices: pd.DataFrame) -> None:
    daily = analyze_prices(prices, 0.0, periods_per_year=252)
    yearly = analyze_prices(prices, 0.0, periods_per_year=1)
    # Annual figures scale linearly in return, as sqrt in volatility.
    np.testing.assert_allclose(
        daily.loc["min_variance", "return"],
        252 * yearly.loc["min_variance", "return"],
        rtol=1e-6,
    )


def test_analyze_prices_passes_max_weights(prices: pd.DataFrame) -> None:
    table = analyze_prices(prices, RISK_FREE_RATE, max_weights=np.full(3, 0.5))
    assert (table[TICKERS] <= 0.5 + 1e-6).all().all()


def test_analyze_prices_rejects_bad_prices(prices: pd.DataFrame) -> None:
    bad = prices.copy()
    bad.iloc[10, 0] = -1.0
    with pytest.raises(ValueError):
        analyze_prices(bad, RISK_FREE_RATE)


# --- analyze_tickers (download replaced, no internet) -----------------------


def test_analyze_tickers_uses_downloaded_prices(
    monkeypatch: pytest.MonkeyPatch, prices: pd.DataFrame
) -> None:
    calls = []

    def fake_download(tickers: list[str], start: str, end: str) -> pd.DataFrame:
        calls.append((tickers, start, end))
        return prices

    monkeypatch.setattr("quantwealth.pipeline.download_prices", fake_download)

    table = analyze_tickers(
        ["vt", "ief", "gld"], "2023-01-01", "2024-01-01", RISK_FREE_RATE
    )

    assert calls == [(["vt", "ief", "gld"], "2023-01-01", "2024-01-01")]
    assert list(table.columns) == TICKERS + METRICS
    pd.testing.assert_frame_equal(table, analyze_prices(prices, RISK_FREE_RATE))


def test_analyze_tickers_forwards_options(
    monkeypatch: pytest.MonkeyPatch, prices: pd.DataFrame
) -> None:
    monkeypatch.setattr(
        "quantwealth.pipeline.download_prices", lambda tickers, start, end: prices
    )
    caps = np.full(3, 0.5)

    table = analyze_tickers(
        TICKERS,
        "2023-01-01",
        "2024-01-01",
        RISK_FREE_RATE,
        periods_per_year=12,
        max_weights=caps,
    )
    expected = analyze_prices(
        prices, RISK_FREE_RATE, periods_per_year=12, max_weights=caps
    )

    pd.testing.assert_frame_equal(table, expected)


def test_analyze_tickers_propagates_download_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_download(tickers: list[str], start: str, end: str) -> pd.DataFrame:
        raise ValueError("Failed to download market data.")

    monkeypatch.setattr("quantwealth.pipeline.download_prices", failing_download)

    with pytest.raises(ValueError, match="Failed to download"):
        analyze_tickers(TICKERS, "2023-01-01", "2024-01-01", RISK_FREE_RATE)
