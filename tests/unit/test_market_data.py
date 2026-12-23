"""Tests for quantwealth.data.market_data (no internet needed)."""

import numpy as np
import pandas as pd
import pytest

from quantwealth.data import market_data
from quantwealth.data.market_data import clean_prices, download_prices

START, END = "2024-01-01", "2024-01-31"


# --- clean_prices -------------------------------------------------------------


@pytest.fixture
def prices():
    return pd.DataFrame(
        {"VT": [100.0, 101.0, 102.0, 103.0], "BIL": [50.0, 50.1, 50.2, 50.3]},
        index=pd.bdate_range(START, periods=4),
    )


def test_clean_keeps_valid_prices_unchanged(prices):
    pd.testing.assert_frame_equal(clean_prices(prices), prices, check_freq=False)


def test_clean_sorts_dates(prices):
    result = clean_prices(prices.iloc[::-1])
    pd.testing.assert_frame_equal(result, prices, check_freq=False)


def test_clean_drops_dates_with_any_missing_price(prices):
    prices.loc[prices.index[1], "BIL"] = np.nan
    result = clean_prices(prices)
    assert list(result.index) == [prices.index[0], prices.index[2], prices.index[3]]


def test_clean_does_not_modify_input(prices):
    prices = prices.iloc[::-1].copy()
    prices.iloc[0, 0] = np.nan
    before = prices.copy()
    clean_prices(prices)
    pd.testing.assert_frame_equal(prices, before)


@pytest.mark.parametrize("bad", [0.0, -1.0, np.inf, -np.inf])
def test_clean_rejects_impossible_prices(prices, bad):
    prices.iloc[1, 0] = bad
    with pytest.raises(ValueError):
        clean_prices(prices)


def test_clean_rejects_empty_prices():
    with pytest.raises(ValueError):
        clean_prices(pd.DataFrame())


def test_clean_rejects_index_without_dates(prices):
    with pytest.raises(ValueError):
        clean_prices(prices.reset_index(drop=True))


def test_clean_rejects_missing_date(prices):
    prices.index = pd.DatetimeIndex([*prices.index[:3], pd.NaT])
    with pytest.raises(ValueError):
        clean_prices(prices)


def test_clean_rejects_duplicate_dates(prices):
    with pytest.raises(ValueError):
        clean_prices(pd.concat([prices, prices.iloc[[0]]]))


def test_clean_rejects_duplicate_assets(prices):
    prices.columns = ["VT", "VT"]
    with pytest.raises(ValueError):
        clean_prices(prices)


def test_clean_needs_three_complete_rows(prices):
    assert len(clean_prices(prices.iloc[:3])) == 3
    prices.iloc[[0, 1], 0] = np.nan
    with pytest.raises(ValueError):
        clean_prices(prices)


# --- download_prices (yfinance is replaced by a fake) -------------------------


@pytest.fixture
def fake_yahoo(monkeypatch):
    """Replace yf.download: set .data to choose the answer, read .calls after."""

    class FakeYahoo:
        def __init__(self):
            self.calls = []
            columns = pd.MultiIndex.from_product([["Close", "Volume"], ["BIL", "VT"]])
            self.data = pd.DataFrame(
                [[50.0, 100.0, 7, 8], [50.1, 101.0, 7, 8], [50.2, 102.0, 7, 8]],
                index=pd.bdate_range(START, periods=3),
                columns=columns,
            )

        def download(self, **kwargs):
            self.calls.append(kwargs)
            return self.data

    fake = FakeYahoo()
    monkeypatch.setattr(market_data.yf, "download", fake.download)
    return fake


def test_download_returns_close_prices_in_requested_order(fake_yahoo):
    result = download_prices(["VT", "BIL"], START, END)
    assert list(result.columns) == ["VT", "BIL"]
    assert result["VT"].tolist() == [100.0, 101.0, 102.0]
    assert result["BIL"].tolist() == [50.0, 50.1, 50.2]


def test_download_cleans_ticker_names(fake_yahoo):
    result = download_prices([" vt ", "bil"], START, END)
    assert list(result.columns) == ["VT", "BIL"]
    assert fake_yahoo.calls[0]["tickers"] == ["VT", "BIL"]


def test_download_asks_for_adjusted_prices_and_dates(fake_yahoo):
    download_prices(["VT", "BIL"], START, END)
    (call,) = fake_yahoo.calls
    assert call["auto_adjust"] is True
    assert (call["start"], call["end"]) == (START, END)


@pytest.mark.parametrize("tickers", ["VT", [], ["VT", 3], ["VT", "  "], ["VT", "vt"]])
def test_download_rejects_bad_tickers_without_calling_yahoo(fake_yahoo, tickers):
    with pytest.raises(ValueError):
        download_prices(tickers, START, END)
    assert fake_yahoo.calls == []


@pytest.mark.parametrize(
    ("start", "end"),
    [(END, START), (START, START), ("01/01/2024", END), (START, "2024-02-31")],
)
def test_download_rejects_bad_dates_without_calling_yahoo(fake_yahoo, start, end):
    with pytest.raises(ValueError):
        download_prices(["VT"], start, end)
    assert fake_yahoo.calls == []


@pytest.mark.parametrize("answer", [None, pd.DataFrame()])
def test_download_rejects_empty_answer(fake_yahoo, answer):
    fake_yahoo.data = answer
    with pytest.raises(ValueError):
        download_prices(["VT"], START, END)


def test_download_rejects_answer_without_close(fake_yahoo):
    fake_yahoo.data = fake_yahoo.data[["Volume"]]
    with pytest.raises(ValueError):
        download_prices(["VT"], START, END)


def test_download_names_missing_ticker(fake_yahoo):
    with pytest.raises(ValueError, match="GLD"):
        download_prices(["VT", "GLD"], START, END)


def test_download_names_ticker_without_any_price(fake_yahoo):
    fake_yahoo.data[("Close", "BIL")] = np.nan
    with pytest.raises(ValueError, match="BIL"):
        download_prices(["VT", "BIL"], START, END)
