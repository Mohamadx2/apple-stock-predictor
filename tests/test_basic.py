"""Basic smoke tests."""

import pandas as pd
from src.data_fetcher import fetch_stock_data
from src.features import add_technical_indicators
from src.sentiment import analyze_text


def test_fetch_data():
    df = fetch_stock_data("AAPL", period="1mo")
    assert not df.empty
    assert "Close" in df.columns
    assert len(df) > 5


def test_technicals():
    df = fetch_stock_data("AAPL", period="3mo")
    enriched = add_technical_indicators(df)
    assert "RSI_14" in enriched.columns
    assert "SMA_20" in enriched.columns


def test_sentiment():
    assert analyze_text("Apple reports record iPhone sales") > 0
    assert analyze_text("Apple faces major lawsuit") < 0
    assert abs(analyze_text("")) < 1e-6
