"""Feature engineering for the stock prediction model."""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add common technical indicators to an OHLCV dataframe.
    Expects columns: Date, Open, High, Low, Close, Volume
    """
    df = df.copy().sort_values("Date").reset_index(drop=True)

    # Returns
    df["Return"] = df["Close"].pct_change()
    df["LogReturn"] = np.log(df["Close"] / df["Close"].shift(1))

    # Simple Moving Averages
    for window in (5, 10, 20):
        df[f"SMA_{window}"] = df["Close"].rolling(window).mean()
        df[f"SMA_{window}_ratio"] = df["Close"] / df[f"SMA_{window}"]

    # Exponential Moving Average
    df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()
    df["EMA_26"] = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = df["EMA_12"] - df["EMA_26"]

    # RSI (14)
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    df["RSI_14"] = 100 - (100 / (1 + rs))

    # Volume features
    df["Volume_Change"] = df["Volume"].pct_change()
    df["Volume_SMA_10"] = df["Volume"].rolling(10).mean()
    df["Volume_Ratio"] = df["Volume"] / df["Volume_SMA_10"]

    # Volatility
    df["Volatility_10"] = df["Return"].rolling(10).std()

    # High-Low range
    df["HL_Range"] = (df["High"] - df["Low"]) / df["Close"]

    return df


def build_feature_matrix(
    df: pd.DataFrame,
    sentiment_score: float = 0.0,
    target_col: str = "Next_Return",
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Create the final feature matrix X and target y.

    Target = next day's percentage return.
    Sentiment is added as a constant feature for the whole period
    (in a production system you would compute rolling news sentiment).
    """
    df = add_technical_indicators(df)

    # Target: next-day return
    df[target_col] = df["Return"].shift(-1)

    # Select features
    feature_cols = [
        "Return", "LogReturn",
        "SMA_5_ratio", "SMA_10_ratio", "SMA_20_ratio",
        "MACD", "RSI_14",
        "Volume_Change", "Volume_Ratio",
        "Volatility_10", "HL_Range",
    ]

    # Add sentiment as a feature (same value for all rows in this simple version)
    df["News_Sentiment"] = sentiment_score
    feature_cols.append("News_Sentiment")

    # Drop rows with NaNs created by indicators / shift
    clean = df.dropna(subset=feature_cols + [target_col]).copy()

    X = clean[feature_cols]
    y = clean[target_col]

    logger.info("Feature matrix shape: %s", X.shape)
    return X, y, clean
