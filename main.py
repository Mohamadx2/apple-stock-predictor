#!/usr/bin/env python3
"""
Apple Stock Price Predictor – CLI entry point.

Usage examples:
  python main.py --days 180 --predict
  python main.py --period 6mo --save-model
"""

from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from src.data_fetcher import fetch_stock_data, get_recent_news
from src.features import build_feature_matrix
from src.model import (
    feature_importance,
    predict_next_return,
    save_model,
    train_model,
)
from src.sentiment import average_sentiment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("aapl-predictor")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict Apple (AAPL) stock price")
    p.add_argument("--ticker", default="AAPL", help="Ticker symbol (default: AAPL)")
    p.add_argument(
        "--period",
        default="1y",
        help="yfinance period (1mo, 3mo, 6mo, 1y, 2y …)",
    )
    p.add_argument(
        "--days",
        type=int,
        default=None,
        help="Alternative to --period: use last N calendar days",
    )
    p.add_argument("--predict", action="store_true", help="Show next-day prediction")
    p.add_argument("--save-model", action="store_true", help="Persist trained model")
    p.add_argument("--show-importance", action="store_true", help="Print feature importances")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # 1. Market data
    if args.days:
        # Approximate period string
        period = f"{max(args.days // 30, 1)}mo" if args.days < 365 else "1y"
        df = fetch_stock_data(args.ticker, period=period)
        cutoff = pd.Timestamp.now() - pd.Timedelta(days=args.days)
        df = df[df["Date"] >= cutoff].reset_index(drop=True)
    else:
        df = fetch_stock_data(args.ticker, period=args.period)

    logger.info("Loaded %d trading days of %s data", len(df), args.ticker)
    latest_close = float(df["Close"].iloc[-1])
    print(f"\nLatest close ({df['Date'].iloc[-1].date()}): ${latest_close:,.2f}")

    # 2. News sentiment
    news = get_recent_news(days=7)
    sentiment = average_sentiment(news)
    print(f"Recent news sentiment score: {sentiment:+.3f}  (−1 bearish … +1 bullish)")

    if news:
        print("\nSample headlines:")
        for item in news[:5]:
            print(f"  • {item['title'][:90]}")

    # 3. Features
    X, y, clean_df = build_feature_matrix(df, sentiment_score=sentiment)

    # 4. Train
    model, metrics = train_model(X, y)
    print(f"\nModel performance (hold-out test set):")
    print(f"  R²   : {metrics['r2']:.3f}")
    print(f"  MAE  : {metrics['mae']:.5f}  (return units)")
    print(f"  RMSE : {metrics['rmse']:.5f}")

    if args.show_importance:
        imp = feature_importance(model, list(X.columns))
        print("\nFeature importance:")
        for name, val in imp.items():
            print(f"  {name:20s} {val:.3f}")

    if args.save_model:
        path = save_model(model)
        print(f"\nModel saved → {path}")

    # 5. Predict next day
    if args.predict:
        latest_row = X.iloc[[-1]]  # most recent feature vector
        next_ret = predict_next_return(model, latest_row)
        predicted_price = latest_close * (1 + next_ret)

        print("\n" + "=" * 50)
        print(f"PREDICTION for next trading day")
        print(f"  Expected return : {next_ret:+.2%}")
        print(f"  Predicted close : ${predicted_price:,.2f}")
        print("=" * 50)
        print("\n⚠️  Educational use only – not financial advice.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
    except Exception as e:
        logger.exception("Fatal error: %s", e)
        sys.exit(1)
