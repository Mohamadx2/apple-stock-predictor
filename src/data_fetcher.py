"""Fetch market data and news headlines for Apple (AAPL)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

from .utils import get_news_api_key

logger = logging.getLogger(__name__)


def fetch_stock_data(
    ticker: str = "AAPL",
    period: str = "1y",
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Download historical OHLCV data using yfinance.

    Parameters
    ----------
    ticker : str
        Stock symbol (default AAPL)
    period : str
        Valid periods: 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max
    interval : str
        1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo
    """
    logger.info("Downloading %s data (period=%s)...", ticker, period)
    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)

    if df.empty:
        raise ValueError(f"No data returned for {ticker}")

    # Flatten multi-index columns if present (newer yfinance)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.rename(columns=str.title)  # Open, High, Low, Close, Volume
    df.index.name = "Date"
    df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    return df


def fetch_news_newsapi(
    query: str = "Apple OR AAPL OR iPhone",
    days: int = 7,
    page_size: int = 50,
) -> list[dict]:
    """Fetch news via NewsAPI (requires free API key)."""
    api_key = get_news_api_key()
    if not api_key:
        logger.warning("No NEWS_API_KEY found – falling back to RSS scraper")
        return []

    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "from": (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d"),
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": page_size,
        "apiKey": api_key,
    }

    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        articles = resp.json().get("articles", [])
        return [
            {
                "title": a.get("title") or "",
                "description": a.get("description") or "",
                "publishedAt": a.get("publishedAt"),
                "source": a.get("source", {}).get("name"),
                "url": a.get("url"),
            }
            for a in articles
            if a.get("title")
        ]
    except Exception as e:
        logger.error("NewsAPI error: %s", e)
        return []


def fetch_news_rss(limit: int = 30) -> list[dict]:
    """
    Simple free fallback: scrape recent Apple-related headlines
    from Google News RSS (no API key required).
    """
    url = (
        "https://news.google.com/rss/search?"
        "q=Apple+OR+AAPL+OR+iPhone+when:7d&hl=en-US&gl=US&ceid=US:en"
    )
    headers = {"User-Agent": "Mozilla/5.0 (compatible; AppleStockPredictor/1.0)"}

    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.content, "xml")
        items = soup.find_all("item")[:limit]

        news = []
        for item in items:
            title = item.title.text if item.title else ""
            pub = item.pubDate.text if item.pubDate else None
            link = item.link.text if item.link else None
            news.append(
                {
                    "title": title,
                    "description": "",
                    "publishedAt": pub,
                    "source": "Google News",
                    "url": link,
                }
            )
        return news
    except Exception as e:
        logger.error("RSS scrape failed: %s", e)
        return []


def get_recent_news(days: int = 7) -> list[dict]:
    """Prefer NewsAPI, fall back to RSS."""
    news = fetch_news_newsapi(days=days)
    if not news:
        news = fetch_news_rss()
    logger.info("Fetched %d news items", len(news))
    return news
