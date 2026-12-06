"""News sentiment analysis for Apple-related headlines."""

from __future__ import annotations

import logging
from typing import Iterable

from textblob import TextBlob

logger = logging.getLogger(__name__)

# Simple keyword boosts (positive / negative) relevant to Apple
POSITIVE_KEYWORDS = {
    "record", "surge", "beat", "strong", "growth", "innovation",
    "iphone", "vision pro", "ai", "services", "upgrade", "bullish",
    "outperform", "buy", "upgrade", "partnership", "deal"
}

NEGATIVE_KEYWORDS = {
    "lawsuit", "ban", "decline", "miss", "weak", "cut", "downgrade",
    "antitrust", "investigation", "recall", "delay", "china", "tariff",
    "regulation", "fine", "probe", "slowdown"
}


def analyze_text(text: str) -> float:
    """
    Return a sentiment score in [-1, 1].
    Combines TextBlob polarity with a light keyword boost.
    """
    if not text or not text.strip():
        return 0.0

    blob = TextBlob(text)
    polarity = blob.sentiment.polarity  # -1 … 1

    text_lower = text.lower()
    boost = 0.0
    for w in POSITIVE_KEYWORDS:
        if w in text_lower:
            boost += 0.08
    for w in NEGATIVE_KEYWORDS:
        if w in text_lower:
            boost -= 0.10

    # Clamp final score
    score = max(-1.0, min(1.0, polarity + boost))
    return score


def average_sentiment(news_items: Iterable[dict]) -> float:
    """Average sentiment across a list of news dicts that have a 'title' key."""
    scores = []
    for item in news_items:
        title = item.get("title") or ""
        desc = item.get("description") or ""
        text = f"{title}. {desc}".strip()
        if text:
            scores.append(analyze_text(text))

    if not scores:
        logger.warning("No news text to score – returning neutral 0.0")
        return 0.0

    avg = sum(scores) / len(scores)
    logger.info("Average news sentiment: %.3f (from %d items)", avg, len(scores))
    return avg
