"""
Streamlit dashboard for the Apple Stock Predictor.
Run with:  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.data_fetcher import fetch_stock_data, get_recent_news
from src.features import build_feature_matrix, add_technical_indicators
from src.model import train_model, predict_next_return, feature_importance
from src.sentiment import average_sentiment, analyze_text

st.set_page_config(
    page_title="AAPL Stock Predictor",
    page_icon="🍎",
    layout="wide",
)

st.title("🍎 Apple (AAPL) Stock Price Predictor")
st.caption("Educational demo – market data + news sentiment → Random Forest prediction")

# Sidebar controls
with st.sidebar:
    st.header("Settings")
    period = st.selectbox(
        "History period",
        options=["3mo", "6mo", "1y", "2y"],
        index=2,
    )
    show_news = st.checkbox("Show recent news", value=True)
    st.markdown("---")
    st.markdown(
        "This is **not** financial advice.\n\n"
        "Anthropic is a private company and has no public stock price."
    )


@st.cache_data(ttl=3600)
def load_data(period: str) -> pd.DataFrame:
    return fetch_stock_data("AAPL", period=period)


@st.cache_data(ttl=1800)
def load_news() -> list[dict]:
    return get_recent_news(days=7)


# Load data
df = load_data(period)
news = load_news()
sentiment = average_sentiment(news)

# Key metrics
latest = df.iloc[-1]
prev = df.iloc[-2]
change = latest["Close"] - prev["Close"]
pct = change / prev["Close"] * 100

col1, col2, col3, col4 = st.columns(4)
col1.metric("Latest Close", f"${latest['Close']:,.2f}", f"{pct:+.2f}%")
col2.metric("News Sentiment", f"{sentiment:+.3f}", "−1 … +1")
col3.metric("Volume", f"{latest['Volume']:,.0f}")
col4.metric("Period", period.upper())

# Price chart
st.subheader("Price & Volume")
fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True,
    row_heights=[0.7, 0.3], vertical_spacing=0.03,
)

fig.add_trace(
    go.Candlestick(
        x=df["Date"],
        open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"],
        name="AAPL",
    ),
    row=1, col=1,
)
fig.add_trace(
    go.Bar(x=df["Date"], y=df["Volume"], name="Volume", marker_color="rgba(100,150,250,0.5)"),
    row=2, col=1,
)
fig.update_layout(
    xaxis_rangeslider_visible=False,
    height=500,
    margin=dict(l=20, r=20, t=30, b=20),
    showlegend=False,
)
st.plotly_chart(fig, use_container_width=True)

# Train & predict
with st.spinner("Training model..."):
    X, y, clean = build_feature_matrix(df, sentiment_score=sentiment)
    model, metrics = train_model(X, y)

    latest_features = X.iloc[[-1]]
    next_ret = predict_next_return(model, latest_features)
    predicted_price = float(latest["Close"]) * (1 + next_ret)

st.subheader("Next-Day Prediction")
c1, c2, c3 = st.columns(3)
c1.metric("Predicted Return", f"{next_ret:+.2%}")
c2.metric("Predicted Close", f"${predicted_price:,.2f}")
c3.metric("Model R² (test)", f"{metrics['r2']:.3f}")

# Feature importance
imp = feature_importance(model, list(X.columns))
st.subheader("Feature Importance")
st.bar_chart(imp)

# News section
if show_news and news:
    st.subheader("Recent Headlines & Sentiment")
    for item in news[:12]:
        score = analyze_text(item.get("title", ""))
        color = "🟢" if score > 0.1 else "🔴" if score < -0.1 else "⚪"
        st.markdown(f"{color} **{item['title']}**  \n_{item.get('source', '')}_ · sentiment `{score:+.2f}`")

st.markdown("---")
st.caption("Built for educational purposes. Do not use for real trading decisions.")
