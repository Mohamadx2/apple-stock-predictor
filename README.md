# 🍎 Apple Stock Price Predictor

**A small, educational Python project that forecasts Apple (AAPL) next-day stock price using market data and US news sentiment.**

This repository demonstrates a complete, end-to-end pipeline:

1. Download historical OHLCV data  
2. Collect recent Apple-related news headlines  
3. Compute technical indicators + news sentiment score  
4. Train a Random Forest model  
5. Predict the next trading day’s closing price  
6. Visualize everything in a clean Streamlit dashboard  

> **Note about Anthropic**  
> Anthropic is a **private company** and currently has **no publicly traded stock**.  
> This project therefore focuses on Apple (AAPL). The code is deliberately modular so you can later adapt it if Anthropic ever goes public.

---

## ✨ Features

- Real-time & historical AAPL data via `yfinance`
- News collection (NewsAPI preferred, Google News RSS fallback)
- Sentiment analysis with TextBlob + Apple-specific keyword boosts
- Technical indicators: SMA ratios, RSI(14), MACD, volatility, volume features
- Random Forest regressor (easy to replace with XGBoost / LightGBM / LSTM)
- CLI for quick predictions
- Interactive Streamlit dashboard with candlestick chart and news feed
- Fully GitHub-ready structure (`.gitignore`, `LICENSE`, `.env.example`)

---

## 📁 Project Structure

```
apple-stock-predictor/
├── src/
│   ├── data_fetcher.py      # Market data + news
│   ├── sentiment.py         # News sentiment analysis
│   ├── features.py          # Technical indicators + feature matrix
│   ├── model.py             # Training & prediction
│   └── utils.py             # Helpers
├── app.py                   # Streamlit dashboard
├── main.py                  # CLI entry point
├── requirements.txt
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & install

```bash
git clone https://github.com/Mohamadx2/apple-stock-predictor.git
cd apple-stock-predictor

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. (Optional) NewsAPI key

For higher-quality news, get a free key at [newsapi.org](https://newsapi.org) and add it:

```bash
cp .env.example .env
# Edit .env and set:
# NEWS_API_KEY=your_key_here
```

Without a key the project automatically falls back to a free Google News RSS scraper.

### 3. Run the CLI

```bash
python main.py --period 6mo --predict
```

Example output:

```
Latest close (2026-12-04): $345.87
Recent news sentiment score: +0.229  (−1 bearish … +1 bullish)

Model performance (hold-out test set):
  R²   : -0.24
  MAE  : 0.0137
  RMSE : 0.0178

==================================================
PREDICTION for next trading day
  Expected return : +0.56%
  Predicted close : $347.79
==================================================
```

Useful flags:

```bash
python main.py --period 1y --predict --show-importance
python main.py --days 180 --predict --save-model
```

### 4. Launch the dashboard

```bash
streamlit run app.py
```

---

## 🧠 How the Model Works

| Component | Details |
|-----------|--------|
| **Market features** | Daily return, log return, SMA(5/10/20) ratios, MACD, RSI(14), volume change, 10-day volatility, high-low range |
| **News features** | Average sentiment of recent headlines (TextBlob polarity + keyword boosts for “record”, “lawsuit”, “iPhone”, “Vision Pro”, etc.) |
| **Target** | Next-day percentage return (converted back to price for the final prediction) |
| **Model** | `RandomForestRegressor` – fast, interpretable, and works well on tabular financial data |

You can easily swap the model for XGBoost, LightGBM, or a small LSTM by editing `src/model.py`.

---

## 💡 Suggestions & Possible Improvements

Here are concrete ways you (or future contributors) can make this project stronger:

1. **Better news handling**  
   - Use a rolling window of news sentiment instead of a single average score for the whole period.  
   - Add more sources (Bloomberg, Reuters, Seeking Alpha) or use the official NewsAPI with better query filters.

2. **Stronger models**  
   - Replace Random Forest with XGBoost / LightGBM.  
   - Add a simple LSTM or Temporal Fusion Transformer for sequence modeling.  
   - Try multi-horizon prediction (next 1 / 3 / 5 days).

3. **More features**  
   - Options market data (implied volatility, put/call ratio).  
   - Macro indicators (VIX, 10Y yield, USD strength).  
   - Earnings calendar and surprise history.

4. **Evaluation**  
   - Walk-forward / purged cross-validation instead of a simple train/test split.  
   - Backtesting with realistic transaction costs and slippage.  
   - Classification version (Up / Down / Flat) in addition to regression.

5. **Production readiness**  
   - Schedule daily predictions with GitHub Actions or a small cron job.  
   - Store predictions and actual outcomes for later analysis.  
   - Add unit tests and a simple CI pipeline.

6. **User experience**  
   - Allow users to select any ticker (not only AAPL).  
   - Add a “confidence interval” around the prediction.  
   - Deploy the Streamlit app to Streamlit Community Cloud or Hugging Face Spaces.

---

## 🗣️ Feedback & Contributions

This is an educational project. Feedback, bug reports, and pull requests are very welcome!

- Open an **Issue** if you find a bug or have a feature request.  
- Feel free to fork and submit a **Pull Request**.  
- Suggestions for better feature engineering, model architecture, or news sources are especially appreciated.

If you use this project in a blog post, tutorial, or classroom, a small mention is always appreciated.

---

## ⚠️ Disclaimer

This project is for **educational and research purposes only**.  

Stock price prediction is extremely difficult. Markets are noisy and influenced by countless factors that no model can fully capture.  

**Past performance is not indicative of future results.**  
**Do not use this code for real trading decisions.**

---

## 📜 License

MIT License – free to use, modify, and distribute.
