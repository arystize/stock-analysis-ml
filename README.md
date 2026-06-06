# Stock Portfolio Analysis & ML Prediction System

An end-to-end machine learning pipeline for stock portfolio analysis and day trading signal generation, with a Power BI dashboard for visualisation.

Built as a portfolio project to demonstrate data engineering, machine learning, and business intelligence skills.

---

## What it does

- Downloads live stock data for multiple tickers (AAPL, MSFT, NVDA, TSLA and more)
- Computes 25+ technical indicators (RSI, MACD, Bollinger Bands, ATR, etc.)
- Trains three ML models per ticker — Random Forest, XGBoost, and LSTM
- Generates BUY / HOLD / SELL signals using an ensemble majority vote
- Backtests the signals on a shared $10,000 portfolio with realistic risk management
- Exports formatted Excel files for Power BI analysis

---

## Tech stack

- **Python** — data pipeline, feature engineering, ML models
- **yfinance** — stock price data
- **scikit-learn / XGBoost / TensorFlow** — machine learning models
- **pandas / numpy / ta** — data processing and technical indicators
- **openpyxl** — Excel export
- **Power BI** — dashboard and visualisation

---

## Project structure

```
Stocks new/
│
├── phase1_data_collection.py      # download prices + news sentiment
├── phase2_feature_engineering.py  # compute technical indicators + labels
├── phase3_ml_models.py            # train RF, XGBoost, LSTM models
├── phase4_portfolio_backtest.py   # portfolio simulation with risk management
├── create_excel_exports.py        # generate Power BI-ready Excel files
├── run_all.py                     # run the full pipeline in one command
│
├── excel_exports/                 # formatted Excel files for Power BI
│   ├── 01_raw_stock_prices.xlsx
│   ├── 02_trading_signals.xlsx
│   ├── 03_trade_log.xlsx
│   ├── 04_portfolio_performance.xlsx
│   └── 05_model_comparison.xlsx
│
├── requirements.txt
├── PROJECT_GUIDE.txt              # detailed explanation of every script
└── README.md
```

---

## How to run

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. (Optional) Set up NewsAPI key for sentiment**

Create a `.env` file in the project folder:
```
NEWS_API_KEY=your_key_here
```
Free key available at [newsapi.org](https://newsapi.org). If you skip this, sentiment scores default to 0.

**3. Run the full pipeline**
```bash
python run_all.py
```

Or run individual phases:
```bash
python phase1_data_collection.py
python phase2_feature_engineering.py
python phase3_ml_models.py
python phase4_portfolio_backtest.py
python create_excel_exports.py
```

---

## Portfolio strategy

The backtester uses a single shared capital pool across all tickers with:

| Parameter | Value |
|-----------|-------|
| Starting capital | $10,000 |
| Max open positions | 4 |
| Allocation per trade | 25% of available cash |
| Stop-loss | ATR x 2.0 (adaptive per ticker) |
| Take-profit | 6% |
| Max hold period | 10 trading days |
| Min buy confidence | 45% (RF probability) |
| Sector limit | 1 stock per sector at a time |

The ATR-adaptive stop-loss is a key design decision — instead of a fixed percentage, each ticker gets a stop sized to its own volatility. NVDA (high volatility, ~3-4% daily ATR) gets a wider stop than AAPL (low volatility, ~1-2% daily ATR), preventing normal price noise from triggering premature exits.

---

## Power BI dashboard

The `excel_exports/` folder contains 5 Excel files designed for Power BI. Each file has intentional data quality issues to demonstrate Power Query cleaning skills:

- Mixed date formats
- Inconsistent label casing (BUY / buy / Buy)
- Text-stored numbers
- Duplicate rows and blank rows
- Extra junk columns

See `PROJECT_GUIDE.txt` for the full list of issues per file and step-by-step Power BI setup instructions including relationships, DAX measures, and all 5 dashboard pages.

---

## Adding more tickers

Edit the `TICKERS` list in `phase1_data_collection.py` and add new tickers to `SECTOR_MAP` in `phase4_portfolio_backtest.py`. Then re-run `python run_all.py`.

---

## Results (sample run)

| Ticker | Return | Sharpe | Win Rate | Profit Factor |
|--------|--------|--------|----------|---------------|
| AAPL | +2.51% | 1.81 | 66.7% | 4.18 |
| MSFT | +0.16% | 0.08 | 69.2% | 1.10 |
| NVDA | +0.58% | 0.18 | 47.1% | 1.37 |
| TSLA | -1.06% | -0.24 | 41.2% | 0.91 |

Results are from the test period only (most recent 20% of data). Past performance does not guarantee future results.

---

## Limitations

- Daily OHLCV data only — day trading ideally needs minute-level data
- 2-3 years of training data per ticker — more data would improve accuracy
- Long-only strategy — no short selling
- Backtesting assumes execution at close price with fixed commission/slippage

---

## Author

Sumedha  
[Your LinkedIn here] | [Your email here]
