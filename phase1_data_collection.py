import sys
import os
import time
import requests
import yfinance as yf
import pandas as pd
from textblob import TextBlob
from datetime import datetime, timedelta

try:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
except:
    pass

def log(msg=""): print(msg, flush=True)

# add or remove tickers here - all phases read from this list
# grouping them by sector helps you remember what you own
# make sure to add new tickers to SECTOR_MAP in phase4 as well
TICKERS    = [
    # tech
    "AAPL", "MSFT", "NVDA", "GOOGL", "META",
    # consumer / EV
    "TSLA", "AMZN",
    # financials
    "JPM",
    # healthcare
    "JNJ",
    # benchmarks
    "SPY", "QQQ",
]
START_DATE = "2023-01-01"
END_DATE   = datetime.today().strftime("%Y-%m-%d")
INTERVAL   = "1d"
NEWS_DAYS  = 30
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")

os.makedirs("data/raw", exist_ok=True)


def get_prices(ticker):
    log(f"  fetching prices for {ticker}...")
    df = yf.Ticker(ticker).history(
        start=START_DATE, end=END_DATE,
        interval=INTERVAL, auto_adjust=True
    )
    if df.empty:
        log(f"  no data returned for {ticker}")
        return pd.DataFrame()
    df.reset_index(inplace=True)
    df["Ticker"] = ticker
    if "Datetime" in df.columns:
        df.rename(columns={"Datetime": "Date"}, inplace=True)
    df["Date"] = pd.to_datetime(df["Date"]).dt.date
    log(f"  got {len(df)} rows")
    return df


def get_sentiment(ticker):
    if not NEWS_API_KEY:
        return pd.DataFrame()
    since = (datetime.today() - timedelta(days=NEWS_DAYS)).strftime("%Y-%m-%d")
    url = (f"https://newsapi.org/v2/everything?q={ticker}&from={since}"
           f"&sortBy=publishedAt&language=en&pageSize=100&apiKey={NEWS_API_KEY}")
    try:
        data = requests.get(url, timeout=10).json().get("articles", [])
    except:
        return pd.DataFrame()
    rows = []
    for a in data:
        h = a.get("title", "")
        if not h:
            continue
        score = TextBlob(h).sentiment.polarity
        rows.append({
            "Date": a.get("publishedAt", "")[:10],
            "Ticker": ticker,
            "Headline": h,
            "Sentiment": round(score, 4),
            "SentimentLabel": "Positive" if score > 0.1 else ("Negative" if score < -0.1 else "Neutral")
        })
    return pd.DataFrame(rows)


def get_info(ticker):
    try:
        i = yf.Ticker(ticker).info
        return {
            "Ticker": ticker,
            "CompanyName": i.get("longName", ""),
            "Sector": i.get("sector", ""),
            "Industry": i.get("industry", ""),
            "MarketCap": i.get("marketCap"),
            "Beta": i.get("beta"),
            "PERatio": i.get("trailingPE"),
            "High52W": i.get("fiftyTwoWeekHigh"),
            "Low52W": i.get("fiftyTwoWeekLow"),
        }
    except:
        return {"Ticker": ticker}


def main():
    log(f"\n{'='*50}")
    log("  Phase 1 - Data Collection")
    log(f"  tickers : {', '.join(TICKERS)}")
    log(f"  period  : {START_DATE} to {END_DATE}")
    log(f"{'='*50}\n")

    prices, sentiment, info = [], [], []

    for t in TICKERS:
        log(f"[{t}]")
        p = get_prices(t)
        if not p.empty:
            prices.append(p)
        s = get_sentiment(t)
        if not s.empty:
            sentiment.append(s)
        info.append(get_info(t))
        time.sleep(1)

    if prices:
        pd.concat(prices, ignore_index=True).to_csv("data/raw/raw_prices.csv", index=False)
        log("[OK] raw_prices.csv")
    if sentiment:
        pd.concat(sentiment, ignore_index=True).to_csv("data/raw/raw_sentiment.csv", index=False)
        log("[OK] raw_sentiment.csv")

    pd.DataFrame(info).to_csv("data/raw/stock_info.csv", index=False)
    log("[OK] stock_info.csv")
    log("\nPhase 1 done.\n")


if __name__ == "__main__":
    main()
