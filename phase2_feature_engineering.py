import sys
import os
import numpy as np
import pandas as pd
from ta import trend, momentum, volatility, volume
from sklearn.preprocessing import MinMaxScaler

try:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
except:
    pass

def log(msg=""): print(msg, flush=True)

os.makedirs("data/features", exist_ok=True)

FEATURES = [
    "RSI", "MACD", "MACD_Signal", "MACD_Hist",
    "BB_Pct", "BB_Width", "ATR_Pct",
    "Volume_Ratio", "Return_1d", "Return_5d", "Return_10d",
    "Gap_Pct", "Volatility_10d", "Stoch_K", "Stoch_D",
    "Price_vs_SMA20", "Price_vs_SMA50", "SentimentScore",
]


def add_indicators(df):
    df["SMA_10"]  = df["Close"].rolling(10).mean()
    df["SMA_20"]  = df["Close"].rolling(20).mean()
    df["SMA_50"]  = df["Close"].rolling(50).mean()
    df["EMA_12"]  = df["Close"].ewm(span=12, adjust=False).mean()
    df["EMA_26"]  = df["Close"].ewm(span=26, adjust=False).mean()
    df["Price_vs_SMA20"] = (df["Close"] - df["SMA_20"]) / df["SMA_20"]
    df["Price_vs_SMA50"] = (df["Close"] - df["SMA_50"]) / df["SMA_50"]

    rsi = momentum.RSIIndicator(df["Close"], window=14)
    df["RSI"] = rsi.rsi()

    macd = trend.MACD(df["Close"])
    df["MACD"]        = macd.macd()
    df["MACD_Signal"] = macd.macd_signal()
    df["MACD_Hist"]   = macd.macd_diff()

    stoch = momentum.StochasticOscillator(df["High"], df["Low"], df["Close"], window=14)
    df["Stoch_K"] = stoch.stoch()
    df["Stoch_D"] = stoch.stoch_signal()

    bb = volatility.BollingerBands(df["Close"], window=20, window_dev=2)
    df["BB_Upper"] = bb.bollinger_hband()
    df["BB_Lower"] = bb.bollinger_lband()
    df["BB_Mid"]   = bb.bollinger_mavg()
    df["BB_Pct"]   = bb.bollinger_pband()
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Mid"]

    atr = volatility.AverageTrueRange(df["High"], df["Low"], df["Close"], window=14)
    df["ATR"]     = atr.average_true_range()
    df["ATR_Pct"] = df["ATR"] / df["Close"]

    obv = volume.OnBalanceVolumeIndicator(df["Close"], df["Volume"])
    df["OBV"]          = obv.on_balance_volume()
    df["Volume_SMA20"] = df["Volume"].rolling(20).mean()
    df["Volume_Ratio"] = df["Volume"] / df["Volume_SMA20"]

    df["Return_1d"]     = df["Close"].pct_change(1) * 100
    df["Return_5d"]     = df["Close"].pct_change(5) * 100
    df["Return_10d"]    = df["Close"].pct_change(10) * 100
    df["Gap_Pct"]       = (df["Open"] - df["Close"].shift(1)) / df["Close"].shift(1) * 100
    df["Volatility_10d"]= df["Return_1d"].rolling(10).std()
    df["IsBullish"]     = (df["Close"] > df["Open"]).astype(int)

    return df


def make_labels(df):
    df["Future_Return"] = df["Close"].pct_change(1).shift(-1) * 100
    threshold = max(df["Future_Return"].abs().median(), 0.2)
    df["Label_Threshold"] = round(threshold, 4)
    conditions = [df["Future_Return"] > threshold, df["Future_Return"] < -threshold]
    df["Label"]     = np.select(conditions, [2, 0], default=1)
    df["LabelText"] = df["Label"].map({0: "SELL", 1: "HOLD", 2: "BUY"})
    dist = df["LabelText"].value_counts()
    log(f"  labels -> BUY:{dist.get('BUY',0)} HOLD:{dist.get('HOLD',0)} SELL:{dist.get('SELL',0)}")
    return df


def main():
    log(f"\n{'='*50}")
    log("  Phase 2 - Feature Engineering")
    log(f"{'='*50}\n")

    df = pd.read_csv("data/raw/raw_prices.csv", parse_dates=["Date"])
    df.sort_values(["Ticker", "Date"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    log(f"loaded {len(df)} rows")

    sent_path = "data/raw/raw_sentiment.csv"
    if os.path.exists(sent_path):
        sent = pd.read_csv(sent_path, parse_dates=["Date"])
        daily_sent = (sent.groupby(["Date", "Ticker"])["Sentiment"]
                      .mean().round(4).reset_index()
                      .rename(columns={"Sentiment": "SentimentScore"}))
    else:
        daily_sent = pd.DataFrame()

    frames = []
    for ticker in df["Ticker"].unique():
        log(f"[{ticker}] computing indicators...")
        t = df[df["Ticker"] == ticker].copy()
        t = add_indicators(t)
        t = make_labels(t)
        frames.append(t)

    out = pd.concat(frames, ignore_index=True)

    if not daily_sent.empty:
        out = out.merge(daily_sent, on=["Date", "Ticker"], how="left")
        out["SentimentScore"] = out["SentimentScore"].fillna(0)
    else:
        out["SentimentScore"] = 0.0

    out.dropna(subset=["SMA_50", "RSI", "MACD", "ATR"], inplace=True)
    out.to_csv("data/features/features.csv", index=False)
    log(f"\n[OK] features.csv saved ({len(out)} rows, {len(out.columns)} cols)")

    scaler = MinMaxScaler()
    scale_cols = [c for c in FEATURES if c in out.columns]
    scaled = scaler.fit_transform(out[scale_cols].fillna(0))
    df_scaled = pd.concat([
        out.reset_index(drop=True),
        pd.DataFrame(scaled, columns=[f"{c}_sc" for c in scale_cols])
    ], axis=1)
    df_scaled.to_csv("data/features/features_scaled.csv", index=False)
    log("[OK] features_scaled.csv saved")
    log("\nPhase 2 done.\n")


if __name__ == "__main__":
    main()
