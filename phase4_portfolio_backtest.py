import sys
import os
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
except:
    pass

def log(msg=""): print(msg, flush=True)

os.makedirs("data/backtest", exist_ok=True)

# portfolio settings - one pool of capital shared across all tickers
CAPITAL         = 10000.0
MAX_POSITIONS   = 4        # max open positions at once - raise this as you add tickers
ALLOC_PER_TRADE = 0.25     # 25% of cash per position - smaller since we hold more
COMMISSION      = 0.001
SLIPPAGE        = 0.001
ATR_MULTI       = 2.0      # stop = 2x ATR
TAKE_PROFIT     = 0.06     # 6% take profit
MAX_HOLD        = 10       # days
MIN_CONF        = 0.45     # minimum RF buy confidence
SIGNAL_COL      = "Ensemble_Signal"
CONF_COL        = "RF_Prob_BUY"
ATR_COL         = "ATR_Pct"
FALLBACK_STOP   = 0.04

# sector map - add your new tickers here with their sector
# this stops the portfolio from holding too many stocks in the same sector
# e.g. NVDA + AMD + INTC = triple semiconductor exposure = too much risk
SECTOR_MAP = {
    "AAPL" : "Technology",
    "MSFT" : "Technology",
    "NVDA" : "Semiconductors",
    "TSLA" : "Consumer",
    "GOOGL": "Technology",
    "AMZN" : "Consumer",
    "META" : "Technology",
    "AMD"  : "Semiconductors",
    "INTC" : "Semiconductors",
    "JPM"  : "Financials",
    "BAC"  : "Financials",
    "GS"   : "Financials",
    "JNJ"  : "Healthcare",
    "PFE"  : "Healthcare",
    "UNH"  : "Healthcare",
    "XOM"  : "Energy",
    "CVX"  : "Energy",
    "SPY"  : "ETF",
    "QQQ"  : "ETF",
    "GLD"  : "Commodity",
}
MAX_PER_SECTOR  = 1   # max 1 stock per sector at a time
                      # increase to 2 if you want more concentration


def run_portfolio(df_all):
    """
    Runs a single shared portfolio across all tickers.
    Each day we scan all tickers for BUY signals and open
    positions if we have cash and haven't hit MAX_POSITIONS.
    """
    df_all = df_all.copy()
    df_all["Date"] = pd.to_datetime(df_all["Date"])
    df_all.sort_values("Date", inplace=True)

    dates     = df_all["Date"].unique()
    cash      = CAPITAL
    positions = {}   # ticker -> {shares, entry_px, entry_date, hold_days, stop_pct}
    nav_series = []
    trade_log  = []

    for date in dates:
        today = df_all[df_all["Date"] == date]

        # check exits first for all open positions
        for ticker in list(positions.keys()):
            row = today[today["Ticker"] == ticker]
            if row.empty:
                continue
            row    = row.iloc[0]
            price  = float(row["Close"])
            pos    = positions[ticker]
            ret    = (price - pos["entry_px"]) / pos["entry_px"]
            signal = str(row.get(SIGNAL_COL, "HOLD"))
            pos["hold_days"] += 1

            reason = None
            if ret <= -pos["stop_pct"]:  reason = "STOP_LOSS"
            elif ret >= TAKE_PROFIT:     reason = "TAKE_PROFIT"
            elif pos["hold_days"] >= MAX_HOLD: reason = "MAX_HOLD"
            elif signal == "SELL":       reason = "SELL_SIGNAL"

            if reason:
                sell_px  = price * (1 - SLIPPAGE)
                proceeds = pos["shares"] * sell_px
                comm     = proceeds * COMMISSION
                cash    += proceeds - comm
                pnl      = (sell_px - pos["entry_px"]) * pos["shares"] - comm
                trade_log.append({
                    "Ticker":      ticker,
                    "Sector":      SECTOR_MAP.get(ticker, "Unknown"),
                    "EntryDate":   pos["entry_date"],
                    "ExitDate":    date,
                    "EntryPrice":  round(pos["entry_px"], 4),
                    "ExitPrice":   round(sell_px, 4),
                    "Shares":      pos["shares"],
                    "PnL_USD":     round(pnl, 2),
                    "PnL_Pct":     round(ret * 100, 4),
                    "Result":      "WIN" if pnl > 0 else "LOSS",
                    "ExitReason":  reason,
                    "HoldDays":    pos["hold_days"],
                    "BuyConf":     round(pos["conf"], 4),
                })
                del positions[ticker]

        # look for new entries if we have capacity
        if len(positions) < MAX_POSITIONS:
            buys = today[today[SIGNAL_COL] == "BUY"].copy()
            if CONF_COL in buys.columns:
                buys = buys[buys[CONF_COL] >= MIN_CONF]
            # sort by confidence so we pick the strongest signal
            if CONF_COL in buys.columns:
                buys = buys.sort_values(CONF_COL, ascending=False)

            # count how many positions we already have per sector
            sector_counts = {}
            for held_ticker in positions:
                s = SECTOR_MAP.get(held_ticker, "Unknown")
                sector_counts[s] = sector_counts.get(s, 0) + 1

            for _, row in buys.iterrows():
                if len(positions) >= MAX_POSITIONS:
                    break
                ticker = row["Ticker"]
                if ticker in positions:
                    continue

                # sector limit check - skip if we already have enough
                # stocks in this sector
                ticker_sector = SECTOR_MAP.get(ticker, "Unknown")
                if sector_counts.get(ticker_sector, 0) >= MAX_PER_SECTOR:
                    continue

                price  = float(row["Close"])
                conf   = float(row.get(CONF_COL, 1.0))
                atr    = float(row.get(ATR_COL, FALLBACK_STOP)) if ATR_COL in row.index else FALLBACK_STOP
                stop   = min(atr * ATR_MULTI, 0.08)
                invest = cash * ALLOC_PER_TRADE
                buy_px = price * (1 + SLIPPAGE)
                shares = int(invest / buy_px)
                if shares < 1 or cash < shares * buy_px:
                    continue
                comm   = shares * buy_px * COMMISSION
                cash  -= shares * buy_px + comm
                positions[ticker] = {
                    "shares":     shares,
                    "entry_px":   buy_px,
                    "entry_date": date,
                    "hold_days":  0,
                    "stop_pct":   stop,
                    "conf":       conf,
                    "sector":     ticker_sector,
                }
                # update sector count for this entry iteration
                sector_counts[ticker_sector] = sector_counts.get(ticker_sector, 0) + 1

        # daily NAV = cash + mark to market of all open positions
        port_val = cash
        for ticker, pos in positions.items():
            row = today[today["Ticker"] == ticker]
            if not row.empty:
                port_val += pos["shares"] * float(row.iloc[0]["Close"])

        sectors_held = list(set(
            SECTOR_MAP.get(t, "Unknown") for t in positions.keys()
        ))
        nav_series.append({
            "Date":           date,
            "PortfolioValue": round(port_val, 2),
            "Cash":           round(cash, 2),
            "OpenPositions":  len(positions),
            "HoldingTickers": ", ".join(sorted(positions.keys())),
            "SectorsHeld":    ", ".join(sorted(sectors_held)),
        })

    return pd.DataFrame(nav_series), pd.DataFrame(trade_log)


def calc_metrics(nav_df, trade_df):
    pv           = nav_df["PortfolioValue"]
    final        = pv.iloc[-1]
    total_ret    = (final - CAPITAL) / CAPITAL * 100
    daily_ret    = pv.pct_change().dropna()
    sharpe       = (daily_ret.mean() / daily_ret.std()) * np.sqrt(252) if daily_ret.std() != 0 else 0
    peak         = pv.cummax()
    drawdown     = (pv - peak) / peak * 100
    max_dd       = drawdown.min()
    nav_df       = nav_df.copy()
    nav_df["Drawdown_Pct"] = drawdown.round(4)

    n = len(nav_df)
    ann_ret = (1 + total_ret / 100) ** (252 / max(n, 1)) - 1
    calmar  = ann_ret / abs(max_dd / 100) if max_dd != 0 else 0

    if len(trade_df) > 0:
        wins     = trade_df[trade_df["Result"] == "WIN"]["PnL_USD"]
        losses   = trade_df[trade_df["Result"] == "LOSS"]["PnL_USD"]
        win_rate = len(wins) / len(trade_df) * 100
        pf       = wins.sum() / abs(losses.sum()) if len(losses) > 0 and losses.sum() != 0 else 0
        avg_win  = wins.mean() if len(wins) > 0 else 0
        avg_loss = abs(losses.mean()) if len(losses) > 0 else 0
        expect   = (win_rate/100 * avg_win) - ((1 - win_rate/100) * avg_loss)
    else:
        win_rate = pf = expect = 0

    return {
        "InitialCapital":   CAPITAL,
        "FinalValue":       round(final, 2),
        "TotalReturn_Pct":  round(total_ret, 4),
        "AnnualisedReturn": round(ann_ret * 100, 4),
        "SharpeRatio":      round(sharpe, 4),
        "MaxDrawdown_Pct":  round(max_dd, 4),
        "CalmarRatio":      round(calmar, 4),
        "WinRate_Pct":      round(win_rate, 4),
        "ProfitFactor":     round(pf, 4),
        "Expectancy_USD":   round(expect, 2),
        "TotalTrades":      len(trade_df),
        "WinningTrades":    int(trade_df["Result"].eq("WIN").sum()) if len(trade_df) else 0,
        "LosingTrades":     int(trade_df["Result"].eq("LOSS").sum()) if len(trade_df) else 0,
        "MaxPositions":     MAX_POSITIONS,
        "AllocPerTrade":    ALLOC_PER_TRADE * 100,
        "ATR_Multiplier":   ATR_MULTI,
        "TakeProfit_Pct":   TAKE_PROFIT * 100,
        "MaxHoldDays":      MAX_HOLD,
    }, nav_df


def buy_and_hold_benchmark(df_all):
    df_all = df_all.copy()
    df_all["Date"] = pd.to_datetime(df_all["Date"])
    df_all.sort_values("Date", inplace=True)
    tickers = df_all["Ticker"].unique()
    alloc   = CAPITAL / len(tickers)
    dates   = df_all["Date"].unique()
    bh_rows = []
    init_prices = {}
    for t in tickers:
        first = df_all[df_all["Ticker"] == t].iloc[0]
        shares = int(alloc / float(first["Close"]))
        init_prices[t] = (shares, float(first["Close"]))
    for date in dates:
        day  = df_all[df_all["Date"] == date]
        val  = 0
        for t, (shares, _) in init_prices.items():
            row = day[day["Ticker"] == t]
            if not row.empty:
                val += shares * float(row.iloc[0]["Close"])
        bh_rows.append({"Date": date, "BH_Value": round(val, 2)})
    return pd.DataFrame(bh_rows)


def main():
    log(f"\n{'='*50}")
    log("  Phase 4 - Portfolio Backtest")
    log(f"  capital      : ${CAPITAL:,.0f}")
    log(f"  max positions: {MAX_POSITIONS}")
    log(f"  alloc/trade  : {ALLOC_PER_TRADE*100:.0f}% of cash")
    log(f"  take profit  : {TAKE_PROFIT*100:.0f}%")
    log(f"  stop loss    : ATR x {ATR_MULTI} (capped 8%)")
    log(f"  min conf     : {MIN_CONF:.0%}")
    log(f"{'='*50}\n")

    df = pd.read_csv("data/signals/signals.csv", parse_dates=["Date"])
    log(f"loaded {len(df)} signal rows across {df['Ticker'].nunique()} tickers\n")

    nav_df, trade_df = run_portfolio(df)
    metrics, nav_df  = calc_metrics(nav_df, trade_df)
    bh_df            = buy_and_hold_benchmark(df)
    nav_df           = nav_df.merge(bh_df, on="Date", how="left")

    nav_df.to_csv("data/backtest/portfolio_nav.csv", index=False)
    trade_df.to_csv("data/backtest/trade_log.csv", index=False)
    pd.DataFrame([metrics]).to_csv("data/backtest/portfolio_metrics.csv", index=False)

    log("[OK] portfolio_nav.csv")
    log("[OK] trade_log.csv")
    log("[OK] portfolio_metrics.csv")

    log(f"\n{'='*50}")
    log("  Portfolio Summary")
    log(f"{'='*50}")
    log(f"  Total Return   : {metrics['TotalReturn_Pct']:.2f}%")
    log(f"  Sharpe Ratio   : {metrics['SharpeRatio']:.4f}")
    log(f"  Max Drawdown   : {metrics['MaxDrawdown_Pct']:.2f}%")
    log(f"  Win Rate       : {metrics['WinRate_Pct']:.1f}%")
    log(f"  Profit Factor  : {metrics['ProfitFactor']:.2f}")
    log(f"  Expectancy     : ${metrics['Expectancy_USD']:.2f} per trade")
    log(f"  Total Trades   : {metrics['TotalTrades']}")
    log(f"\nPhase 4 done. Run create_excel_exports.py next.\n")


if __name__ == "__main__":
    main()
