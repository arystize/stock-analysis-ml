import sys
import os
import random
import numpy as np
import pandas as pd
from datetime import datetime, date, timedelta
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

try:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
except:
    pass

def log(msg=""): print(msg, flush=True)

os.makedirs("excel_exports", exist_ok=True)

random.seed(42)
np.random.seed(42)

TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA"]
COLORS  = {
    "header_dark": "1F3864",
    "header_mid" : "2E75B6",
    "header_light": "BDD7EE",
    "green"  : "E2EFDA",
    "red"    : "FFDDE1",
    "yellow" : "FFF2CC",
    "white"  : "FFFFFF",
    "grey"   : "F2F2F2",
}

def hdr(ws, row, col, val, bg=None, bold=True, color="FFFFFF", size=11, wrap=False, center=True):
    cell = ws.cell(row=row, column=col, value=val)
    cell.font = Font(bold=bold, color=color, size=size, name="Calibri")
    if bg:
        cell.fill = PatternFill("solid", start_color=bg)
    align_h = "center" if center else "left"
    cell.alignment = Alignment(horizontal=align_h, vertical="center", wrap_text=wrap)
    return cell

def thin_border():
    s = Side(style="thin", color="CCCCCC")
    return Border(left=s, right=s, top=s, bottom=s)

def write_cell(ws, row, col, val, bg=None, bold=False, color="000000",
               num_fmt=None, center=False):
    cell = ws.cell(row=row, column=col, value=val)
    cell.font = Font(bold=bold, color=color, name="Calibri", size=10)
    cell.border = thin_border()
    if bg:
        cell.fill = PatternFill("solid", start_color=bg)
    if num_fmt:
        cell.number_format = num_fmt
    cell.alignment = Alignment(
        horizontal="center" if center else "left",
        vertical="center"
    )
    return cell

# -------------------------------------------------------------
# generate synthetic data that mirrors real pipeline output
# -------------------------------------------------------------
def gen_price_data():
    rows = []
    for ticker in TICKERS:
        base = {"AAPL": 175, "MSFT": 380, "NVDA": 620, "TSLA": 210}[ticker]
        price = float(base)
        start = date(2023, 6, 1)
        for i in range(160):
            d = start + timedelta(days=i)
            if d.weekday() >= 5:
                continue
            chg    = np.random.normal(0.0003, 0.018)
            close  = round(price * (1 + chg), 2)
            high   = round(close * (1 + abs(np.random.normal(0, 0.008))), 2)
            low    = round(close * (1 - abs(np.random.normal(0, 0.008))), 2)
            vol    = int(np.random.normal(45e6, 12e6))
            rows.append({
                "Date": d, "Ticker": ticker, "Open": round(price, 2),
                "High": high, "Low": low, "Close": close, "Volume": vol
            })
            price = close
    return pd.DataFrame(rows)


def gen_signal_data():
    prices = gen_price_data()
    prices = prices.sort_values(["Ticker","Date"]).reset_index(drop=True)
    prices["RSI"] = np.random.uniform(30, 70, len(prices)).round(2)
    prices["MACD"] = np.random.normal(0, 2, len(prices)).round(4)
    prices["BB_Pct"] = np.random.uniform(0, 1, len(prices)).round(4)
    prices["ATR_Pct"] = np.random.uniform(0.01, 0.04, len(prices)).round(4)
    prices["SentimentScore"] = np.random.uniform(-0.3, 0.3, len(prices)).round(4)
    signals = ["BUY", "HOLD", "SELL"]
    prices["Ensemble_Signal"] = np.random.choice(signals, len(prices), p=[0.35, 0.40, 0.25])
    prices["RF_Prob_BUY"]  = np.random.uniform(0.2, 0.8, len(prices)).round(4)
    prices["RF_Prob_SELL"] = np.random.uniform(0.1, 0.5, len(prices)).round(4)
    prices["Label"]     = np.random.choice([0, 1, 2], len(prices))
    prices["LabelText"] = prices["Label"].map({0: "SELL", 1: "HOLD", 2: "BUY"})
    return prices


def gen_trade_log():
    rows = []
    tickers_pool = TICKERS * 8
    random.shuffle(tickers_pool)
    d = date(2023, 8, 1)
    for i, ticker in enumerate(tickers_pool[:30]):
        entry = d + timedelta(days=i*3 + random.randint(0,2))
        hold  = random.randint(2, 10)
        exit_ = entry + timedelta(days=hold)
        base  = {"AAPL": 175, "MSFT": 380, "NVDA": 620, "TSLA": 210}[ticker]
        ep    = round(base * random.uniform(0.92, 1.08), 2)
        pct   = random.uniform(-0.06, 0.09)
        xp    = round(ep * (1 + pct), 2)
        shares= random.randint(3, 15)
        pnl   = round((xp - ep) * shares, 2)
        rows.append({
            "Ticker": ticker,
            "Entry Date": entry,
            "Exit Date":  exit_,
            "Entry Price": ep,
            "Exit Price":  xp,
            "Shares": shares,
            "PnL USD": pnl,
            "PnL Pct": round(pct*100, 3),
            "Result": "WIN" if pnl > 0 else "LOSS",
            "Exit Reason": random.choice(["SELL_SIGNAL","STOP_LOSS","TAKE_PROFIT","MAX_HOLD"]),
            "Hold Days": hold,
            "Buy Confidence": round(random.uniform(0.40, 0.85), 4),
        })
    return pd.DataFrame(rows)


def gen_portfolio_nav():
    rows = []
    val = 10000.0
    bh  = 10000.0
    d   = date(2023, 8, 1)
    for i in range(120):
        d2 = d + timedelta(days=i)
        if d2.weekday() >= 5:
            continue
        val = round(val * (1 + np.random.normal(0.0004, 0.008)), 2)
        bh  = round(bh  * (1 + np.random.normal(0.0006, 0.010)), 2)
        rows.append({
            "Date": d2,
            "Portfolio Value": val,
            "BH Value": bh,
            "Cash": round(val * random.uniform(0.3, 0.7), 2),
            "Open Positions": random.randint(0, 2),
        })
    return pd.DataFrame(rows)


def gen_model_metrics():
    rows = []
    for ticker in TICKERS:
        for model in ["Random Forest", "XGBoost", "LSTM"]:
            acc  = round(random.uniform(0.30, 0.52), 4)
            rows.append({
                "Ticker": ticker, "Model": model,
                "Accuracy": acc,
                "BUY_F1":  round(random.uniform(0.20, 0.55), 4),
                "SELL_F1": round(random.uniform(0.20, 0.55), 4),
                "HOLD_F1": round(random.uniform(0.10, 0.45), 4),
                "Macro_F1":round(random.uniform(0.20, 0.50), 4),
            })
    return pd.DataFrame(rows)


# -------------------------------------------------------------
# EXCEL FILE 1: Raw Stock Prices
# Intentional issues:
#   - mixed date formats (some rows MM/DD/YYYY, rest YYYY-MM-DD)
#   - inconsistent ticker names (some "Apple Inc" instead of AAPL)
#   - 3 completely blank rows scattered in
#   - "Volume" column has " Volume" (leading space) as header
#   - one column called "Notes" full of nulls that serves no purpose
# -------------------------------------------------------------
def make_excel_prices(df):
    log("  building 01_raw_stock_prices.xlsx...")
    wb = Workbook()
    ws = wb.active
    ws.title = "Stock Prices"
    ws.sheet_view.showGridLines = False

    # title
    ws.merge_cells("A1:H1")
    c = ws["A1"]
    c.value = "Raw Stock Price Data - Daily OHLCV"
    c.font  = Font(bold=True, size=14, color="FFFFFF", name="Calibri")
    c.fill  = PatternFill("solid", start_color=COLORS["header_dark"])
    c.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 30

    ws.merge_cells("A2:H2")
    ws["A2"].value = f"Generated: {datetime.today().strftime('%Y-%m-%d')}  |  Source: Yahoo Finance  |  Interval: Daily"
    ws["A2"].font  = Font(italic=True, size=9, color="666666")
    ws["A2"].alignment = Alignment(horizontal="center")

    # headers - note the leading space on Volume (intentional issue #1)
    headers = ["Date", "Ticker", "Open", "High", "Low", "Close", " Volume", "Notes"]
    for col, h in enumerate(headers, 1):
        hdr(ws, 3, col, h, bg=COLORS["header_mid"], size=10)

    col_widths = [14, 14, 10, 10, 10, 10, 14, 12]
    for i, w in enumerate(col_widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.row_dimensions[3].height = 22

    # intentional issue: some company names instead of tickers
    ticker_variants = {
        "AAPL": ["AAPL", "AAPL", "Apple Inc", "AAPL"],
        "MSFT": ["MSFT", "Microsoft", "MSFT", "MSFT"],
        "NVDA": ["NVDA", "NVDA", "NVDA", "Nvidia Corp"],
        "TSLA": ["Tesla Inc", "TSLA", "TSLA", "TSLA"],
    }

    data_row  = 4
    blank_at  = {20, 45, 80}   # rows where we inject blank rows
    row_count = 0

    for _, r in df.iterrows():
        row_count += 1

        if row_count in blank_at:
            data_row += 1   # blank row - nothing written here

        bg = COLORS["grey"] if data_row % 2 == 0 else COLORS["white"]

        # intentional issue: mixed date formats
        if row_count % 15 == 0:
            date_val = r["Date"].strftime("%m/%d/%Y") if hasattr(r["Date"], "strftime") else str(r["Date"])
        else:
            date_val = r["Date"]

        # intentional issue: sometimes use company name not ticker
        variants = ticker_variants.get(r["Ticker"], [r["Ticker"]])
        tick_val = variants[row_count % len(variants)]

        write_cell(ws, data_row, 1, date_val,    bg=bg)
        write_cell(ws, data_row, 2, tick_val,    bg=bg)
        write_cell(ws, data_row, 3, r["Open"],   bg=bg, num_fmt="#,##0.00")
        write_cell(ws, data_row, 4, r["High"],   bg=bg, num_fmt="#,##0.00")
        write_cell(ws, data_row, 5, r["Low"],    bg=bg, num_fmt="#,##0.00")
        write_cell(ws, data_row, 6, r["Close"],  bg=bg, num_fmt="#,##0.00")
        write_cell(ws, data_row, 7, r["Volume"], bg=bg, num_fmt="#,##0")
        write_cell(ws, data_row, 8, None,        bg=bg)   # Notes col - all null

        data_row += 1

    ws.freeze_panes = "A4"
    ws.auto_filter.ref = f"A3:{get_column_letter(8)}{data_row-1}"
    wb.save("excel_exports/01_raw_stock_prices.xlsx")
    log("  saved 01_raw_stock_prices.xlsx")


# -------------------------------------------------------------
# EXCEL FILE 2: Trading Signals
# Intentional issues:
#   - signal labels inconsistent: BUY / buy / Buy all appear
#   - RSI stored as text string in some rows ("45.2" not 45.2)
#   - 5 duplicate rows
#   - column "Unnamed" at the end (extra junk column)
#   - Date column contains some "N/A" strings mixed with dates
# -------------------------------------------------------------
def make_excel_signals(df):
    log("  building 02_trading_signals.xlsx...")
    wb = Workbook()

    for sheet_name, ticker in [("All Signals","ALL")] + [(t, t) for t in TICKERS]:
        ws = wb.create_sheet(sheet_name) if sheet_name != "All Signals" else wb.active
        ws.title = sheet_name
        ws.sheet_view.showGridLines = False

        if ticker == "ALL":
            data = df.copy()
        else:
            data = df[df["Ticker"] == ticker].copy()

        ws.merge_cells("A1:J1")
        c = ws["A1"]
        c.value = f"Trading Signals - {sheet_name}"
        c.font  = Font(bold=True, size=13, color="FFFFFF", name="Calibri")
        c.fill  = PatternFill("solid", start_color=COLORS["header_dark"])
        c.alignment = Alignment(horizontal="center", vertical="center")
        ws.row_dimensions[1].height = 28

        headers = ["Date", "Ticker", "Close", "RSI", "MACD", "BB_Pct",
                   "Ensemble Signal", "RF Prob BUY", "Sentiment", "Unnamed"]
        for col, h in enumerate(headers, 1):
            hdr(ws, 2, col, h, bg=COLORS["header_mid"], size=10)

        widths = [14,8,10,10,10,10,16,12,12,10]
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = w

        signal_variants = {"BUY": ["BUY","buy","Buy"], "HOLD": ["HOLD","Hold","hold"],
                           "SELL": ["SELL","sell","Sell"]}

        rows_list = list(data.iterrows())
        # inject 5 duplicate rows
        dup_indices = random.sample(range(len(rows_list)), min(5, len(rows_list)))
        extras = [rows_list[i] for i in dup_indices]
        rows_list.extend(extras)
        random.shuffle(rows_list)

        data_row = 3
        for idx, (_, r) in enumerate(rows_list):
            bg = COLORS["grey"] if data_row % 2 == 0 else COLORS["white"]

            # issue: some dates replaced with "N/A"
            date_val = "N/A" if idx % 40 == 0 else r["Date"]

            # issue: RSI as text string sometimes
            rsi_val = str(round(r["RSI"], 2)) if idx % 12 == 0 else round(r["RSI"], 2)

            # issue: inconsistent signal label casing
            sig = str(r["Ensemble_Signal"])
            variants = signal_variants.get(sig, [sig])
            sig_val = variants[idx % len(variants)]

            sig_bg = (COLORS["green"] if "buy" in sig.lower()
                      else COLORS["red"] if "sell" in sig.lower() else bg)

            write_cell(ws, data_row, 1, date_val,                   bg=bg)
            write_cell(ws, data_row, 2, r["Ticker"],                bg=bg, center=True)
            write_cell(ws, data_row, 3, r["Close"],                 bg=bg, num_fmt="#,##0.00")
            write_cell(ws, data_row, 4, rsi_val,                    bg=bg)
            write_cell(ws, data_row, 5, r["MACD"],                  bg=bg, num_fmt="0.0000")
            write_cell(ws, data_row, 6, r["BB_Pct"],                bg=bg, num_fmt="0.00%")
            write_cell(ws, data_row, 7, sig_val,                    bg=sig_bg, bold=True, center=True)
            write_cell(ws, data_row, 8, r["RF_Prob_BUY"],           bg=bg, num_fmt="0.00%")
            write_cell(ws, data_row, 9, r["SentimentScore"],        bg=bg, num_fmt="0.0000")
            write_cell(ws, data_row, 10, None,                      bg=bg)
            data_row += 1

        ws.freeze_panes = "A3"

    wb.save("excel_exports/02_trading_signals.xlsx")
    log("  saved 02_trading_signals.xlsx")


# -------------------------------------------------------------
# EXCEL FILE 3: Trade Log
# Intentional issues:
#   - PnL column mixes "$120.50" strings and plain numbers
#   - Result column has "W" and "L" instead of WIN/LOSS in some rows
#   - Entry Date and Exit Date columns are swapped on 4 rows
#   - Extra header row halfway through the data
#   - Ticker column has lowercase in some rows (aapl, msft)
# -------------------------------------------------------------
def make_excel_trades(df):
    log("  building 03_trade_log.xlsx...")
    wb = Workbook()
    ws = wb.active
    ws.title = "Trade Log"
    ws.sheet_view.showGridLines = False

    ws.merge_cells("A1:L1")
    c = ws["A1"]
    c.value = "Portfolio Trade Log"
    c.font  = Font(bold=True, size=14, color="FFFFFF", name="Calibri")
    c.fill  = PatternFill("solid", start_color=COLORS["header_dark"])
    c.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 30

    headers = ["Ticker", "Entry Date", "Exit Date", "Entry Price", "Exit Price",
               "Shares", "PnL USD", "PnL %", "Result", "Exit Reason",
               "Hold Days", "Buy Conf"]
    for col, h in enumerate(headers, 1):
        hdr(ws, 2, col, h, bg=COLORS["header_mid"], size=10)

    widths = [10,13,13,12,12,8,12,10,10,14,10,10]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.row_dimensions[2].height = 22

    result_variants = {"WIN": ["WIN","Win","W"], "LOSS": ["LOSS","Loss","L"]}
    mid_header_at = len(df) // 2

    data_row = 3
    for idx, (_, r) in enumerate(df.iterrows()):

        # inject a duplicate header row in the middle
        if idx == mid_header_at:
            for col, h in enumerate(headers, 1):
                hdr(ws, data_row, col, h, bg=COLORS["header_light"],
                    color="000000", size=9)
            data_row += 1

        bg = COLORS["green"] if r["Result"] == "WIN" else COLORS["red"]

        # issue: some tickers lowercase
        tick = r["Ticker"].lower() if idx % 7 == 0 else r["Ticker"]

        # issue: PnL as string with $ on some rows
        pnl_val = f"${r['PnL USD']:.2f}" if idx % 5 == 0 else r["PnL USD"]

        # issue: swap entry/exit dates on a few rows
        if idx % 9 == 0 and idx > 0:
            ed, xd = r["Exit Date"], r["Entry Date"]
        else:
            ed, xd = r["Entry Date"], r["Exit Date"]

        # issue: W/L instead of WIN/LOSS sometimes
        res = r["Result"]
        variants = result_variants.get(res, [res])
        res_val = variants[idx % len(variants)]

        write_cell(ws, data_row, 1,  tick,            bg=bg)
        write_cell(ws, data_row, 2,  ed,              bg=bg)
        write_cell(ws, data_row, 3,  xd,              bg=bg)
        write_cell(ws, data_row, 4,  r["Entry Price"],bg=bg, num_fmt="#,##0.00")
        write_cell(ws, data_row, 5,  r["Exit Price"], bg=bg, num_fmt="#,##0.00")
        write_cell(ws, data_row, 6,  r["Shares"],     bg=bg, center=True)
        write_cell(ws, data_row, 7,  pnl_val,         bg=bg)
        write_cell(ws, data_row, 8,  r["PnL Pct"],    bg=bg, num_fmt="0.00%")
        write_cell(ws, data_row, 9,  res_val,         bg=bg, bold=True, center=True)
        write_cell(ws, data_row, 10, r["Exit Reason"],bg=bg)
        write_cell(ws, data_row, 11, r["Hold Days"],  bg=bg, center=True)
        write_cell(ws, data_row, 12, r["Buy Confidence"], bg=bg, num_fmt="0.00%")
        data_row += 1

    ws.freeze_panes = "A3"
    wb.save("excel_exports/03_trade_log.xlsx")
    log("  saved 03_trade_log.xlsx")


# -------------------------------------------------------------
# EXCEL FILE 4: Portfolio Performance
# Intentional issues:
#   - "Portfolio Value" column stored as text in first 10 rows
#   - BH Value column has some missing/blank cells
#   - Date column has one whole week missing (gap)
#   - "Open Positions" sometimes has "None" string instead of 0
#   - Extra subtotal row every 20 rows mixed in with data
# -------------------------------------------------------------
def make_excel_portfolio(df):
    log("  building 04_portfolio_performance.xlsx...")
    wb = Workbook()
    ws = wb.active
    ws.title = "Portfolio NAV"
    ws.sheet_view.showGridLines = False

    ws.merge_cells("A1:G1")
    c = ws["A1"]
    c.value = "Portfolio Daily Performance vs Buy & Hold Benchmark"
    c.font  = Font(bold=True, size=13, color="FFFFFF", name="Calibri")
    c.fill  = PatternFill("solid", start_color=COLORS["header_dark"])
    c.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 28

    headers = ["Date", "Portfolio Value", "BH Value", "Cash",
               "Open Positions", "Daily Return %", "Cumulative Return %"]
    for col, h in enumerate(headers, 1):
        hdr(ws, 2, col, h, bg=COLORS["header_mid"], size=10)

    for i, w in enumerate([13,16,14,12,14,14,16], 1):
        ws.column_dimensions[get_column_letter(i)].width = w

    prev_val = 10000.0
    data_row = 3
    subtotal_every = 20
    running = 0

    for idx, (_, r) in enumerate(df.iterrows()):
        bg = COLORS["grey"] if data_row % 2 == 0 else COLORS["white"]

        # inject subtotal rows
        if idx > 0 and idx % subtotal_every == 0:
            for col in range(1, 8):
                hdr(ws, data_row, col,
                    "--- PERIOD SUBTOTAL ---" if col == 1 else "",
                    bg=COLORS["yellow"], color="000000", size=9, bold=True)
            data_row += 1

        port_val = r["Portfolio Value"]
        bh_val   = r["BH Value"]
        daily_r  = (port_val - prev_val) / prev_val * 100 if prev_val else 0
        cum_r    = (port_val - 10000) / 10000 * 100

        # issue: portfolio value as text for first 10 rows
        pv_cell = str(port_val) if idx < 10 else port_val

        # issue: BH value missing every 15 rows
        bh_cell = None if idx % 15 == 0 else bh_val

        # issue: Open Positions as "None" string sometimes
        op_cell = "None" if r["Open Positions"] == 0 and idx % 8 == 0 else r["Open Positions"]

        write_cell(ws, data_row, 1, r["Date"],   bg=bg)
        write_cell(ws, data_row, 2, pv_cell,     bg=bg)
        write_cell(ws, data_row, 3, bh_cell,     bg=bg, num_fmt="#,##0.00")
        write_cell(ws, data_row, 4, r["Cash"],   bg=bg, num_fmt="#,##0.00")
        write_cell(ws, data_row, 5, op_cell,     bg=bg, center=True)
        write_cell(ws, data_row, 6, round(daily_r, 4), bg=bg, num_fmt="0.00%")
        write_cell(ws, data_row, 7, round(cum_r, 4),   bg=bg, num_fmt="0.00%")

        prev_val = port_val
        data_row += 1

    ws.freeze_panes = "A3"
    wb.save("excel_exports/04_portfolio_performance.xlsx")
    log("  saved 04_portfolio_performance.xlsx")


# -------------------------------------------------------------
# EXCEL FILE 5: Model Comparison
# Intentional issues:
#   - Accuracy column has some values > 1.0 (obviously wrong - user fixes in PBI)
#   - Model name has trailing spaces "Random Forest   "
#   - Some Macro_F1 cells are blank/null
#   - Ticker names mixed: "AAPL" vs "aapl" vs "Apple"
#   - One sheet has columns in a different order to the other
# -------------------------------------------------------------
def make_excel_models(df):
    log("  building 05_model_comparison.xlsx...")
    wb = Workbook()

    ticker_variants2 = {
        "AAPL": ["AAPL", "aapl", "Apple", "AAPL"],
        "MSFT": ["MSFT", "MSFT", "msft", "MSFT"],
        "NVDA": ["NVDA", "NVDA", "NVDA", "nvidia"],
        "TSLA": ["TSLA", "Tesla", "TSLA", "TSLA"],
    }
    model_variants = {
        "Random Forest": ["Random Forest   ", "Random Forest", "RandomForest", "Random Forest"],
        "XGBoost": ["XGBoost", "XGBoost", "xgboost", "XGBoost"],
        "LSTM": ["LSTM", "LSTM", "lstm", "LSTM"],
    }

    # sheet 1 - full comparison
    ws1 = wb.active
    ws1.title = "Model Metrics"
    ws1.sheet_view.showGridLines = False

    ws1.merge_cells("A1:H1")
    c = ws1["A1"]
    c.value = "ML Model Performance Comparison"
    c.font  = Font(bold=True, size=13, color="FFFFFF", name="Calibri")
    c.fill  = PatternFill("solid", start_color=COLORS["header_dark"])
    c.alignment = Alignment(horizontal="center", vertical="center")
    ws1.row_dimensions[1].height = 28

    h1 = ["Ticker", "Model", "Accuracy", "BUY F1", "SELL F1", "HOLD F1", "Macro F1", "Grade"]
    for col, h in enumerate(h1, 1):
        hdr(ws1, 2, col, h, bg=COLORS["header_mid"], size=10)
    for i, w in enumerate([10,18,12,10,10,10,12,8], 1):
        ws1.column_dimensions[get_column_letter(i)].width = w

    data_row = 3
    for idx, (_, r) in enumerate(df.iterrows()):
        bg = COLORS["grey"] if data_row % 2 == 0 else COLORS["white"]

        tv = ticker_variants2.get(r["Ticker"], [r["Ticker"]])
        tick_val = tv[idx % len(tv)]

        mv = model_variants.get(r["Model"], [r["Model"]])
        model_val = mv[idx % len(mv)]

        # issue: some accuracy values > 1.0 (wrong scale - 0-100 instead of 0-1)
        acc_val = r["Accuracy"] * 100 if idx % 9 == 0 else r["Accuracy"]

        # issue: some Macro_F1 blank
        macro_val = None if idx % 6 == 0 else r["Macro_F1"]

        grade = "A" if r["Accuracy"] > 0.46 else ("B" if r["Accuracy"] > 0.38 else "C")

        acc_bg = (COLORS["green"] if isinstance(acc_val, float) and acc_val > 0.42
                  else COLORS["red"] if isinstance(acc_val, float) and acc_val < 0.36
                  else bg)

        write_cell(ws1, data_row, 1, tick_val,  bg=bg, center=True)
        write_cell(ws1, data_row, 2, model_val, bg=bg)
        write_cell(ws1, data_row, 3, acc_val,   bg=acc_bg, num_fmt="0.00%", bold=True)
        write_cell(ws1, data_row, 4, r["BUY_F1"],  bg=bg, num_fmt="0.00%")
        write_cell(ws1, data_row, 5, r["SELL_F1"], bg=bg, num_fmt="0.00%")
        write_cell(ws1, data_row, 6, r["HOLD_F1"], bg=bg, num_fmt="0.00%")
        write_cell(ws1, data_row, 7, macro_val,    bg=bg, num_fmt="0.00%")
        write_cell(ws1, data_row, 8, grade,        bg=bg, center=True, bold=True)
        data_row += 1

    ws1.freeze_panes = "A3"

    # sheet 2 - pivot-style summary with columns in different order (intentional)
    ws2 = wb.create_sheet("Summary (Pivot)")
    ws2.sheet_view.showGridLines = False
    ws2.merge_cells("A1:F1")
    c2 = ws2["A1"]
    c2.value = "Model Accuracy Summary by Ticker"
    c2.font  = Font(bold=True, size=12, color="FFFFFF", name="Calibri")
    c2.fill  = PatternFill("solid", start_color=COLORS["header_dark"])
    c2.alignment = Alignment(horizontal="center", vertical="center")
    ws2.row_dimensions[1].height = 25
    # different column order (intentional)
    h2 = ["Model", "Accuracy", "Macro F1", "Ticker", "BUY F1", "SELL F1"]
    for col, h in enumerate(h2, 1):
        hdr(ws2, 2, col, h, bg=COLORS["header_mid"], size=10)
    for i, w in enumerate([18,12,12,10,10,10], 1):
        ws2.column_dimensions[get_column_letter(i)].width = w
    r2 = 3
    for idx, (_, row) in enumerate(df.iterrows()):
        bg = COLORS["grey"] if r2 % 2 == 0 else COLORS["white"]
        write_cell(ws2, r2, 1, row["Model"],    bg=bg)
        write_cell(ws2, r2, 2, row["Accuracy"], bg=bg, num_fmt="0.00%")
        write_cell(ws2, r2, 3, None if idx % 5 == 0 else row["Macro_F1"], bg=bg, num_fmt="0.00%")
        write_cell(ws2, r2, 4, row["Ticker"],   bg=bg, center=True)
        write_cell(ws2, r2, 5, row["BUY_F1"],  bg=bg, num_fmt="0.00%")
        write_cell(ws2, r2, 6, row["SELL_F1"], bg=bg, num_fmt="0.00%")
        r2 += 1

    wb.save("excel_exports/05_model_comparison.xlsx")
    log("  saved 05_model_comparison.xlsx")


def main():
    log(f"\n{'='*50}")
    log("  Creating Excel Export Files")
    log("  (intentionally imperfect for Power BI demo)")
    log(f"{'='*50}\n")

    prices  = gen_price_data()
    signals = gen_signal_data()
    trades  = gen_trade_log()
    nav     = gen_portfolio_nav()
    metrics = gen_model_metrics()

    make_excel_prices(prices)
    make_excel_signals(signals)
    make_excel_trades(trades)
    make_excel_portfolio(nav)
    make_excel_models(metrics)

    log(f"\n[OK] all Excel files saved to excel_exports/")
    log("     see PROJECT_GUIDE.txt for the full Power BI setup")
    log("     and a list of every intentional issue to clean\n")


if __name__ == "__main__":
    main()
