import sys
import os
import time
import subprocess
from datetime import datetime

try:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
except:
    pass

def log(msg=""): print(msg, flush=True)

PHASES = {
    1: "phase1_data_collection.py",
    2: "phase2_feature_engineering.py",
    3: "phase3_ml_models.py",
    4: "phase4_portfolio_backtest.py",
    5: "create_excel_exports.py",
}

def run(script):
    if not os.path.exists(script):
        log(f"  [FAIL] {script} not found")
        return False
    result = subprocess.run([sys.executable, "-u", script])
    return result.returncode == 0

def check_outputs(phase):
    expected = {
        1: ["data/raw/raw_prices.csv", "data/raw/stock_info.csv"],
        2: ["data/features/features.csv"],
        3: ["data/signals/signals.csv", "data/signals/model_metrics.csv"],
        4: ["data/backtest/portfolio_nav.csv", "data/backtest/trade_log.csv"],
        5: ["excel_exports/01_raw_stock_prices.xlsx",
            "excel_exports/02_trading_signals.xlsx",
            "excel_exports/03_trade_log.xlsx",
            "excel_exports/04_portfolio_performance.xlsx",
            "excel_exports/05_model_comparison.xlsx"],
    }.get(phase, [])
    ok = True
    for f in expected:
        if os.path.exists(f) and os.path.getsize(f) > 0:
            log(f"  [OK] {f}")
        else:
            log(f"  [MISSING] {f}")
            ok = False
    return ok

def main():
    for d in ["data/raw","data/features","data/signals","data/backtest","models","excel_exports"]:
        os.makedirs(d, exist_ok=True)

    log(f"\n{'='*50}")
    log(f"  Stock Analysis System - Full Pipeline")
    log(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    log(f"{'='*50}\n")

    results = {}
    start   = time.time()

    for phase, script in PHASES.items():
        log(f"\n>>> Phase {phase}: {script}")
        log(f"    started {datetime.now().strftime('%H:%M:%S')}")
        t0 = time.time()
        ok = run(script)
        elapsed = time.time() - t0
        log(f"\n  outputs check:")
        files_ok = check_outputs(phase)
        results[phase] = ok and files_ok
        log(f"  phase {phase} {'PASSED' if results[phase] else 'FAILED'} ({elapsed:.0f}s)")
        if not ok:
            log(f"  stopping here - fix the error above then re-run: python run_all.py")
            break

    total = time.time() - start
    log(f"\n{'='*50}")
    log(f"  Summary ({total:.0f}s total)")
    log(f"{'='*50}")
    for p, ok in results.items():
        log(f"  Phase {p}: {'PASS' if ok else 'FAIL'}")

    if all(results.values()):
        log(f"\n  All done! Import files from excel_exports/ into Power BI.")
        log(f"  See PROJECT_GUIDE.txt for setup instructions.\n")

if __name__ == "__main__":
    main()
