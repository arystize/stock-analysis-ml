import sys
import os
import pickle
import importlib as _il
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import MinMaxScaler
import xgboost as xgb

try:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
except:
    pass

def log(msg=""): print(msg, flush=True)

os.makedirs("models", exist_ok=True)
os.makedirs("data/signals", exist_ok=True)

FEATURES = [
    "RSI", "MACD", "MACD_Signal", "MACD_Hist",
    "BB_Pct", "BB_Width", "ATR_Pct",
    "Volume_Ratio", "Return_1d", "Return_5d", "Return_10d",
    "Gap_Pct", "Volatility_10d", "Stoch_K", "Stoch_D",
    "Price_vs_SMA20", "Price_vs_SMA50", "SentimentScore",
]
TEST_FRAC    = 0.2
LSTM_LOOKBACK = 10
LSTM_EPOCHS   = 30
LSTM_BATCH    = 32
SEED          = 42

TF_AVAILABLE = False
_Sequential = _Dense = _LSTM = _Dropout = _Input = None
_EarlyStopping = _to_categorical = None


def _load_keras():
    global TF_AVAILABLE, _Sequential, _Dense, _LSTM
    global _Dropout, _Input, _EarlyStopping, _to_categorical
    for pkg in ["keras", "tensorflow.keras"]:
        try:
            root = pkg.split(".")[0]
            if _il.util.find_spec(root) is None:
                continue
            m = _il.import_module(f"{pkg}.models")
            l = _il.import_module(f"{pkg}.layers")
            c = _il.import_module(f"{pkg}.callbacks")
            u = _il.import_module(f"{pkg}.utils")
            _Sequential    = m.Sequential
            _LSTM          = l.LSTM
            _Dense         = l.Dense
            _Dropout       = l.Dropout
            _Input         = l.Input
            _EarlyStopping = c.EarlyStopping
            _to_categorical= u.to_categorical
            TF_AVAILABLE   = True
            log(f"  [keras] loaded via {pkg}")
            return
        except Exception as e:
            continue
    log("  [keras] not available - LSTM will be skipped")

_load_keras()

np_ver = tuple(int(x) for x in np.__version__.split(".")[:2])
if np_ver >= (2, 0):
    log(f"  [warn] NumPy {np.__version__} - if imports crash run: pip install \"numpy<2\"")


def split_time(df, frac=TEST_FRAC):
    idx = int(len(df) * (1 - frac))
    return df.iloc[:idx], df.iloc[idx:]


def eval_model(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    rep = classification_report(y_true, y_pred,
          target_names=["SELL","HOLD","BUY"], output_dict=True, zero_division=0)
    log(f"\n  {name} accuracy: {acc:.4f}")
    log(classification_report(y_true, y_pred,
        target_names=["SELL","HOLD","BUY"], zero_division=0))
    return {"Model": name, "Accuracy": round(acc,4),
            "BUY_F1": round(rep["BUY"]["f1-score"],4),
            "SELL_F1": round(rep["SELL"]["f1-score"],4),
            "HOLD_F1": round(rep["HOLD"]["f1-score"],4),
            "Macro_F1": round(rep["macro avg"]["f1-score"],4)}


def train_rf(X_tr, y_tr, X_te, y_te):
    log("\n[RF] training...")
    m = RandomForestClassifier(n_estimators=300, max_depth=12,
        min_samples_leaf=5, class_weight="balanced",
        random_state=SEED, n_jobs=-1)
    m.fit(X_tr.fillna(0), y_tr)
    pred = m.predict(X_te.fillna(0))
    prob = m.predict_proba(X_te.fillna(0))
    imp  = pd.DataFrame({"Feature": X_tr.columns, "Importance": m.feature_importances_})
    imp  = imp.sort_values("Importance", ascending=False)
    return m, pred, prob, eval_model("Random Forest", y_te, pred), imp


def train_xgb(X_tr, y_tr, X_te, y_te):
    log("\n[XGB] training...")
    counts = y_tr.value_counts()
    total  = len(y_tr)
    w      = y_tr.map(lambda c: (total / (3 * counts[c])) ** 0.5)
    m = xgb.XGBClassifier(
        objective="multi:softprob", num_class=3,
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
        eval_metric="mlogloss", random_state=SEED, n_jobs=-1, verbosity=0)
    m.fit(X_tr.fillna(0), y_tr, sample_weight=w,
          eval_set=[(X_te.fillna(0), y_te)], verbose=False)
    pred = m.predict(X_te.fillna(0))
    prob = m.predict_proba(X_te.fillna(0))
    imp  = pd.DataFrame({"Feature": X_tr.columns, "Importance": m.feature_importances_})
    imp  = imp.sort_values("Importance", ascending=False)
    return m, pred, prob, eval_model("XGBoost", y_te, pred), imp


def make_sequences(X, y, lookback):
    Xs, ys = [], []
    for i in range(lookback, len(X)):
        Xs.append(X[i-lookback:i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)


def train_lstm(X_tr, y_tr, X_te, y_te, lookback=LSTM_LOOKBACK):
    if not TF_AVAILABLE:
        return None, None, None, None, None
    log("\n[LSTM] building sequences...")
    sc      = MinMaxScaler()
    X_tr_s  = sc.fit_transform(X_tr.fillna(0))
    X_te_s  = sc.transform(X_te.fillna(0))
    Xtr, ytr = make_sequences(X_tr_s, y_tr.values, lookback)
    Xte, yte = make_sequences(X_te_s, y_te.values, lookback)
    ytr_cat  = _to_categorical(ytr, num_classes=3)
    nf       = Xtr.shape[2]

    model = _Sequential([
        _Input(shape=(lookback, nf)),
        _LSTM(64, return_sequences=False),
        _Dropout(0.4),
        _Dense(32, activation="relu"),
        _Dense(3, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    es = _EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    log("\n[LSTM] training...")
    model.fit(Xtr, ytr_cat, epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH,
              validation_split=0.1, callbacks=[es], verbose=1)

    prob_raw = model.predict(Xte)
    pred     = np.argmax(prob_raw, axis=1)
    metrics  = eval_model("LSTM", yte, pred)

    full_pred = np.full(len(y_te), 1)
    full_prob = np.full((len(y_te), 3), 1/3)
    full_pred[lookback:] = pred
    full_prob[lookback:] = prob_raw
    return model, full_pred, full_prob, metrics, sc


def main():
    log(f"\n{'='*50}")
    log("  Phase 3 - ML Models")
    log(f"{'='*50}\n")

    df = pd.read_csv("data/features/features.csv", parse_dates=["Date"])
    df.sort_values(["Ticker", "Date"], inplace=True)
    feat_cols = [f for f in FEATURES if f in df.columns]
    log(f"loaded {len(df)} rows, {len(feat_cols)} features\n")

    all_sigs, all_metrics, all_imp = [], [], []

    for ticker in df["Ticker"].unique():
        log(f"\n{'-'*45}")
        log(f"  {ticker}")
        log(f"{'-'*45}")
        t = df[df["Ticker"] == ticker].copy()
        t.dropna(subset=feat_cols + ["Label"], inplace=True)
        if len(t) < 200:
            log(f"  skipping - not enough data ({len(t)} rows)")
            continue

        train, test = split_time(t)
        Xtr = train[feat_cols]; ytr = train["Label"]
        Xte = test[feat_cols];  yte = test["Label"]
        log(f"  train: {len(train)}  test: {len(test)}")

        rf_m,  rf_pred,  rf_prob,  rf_met,  rf_imp  = train_rf(Xtr, ytr, Xte, yte)
        xgb_m, xgb_pred, xgb_prob, xgb_met, xgb_imp = train_xgb(Xtr, ytr, Xte, yte)
        lst_m, lst_pred, lst_prob, lst_met, _        = train_lstm(Xtr, ytr, Xte, yte)

        with open(f"models/rf_{ticker}.pkl",  "wb") as f: pickle.dump(rf_m,  f)
        with open(f"models/xgb_{ticker}.pkl", "wb") as f: pickle.dump(xgb_m, f)
        if lst_m: lst_m.save(f"models/lstm_{ticker}.keras")
        log(f"\n  models saved")

        sig = test[["Date","Ticker","Close","Volume","Label","LabelText",
                    "RSI","MACD","BB_Pct","ATR_Pct","SentimentScore"]].copy()
        sig["RF_Pred"]    = rf_pred
        sig["RF_Prob_BUY"]  = rf_prob[:, 2].round(4)
        sig["RF_Prob_SELL"] = rf_prob[:, 0].round(4)
        sig["XGB_Pred"]   = xgb_pred
        sig["XGB_Prob_BUY"]  = xgb_prob[:, 2].round(4)
        sig["XGB_Prob_SELL"] = xgb_prob[:, 0].round(4)
        if lst_pred is not None:
            sig["LSTM_Pred"]     = lst_pred
            sig["LSTM_Prob_BUY"] = lst_prob[:, 2].round(4)
        vote_cols = ["RF_Pred","XGB_Pred"] + (["LSTM_Pred"] if lst_pred is not None else [])
        sig["Ensemble_Pred"]   = sig[vote_cols].mode(axis=1)[0].astype(int)
        sig["Ensemble_Signal"] = sig["Ensemble_Pred"].map({0:"SELL",1:"HOLD",2:"BUY"})
        all_sigs.append(sig)

        for m in [rf_met, xgb_met]:
            m["Ticker"] = ticker; all_metrics.append(m)
        if lst_met:
            lst_met["Ticker"] = ticker; all_metrics.append(lst_met)

        rf_imp["Ticker"]  = ticker; rf_imp["Model"]  = "RandomForest"
        xgb_imp["Ticker"] = ticker; xgb_imp["Model"] = "XGBoost"
        all_imp += [rf_imp, xgb_imp]

    pd.concat(all_sigs, ignore_index=True).to_csv("data/signals/signals.csv", index=False)
    pd.DataFrame(all_metrics).to_csv("data/signals/model_metrics.csv", index=False)
    pd.concat(all_imp, ignore_index=True).to_csv("data/signals/feature_importance.csv", index=False)

    log(f"\n[OK] signals.csv")
    log(f"[OK] model_metrics.csv")
    log(f"[OK] feature_importance.csv")
    log("\nPhase 3 done. Run phase4_portfolio.py next.\n")


if __name__ == "__main__":
    main()
