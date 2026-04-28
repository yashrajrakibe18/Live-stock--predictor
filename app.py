"""
app.py  –  StockSage AI
Models are trained ONCE synchronously at startup via gunicorn_config.py
preload. MODELS dict is populated before any request is served.
"""

import os, warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from flask import Flask, render_template, jsonify

warnings.filterwarnings("ignore")

app = Flask(__name__)

# Populated by train_all() called from gunicorn_config.py on_starting hook
MODELS: dict = {}

# ─── FEATURE ENGINEERING ─────────────────────────────────────────────────────

STOCKS = {
    "RELIANCE.NS":   "Reliance Industries",
    "TCS.NS":        "Tata Consultancy Services",
    "INFY.NS":       "Infosys",
    "HDFCBANK.NS":   "HDFC Bank",
    "ICICIBANK.NS":  "ICICI Bank",
    "WIPRO.NS":      "Wipro",
    "SBIN.NS":       "State Bank of India",
    "BAJFINANCE.NS": "Bajaj Finance",
    "HINDUNILVR.NS": "Hindustan Unilever",
    "ADANIENT.NS":   "Adani Enterprises",
}

LOOK_BACK   = 30
FUTURE_DAYS = 7
START_DATE  = (datetime.today() - timedelta(days=5 * 365)).strftime("%Y-%m-%d")
END_DATE    = datetime.today().strftime("%Y-%m-%d")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c = df["Close"]
    df["ma7"]         = c.rolling(7).mean()
    df["ma21"]        = c.rolling(21).mean()
    df["ma50"]        = c.rolling(50).mean()
    df["ret1"]        = c.pct_change(1)
    df["ret5"]        = c.pct_change(5)
    df["ret21"]       = c.pct_change(21)
    df["std7"]        = c.rolling(7).std()
    df["std21"]       = c.rolling(21).std()
    delta             = c.diff()
    gain              = delta.clip(lower=0).rolling(14).mean()
    loss              = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"]         = 100 - 100 / (1 + gain / (loss + 1e-9))
    ema12             = c.ewm(span=12, adjust=False).mean()
    ema26             = c.ewm(span=26, adjust=False).mean()
    df["macd"]        = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    bb_mid            = c.rolling(20).mean()
    bb_std            = c.rolling(20).std()
    df["bb_pos"]      = (c - bb_mid) / (2 * bb_std + 1e-9)
    for lag in range(1, LOOK_BACK + 1):
        df[f"lag_{lag}"] = c.shift(lag)
    df.dropna(inplace=True)
    return df


def get_signal(cur: float, pred: float) -> str:
    pct = (pred - cur) / cur * 100
    if pct > 1.5:  return "BUY"
    if pct < -1.5: return "SELL"
    return "HOLD"


def train_stock(ticker: str, name: str) -> dict:
    import yfinance as yf
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_squared_error, mean_absolute_error

    raw = yf.download(ticker, start=START_DATE, end=END_DATE,
                      progress=False, auto_adjust=True)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw[["Open", "High", "Low", "Close", "Volume"]].dropna()

    df  = add_features(raw)
    feature_cols = [c for c in df.columns if c != "Close"]
    X, y = df[feature_cols].values, df["Close"].values

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    sx, sy = MinMaxScaler(), MinMaxScaler()
    Xtr = sx.fit_transform(X_train)
    Xte = sx.transform(X_test)
    ytr = sy.fit_transform(y_train.reshape(-1, 1)).ravel()

    model = Ridge(alpha=1.0)
    model.fit(Xtr, ytr)

    yp  = sy.inverse_transform(model.predict(Xte).reshape(-1, 1)).ravel()
    rmse = float(np.sqrt(mean_squared_error(y_test, yp)))
    mae  = float(mean_absolute_error(y_test, yp))

    # iterative future forecast
    ch, vh = list(raw["Close"].values), list(raw["Volume"].values)
    future_prices = []
    for _ in range(FUTURE_DAYS):
        tmp = pd.DataFrame({"Open": ch, "High": ch, "Low": ch, "Close": ch, "Volume": vh})
        feat = add_features(tmp)
        if feat.empty:
            future_prices.append(ch[-1]); ch.append(ch[-1]); vh.append(vh[-1]); continue
        row  = feat[feature_cols].iloc[-1].values
        pred = float(sy.inverse_transform(
            model.predict(sx.transform(row.reshape(1, -1))).reshape(-1, 1))[0, 0])
        future_prices.append(pred); ch.append(pred); vh.append(vh[-1])

    cur   = float(raw["Close"].iloc[-1])
    pred  = float(future_prices[-1])
    pct   = round((pred - cur) / cur * 100, 2)
    hist  = raw["Close"].tail(180).reset_index()
    hist.columns = ["Date", "Close"]
    hist["Date"] = hist["Date"].astype(str)
    fdates = pd.date_range(start=raw.index[-1] + timedelta(days=1), periods=FUTURE_DAYS, freq="B")
    ly = raw["Close"].tail(252)

    return {
        "ticker": ticker, "name": name,
        "rmse": round(rmse, 2), "mae": round(mae, 2),
        "current_price": round(cur, 2), "predicted_price": round(pred, 2),
        "pct_change": pct, "recommendation": get_signal(cur, pred),
        "high_52w": round(float(ly.max()), 2), "low_52w": round(float(ly.min()), 2),
        "avg_volume": int(raw["Volume"].tail(30).mean()),
        "future_dates": [d.strftime("%Y-%m-%d") for d in fdates],
        "future_prices": [round(p, 2) for p in future_prices],
        "hist_dates": hist["Date"].tolist(),
        "hist_prices": hist["Close"].round(2).tolist(),
        "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


def train_all():
    """Called synchronously before gunicorn forks workers."""
    global MODELS
    print("[STARTUP] Training models — this may take 2-3 minutes...")
    for ticker, name in STOCKS.items():
        try:
            print(f"  → {ticker} ...", flush=True)
            MODELS[ticker] = train_stock(ticker, name)
            print(f"  ✓ {ticker}  rec={MODELS[ticker]['recommendation']}", flush=True)
        except Exception as e:
            print(f"  ✗ {ticker}: {e}", flush=True)
    print(f"[STARTUP] Done. {len(MODELS)}/10 models ready.", flush=True)


# ── Called directly when running `python app.py` locally ─────────────────────
if os.environ.get("FLASK_RUN_DIRECT"):
    train_all()

# ─── ROUTES ──────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    stocks_meta = sorted([
        {"ticker": t, "name": b["name"], "current_price": b["current_price"],
         "predicted_price": b["predicted_price"], "pct_change": b.get("pct_change", 0),
         "recommendation": b["recommendation"], "rmse": b["rmse"],
         "mae": b["mae"], "last_updated": b["last_updated"]}
        for t, b in MODELS.items()
    ], key=lambda x: x["name"])
    return render_template("index.html", stocks=stocks_meta, ready=True,
                           progress=len(MODELS), total=len(STOCKS))


@app.route("/api/stock/<path:ticker>")
def api_stock(ticker):
    b = MODELS.get(ticker)
    if not b:
        return jsonify({"error": f"'{ticker}' not found"}), 404
    return jsonify(b)


@app.route("/api/stocks")
def api_stocks():
    return jsonify(sorted(
        [{"ticker": t, "name": b["name"], "current_price": b["current_price"],
          "predicted_price": b["predicted_price"], "pct_change": b.get("pct_change", 0),
          "recommendation": b["recommendation"]} for t, b in MODELS.items()],
        key=lambda x: x["name"]))


@app.route("/health")
def health():
    return jsonify({"status": "ok", "models_loaded": len(MODELS)})


if __name__ == "__main__":
    train_all()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
