import os
import math
import numpy as np
import pandas as pd
import yfinance as yf

# ---------------------------------------------------------
# Configuration (Matches stock_dashboard.py)
# ---------------------------------------------------------
STOCKS = {
    "0005.HK": "HSBC Holdings",
    "0700.HK": "Tencent Holdings",
    "1299.HK": "AIA Group"
}
LOG_FILE = "hk_stocks_daily_log_v4.csv"

def compute_indicators_and_forecast(df: pd.DataFrame, horizon_days: int = 5) -> dict:
    """Computes multi-layer indicators and 5-day ahead forecast matching stock_dashboard.py."""
    df = df.copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)

    # 1. Price & Trend
    df["SMA20"] = df["Close"].rolling(window=20).mean()
    df["SMA50"] = df["Close"].rolling(window=50).mean()
    df["SMA200"] = df["Close"].rolling(window=200).mean()

    # 2. Momentum (RSI 14 & MACD)
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    # 3. Volatility & Volume
    df["Daily_Ret"] = df["Close"].pct_change()
    df["Ann_Vol"] = df["Daily_Ret"].rolling(window=20).std() * np.sqrt(252) * 100
    df["Vol_SMA20"] = df["Volume"].rolling(window=20).mean()
    df["Vol_Ratio"] = df["Volume"] / df["Vol_SMA20"].replace(0, np.nan)

    # 4. 5-Day Ahead Ridge Forecast
    work = df.dropna(subset=["SMA20", "SMA50", "RSI", "Vol_Ratio", "Daily_Ret"]).copy()
    pred_ret_pct = None
    if len(work) >= 80:
        work["Target_Ret"] = work["Close"].shift(-horizon_days) / work["Close"] - 1.0
        work["F_Ret1"] = work["Daily_Ret"]
        work["F_Ret5"] = work["Close"].pct_change(5)
        work["F_MA_Spread"] = (work["Close"] - work["SMA20"]) / work["SMA20"]
        work["F_RSI"] = (work["RSI"] - 50.0) / 50.0
        work["F_Vol"] = np.log1p(work["Vol_Ratio"].clip(lower=0))

        features = ["F_Ret1", "F_Ret5", "F_MA_Spread", "F_RSI", "F_Vol"]
        train_df = work.dropna(subset=features + ["Target_Ret"]).copy()
        if len(train_df) >= 60:
            X = train_df[features].values
            y = train_df["Target_Ret"].values
            X_full = np.column_stack([np.ones(len(X)), X])
            lam = 5.0
            reg = lam * np.eye(X_full.shape[1])
            reg[0, 0] = 0.0
            beta_full = np.linalg.solve(X_full.T @ X_full + reg, X_full.T @ y)

            latest_row = work.iloc[-1]
            x_now = np.concatenate([[1.0], latest_row[features].values.astype(float)])
            pred_ret_pct = round(float(x_now @ beta_full) * 100, 2)

    latest = df.iloc[-1]
    prev = df.iloc[-2]
    ret_1d = ((latest["Close"] - prev["Close"]) / prev["Close"]) * 100
    rsi_val = latest["RSI"] if pd.notna(latest["RSI"]) else 50.0

    return {
        "Date": df.index[-1].strftime("%Y-%m-%d"),
        "Ticker": None,  # Filled by caller
        "Close": round(float(latest["Close"]), 2),
        "1D_Ret_%": round(float(ret_1d), 2),
        "SMA20": round(float(latest["SMA20"]), 2) if pd.notna(latest["SMA20"]) else None,
        "SMA50": round(float(latest["SMA50"]), 2) if pd.notna(latest["SMA50"]) else None,
        "SMA200": round(float(latest["SMA200"]), 2) if pd.notna(latest["SMA200"]) else None,
        "RSI14": round(float(rsi_val), 1),
        "MACD_Hist": round(float(latest["MACD_Hist"]), 3),
        "Ann_Vol_%": round(float(latest["Ann_Vol"]), 2) if pd.notna(latest["Ann_Vol"]) else None,
        "Vol_Ratio": round(float(latest["Vol_Ratio"]), 2) if pd.notna(latest["Vol_Ratio"]) else None,
        "Pred_Ret_%": pred_ret_pct
    }

def run_daily_capture():
    records = []
    for ticker in STOCKS.keys():
        df = yf.Ticker(ticker).history(period="2y", interval="1d")
        if df.empty or len(df) < 30:
            print(f"Skipping {ticker}: insufficient data.")
            continue
        rec = compute_indicators_and_forecast(df, horizon_days=5)
        rec["Ticker"] = ticker
        records.append(rec)

    if records:
        new_df = pd.DataFrame(records)
        if os.path.exists(LOG_FILE):
            old_df = pd.read_csv(LOG_FILE)
            comb = pd.concat([old_df, new_df], ignore_index=True)
            comb.drop_duplicates(subset=["Date", "Ticker"], keep="last", inplace=True)
        else:
            comb = new_df
        comb.to_csv(LOG_FILE, index=False)
        print(f"Successfully updated {LOG_FILE} with {len(records)} rows.")

if __name__ == "__main__":
    run_daily_capture()
