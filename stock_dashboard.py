import os
import math
from datetime import datetime
import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Multi-Layer Stock Scorecard & Forecast Dashboard (0005, 0700, 1299)",
    page_icon="📊",
    layout="wide"
)

# Custom CSS to shrink st.metric font sizes and prevent HK$7xx truncation
st.markdown(
    """
    <style>
    [data-testid="stMetricValue"] {
        font-size: 1.25rem !important;
        line-height: 1.2 !important;
    }
    [data-testid="stMetricValue"] > div {
        white-space: nowrap !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.85rem !important;
    }
    [data-testid="stMetricDelta"] {
        font-size: 0.80rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📊 Multi-Layer Stock Scorecard & Forecast Dashboard")
st.markdown(
    "Comprehensive 6-panel analytical scorecard for **HSBC Holdings (0005.HK)**, "
    "**Tencent Holdings (0700.HK)**, and **AIA Group (1299.HK)** benchmarked against **Hang Seng Index (`^HSI`)**."
)

# ---------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------
STOCKS = {
    "0005.HK": "HSBC Holdings (0005.HK)",
    "0700.HK": "Tencent Holdings (0700.HK)",
    "1299.HK": "AIA Group (1299.HK)"
}
BENCHMARK_TICKER = "^HSI"
BENCHMARK_NAME = "Hang Seng Index (^HSI)"
LOG_FILE = "hk_stocks_daily_log_v4.csv"

# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
st.sidebar.header("⚙️ Scorecard Settings")

auto_refresh = st.sidebar.checkbox("⏱️ Auto-Refresh Every 5 Minutes", value=True)
selected_ticker = st.sidebar.selectbox(
    "Select Primary Stock Scorecard:",
    options=list(STOCKS.keys()),
    format_func=lambda x: STOCKS[x]
)

horizon = st.sidebar.selectbox(
    "Forecast & Analysis Horizon:",
    options=["Daily to Weekly (Short-Term)", "Monthly to Quarterly (Medium-Term)", "Quarterly to Annual (Long-Term)"],
    index=0
)

period_map = {
    "Daily to Weekly (Short-Term)": "6mo",
    "Monthly to Quarterly (Medium-Term)": "1y",
    "Quarterly to Annual (Long-Term)": "2y"
}
chart_period = period_map[horizon]

if st.sidebar.button("🔄 Force Refresh Data"):
    st.cache_data.clear()

st.sidebar.markdown("---")
st.sidebar.info(
    "**Horizon Focus Guide:**\n"
    "- **Daily–Weekly:** Prioritize Price/Trend, Momentum (RSI/MACD), Volatility, & Volume/VWAP.\n"
    "- **Monthly–Quarterly:** Balance Trend/Momentum with Valuation & Earnings.\n"
    "- **Quarterly–Annual:** Prioritize Valuation (P/E, P/B, PEG) & Fundamentals (ROE, Growth, Yield)."
)

# ---------------------------------------------------------
# Data Fetching & Multi-Layer Indicator Computation
# ---------------------------------------------------------
@st.cache_data(ttl=300)
def fetch_full_history(ticker: str, period: str = "2y") -> pd.DataFrame:
    df = yf.Ticker(ticker).history(period=period, interval="1d")
    if df.empty:
        return df
    df.index = pd.to_datetime(df.index).tz_localize(None)

    # 1. Price & Trend Indicators
    df["SMA20"] = df["Close"].rolling(window=20).mean()
    df["SMA50"] = df["Close"].rolling(window=50).mean()
    df["SMA200"] = df["Close"].rolling(window=200).mean()

    # 2. Momentum Indicators
    # RSI (14)
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    # MACD (12, 26, 9)
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    # ROC (12-day Rate of Change)
    df["ROC"] = ((df["Close"] - df["Close"].shift(12)) / df["Close"].shift(12)) * 100

    # 3. Volatility & Risk Indicators
    df["Daily_Ret"] = df["Close"].pct_change()
    df["Ann_Vol"] = df["Daily_Ret"].rolling(window=20).std() * np.sqrt(252) * 100

    # ATR (14)
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close = (df["Low"] - df["Close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(window=14).mean()

    # Bollinger Bands (20, 2)
    bb_std = df["Close"].rolling(window=20).std()
    df["BB_Upper"] = df["SMA20"] + 2 * bb_std
    df["BB_Lower"] = df["SMA20"] - 2 * bb_std
    df["BB_Width"] = ((df["BB_Upper"] - df["BB_Lower"]) / df["SMA20"]) * 100
    df["BB_Pos"] = (df["Close"] - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"]).replace(0, np.nan)

    # Drawdown
    df["Cum_Max"] = df["Close"].cummax()
    df["Drawdown"] = ((df["Close"] - df["Cum_Max"]) / df["Cum_Max"]) * 100

    # 4. Volume & Liquidity Indicators
    df["Vol_SMA20"] = df["Volume"].rolling(window=20).mean()
    df["Vol_Ratio"] = df["Volume"] / df["Vol_SMA20"].replace(0, np.nan)
    df["Dollar_Vol"] = df["Close"] * df["Volume"]

    # On-Balance Volume (OBV)
    obv_dir = np.sign(df["Close"].diff()).fillna(0)
    df["OBV"] = (obv_dir * df["Volume"]).cumsum()

    # Rolling 20-Day VWAP Approximation
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
    df["VWAP20"] = (typical_price * df["Volume"]).rolling(window=20).sum() / df["Volume"].rolling(window=20).sum().replace(0, np.nan)

    return df

@st.cache_data(ttl=1800)
def fetch_fundamentals(ticker: str) -> dict:
    try:
        info = yf.Ticker(ticker).info
        return {
            "Trailing P/E": info.get("trailingPE"),
            "Forward P/E": info.get("forwardPE"),
            "Price / Book (P/B)": info.get("priceToBook"),
            "PEG Ratio": info.get("pegRatio"),
            "EPS Growth (YoY)": info.get("earningsGrowth"),
            "Revenue Growth (YoY)": info.get("revenueGrowth"),
            "Return on Equity (ROE)": info.get("returnOnEquity"),
            "Return on Assets (ROA)": info.get("returnOnAssets"),
            "Debt-to-Equity": info.get("debtToEquity"),
            "Dividend Yield": info.get("dividendYield"),
            "Beta": info.get("beta"),
            "52W High": info.get("fiftyTwoWeekHigh"),
            "52W Low": info.get("fiftyTwoWeekLow"),
            "Market Cap": info.get("marketCap")
        }
    except Exception:
        return {}

# ---------------------------------------------------------
# Forecast & Evaluation Engine (Ridge / Linear Trend + Momentum)
# ---------------------------------------------------------
def run_forecast_and_backtest(df: pd.DataFrame, horizon_days: int = 5) -> dict:
    """
    Lightweight walk-forward regression using lag return, MA spread, RSI, and Volume Ratio
    to generate next-period probabilistic return range and out-of-sample evaluation metrics.
    """
    work = df.copy().dropna(subset=["SMA20", "SMA50", "RSI", "Vol_Ratio", "Daily_Ret"])
    if len(work) < 80:
        return {}

    work["Target_Ret"] = work["Close"].shift(-horizon_days) / work["Close"] - 1.0
    work["F_Ret1"] = work["Daily_Ret"]
    work["F_Ret5"] = work["Close"].pct_change(5)
    work["F_MA_Spread"] = (work["Close"] - work["SMA20"]) / work["SMA20"]
    work["F_RSI"] = (work["RSI"] - 50.0) / 50.0
    work["F_Vol"] = np.log1p(work["Vol_Ratio"].clip(lower=0))

    features = ["F_Ret1", "F_Ret5", "F_MA_Spread", "F_RSI", "F_Vol"]
    train_df = work.dropna(subset=features + ["Target_Ret"]).copy()
    if len(train_df) < 60:
        return {}

    X = train_df[features].values
    y = train_df["Target_Ret"].values

    # Walk-forward expanding window validation (last 40 observations)
    test_size = min(40, len(train_df) // 3)
    split_idx = len(train_df) - test_size

    preds = []
    actuals = []
    lam = 5.0  # L2 ridge regularization

    for i in range(split_idx, len(train_df)):
        X_tr = np.column_stack([np.ones(i), X[:i]])
        y_tr = y[:i]
        reg = lam * np.eye(X_tr.shape[1])
        reg[0, 0] = 0.0
        beta = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ y_tr)
        x_te = np.concatenate([[1.0], X[i]])
        preds.append(float(x_te @ beta))
        actuals.append(float(y[i]))

    preds = np.array(preds)
    actuals = np.array(actuals)
    residuals = actuals - preds
    resid_std = np.std(residuals, ddof=1) if len(residuals) > 1 else 0.02

    # Evaluation Metrics
    mae = np.mean(np.abs(residuals))
    rmse = np.sqrt(np.mean(residuals ** 2))
    # SMAPE on gross return factor (1 + r)
    smape = np.mean(2 * np.abs(preds - actuals) / (np.abs(1 + preds) + np.abs(1 + actuals))) * 100
    dir_acc = np.mean(np.sign(preds) == np.sign(actuals)) * 100

    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((actuals - np.mean(actuals)) ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    # Strategy Sharpe (long if pred > 0, flat/short otherwise)
    strat_rets = np.sign(preds) * actuals
    periods_per_year = 252 / horizon_days
    sharpe = (np.mean(strat_rets) / np.std(strat_rets, ddof=1)) * np.sqrt(periods_per_year) if np.std(strat_rets, ddof=1) > 0 else 0.0

    # Fit on full available labeled set for next-period forecast
    X_full = np.column_stack([np.ones(len(X)), X])
    reg = lam * np.eye(X_full.shape[1])
    reg[0, 0] = 0.0
    beta_full = np.linalg.solve(X_full.T @ X_full + reg, X_full.T @ y)

    latest_row = work.iloc[-1]
    x_now = np.concatenate([[1.0], latest_row[features].values.astype(float)])
    pred_ret = float(x_now @ beta_full)

    curr_price = float(latest_row["Close"])
    pred_price = curr_price * (1 + pred_ret)
    ci_low = curr_price * (1 + pred_ret - 1.28 * resid_std)   # ~80% confidence interval
    ci_high = curr_price * (1 + pred_ret + 1.28 * resid_std)

    # Normal CDF approximation for Up probability
    z = pred_ret / max(resid_std, 1e-4)
    prob_up = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0))) * 100

    return {
        "horizon_days": horizon_days,
        "pred_ret_pct": pred_ret * 100,
        "pred_price": pred_price,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "prob_up": prob_up,
        "MAE_pct": mae * 100,
        "RMSE_pct": rmse * 100,
        "SMAPE_pct": smape,
        "Dir_Acc_pct": dir_acc,
        "R2": r2,
        "Sharpe": sharpe
    }

def compute_period_returns(df: pd.DataFrame) -> dict:
    if len(df) < 2:
        return {}
    c = df["Close"]
    curr = c.iloc[-1]
    def safe_ret(bars):
        return ((curr - c.iloc[-1 - bars]) / c.iloc[-1 - bars]) * 100 if len(c) > bars else np.nan
    return {
        "1D": safe_ret(1),
        "1W (5D)": safe_ret(5),
        "1M (21D)": safe_ret(21),
        "3M (63D)": safe_ret(63),
        "12M (252D)": safe_ret(252)
    }

def append_daily_log(record: dict):
    new_df = pd.DataFrame([record])
    if os.path.exists(LOG_FILE):
        old_df = pd.read_csv(LOG_FILE)
        comb = pd.concat([old_df, new_df], ignore_index=True)
        comb.drop_duplicates(subset=["Date", "Ticker"], keep="last", inplace=True)
    else:
        comb = new_df
    comb.to_csv(LOG_FILE, index=False)

# ---------------------------------------------------------
# Live Dashboard Rendering
# ---------------------------------------------------------
run_every = "5m" if auto_refresh else None

@st.fragment(run_every=run_every)
def render_scorecard():
    df_all = fetch_full_history(selected_ticker, period="2y")
    hsi_all = fetch_full_history(BENCHMARK_TICKER, period="2y")
    fund = fetch_fundamentals(selected_ticker)

    if df_all.empty or len(df_all) < 30:
        st.error(f"Insufficient market data returned for {selected_ticker}.")
        return

    # Slice for selected chart period
    days_slice = {"6mo": 126, "1y": 252, "2y": 504}[chart_period]
    df = df_all.tail(days_slice).copy()
    hsi = hsi_all.tail(days_slice).copy() if not hsi_all.empty else pd.DataFrame()

    latest = df_all.iloc[-1]
    rets = compute_period_returns(df_all)
    hsi_rets = compute_period_returns(hsi_all) if not hsi_all.empty else {}

    # Benchmark-relative return (1M & 12M)
    rel_1m = rets.get("1M (21D)", np.nan) - hsi_rets.get("1M (21D)", np.nan)
    rel_12m = rets.get("12M (252D)", np.nan) - hsi_rets.get("12M (252D)", np.nan)

    # 52-Week Range
    w52_df = df_all.tail(252)
    high_52w = fund.get("52W High") or w52_df["High"].max()
    low_52w = fund.get("52W Low") or w52_df["Low"].min()
    pos_52w = ((latest["Close"] - low_52w) / (high_52w - low_52w)) * 100 if high_52w > low_52w else 50.0

    # Composite Momentum Score (0-100)
    rsi_val = latest["RSI"] if pd.notna(latest["RSI"]) else 50.0
    trend_bonus = 15 if latest["Close"] > latest["SMA50"] else -15
    macd_bonus = 10 if latest["MACD_Hist"] > 0 else -10
    mom_score = float(np.clip(rsi_val + trend_bonus + macd_bonus, 0, 100))

    # Beta calculation against ^HSI if info missing
    beta_val = fund.get("Beta")
    if beta_val is None and not hsi_all.empty:
        aligned = pd.concat([df_all["Daily_Ret"], hsi_all["Daily_Ret"]], axis=1).dropna()
        if len(aligned) > 30:
            cov = np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])[0, 1]
            var_m = np.var(aligned.iloc[:, 1])
            beta_val = cov / var_m if var_m > 0 else np.nan

    # Forecast & Backtest
    horizon_days = {"Daily to Weekly (Short-Term)": 5, "Monthly to Quarterly (Medium-Term)": 21, "Quarterly to Annual (Long-Term)": 63}[horizon]
    fc = run_forecast_and_backtest(df_all, horizon_days=horizon_days)

    # Archive daily snapshot
    append_daily_log({
        "Date": df_all.index[-1].strftime("%Y-%m-%d"),
        "Ticker": selected_ticker,
        "Close": round(latest["Close"], 2),
        "1D_Ret_%": round(rets.get("1D", 0), 2),
        "SMA20": round(latest["SMA20"], 2) if pd.notna(latest["SMA20"]) else None,
        "SMA50": round(latest["SMA50"], 2) if pd.notna(latest["SMA50"]) else None,
        "SMA200": round(latest["SMA200"], 2) if pd.notna(latest["SMA200"]) else None,
        "RSI14": round(rsi_val, 1),
        "MACD_Hist": round(latest["MACD_Hist"], 3),
        "Ann_Vol_%": round(latest["Ann_Vol"], 2) if pd.notna(latest["Ann_Vol"]) else None,
        "Vol_Ratio": round(latest["Vol_Ratio"], 2) if pd.notna(latest["Vol_Ratio"]) else None,
        "Pred_Ret_%": round(fc.get("pred_ret_pct", 0), 2) if fc else None
    })

    # Top Header Status Bar
    st.caption(
        f"Last Synced: **{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}** | "
        f"Active Scorecard: **{STOCKS[selected_ticker]}** | "
        f"Benchmark: **{BENCHMARK_NAME}** | Horizon: **{horizon}**"
    )

    # Executive Top Strip: High-Signal KPI Summary
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Closing Price", f"HK${latest['Close']:,.2f}", f"{rets.get('1D', 0):+.2f}% (1D)")
    k2.metric("vs. ^HSI (1M / 12M)", f"{rel_1m:+.2f}%", f"{rel_12m:+.2f}% (12M Alpha)")
    k3.metric("Momentum Score", f"{mom_score:.0f} / 100", f"RSI(14): {rsi_val:.1f}")
    k4.metric("Annualized Volatility", f"{latest['Ann_Vol']:.1f}%", f"ATR(14): HK${latest['ATR14']:.2f}")
    k5.metric("Volume vs. 20D Avg", f"{latest['Vol_Ratio']:.2f}x", f"Vol: {int(latest['Volume']):,}")
    pe_str = f"{fund.get('Trailing P/E'):.1f}x" if fund.get("Trailing P/E") else "N/A"
    pb_str = f"P/B: {fund.get('Price / Book (P/B)'):.2f}x" if fund.get("Price / Book (P/B)") else "P/B: N/A"
    k6.metric("Trailing P/E", pe_str, pb_str)

    st.markdown("---")

    # =========================================================
    # ROW 1: PANEL 1 (TREND) & PANEL 2 (MOMENTUM)
    # =========================================================
    col_trend, col_mom = st.columns([1.35, 1.0])

    with col_trend:
        st.subheader("1️⃣ Price & Trend Panel")
        t_c1, t_c2, t_c3 = st.columns(3)
        t_c1.metric("52-Week Range", f"{low_52w:,.1f} – {high_52w:,.1f}", f"{pos_52w:.0f}% of Range")
        t_c2.metric("SMA 20 / SMA 50", f"{latest['SMA20']:,.1f} / {latest['SMA50']:,.1f}")
        sma200_disp = f"HK${latest['SMA200']:,.2f}" if pd.notna(latest["SMA200"]) else "N/A"
        t_c3.metric("200-Day SMA", sma200_disp, "Above 200D" if pd.notna(latest["SMA200"]) and latest["Close"] > latest["SMA200"] else "Below 200D")

        fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
        fig_trend.add_trace(
            go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name="Price"),
            secondary_y=False
        )
        fig_trend.add_trace(go.Scatter(x=df.index, y=df["SMA20"], line=dict(color="#FF9800", width=1.3), name="SMA 20"), secondary_y=False)
        fig_trend.add_trace(go.Scatter(x=df.index, y=df["SMA50"], line=dict(color="#2196F3", width=1.3), name="SMA 50"), secondary_y=False)
        if df["SMA200"].notna().any():
            fig_trend.add_trace(go.Scatter(x=df.index, y=df["SMA200"], line=dict(color="#4CAF50", width=1.6), name="SMA 200"), secondary_y=False)

        if not hsi.empty:
            hsi_rebased = hsi["Close"] * (df["Close"].iloc[0] / hsi["Close"].iloc[0])
            fig_trend.add_trace(
                go.Scatter(x=hsi.index, y=hsi_rebased, line=dict(color="#555555", width=1.3, dash="dot"), name="^HSI (Rebased)"),
                secondary_y=False
            )

        fig_trend.update_layout(
            height=360, xaxis_rangeslider_visible=False, template="plotly_white",
            margin=dict(l=10, r=10, t=25, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        fig_trend.update_yaxes(title_text="Price (HKD)", secondary_y=False)
        st.plotly_chart(fig_trend, use_container_width=True)

    with col_mom:
        st.subheader("2️⃣ Momentum Panel")
        m_c1, m_c2, m_c3, m_c4 = st.columns(4)
        m_c1.metric("1W Return", f"{rets.get('1W (5D)', 0):+.2f}%")
        m_c2.metric("1M Return", f"{rets.get('1M (21D)', 0):+.2f}%")
        m_c3.metric("3M Return", f"{rets.get('3M (63D)', 0):+.2f}%")
        m_c4.metric("12M Return", f"{rets.get('12M (252D)', 0):+.2f}%" if pd.notna(rets.get("12M (252D)")) else "N/A")

        fig_mom = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.5, 0.5])
        fig_mom.add_trace(go.Scatter(x=df.index, y=df["RSI"], line=dict(color="#9C27B0", width=1.5), name="RSI (14)"), row=1, col=1)
        fig_mom.add_hline(y=70, line_dash="dash", line_color="red", row=1, col=1)
        fig_mom.add_hline(y=30, line_dash="dash", line_color="green", row=1, col=1)
        fig_mom.update_yaxes(title_text="RSI", range=[0, 100], row=1, col=1)

        hist_colors = ["#26A69A" if v >= 0 else "#EF5350" for v in df["MACD_Hist"]]
        fig_mom.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], marker_color=hist_colors, name="MACD Hist"), row=2, col=1)
        fig_mom.add_trace(go.Scatter(x=df.index, y=df["MACD"], line=dict(color="#1976D2", width=1.2), name="MACD"), row=2, col=1)
        fig_mom.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], line=dict(color="#FF9800", width=1.2), name="Signal"), row=2, col=1)
        fig_mom.update_yaxes(title_text="MACD", row=2, col=1)

        fig_mom.update_layout(
            height=360, template="plotly_white", margin=dict(l=10, r=10, t=25, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_mom, use_container_width=True)

    st.markdown("---")

    # =========================================================
    # ROW 2: PANEL 3 (VOLATILITY & RISK) & PANEL 4 (VOLUME & LIQUIDITY)
    # =========================================================
    col_risk, col_vol = st.columns(2)

    with col_risk:
        st.subheader("3️⃣ Volatility & Risk Panel")
        r_c1, r_c2, r_c3, r_c4 = st.columns(4)
        r_c1.metric("Max Drawdown", f"{df['Drawdown'].min():.2f}%", f"Current: {latest['Drawdown']:.2f}%")
        r_c2.metric("Beta (vs. ^HSI)", f"{beta_val:.2f}" if pd.notna(beta_val) else "N/A")
        r_c3.metric("BB Width (%)", f"{latest['BB_Width']:.2f}%")
        r_c4.metric("BB Position", f"{latest['BB_Pos']*100:.0f}%", "0%=Lower, 100%=Upper")

        fig_risk = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.6, 0.4])
        fig_risk.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], line=dict(color="rgba(33,150,243,0.4)", width=1), name="BB Upper"), row=1, col=1)
        fig_risk.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"], line=dict(color="rgba(33,150,243,0.4)", width=1), fill="tonexty", fillcolor="rgba(33,150,243,0.08)", name="BB Band"), row=1, col=1)
        fig_risk.add_trace(go.Scatter(x=df.index, y=df["Close"], line=dict(color="#111111", width=1.5), name="Close"), row=1, col=1)
        fig_risk.update_yaxes(title_text="Bollinger Bands", row=1, col=1)

        fig_risk.add_trace(go.Scatter(x=df.index, y=df["Drawdown"], fill="tozeroy", line=dict(color="#E53935", width=1.2), name="Drawdown %"), row=2, col=1)
        fig_risk.update_yaxes(title_text="Drawdown %", row=2, col=1)

        fig_risk.update_layout(
            height=330, template="plotly_white", margin=dict(l=10, r=10, t=25, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_risk, use_container_width=True)

    with col_vol:
        st.subheader("4️⃣ Volume & Liquidity Panel")
        v_c1, v_c2, v_c3, v_c4 = st.columns(4)
        v_c1.metric("Daily Volume", f"{int(latest['Volume']):,}")
        v_c2.metric("20D Avg Volume", f"{int(latest['Vol_SMA20']):,}")
        v_c3.metric("20D VWAP", f"HK${latest['VWAP20']:,.2f}", "Above VWAP" if latest["Close"] > latest["VWAP20"] else "Below VWAP")
        v_c4.metric("Dollar Volume", f"HK${latest['Dollar_Vol']/1e6:,.1f}M")

        fig_vol = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.55, 0.45])
        v_colors = ["#26A69A" if c >= o else "#EF5350" for c, o in zip(df["Close"], df["Open"])]
        fig_vol.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=v_colors, name="Daily Vol"), row=1, col=1)
        fig_vol.add_trace(go.Scatter(x=df.index, y=df["Vol_SMA20"], line=dict(color="#FF9800", width=1.5), name="20D Avg Vol"), row=1, col=1)
        fig_vol.update_yaxes(title_text="Volume", row=1, col=1)

        fig_vol.add_trace(go.Scatter(x=df.index, y=df["OBV"], line=dict(color="#00897B", width=1.6), name="OBV"), row=2, col=1)
        fig_vol.update_yaxes(title_text="OBV", row=2, col=1)

        fig_vol.update_layout(
            height=330, template="plotly_white", margin=dict(l=10, r=10, t=25, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_vol, use_container_width=True)

    st.markdown("---")

    # =========================================================
    # ROW 3: PANEL 5 (FUNDAMENTALS) & PANEL 6 (FORECAST & EVALUATION)
    # =========================================================
    col_fund, col_fc = st.columns([1.0, 1.25])

    with col_fund:
        st.subheader("5️⃣ Valuation & Fundamentals Panel")
        def fmt_pct(v):
            return f"{v*100:.2f}%" if v is not None else "N/A"
        def fmt_num(v, suffix=""):
            return f"{v:.2f}{suffix}" if v is not None else "N/A"

        fund_rows = [
            {"Metric": "Trailing P/E", "Value": fmt_num(fund.get("Trailing P/E"), "x"), "Category": "Valuation"},
            {"Metric": "Forward P/E", "Value": fmt_num(fund.get("Forward P/E"), "x"), "Category": "Valuation"},
            {"Metric": "Price-to-Book (P/B)", "Value": fmt_num(fund.get("Price / Book (P/B)"), "x"), "Category": "Valuation"},
            {"Metric": "PEG Ratio", "Value": fmt_num(fund.get("PEG Ratio")), "Category": "Valuation"},
            {"Metric": "EPS Growth (YoY)", "Value": fmt_pct(fund.get("EPS Growth (YoY)")), "Category": "Growth"},
            {"Metric": "Revenue Growth (YoY)", "Value": fmt_pct(fund.get("Revenue Growth (YoY)")), "Category": "Growth"},
            {"Metric": "Return on Equity (ROE)", "Value": fmt_pct(fund.get("Return on Equity (ROE)")), "Category": "Profitability"},
            {"Metric": "Return on Assets (ROA)", "Value": fmt_pct(fund.get("Return on Assets (ROA)")), "Category": "Profitability"},
            {"Metric": "Debt-to-Equity", "Value": fmt_num(fund.get("Debt-to-Equity"), "%"), "Category": "Financial Health"},
            {"Metric": "Dividend Yield", "Value": fmt_pct(fund.get("Dividend Yield")), "Category": "Income"}
        ]
        st.dataframe(pd.DataFrame(fund_rows), use_container_width=True, hide_index=True, height=385)

    with col_fc:
        st.subheader(f"6️⃣ Probabilistic Forecast & Backtest Panel ({horizon_days}-Day Ahead)")
        if fc:
            f1, f2, f3 = st.columns(3)
            f1.metric(
                f"Predicted Price ({horizon_days}D)",
                f"HK${fc['pred_price']:,.2f}",
                f"{fc['pred_ret_pct']:+.2f}% Expected Return"
            )
            f2.metric(
                "80% Confidence Interval",
                f"{fc['ci_low']:,.1f} – {fc['ci_high']:,.1f}",
                "HKD Range"
            )
            f3.metric(
                "Upward Direction Prob.",
                f"{fc['prob_up']:.1f}%",
                "Bullish Bias" if fc["prob_up"] >= 50 else "Bearish Bias"
            )

            st.markdown("#### 📏 Walk-Forward Forecast Evaluation Metrics (Out-of-Sample)")
            eval_df = pd.DataFrame([
                {"Evaluation Metric": "MAE (Mean Absolute Error)", "Value": f"{fc['MAE_pct']:.2f}%", "Interpretation": "Average forecast return error magnitude"},
                {"Evaluation Metric": "RMSE (Root Mean Squared Error)", "Value": f"{fc['RMSE_pct']:.2f}%", "Interpretation": "Penalizes large outlier forecast errors"},
                {"Evaluation Metric": "SMAPE (Symmetric MAPE)", "Value": f"{fc['SMAPE_pct']:.2f}%", "Interpretation": "Scale-free % error across different price levels"},
                {"Evaluation Metric": "Directional Accuracy", "Value": f"{fc['Dir_Acc_pct']:.1f}%", "Interpretation": "% of correctly predicted up/down moves"},
                {"Evaluation Metric": "R-Squared (R²)", "Value": f"{fc['R2']:.3f}", "Interpretation": "Proportion of return variance explained"},
                {"Evaluation Metric": "Strategy Sharpe Ratio", "Value": f"{fc['Sharpe']:.2f}", "Interpretation": "Risk-adjusted return if signals drive trades"}
            ])
            st.dataframe(eval_df, use_container_width=True, hide_index=True)

            st.warning(
                "**Important Caveat:** Use forecasts as probabilistic ranges and decision support, not certainties. "
                "Stock prices can move sharply on earnings, news, macroeconomic shifts, and market-wide risk."
            )
        else:
            st.info("Insufficient historical window to run walk-forward forecast evaluation.")

    # Export / Log Download Strip
    st.markdown("---")
    dl1, dl2 = st.columns(2)
    with dl1:
        if os.path.exists(LOG_FILE):
            with open(LOG_FILE, "rb") as f:
                st.download_button(
                    label="⬇️ Download Daily Continuous Log (hk_stocks_daily_log_v4.csv)",
                    data=f.read(),
                    file_name=LOG_FILE,
                    mime="text/csv"
                )
    with dl2:
        hist_csv = df_all.tail(252).to_csv().encode("utf-8")
        st.download_button(
            label=f"⬇️ Download {selected_ticker} Full Multi-Indicator Dataset (.csv)",
            data=hist_csv,
            file_name=f"{selected_ticker.replace('.', '_')}_multilayer_indicators.csv",
            mime="text/csv"
        )

render_scorecard()
