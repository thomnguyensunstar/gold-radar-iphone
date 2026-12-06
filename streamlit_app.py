from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

# ==================== CẤU HÌNH TRANG & GIAO DIỆN MOBILE ====================
st.set_page_config(
    page_title="Gold Radar XAUUSD",
    page_icon="🪙",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b0f19;
        color: #f1f5f9;
    }
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 3rem;
        padding-left: 1rem;
        padding-right: 1rem;
        max-width: 540px;
    }
    .gold-card {
        background: linear-gradient(145deg, #131b2e, #1a243b);
        border: 1px solid #2a3756;
        border-radius: 16px;
        padding: 15px;
        margin-bottom: 12px;
        box-shadow: 0 4px 14px rgba(0,0,0,0.35);
    }
    .candle-box {
        background-color: #111827;
        border: 1px solid #26324d;
        border-radius: 12px;
        padding: 12px;
        margin-bottom: 10px;
    }
    .badge-bull {
        background-color: rgba(16, 185, 129, 0.18);
        color: #34d399;
        border: 1px solid #10b981;
        padding: 3px 10px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.78rem;
        display: inline-block;
    }
    .badge-bear {
        background-color: rgba(239, 68, 68, 0.18);
        color: #f87171;
        border: 1px solid #ef4444;
        padding: 3px 10px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.78rem;
        display: inline-block;
    }
    .badge-neutral {
        background-color: rgba(245, 158, 11, 0.18);
        color: #fbbf24;
        border: 1px solid #f59e0b;
        padding: 3px 10px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.78rem;
        display: inline-block;
    }
    .news-item {
        background-color: #111827;
        border-left: 4px solid #f59e0b;
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .small-muted {
        color: #94a3b8;
        font-size: 0.82rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

VN_TZ = timezone(timedelta(hours=7))

NEWS_FEED_URLS = [
    "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
    "https://nfs.faireconomy.media/ff_calendar_nextweek.json",
]

GOLD_KEY_KEYWORDS = [
    "CPI", "Non-Farm", "NFP", "FOMC", "Federal Funds Rate", "Fed Chair",
    "Powell", "Core PCE", "Unemployment Rate", "GDP", "Retail Sales", "ISM"
]


# ==================== HÀM TẢI DỮ LIỆU & CHỈ BÁO ====================
@st.cache_data(ttl=60)
def load_gold_candles(interval: str, period: str, min_bars: int = 25) -> pd.DataFrame:
    for ticker in ["XAUUSD=X", "GC=F"]:
        try:
            df = yf.download(
                ticker,
                period=period,
                interval=interval,
                progress=False,
                auto_adjust=True,
            )
            if df is not None and not df.empty and len(df) >= min_bars:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df = df.dropna().copy()
                return df
        except Exception:
            continue
    return pd.DataFrame()


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]

    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()
    df["EMA200"] = close.ewm(span=200, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = (100 - (100 / (1 + rs))).fillna(50)

    tr = pd.concat(
        [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / df["ATR"].replace(0, np.nan)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / df["ATR"].replace(0, np.nan)
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0)
    df["ADX"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    return df


def analyze_candlestick_patterns(df: pd.DataFrame, max_signals: int = 5) -> list[dict]:
    if df.empty or len(df) < 5:
        return []

    signals = []
    start_idx = max(1, len(df) - 24)

    for i in range(start_idx, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]

        o, h
