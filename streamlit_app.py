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
@st.cache_data(ttl=120)
def load_gold_candles(interval: str, period: str) -> pd.DataFrame:
    for ticker in ["XAUUSD=X", "GC=F"]:
        try:
            df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
            if df is not None and not df.empty and len(df) >= 30:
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
    start_idx = max(1, len(df) - 18)

    for i in range(start_idx, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]

        o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
        po, ph, pl, pc = float(prev["Open"]), float(prev["High"]), float(prev["Low"]), float(prev["Close"])

        rng = max(h - l, 1e-6)
        body = abs(c - o)
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l
        body_ratio = body / rng

        t_str = (
            row.name.tz_convert(VN_TZ).strftime("%d/%m %H:%M")
            if hasattr(row.name, "tz_convert")
            else str(row.name)[:16]
        )

        if pc < po and c > o and c >= po and o <= pc and body_ratio >= 0.45:
            signals.append({
                "time": t_str,
                "name": "Bullish Engulfing (Nhấn chìm tăng)",
                "direction": "BULLISH",
                "badge": "badge-bull",
                "note": "Phe mua lấn át nến giảm trước đó; có giá trị tham khảo hơn khi gần vùng hỗ trợ.",
            })
        elif pc > po and c < o and c <= po and o >= pc and body_ratio >= 0.45:
            signals.append({
                "time": t_str,
                "name": "Bearish Engulfing (Nhấn chìm giảm)",
                "direction": "BEARISH",
                "badge": "badge-bear",
                "note": "Áp lực bán lấn át nhịp tăng trước; lưu ý rủi ro đảo chiều giảm khi gần kháng cự.",
            })
        elif lower_wick >= body * 2.2 and upper_wick <= body * 0.6 and body_ratio <= 0.38:
            signals.append({
                "time": t_str,
                "name": "Hammer (Nến Búa đảo chiều tăng)",
                "direction": "BULLISH",
                "badge": "badge-bull",
                "note": "Lực cầu kéo giá đóng cửa lên cao sau nhịp ép xuống; chờ thêm xác nhận.",
            })
        elif upper_wick >= body * 2.2 and lower_wick <= body * 0.6 and body_ratio <= 0.38:
            signals.append({
                "time": t_str,
                "name": "Shooting Star (Sao băng)",
                "direction": "BEARISH",
                "badge": "badge-bear",
                "note": "Giá bị bán ngược từ vùng cao; dễ có nhịp điều chỉnh ngắn hạn.",
            })
        elif body_ratio <= 0.12 and rng > 0:
            signals.append({
                "time": t_str,
                "name": "Doji (Nến lưỡng lự)",
                "direction": "NEUTRAL",
                "badge": "badge-neutral",
                "note": "Cung - cầu tạm cân bằng; chú ý nhịp phá vỡ biên độ sắp tới.",
            })

    return signals[-max_signals:][::-1]


def build_candlestick_figure(df: pd.DataFrame, title: str, bars: int = 70) -> go.Figure:
    sub = df.tail(bars).copy()
    x_vals = sub.index.tz_convert(VN_TZ) if hasattr(sub.index, "tz_convert") else sub.index

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=x_vals,
            open=sub["Open"],
            high=sub["High"],
            low=sub["Low"],
            close=sub["Close"],
            name="XAUUSD",
            increasing_line_color="#10b981",
            increasing_fillcolor="#10b981",
            decreasing_line_color="#ef4444",
            decreasing_fillcolor="#ef4444",
        )
    )
    if "EMA20" in sub.columns:
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=sub["EMA20"],
                mode="lines",
                name="EMA20",
                line=dict(color="#38bdf8", width=1.6),
            )
        )
    if "EMA50" in sub.columns:
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=sub["EMA50"],
                mode="lines",
                name="EMA50",
                line=dict(color="#f59e0b", width=1.6),
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#f8fafc")),
        paper_bgcolor="#0b0f19",
        plot_bgcolor="#111827",
        font=dict(color="#cbd5e1", size=11),
        height=320,
        margin=dict(l=6, r=6, t=36, b=10),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    fig.update_xaxes(gridcolor="#1e293b", showline=False)
    fig.update_yaxes(gridcolor="#1e293b", side="right")
    return fig


def evaluate_timeframe(df: pd.DataFrame, tf_label: str) -> dict | None:
    if df.empty or len(df) < 35:
        return None
    df = compute_indicators(df)
    last = df.iloc[-1]

    price = float(last["Close"])
    ema20 = float(last["EMA20"])
    ema50 = float(last["EMA50"])
    ema200 = float(last["EMA200"])
    rsi = float(last["RSI"])
    adx = float(last["ADX"])
    atr = float(last["ATR"])

    score = 0
    if price > ema20 > ema50:
        score += 2
    elif price < ema20 < ema50:
        score -= 2

    score += 1 if price > ema200 else -1

    if rsi >= 58:
        score += 1
    elif rsi <= 42:
        score -= 1

    if score >= 3:
        bias, badge = "TĂNG MẠNH", "badge-bull"
    elif score in (1, 2):
        bias, badge = "NGHIÊNG TĂNG", "badge-bull"
    elif score <= -3:
        bias, badge = "GIẢM MẠNH", "badge-bear"
    elif score in (-1, -2):
        bias, badge = "NGHIÊNG GIẢM", "badge-bear"
    else:
        bias, badge = "SIDEWAY", "badge-neutral"

    lookback = min(20, len(df))
    resistance = float(df["High"].iloc[-lookback:].max())
    support = float(df["Low"].iloc[-lookback:].min())

    return {
        "tf": tf_label,
        "price": price,
        "score": score,
        "bias": bias,
        "badge": badge,
        "rsi": rsi,
        "adx": adx,
        "atr": atr,
        "ema20": ema20,
        "ema50": ema50,
        "ema200": ema200,
        "resistance": resistance,
        "support": support,
        "df": df,
    }


def parse_numeric(val: str) -> float | None:
    if not val:
        return None
    cleaned = "".join(ch for ch in str(val) if ch.isdigit() or ch in ".-")
    try:
        return float(cleaned)
    except ValueError:
        return None


def predict_gold_impact(title: str, forecast_str: str, previous_str: str) -> tuple[str, str]:
    f_val = parse_numeric(forecast_str)
    p_val = parse_numeric(previous_str)
    t_upper = title.upper()
    is_inverse = any(k in t_upper for k in ["UNEMPLOYMENT", "JOBLESS CLAIMS"])

    if f_val is not None and p_val is not None:
        diff = f_val - p_val
        if abs(diff) < 1e-9:
            return "TRUNG LẬP", "Dự báo ngang kỳ trước -> Chờ số Actual thực tế để xác nhận sóng."

        if not is_inverse:
            if diff > 0:
                return "BEARISH (Áp lực Giảm)", f"Dự báo ({forecast_str}) > Kỳ trước ({previous_str}): Kỳ vọng USD mạnh lên, gây áp lực giảm cho Vàng."
            return "BULLISH (Hỗ trợ Tăng)", f"Dự báo ({forecast_str}) < Kỳ trước ({previous_str}): Kỳ vọng USD hạ nhiệt, hỗ trợ giá Vàng tăng."
        else:
            if diff > 0:
                return "BULLISH (Hỗ trợ Tăng)", f"Thất nghiệp/trợ cấp dự báo ({forecast_str}) > Kỳ trước ({previous_str}): Kỳ vọng USD yếu đi, có lợi cho Vàng."
            return "BEARISH (Áp lực Giảm)", f"Thất nghiệp/trợ cấp dự báo ({forecast_str}) < Kỳ trước ({previous_str}): Lao động Mỹ vững, tạo áp lực giảm lên Vàng."

    return "BIẾN ĐỘNG 2 CHIỀU", "Chưa có số liệu Forecast/Previous định lượng -> Cẩn trọng giãn spread Exness và quét 2 đầu."


@st.cache_data(ttl=900)
def fetch_gold_news() -> list[dict]:
    events = []
    seen = set()
    now_utc = datetime.now(timezone.utc)

    for url in NEWS_FEED_URLS:
        try:
            resp = requests.get(url, timeout=10)
            if resp.status_code != 200:
                continue
            for item in resp.json():
                if item.get("country") != "USD":
                    continue
                impact = item.get("impact", "")
                title = item.get("title", "")
                date_str = item.get("date", "")

                is_high = impact == "High"
                is_key = any(k.lower() in title.lower() for k in GOLD_KEY_KEYWORDS)
                if not (is_high or is_key):
                    continue

                try:
                    ev_time = datetime.fromisoformat(date_str)
