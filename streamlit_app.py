from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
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
    /* Tối ưu giao diện tối & kích thước chạm cho màn hình iPhone */
    .stApp {
        background-color: #0b0f19;
        color: #f1f5f9;
    }
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 3rem;
        padding-left: 1rem;
        padding-right: 1rem;
        max-width: 520px;
    }
    .gold-card {
        background: linear-gradient(145deg, #131b2e, #1a243b);
        border: 1px solid #2a3756;
        border-radius: 16px;
        padding: 16px;
        margin-bottom: 14px;
        box-shadow: 0 4px 14px rgba(0,0,0,0.35);
    }
    .badge-bull {
        background-color: rgba(16, 185, 129, 0.18);
        color: #34d399;
        border: 1px solid #10b981;
        padding: 4px 10px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.82rem;
        display: inline-block;
    }
    .badge-bear {
        background-color: rgba(239, 68, 68, 0.18);
        color: #f87171;
        border: 1px solid #ef4444;
        padding: 4px 10px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.82rem;
        display: inline-block;
    }
    .badge-neutral {
        background-color: rgba(245, 158, 11, 0.18);
        color: #fbbf24;
        border: 1px solid #f59e0b;
        padding: 4px 10px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.82rem;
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


# ==================== HÀM TẢI DỮ LIỆU & PHÂN TÍCH ====================
@st.cache_data(ttl=120)
def load_gold_candles(interval: str, period: str) -> pd.DataFrame:
    """
    Lấy dữ liệu vàng quốc tế qua Yahoo Finance (GC=F / XAUUSD=X).
    Ưu tiên XAUUSD=X (Spot Gold), dự phòng GC=F (Gold Futures) nếu thiếu nến.
    """
    for ticker in ["XAUUSD=X", "GC=F"]:
        try:
            df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
            if df is not None and not df.empty and len(df) >= 30:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df = df.dropna().copy()
                df.attrs["ticker"] = ticker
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
        bias = "TĂNG MẠNH"
        badge = "badge-bull"
    elif score in (1, 2):
        bias = "NGHIÊNG TĂNG"
        badge = "badge-bull"
    elif score <= -3:
        bias = "GIẢM MẠNH"
        badge = "badge-bear"
    elif score in (-1, -2):
        bias = "NGHIÊNG GIẢM"
        badge = "badge-bear"
    else:
        bias = "SIDEWAY"
        badge = "badge-neutral"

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
                    if ev_time.tzinfo is None:
                        ev_time = ev_time.replace(tzinfo=timezone.utc)
                    else:
                        ev_time = ev_time.astimezone(timezone.utc)
                except Exception:
                    continue

                if ev_time < now_utc - timedelta(hours=6) or ev_time > now_utc + timedelta(days=7):
                    continue

                uid = f"{title}_{ev_time.isoformat()}"
                if uid in seen:
                    continue
                seen.add(uid)

                forecast = item.get("forecast", "")
                previous = item.get("previous", "")
                actual = item.get("actual", "")
                tag, desc = predict_gold_impact(title, forecast, previous)

                events.append({
                    "title": title,
                    "impact": impact,
                    "time_utc": ev_time,
                    "forecast": forecast,
                    "previous": previous,
                    "actual": actual,
                    "tag": tag,
                    "desc": desc,
                })
        except Exception:
            continue

    events.sort(key=lambda x: x["time_utc"])
    return events


# ==================== GIAO DIỆN CHÍNH TRÊN IPHONE ====================
now_vn = datetime.now(VN_TZ)
col_title, col_btn = st.columns([3, 1])
with col_title:
    st.markdown("### 🪙 Gold Radar `XAUUSD`")
    st.markdown(f"<div class='small-muted'>Cập nhật: {now_vn.strftime('%H:%M • %d/%m/%Y')} (Giờ VN)</div>", unsafe_allow_html=True)
with col_btn:
    if st.button("🔄 Làm mới", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# Tải dữ liệu 3 khung thời gian
df_d1 = load_gold_candles("1d", "1y")
df_h4 = load_gold_candles("1h", "60d")
if not df_h4.empty:
    # Gộp nến 1h thành 4h chuẩn
    df_h4_resampled = (
        df_h4.resample("4h")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
        .dropna()
    )
else:
    df_h4_resampled = pd.DataFrame()
df_h1 = load_gold_candles("1h", "14d")

res_d1 = evaluate_timeframe(df_d1, "D1 (Ngày)")
res_h4 = evaluate_timeframe(df_h4_resampled, "H4 (4 Giờ)")
res_h1 = evaluate_timeframe(df_h1, "H1 (1 Giờ)")

# 1. THẺ GIÁ VÀNG & XU HƯỚNG TỔNG HỢP
if res_d1:
    prev_close = float(df_d1["Close"].iloc[-2]) if len(df_d1) >= 2 else res_d1["price"]
    change_usd = res_d1["price"] - prev_close
    change_pct = (change_usd / prev_close) * 100 if prev_close else 0.0

    total_score = 0
    for item, w in [(res_d1, 2), (res_h4, 2), (res_h1, 1)]:
        if item:
            total_score += item["score"] * w

    if total_score >= 6:
        overall_text = "XU HƯỚNG TĂNG CHỦ ĐẠO"
        overall_sub = "Ưu tiên canh Buy tại các nhịp hồi về vùng hỗ trợ / EMA20."
        overall_badge = "badge-bull"
    elif total_score >= 2:
        overall_text = "NGHIÊNG TĂNG / HỒI PHỤC"
        overall_sub = "Có thể canh Buy ngắn hạn, chú ý chốt lời gần vùng kháng cự."
        overall_badge = "badge-bull"
    elif total_score <= -6:
        overall_text = "XU HƯỚNG GIẢM CHỦ ĐẠO"
        overall_sub = "Ưu tiên canh Sell khi giá hồi lên kháng cự / EMA20."
        overall_badge = "badge-bear"
    elif total_score <= -2:
        overall_text = "NGHIÊNG GIẢM / SUY YẾU"
        overall_sub = "Thận trọng với các lệnh Buy bắt đáy khi chưa có xác nhận."
        overall_badge = "badge-bear"
    else:
        overall_text = "SIDEWAY / TÍCH LŨY BIÊN ĐỘ"
        overall_sub = "Giao dịch trong biên Hỗ trợ - Kháng cự, giảm khối lượng lot."
        overall_badge = "badge-neutral"

    color_delta = "#34d399" if change_usd >= 0 else "#f87171"
    sign = "+" if change_usd >= 0 else ""

    st.markdown(
        f"""
        <div class="gold-card">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span class="small-muted">GIÁ VÀNG THAM CHIẾU (USD/OZ)</span>
                <span class="{overall_badge}">Điểm xu hướng: {total_score}/20</span>
            </div>
            <div style="font-size:2.1rem; font-weight:800; margin:6px 0; color:#fbbf24;">
                ${res_d1['price']:,.2f}
                <span style="font-size:1rem; color:{color_delta}; font-weight:600;">
                    ({sign}{change_usd:.2f} | {sign}{change_pct:.2f}%)
                </span>
            </div>
            <div style="font-weight:700; font-size:1.02rem; margin-bottom:4px;">{overall_text}</div>
            <div class="small-muted">{overall_sub}</div>
            <hr style="border-color:#2a3756; margin:12px 0;">
            <div style="display:flex; justify-content:space-between; font-size:0.88rem;">
                <div>🟢 Hỗ trợ D1: <b>${res_d1['support']:,.2f}</b></div>
                <div>🔴 Kháng cự D1: <b>${res_d1['resistance']:,.2f}</b></div>
            </div>
            <div class="small-muted" style="margin-top:6px;">
                Biên độ biến động ngày (ATR14): <b>~${res_d1['atr']:.2f}/ngày</b> • Lệch nhẹ ~$0.5–$2 so với Exness.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# 2. CÁC TAB ĐIỀU HƯỚNG GỌN TRÊN IPHONE
tab_trend, tab_news, tab_alert = st.tabs(["📊 Xu hướng", "📰 Tin & Dự báo", "🔔 Cảnh báo giá"])

with tab_trend:
    for item in [res_d1, res_h4, res_h1]:
        if not item:
            continue
        st.markdown(
            f"""
            <div class="gold-card" style="padding:13px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <b style="font-size:1rem;">Khung {item['tf']}</b>
                    <span class="{item['badge']}">{item['bias']}</span>
                </div>
                <div style="margin-top:8px; font-size:0.86rem; color:#cbd5e1;">
                    RSI(14): <b>{item['rsi']:.1f}</b> &nbsp;|&nbsp;
                    ADX(14): <b>{item['adx']:.1f}</b> ({'Sóng rõ' if item['adx'] >= 25 else 'Đi ngang'})
                </div>
                <div class="small-muted" style="margin-top:4px;">
                    EMA20: ${item['ema20']:,.1f} • EMA50: ${item['ema50']:,.1f} • EMA200: ${item['ema200']:,.1f}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if res_h1 and not res_h1["df"].empty:
        st.caption("Biểu đồ giá & EMA20 / EMA50 (Khung H1 - 7 ngày gần nhất)")
        chart_df = res_h1["df"][["Close", "EMA20", "EMA50"]].tail(120)
        st.line_chart(chart_df, height=240)

with tab_news:
    events = fetch_gold_news()
    if not events:
        st.info("Hiện chưa có tin USD trọng yếu nào trong lịch sắp tới.")
    else:
        for ev in events[:12]:
            vn_ev_time = ev["time_utc"].astimezone(VN_TZ)
            mins_diff = (ev["time_utc"] - datetime.now(timezone.utc)).total_seconds() / 60
            countdown = (
                f"⏳ Còn {int(mins_diff // 60)}g {int(mins_diff % 60)}p"
                if mins_diff > 0
                else "✅ Đã công bố"
            )
            st.markdown(
                f"""
                <div class="news-item">
                    <div style="display:flex; justify-content:space-between; font-size:0.8rem; color:#fbbf24;">
                        <span><b>{vn_ev_time.strftime('%d/%m • %H:%M')}</b> (VN)</span>
                        <span>{countdown}</span>
                    </div>
                    <div style="font-weight:700; font-size:0.96rem; margin:4px 0;">
                        [{ev['impact']}] {ev['title']}
                    </div>
                    <div class="small-muted">
                        Forecast: <b>{ev['forecast'] or '-'}</b> &nbsp;|&nbsp;
                        Previous: <b>{ev['previous'] or '-'}</b> &nbsp;|&nbsp;
                        Actual: <b>{ev['actual'] or 'Chờ'}</b>
                    </div>
                    <div style="margin-top:6px; font-size:0.85rem; color:#e2e8f0;">
                        <b>Kịch bản ({ev['tag']}):</b> {ev['desc']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

with tab_alert:
    st.markdown("#### Kiểm tra mốc giá mục tiêu trên Exness")
    st.caption("Nhập các mốc kháng cự / hỗ trợ bạn đang theo dõi để kiểm tra trạng thái chạm vùng giá:")

    default_above = round(res_d1["resistance"], 1) if res_d1 else 3800.0
    default_below = round(res_d1["support"], 1) if res_d1 else 3630.0

    target_up = st.number_input("Mốc cảnh báo TĂNG vượt trên ($)", value=float(default_above), step=5.0)
    target_down = st.number_input("Mốc cảnh báo GIẢM thủng dưới ($)", value=float(default_below), step=5.0)

    if res_d1:
        curr = res_d1["price"]
        if curr >= target_up:
            st.error(f"🚨 GIÁ ĐÃ VƯỢT MỐC TRÊN ${target_up:,.2f} (Hiện tại: ${curr:,.2f}) — Kiểm tra spread trên Exness trước khi vào lệnh!")
        elif curr <= target_down:
            st.error(f"🚨 GIÁ ĐÃ THỦNG MỐC DƯỚI ${target_down:,.2f} (Hiện tại: ${curr:,.2f}) — Cảnh giác áp lực bán mạnh!")
        else:
            st.success(
                f"✅ Giá (${curr:,.2f}) đang nằm trong vùng an toàn giữa ${target_down:,.2f} và ${target_up:,.2f}."
            )
