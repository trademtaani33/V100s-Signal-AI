
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st
import websocket
import plotly.graph_objects as go
from streamlit_autorefresh import st_autorefresh

# PAGE SETTINGS
st.set_page_config(
    page_title="V100s Signal AI",
    page_icon="📈",
    layout="wide"
)

st_autorefresh(interval=30000, key="refresh")

SYMBOL = "1HZ100V"
GRANULARITY = 300

st.title("📈 V100s Signal AI")
st.caption("Volatility 100 (1s) | 5-minute analysis")
st.info("Experimental signals only. No automatic trading.")

# RSI CALCULATION
def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0)

    return rsi

# GET DERIV CANDLES
def get_live_price():
    ws = websocket.create_connection(
        "wss://api.derivws.com/trading/v1/options/ws/public",
        timeout=10
    )

    try:
        ws.send(json.dumps({
            "ticks": SYMBOL,
            "subscribe": 1
        }))

        while True:
            response = json.loads(ws.recv())

            if "error" in response:
                raise Exception(response["error"])

            if response.get("msg_type") == "tick":
                return float(response["tick"]["quote"])

    finally:
        ws.close()
def get_candles():
    ws = websocket.create_connection(
        "wss://api.derivws.com/trading/v1/options/ws/public",
        timeout=20
    )

    request = {
        "ticks_history": SYMBOL,
        "adjust_start_time": 1,
        "count": 200,
        "end": "latest",
        "style": "candles",
        "granularity": GRANULARITY,
        "req_id": 25
    }

    try:
        ws.send(json.dumps(request))

        while True:
            response = json.loads(ws.recv())

            if "error" in response:
                raise Exception(response["error"])

            if response.get("msg_type") == "candles":
                df = pd.DataFrame(response["candles"])

                for col in ["open", "high", "low", "close", "epoch"]:
                    df[col] = pd.to_numeric(df[col])

                return df.sort_values("epoch").reset_index(drop=True)

    finally:
        ws.close()

# INDICATORS AND CANDLE PATTERNS
def analyse_candles(df):
    df = df.copy()

    df["MA9"] = df["close"].rolling(9).mean()
    df["RSI14"] = calculate_rsi(df["close"])

    lowest = df["RSI14"].rolling(14).min()
    highest = df["RSI14"].rolling(14).max()

    df["StochRSI"] = (
        (df["RSI14"] - lowest) /
        (highest - lowest).replace(0, np.nan)
    ) * 100

    previous_close = df["close"].shift(1)

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - previous_close).abs(),
        (df["low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    df["ATR14"] = tr.rolling(14).mean()

    df["FractalHigh"] = (
        (df["high"] > df["high"].shift(1)) &
        (df["high"] > df["high"].shift(2)) &
        (df["high"] > df["high"].shift(-1)) &
        (df["high"] > df["high"].shift(-2))
    )

    df["FractalLow"] = (
        (df["low"] < df["low"].shift(1)) &
        (df["low"] < df["low"].shift(2)) &
        (df["low"] < df["low"].shift(-1)) &
        (df["low"] < df["low"].shift(-2))
    )

    body = (df["close"] - df["open"]).abs()
    bullish = df["close"] > df["open"]
    bearish = df["close"] < df["open"]

    prev_bull = df["close"].shift(1) > df["open"].shift(1)
    prev_bear = df["close"].shift(1) < df["open"].shift(1)

    df["BullishEngulfing"] = (
        bullish & prev_bear &
        (df["open"] <= df["close"].shift(1)) &
        (df["close"] >= df["open"].shift(1))
    )

    df["BearishEngulfing"] = (
        bearish & prev_bull &
        (df["open"] >= df["close"].shift(1)) &
        (df["close"] <= df["open"].shift(1))
    )

    middle_small = body.shift(1) < body.shift(2) * 0.5
    first_bear = df["close"].shift(2) < df["open"].shift(2)
    first_bull = df["close"].shift(2) > df["open"].shift(2)
    midpoint = (
        df["open"].shift(2) + df["close"].shift(2)
    ) / 2

    df["MorningStar"] = (
        first_bear & middle_small & bullish &
        (df["close"] > midpoint)
    )

    df["EveningStar"] = (
        first_bull & middle_small & bearish &
        (df["close"] < midpoint)
    )

    return df

# SIGNAL ENGINE
def generate_signal(df):
    latest = df.iloc[-1]
    previous = df.iloc[-2]

    falling = df["MA9"].iloc[-1] < df["MA9"].iloc[-4]
    rising = df["MA9"].iloc[-1] > df["MA9"].iloc[-4]

    downtrend = latest["close"] < latest["MA9"] and falling
    uptrend = latest["close"] > latest["MA9"] and rising

    atr = latest["ATR14"]

    if pd.isna(atr) or atr <= 0:
        return "WAIT", "ATR unavailable"

    confirmed = df.iloc[:-2]

    supports = confirmed.loc[
        confirmed["FractalLow"], "low"
    ]
    resistances = confirmed.loc[
        confirmed["FractalHigh"], "high"
    ]

    support = supports.iloc[-1] if len(supports) else np.nan
    resistance = resistances.iloc[-1] if len(resistances) else np.nan

    near_support = (
        not pd.isna(support)
        and abs(latest["close"] - support) <= atr * 0.5
        and latest["close"] >= support
    )

    near_resistance = (
        not pd.isna(resistance)
        and abs(latest["close"] - resistance) <= atr * 0.5
        and latest["close"] <= resistance
    )

    bullish_pattern = (
        latest["BullishEngulfing"] or latest["MorningStar"]
    )

    bearish_pattern = (
        latest["BearishEngulfing"] or latest["EveningStar"]
    )

    stoch_rising = latest["StochRSI"] > previous["StochRSI"]
    stoch_falling = latest["StochRSI"] < previous["StochRSI"]

    if (
        downtrend and near_support and bullish_pattern
        and latest["StochRSI"] < 20 and stoch_rising
    ):
        return "RISE", "Bullish reversal conditions confirmed"

    if (
        uptrend and near_resistance and bearish_pattern
        and latest["StochRSI"] > 80 and stoch_falling
    ):
        return "FALL", "Bearish reversal conditions confirmed"

    return "WAIT", "Required conditions not satisfied"

# MAIN DASHBOARD
st_autorefresh(interval=30000, key="market_refresh")

try:
    raw = get_candles()

    now = int(time.time())

    raw = raw[raw["epoch"] + 300 <= now].copy()
    raw = raw.reset_index(drop=True)

    if len(raw) < 40:
        st.warning("Waiting for enough completed candles.")
        st.stop()

    data = analyse_candles(raw)

    signal, reason = generate_signal(data)
    latest = data.iloc[-1]

    st.caption(
        "Last completed candle: " +
        datetime.fromtimestamp(
            int(latest["epoch"]), timezone.utc
        ).strftime("%Y-%m-%d %H:%M UTC")
    )

    st.subheader("Current market signal")

    if signal == "RISE":
        st.success("🟢 RISE")
    elif signal == "FALL":
        st.error("🔴 FALL")
    else:
        st.warning("🟡 WAIT")

    st.write("Reason:", reason)

    a, b, c = st.columns(3)
    a.metric("Market price", f'{get_live_price():.2f}')
    b.metric("MA9", f'{latest["MA9"]:.2f}')
    c.metric("RSI14", f'{latest["RSI14"]:.2f}')

    d, e = st.columns(2)
    d.metric("Stoch RSI", f'{latest["StochRSI"]:.2f}')
    e.metric("ATR14", f'{latest["ATR14"]:.2f}')

    # PRICE CHART
    st.subheader("Price chart")

    chart = go.Figure(data=[
        go.Candlestick(
            x=pd.to_datetime(data["epoch"], unit="s", utc=True),
            open=data["open"],
            high=data["high"],
            low=data["low"],
            close=data["close"],
            name="V100s"
        )
    ])

    chart.update_layout(
        height=450,
        xaxis_title="Time (UTC)",
        yaxis_title="Price",
        xaxis_rangeslider_visible=False
    )

    st.plotly_chart(chart, use_container_width=True)

    # HISTORICAL SIGNALS
    st.subheader("Recent signal history")

    history = []

    for i in range(40, len(data)):
        part = data.iloc[:i + 1]
        old_signal, _ = generate_signal(part)

        history.append({
            "Candle time (UTC)": datetime.fromtimestamp(
                int(part.iloc[-1]["epoch"]), timezone.utc
            ).strftime("%H:%M:%S"),
            "Price": round(part.iloc[-1]["close"], 2),
            "Signal": old_signal
        })

    history_df = pd.DataFrame(history)

    st.dataframe(
        history_df.tail(20),
        use_container_width=True,
        hide_index=True
    )

    if not history_df.empty:
        counts = history_df["Signal"].value_counts()

        st.subheader("Signal statistics")

        x, y, z = st.columns(3)
        x.metric("RISE", int(counts.get("RISE", 0)))
        y.metric("FALL", int(counts.get("FALL", 0)))
        z.metric("WAIT", int(counts.get("WAIT", 0)))

    st.caption(
        "Data from Deriv public market feed. "
        "Signals are experimental and are not guaranteed."
    )

except Exception as error:
    st.error(f"Market data error: {error}")
    st.info("The dashboard will retry when it refreshes.")
