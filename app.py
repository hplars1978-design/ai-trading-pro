import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AI Trading Pro", page_icon="📈", layout="wide")

START_CAPITAL = 100_000.0
ASSETS = {
    "NVDA": "NVDA", "Tesla": "TSLA", "Nasdaq 100": "QQQ",
    "Gull": "GC=F", "Sølv": "SI=F",
    "Bitcoin": "BTC-USD", "Ethereum": "ETH-USD",
    "EUR/USD": "EURUSD=X", "GBP/USD": "GBPUSD=X", "USD/JPY": "JPY=X"
}

def load_prices(symbol, period="6mo", interval="1d"):
    """Fetch public market history from Yahoo Finance via yfinance.
    This is a data convenience source, not an eToro execution connection.
    """
    try:
        import yfinance as yf
        data = yf.download(symbol, period=period, interval=interval,
                           auto_adjust=True, progress=False, threads=False)
        if data is None or data.empty:
            return None
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        data = data.rename(columns=str.title)
        if "Close" not in data.columns:
            return None
        return data.dropna(subset=["Close"])
    except Exception:
        return None

def indicators(df):
    d = df.copy()
    close = d["Close"].astype(float)
    d["EMA20"] = close.ewm(span=20, adjust=False).mean()
    d["EMA50"] = close.ewm(span=50, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI"] = 100 - (100 / (1 + rs))
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACDSignal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    if "Volume" in d.columns:
        typical = (d.get("High", close) + d.get("Low", close) + close) / 3
        vol = d["Volume"].replace(0, np.nan)
        d["VWAP"] = (typical * vol).rolling(20).sum() / vol.rolling(20).sum()
    else:
        d["VWAP"] = np.nan
    return d.dropna(subset=["EMA50", "RSI", "MACDSignal"])

def evaluate(d):
    last = d.iloc[-1]
    score = 0
    reasons = []
    if last["EMA20"] > last["EMA50"]:
        score += 1; reasons.append("EMA20 over EMA50")
    else:
        score -= 1; reasons.append("EMA20 under EMA50")
    if last["MACD"] > last["MACDSignal"]:
        score += 1; reasons.append("MACD bullish")
    else:
        score -= 1; reasons.append("MACD bearish")
    if last["RSI"] < 35:
        score += 1; reasons.append("RSI oversold")
    elif last["RSI"] > 70:
        score -= 1; reasons.append("RSI overbought")
    else:
        reasons.append("RSI neutral")
    if pd.notna(last.get("VWAP", np.nan)):
        if last["Close"] > last["VWAP"]:
            score += 1; reasons.append("Price above VWAP")
        else:
            score -= 1; reasons.append("Price below VWAP")
    signal = "BUY" if score >= 2 else "SELL" if score <= -2 else "WAIT"
    return signal, score, reasons

def money(x):
    return f"{x:,.2f} NOK".replace(",", " ")

if "cash" not in st.session_state:
    st.session_state.cash = START_CAPITAL
if "positions" not in st.session_state:
    st.session_state.positions = []
if "history" not in st.session_state:
    st.session_state.history = []
if "latest" not in st.session_state:
    st.session_state.latest = {}

st.title("📈 AI Trading Pro")
st.caption("MVP · Multi-asset scanner · Paper trading · eToro-ready architecture")
st.warning("SIMULERING: Denne versjonen sender ingen ordre til eToro og bruker ikke ekte penger. Markedsdata kan være forsinket eller utilgjengelig.")

with st.sidebar:
    st.header("Kontrollpanel")
    st.metric("Simuleringskapital", money(st.session_state.cash))
    st.metric("Åpne posisjoner", len(st.session_state.positions))
    st.divider()
    mode = st.selectbox("Analyseintervall", ["1d", "1h", "15m", "5m", "1m"], index=0)
    period = st.selectbox("Historikk", ["1mo", "3mo", "6mo", "1y", "2y"], index=2)
    risk_pct = st.slider("Risiko per handel (%)", 0.25, 2.0, 0.5, 0.25)
    daily_limit = st.slider("Maks daglig tap (%)", 1.0, 5.0, 2.0, 0.5)
    st.caption("Startkapital: 100 000 NOK. Risiko er en simuleringsinnstilling.")

tab1, tab2, tab3, tab4 = st.tabs(["Oversikt", "AI Scanner", "Paper Trading", "Handelslogg"])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Kontantbeholdning", money(st.session_state.cash))
    c2.metric("Handler registrert", len(st.session_state.history))
    realized = sum(x["PnL"] for x in st.session_state.history)
    c3.metric("Realisert P/L", money(realized), delta=money(realized))
    st.subheader("Instrumenter")
    st.write("Velg instrumenter i AI Scanner for å hente historiske markedsdata og beregne signaler.")
    st.info("MVP-en bruker Yahoo Finance-historikk gjennom yfinance. Dette er ikke en garantert sanntidsfeed eller eToro-kursfeed.")

with tab2:
    st.subheader("AI Market Scanner")
    selected = st.multiselect("Instrumenter", list(ASSETS.keys()), default=["NVDA", "Tesla", "Nasdaq 100", "Gull", "Bitcoin", "EUR/USD"])
    if st.button("Kjør markedsskanning", type="primary"):
        results, errors = [], []
        progress = st.progress(0)
        for i, name in enumerate(selected):
            frame = load_prices(ASSETS[name], period=period, interval=mode)
            if frame is None or len(frame) < 55:
                errors.append(name)
            else:
                calc = indicators(frame)
                if len(calc):
                    sig, score, why = evaluate(calc)
                    last = calc.iloc[-1]
                    results.append({
                        "Instrument": name, "Signal": sig, "Score": score,
                        "Siste kurs": float(last["Close"]),
                        "RSI": float(last["RSI"]),
                        "EMA20": float(last["EMA20"]),
                        "EMA50": float(last["EMA50"]),
                        "Tid": str(calc.index[-1])
                    })
                    st.session_state.latest[name] = {
                        "signal": sig, "price": float(last["Close"]),
                        "reasons": why, "score": score
                    }
            progress.progress((i + 1) / max(1, len(selected)))
        st.session_state.scan_results = results
        st.session_state.scan_errors = errors
    if "scan_results" in st.session_state:
        rows = st.session_state.scan_results
        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)
            for row in rows:
                with st.expander(f'{row["Instrument"]}: {row["Signal"]} (score {row["Score"]})'):
                    st.write("Signaler er regelbaserte og må vurderes før handel.")
                    st.write(st.session_state.latest[row["Instrument"]]["reasons"])
        if st.session_state.get("scan_errors"):
            st.warning("Kunne ikke hente nok data for: " + ", ".join(st.session_state.scan_errors))
    st.caption("Signalene er en enkel teknisk MVP (EMA, RSI, MACD og VWAP), ikke en trent prediktiv AI-modell.")

with tab3:
    st.subheader("Paper Trading")
    st.write("Handler blir simulert lokalt i denne nettleserøkten. Ingen ordre sendes til eToro.")
    instrument = st.selectbox("Instrument", list(ASSETS.keys()), key="trade_asset")
    latest = st.session_state.latest.get(instrument)
    if latest:
        st.write(f'Siste hentede kurs: **{latest["price"]:.4f}** · Signal: **{latest["signal"]}**')
    else:
        st.info("Kjør AI Scanner først for å hente kurs og signal.")
    side = st.radio("Retning", ["BUY", "SELL"], horizontal=True)
    entry_default = float(latest["price"]) if latest else 100.0
    entry = st.number_input("Inngangskurs (instrumentets noteringsvaluta)", min_value=0.000001, value=max(0.000001, entry_default), format="%.6f")
    stop = st.number_input("Stop-loss-kurs", min_value=0.000001, value=max(0.000001, entry_default * (0.99 if side == "BUY" else 1.01)), format="%.6f")
    target = st.number_input("Take-profit-kurs", min_value=0.000001, value=max(0.000001, entry_default * (1.02 if side == "BUY" else 0.98)), format="%.6f")
    risk_cash = st.session_state.cash * risk_pct / 100
    distance = abs(entry - stop)
    units = risk_cash / distance if distance > 0 else 0
    st.metric("Beregnet størrelse", f"{units:.6f} enheter", help="Beregnet fra risikobudsjett / avstand til stop-loss. Valutaomregning og instrumentkrav er ikke inkludert.")
    st.caption(f"Omtrentlig risikobudsjett: {money(risk_cash)} · Risiko per handel: {risk_pct:.2f}%")
    if st.button("Åpne simulert posisjon", type="primary"):
        if distance <= 0 or (side == "BUY" and not stop < entry < target) or (side == "SELL" and not target < entry < stop):
            st.error("Ugyldige nivåer. BUY krever stop < inngang < mål; SELL krever mål < inngang < stop.")
        elif units * entry > st.session_state.cash:
            st.error("Simulert kontantbeholdning er for lav for denne posisjonen. Reduser risiko eller velg annet instrument.")
        else:
            st.session_state.positions.append({
                "Instrument": instrument, "Side": side, "Entry": entry,
                "Stop": stop, "Target": target, "Units": units,
                "Risk NOK (est.)": risk_cash, "Opened": datetime.now().isoformat(timespec="seconds")
            })
            st.session_state.cash -= units * entry
            st.success("Simulert posisjon åpnet.")
            st.rerun()
    if st.session_state.positions:
        st.markdown("**Åpne posisjoner**")
        st.dataframe(pd.DataFrame(st.session_state.positions), use_container_width=True, hide_index=True)
        close_idx = st.selectbox("Velg posisjon som skal lukkes", range(len(st.session_state.positions)),
                                 format_func=lambda i: f'{i+1}. {st.session_state.positions[i]["Instrument"]} {st.session_state.positions[i]["Side"]}')
        exit_price = st.number_input("Lukkekurs", min_value=0.000001, value=float(st.session_state.positions[close_idx]["Entry"]), format="%.6f")
        if st.button("Lukk simulert posisjon"):
            p = st.session_state.positions.pop(close_idx)
            pnl_units = (exit_price - p["Entry"]) * p["Units"] * (1 if p["Side"] == "BUY" else -1)
            proceeds = p["Units"] * exit_price
            st.session_state.cash += proceeds
            st.session_state.history.append({
                "Instrument": p["Instrument"], "Side": p["Side"],
                "Entry": p["Entry"], "Exit": exit_price, "Units": p["Units"],
                "PnL": pnl_units, "Closed": datetime.now().isoformat(timespec="seconds")
            })
            st.success(f"Posisjon lukket. Beregnet P/L: {money(pnl_units)}")
            st.rerun()
    if st.button("Nullstill simulering"):
        st.session_state.cash = START_CAPITAL
        st.session_state.positions = []
        st.session_state.history = []
        st.session_state.latest = {}
        st.rerun()

with tab4:
    st.subheader("Handelslogg")
    if st.session_state.history:
        hist = pd.DataFrame(st.session_state.history)
        st.dataframe(hist, use_container_width=True, hide_index=True)
        st.metric("Samlet realisert P/L", money(hist["PnL"].sum()))
    else:
        st.info("Ingen lukkede handler ennå.")

st.divider()
st.caption("AI Trading Pro MVP · Ikke investeringsråd. Data kan være forsinket, feil eller utilgjengelig. Test strategier grundig før eventuell bruk med ekte kapital.")
