import math
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="AI Trading Pro 3.1", page_icon="📈", layout="wide")

ASSETS = {
    "NVDA": ("NVIDIA", "NVDA", "USD"),
    "Tesla": ("Tesla", "TSLA", "USD"),
    "Nasdaq 100 (QQQ)": ("Nasdaq 100 proxy", "QQQ", "USD"),
    "Gull": ("Gold futures proxy", "GC=F", "USD"),
    "Sølv": ("Silver futures proxy", "SI=F", "USD"),
    "Bitcoin": ("Bitcoin", "BTC-USD", "USD"),
    "Ethereum": ("Ethereum", "ETH-USD", "USD"),
    "EUR/USD": ("Euro / US dollar", "EURUSD=X", "USD"),
    "GBP/USD": ("British pound / US dollar", "GBPUSD=X", "USD"),
    "USD/JPY": ("US dollar / Japanese yen", "JPY=X", "JPY"),
}

# Temporary storage: survives Streamlit reruns in this browser session only.
if "trades" not in st.session_state:
    st.session_state.trades = []
if "next_trade_id" not in st.session_state:
    st.session_state.next_trade_id = 1
if "scan_results" not in st.session_state:
    st.session_state.scan_results = []
if "qualified" not in st.session_state:
    st.session_state.qualified = []

@st.cache_data(ttl=60, show_spinner=False)
def load_data(ticker, interval):
    period = "5d" if interval in ("5m", "15m") else "1mo" if interval == "1h" else "1y"
    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()

def indicators(df):
    d = df.copy()
    c, h, low = d["Close"], d["High"], d["Low"]
    d["EMA20"] = c.ewm(span=20, adjust=False).mean()
    d["EMA50"] = c.ewm(span=50, adjust=False).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    d["RSI"] = 100 - (100 / (1 + rs))
    tr = pd.concat([(h-low), (h-c.shift()).abs(), (low-c.shift()).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.rolling(14).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["MACD_H"] = macd - macd.ewm(span=9, adjust=False).mean()
    return d.dropna()

def scan_one(label, interval):
    name, ticker, ccy = ASSETS[label]
    raw = load_data(ticker, interval)
    if raw.empty or len(raw) < 55:
        return None
    d = indicators(raw)
    if d.empty:
        return None
    x = d.iloc[-1]
    score, reasons = 0, []
    if x.EMA20 > x.EMA50:
        score += 1; reasons.append("EMA20 over EMA50")
    else:
        score -= 1; reasons.append("EMA20 under EMA50")
    if x.MACD_H > 0:
        score += 1; reasons.append("MACD bullish")
    else:
        score -= 1; reasons.append("MACD bearish")
    if x.RSI < 35:
        score += 1; reasons.append("RSI oversold – mulig rekyl")
    elif x.RSI > 65:
        score -= 1; reasons.append("RSI overbought")
    if x.Close > x.EMA20:
        score += 1
    else:
        score -= 1
    signal = "BUY" if score >= 3 else "SELL" if score <= -3 else "WAIT"
    return {
        "Instrument": label, "Name": name, "Ticker": ticker, "Signal": signal,
        "Score": int(score), "Price": float(x.Close), "RSI": float(x.RSI),
        "ATR": float(x.ATR), "EMA20": float(x.EMA20), "EMA50": float(x.EMA50),
        "Reasons": "; ".join(reasons), "Currency": ccy,
    }

def open_trades():
    return [t for t in st.session_state.trades if t["status"] == "OPEN"]

def closed_trades():
    return [t for t in st.session_state.trades if t["status"] == "CLOSED"]

def add_trade(sig, mode, equity, risk_pct, max_exposure_pct):
    if any(t["Ticker"] == sig["Ticker"] and t["status"] == "OPEN" for t in st.session_state.trades):
        return False, "Det finnes allerede en åpen simulert handel i dette instrumentet."
    entry, atr = sig["Price"], sig["ATR"]
    if not math.isfinite(atr) or atr <= 0 or entry <= 0:
        return False, "Ugyldig kurs eller ATR – handelen ble ikke opprettet."
    side = sig["Signal"]
    stop = entry - 1.5*atr if side == "BUY" else entry + 1.5*atr
    target = entry + 2*atr if side == "BUY" else entry - 2*atr
    risk_budget = equity * risk_pct / 100
    qty_by_risk = risk_budget / abs(entry-stop)
    qty_by_exposure = (equity * max_exposure_pct / 100) / entry
    qty = min(qty_by_risk, qty_by_exposure)
    estimated_risk_quote = qty * abs(entry-stop)
    trade = {
        "id": st.session_state.next_trade_id, "Instrument": sig["Instrument"],
        "Ticker": sig["Ticker"], "side": side, "entry": entry, "stop": stop,
        "target": target, "quantity": qty, "risk_quote": estimated_risk_quote,
        "currency": sig["Currency"], "status": "OPEN", "mode": mode,
        "opened_at": datetime.now(timezone.utc).isoformat(),
        "closed_at": None, "exit_price": None, "pnl_quote": None,
        "note": sig["Reasons"],
    }
    st.session_state.trades.append(trade)
    st.session_state.next_trade_id += 1
    return True, "Simulert handel åpnet."

def close_trade(trade_id, price):
    for t in st.session_state.trades:
        if t["id"] == trade_id and t["status"] == "OPEN":
            direction = 1 if t["side"] == "BUY" else -1
            t["pnl_quote"] = (price-t["entry"]) * t["quantity"] * direction
            t["exit_price"] = price
            t["closed_at"] = datetime.now(timezone.utc).isoformat()
            t["status"] = "CLOSED"
            return True
    return False

st.title("📈 AI Trading Pro 3.1")
st.caption("Kvalitet fremfor kvantitet · Manuell og automatisk Paper Trading · Midlertidig øktlagring")
st.warning(
    "SIMULERING ONLY: Ingen ordre sendes til eToro eller andre meglere. "
    "Markedsdata fra Yahoo Finance kan være forsinket, ufullstendig eller utilgjengelig. "
    "Signalene er regelbaserte tekniske indikatorer, ikke en prediktiv AI-modell eller investeringsråd."
)

with st.sidebar:
    st.header("Risikoinnstillinger")
    equity = st.number_input("Startkapital / egenkapital (NOK)", min_value=1000.0, value=100000.0, step=1000.0)
    risk_pct = st.number_input("Risiko per handel (%)", min_value=0.1, max_value=2.0, value=0.5, step=0.1)
    max_exposure = st.slider("Maks eksponering per handel (% av egenkapital)", 5, 100, 20)
    mode = st.radio("Handelsmodus", ["Manuell godkjenning", "Automatisk Paper Trading"])
    interval = st.selectbox("Tradingintervall", ["5m", "15m", "1h", "1d"], index=0,
        format_func=lambda x: {"5m":"5 minutter", "15m":"15 minutter", "1h":"1 time", "1d":"1 dag"}[x])
    st.metric("Maks risikobudsjett per handel", f"{equity*risk_pct/100:,.2f} NOK")
    st.caption("Posisjonsrisiko vises i instrumentets noteringsvaluta. NOK-omregning er ikke inkludert.")

tabs = st.tabs(["Oversikt", "AI Scanner", "Trade Plan", "Paper Trading", "Handelslogg"])

with tabs[0]:
    opened, closed = open_trades(), closed_trades()
    realized = sum(t["pnl_quote"] or 0 for t in closed)
    c1, c2, c3 = st.columns(3)
    c1.metric("Startkapital", f"{equity:,.0f} NOK")
    c2.metric("Åpne handler", len(opened))
    c3.metric("Realisert P/L (blandet valuta)", f"{realized:,.2f}")
    st.subheader("Systemstatus")
    st.write("Lagring: **Midlertidig Streamlit-økt**")
    st.write("Handelsmodus:", mode, "· Risiko:", f"{risk_pct:.2f}%")
    st.info("Handler og skanneresultater beholdes ved vanlige sideoppdateringer i samme økt, men kan forsvinne når økten avsluttes eller appen startes på nytt. Permanent lagring legges til senere.")

with tabs[1]:
    st.subheader("AI Market Scanner – kvalitet fremfor kvantitet")
    chosen = st.multiselect("Velg instrumenter", list(ASSETS.keys()),
        default=["NVDA","Tesla","Nasdaq 100 (QQQ)","Gull","Sølv","Bitcoin","Ethereum","EUR/USD","GBP/USD","USD/JPY"])
    if st.button("Kjør markedsskanning", type="primary"):
        rows = []
        with st.spinner("Henter markedsdata og beregner signaler..."):
            for label in chosen:
                try:
                    result = scan_one(label, interval)
                    if result:
                        rows.append(result)
                except Exception as exc:
                    st.caption(f"{label}: data utilgjengelig ({exc})")
        st.session_state.scan_results = rows
        st.session_state.qualified = [r for r in rows if abs(r["Score"]) >= 3 and r["Signal"] in ("BUY","SELL")]
    rows = st.session_state.scan_results
    if rows:
        df = pd.DataFrame(rows).sort_values("Score", key=lambda s: s.abs(), ascending=False)
        st.dataframe(df[["Instrument","Signal","Score","Price","Currency","RSI","ATR","EMA20","EMA50"]], use_container_width=True, hide_index=True)
        qualified = st.session_state.qualified
        st.subheader("Kvalifiserte signaler")
        if qualified:
            st.dataframe(pd.DataFrame(qualified)[["Instrument","Signal","Score","Price","Currency","RSI","ATR"]], use_container_width=True, hide_index=True)
        else:
            st.info("Ingen signaler oppfyller kvalitetsfilteret akkurat nå.")
    else:
        st.info("Velg instrumenter og kjør markedsskanning. Kun score ≥ +3 eller ≤ -3 kvalifiserer.")

with tabs[2]:
    st.subheader("Trade Plan")
    qualified = st.session_state.qualified
    if qualified:
        labels = [f'{s["Instrument"]} · {s["Signal"]} · score {s["Score"]}' for s in qualified]
        idx = st.selectbox("Velg kvalifisert signal", range(len(labels)), format_func=lambda i: labels[i])
        sig = qualified[idx]
        entry, atr, buy = sig["Price"], sig["ATR"], sig["Signal"] == "BUY"
        stop = entry - 1.5*atr if buy else entry + 1.5*atr
        target = entry + 2*atr if buy else entry - 2*atr
        risk_budget = equity*risk_pct/100
        qty = min(risk_budget/abs(entry-stop), (equity*max_exposure/100)/entry)
        st.metric("Siste observerte kurs", f'{entry:.5f} {sig["Currency"]}')
        a,b,c = st.columns(3)
        a.metric("Stop-loss", f"{stop:.5f}")
        b.metric("Take Profit 2", f"{target:.5f}")
        c.metric("Estimert størrelse", f"{qty:.5f}")
        st.write(f'Retning: **{sig["Signal"]}** · Score: **{sig["Score"]}** · Estimert risiko: **{qty*abs(entry-stop):.2f} {sig["Currency"]}**')
        st.caption("Viktig: Risikoen over er i instrumentets noteringsvaluta, ikke NOK. Kontraktmultiplikatorer, valutakonvertering, spread, kurtasje og slippage er ikke modellert. Ikke bruk størrelsen som ordregrunnlag.")
        if mode == "Manuell godkjenning":
            if st.button("Godkjenn og åpne simulert handel", type="primary"):
                ok, msg = add_trade(sig, "Manuell", equity, risk_pct, max_exposure)
                (st.success if ok else st.warning)(msg)
                if ok: st.rerun()
        else:
            st.info("Automatisk modus: åpner kvalifiserte signaler i Paper Trading når du trykker på knappen nedenfor. Ingen ekte ordre sendes.")
            if st.button("Utfør automatisk Paper Trading", type="primary"):
                count = 0
                for s in qualified:
                    ok, _ = add_trade(s, "Automatisk", equity, risk_pct, max_exposure)
                    count += int(ok)
                st.success(f"{count} nye simulerte handler åpnet. Doble åpne posisjoner ble hoppet over.")
                st.rerun()
    else:
        st.info("Kjør markedsskanning og velg et kvalifisert signal først.")

with tabs[3]:
    st.subheader("Paper Trading – åpen simulering")
    if st.button("Oppdater posisjoner / vurder stop-loss og take-profit"):
        checked = closed_count = 0
        for trade in list(open_trades()):
            try:
                data = load_data(trade["Ticker"], interval)
                if data.empty: continue
                price = float(data["Close"].iloc[-1]); checked += 1
                hit_stop = (trade["side"] == "BUY" and price <= trade["stop"]) or (trade["side"] == "SELL" and price >= trade["stop"])
                hit_target = (trade["side"] == "BUY" and price >= trade["target"]) or (trade["side"] == "SELL" and price <= trade["target"])
                if hit_stop:
                    close_trade(trade["id"], trade["stop"]); closed_count += 1
                elif hit_target:
                    close_trade(trade["id"], trade["target"]); closed_count += 1
            except Exception:
                continue
        st.success(f"Kontrollerte {checked} posisjon(er). Lukket {closed_count} ved stop-loss eller take-profit.")
        st.rerun()
    opened = open_trades()
    if not opened:
        st.info("Ingen åpne simulerte handler.")
    for trade in opened:
        with st.container(border=True):
            st.markdown(f'**#{trade["id"]} · {trade["Instrument"]} · {trade["side"]}**')
            st.write(f'Inngang: {trade["entry"]:.5f} {trade["currency"]} · Stop: {trade["stop"]:.5f} · Mål: {trade["target"]:.5f}')
            st.write(f'Størrelse: {trade["quantity"]:.5f} · Estimert risiko: {trade["risk_quote"]:.2f} {trade["currency"]} · Modus: {trade["mode"]}')
            if st.button(f'Lukk simulert handel #{trade["id"]}', key=f'close_{trade["id"]}'):
                try:
                    data = load_data(trade["Ticker"], interval)
                    if not data.empty:
                        close_trade(trade["id"], float(data["Close"].iloc[-1]))
                        st.success("Simulert handel lukket."); st.rerun()
                    else:
                        st.error("Kunne ikke hente siste kurs. Handelen er fortsatt åpen.")
                except Exception as exc:
                    st.error(f"Kunne ikke lukke handelen: {exc}")
    st.caption("Posisjoner kontrolleres bare når du trykker Oppdater. Appen kjører ikke kontinuerlig i bakgrunnen.")

with tabs[4]:
    st.subheader("Handelslogg")
    history = st.session_state.trades
    if not history:
        st.info("Ingen handler registrert ennå.")
    else:
        log = pd.DataFrame(history)
        st.dataframe(log[["id","Instrument","side","entry","stop","target","quantity","risk_quote","currency","status","mode","opened_at","closed_at","exit_price","pnl_quote"]], use_container_width=True, hide_index=True)
        closed = closed_trades()
        if closed:
            wins = sum(1 for t in closed if (t["pnl_quote"] or 0) > 0)
            st.metric("Treffprosent på lukkede handler", f"{wins/len(closed)*100:.1f}%", f"{wins} av {len(closed)} vinnere")
            st.caption("P/L summeres ikke til NOK fordi handler kan være i ulike noteringsvalutaer.")
            st.metric("Antall lukkede handler", len(closed))
