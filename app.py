import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timezone

st.set_page_config(page_title="AI Trading Pro 3.0", page_icon="📈", layout="wide")

START_CAPITAL = 100_000.0
RISK_PCT = 0.005
MAX_OPEN_TRADES = 3
ASSETS = {
    "NVDA": ("NVDA", "USD"), "Tesla": ("TSLA", "USD"),
    "Nasdaq 100 (QQQ proxy)": ("QQQ", "USD"),
    "Gull": ("GC=F", "USD"), "Sølv": ("SI=F", "USD"),
    "Bitcoin": ("BTC-USD", "USD"), "Ethereum": ("ETH-USD", "USD"),
    "EUR/USD": ("EURUSD=X", "USD"), "GBP/USD": ("GBPUSD=X", "USD"),
    "USD/JPY": ("JPY=X", "JPY")
}
FX_TO_NOK_DEFAULT = {"USD": 10.5, "JPY": 0.071, "NOK": 1.0}

@st.cache_data(ttl=300, show_spinner=False)
def fetch_prices(symbol, interval, period):
    try:
        import yfinance as yf
        raw = yf.download(symbol, period=period, interval=interval, auto_adjust=True,
                          progress=False, threads=False)
        if raw is None or raw.empty:
            return None
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw.columns = [str(c).title() for c in raw.columns]
        for col in ["Open", "High", "Low", "Volume"]:
            if col not in raw.columns:
                raw[col] = np.nan
        if "Close" not in raw.columns:
            return None
        return raw.dropna(subset=["Close"]).copy()
    except Exception:
        return None

def add_indicators(df):
    d = df.copy()
    c = d["Close"].astype(float)
    d["EMA20"] = c.ewm(span=20, adjust=False).mean()
    d["EMA50"] = c.ewm(span=50, adjust=False).mean()
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    d["RSI"] = 100 - 100/(1+rs)
    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    d["MACD"] = e12-e26
    d["MACDSignal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    prev = c.shift(1)
    tr = pd.concat([(d["High"]-d["Low"]).abs(), (d["High"]-prev).abs(),
                    (d["Low"]-prev).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()
    vol = d["Volume"].replace(0, np.nan)
    typical = (d["High"] + d["Low"] + c)/3
    d["VWAP20"] = (typical*vol).rolling(20).sum()/vol.rolling(20).sum()
    return d.dropna(subset=["EMA50", "RSI", "MACDSignal", "ATR"])

def analyze(df):
    last = df.iloc[-1]
    score, reasons = 0, []
    if last.EMA20 > last.EMA50:
        score += 1; reasons.append("EMA20 over EMA50: positiv trend")
    else:
        score -= 1; reasons.append("EMA20 under EMA50: negativ trend")
    if last.MACD > last.MACDSignal:
        score += 1; reasons.append("MACD over signallinjen: positivt momentum")
    else:
        score -= 1; reasons.append("MACD under signallinjen: negativt momentum")
    if pd.notna(last.VWAP20):
        if last.Close > last.VWAP20:
            score += 1; reasons.append("Kurs over rullerende VWAP")
        else:
            score -= 1; reasons.append("Kurs under rullerende VWAP")
    rsi = float(last.RSI)
    if rsi < 35:
        reasons.append("RSI lav: mulig rekylfare – blokkerer nytt SELL-signal")
    elif rsi > 65:
        reasons.append("RSI høy: mulig rekylfare – blokkerer nytt BUY-signal")
    else:
        reasons.append("RSI i akseptabelt område")
    if score >= 3 and 35 <= rsi <= 65:
        signal, status = "BUY", "Sterkt samsvar: trend, momentum, VWAP og RSI"
    elif score <= -3 and 35 <= rsi <= 65:
        signal, status = "SELL", "Sterkt samsvar: trend, momentum, VWAP og RSI"
    else:
        signal, status = "WAIT", "Kvalitetsfilter: ikke nok bekreftelse eller RSI utenfor området"
    return {
        "signal": signal, "score": int(score), "status": status, "reasons": reasons,
        "price": float(last.Close), "rsi": rsi, "atr": float(last.ATR),
        "ema20": float(last.EMA20), "ema50": float(last.EMA50),
        "timestamp": str(df.index[-1])
    }

def make_plan(a, side):
    p, atr = a["price"], a["atr"]
    if side == "BUY":
        return p-1.5*atr, p+1.5*atr, p+2.0*atr, p+3.0*atr
    return p+1.5*atr, p-1.5*atr, p-2.0*atr, p-3.0*atr

def init_state():
    defaults = {
        "scan": [], "scan_errors": [], "paper_log": [], "open_trades": [],
        "mode": "Manuell godkjenning", "last_auto_scan": None,
        "next_trade_id": 1, "equity": START_CAPITAL
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

def calc_size(entry, stop, fx, equity, risk_pct, max_notional_pct, cost_bps):
    risk_nok = equity * risk_pct
    stop_distance = abs(entry-stop)
    if stop_distance <= 0 or fx <= 0:
        return 0.0, 0.0, risk_nok
    # Conservative allowance for estimated round-trip friction.
    friction_per_unit = entry * (cost_bps/10000.0) * 2
    risk_per_unit_nok = (stop_distance + friction_per_unit) * fx
    units_by_risk = risk_nok / risk_per_unit_nok
    max_notional_nok = equity * max_notional_pct
    units_by_exposure = max_notional_nok / (entry * fx)
    units = max(0.0, min(units_by_risk, units_by_exposure))
    actual_risk = units * risk_per_unit_nok
    return units, actual_risk, risk_nok

def open_trade(a, fx, risk_pct, max_exposure_pct, cost_bps, mode_label):
    if a["signal"] not in ("BUY", "SELL"):
        return False, "Signalet er ikke kvalifisert."
    if any(t["instrument"] == a["instrument"] for t in st.session_state.open_trades):
        return False, "Det finnes allerede en åpen simulert handel i dette instrumentet."
    if len(st.session_state.open_trades) >= MAX_OPEN_TRADES:
        return False, f"Maksimalt {MAX_OPEN_TRADES} åpne handler er nådd."
    side = a["signal"]
    stop, tp1, tp2, tp3 = make_plan(a, side)
    units, risk_nok, risk_budget = calc_size(
        a["price"], stop, fx, st.session_state.equity, risk_pct, max_exposure_pct, cost_bps
    )
    if units <= 0:
        return False, "Posisjonsstørrelsen ble null. Kontroller kurs, stop-loss og valutakurs."
    # Entry slippage is adverse to the trader.
    slip = cost_bps/10000.0
    entry = a["price"]*(1+slip if side == "BUY" else 1-slip)
    trade = {
        "id": st.session_state.next_trade_id, "instrument": a["instrument"],
        "symbol": a["symbol"], "side": side, "quote": a["quote"],
        "entry": entry, "reference_price": a["price"], "stop": stop,
        "tp1": tp1, "tp2": tp2, "tp3": tp3, "units": units,
        "fx_nok": fx, "risk_nok": risk_nok, "opened_at": datetime.now().isoformat(timespec="seconds"),
        "status": "OPEN", "mode": mode_label, "entry_cost_bps": cost_bps
    }
    st.session_state.open_trades.append(trade)
    st.session_state.next_trade_id += 1
    return True, f"{a['instrument']} {side} åpnet i Paper Trading."

def close_trade(trade, exit_price, reason, cost_bps):
    side = trade["side"]
    slip = cost_bps/10000.0
    executed_exit = exit_price*(1-slip if side == "BUY" else 1+slip)
    gross_quote = (executed_exit-trade["entry"])*trade["units"]
    if side == "SELL":
        gross_quote = (trade["entry"]-executed_exit)*trade["units"]
    # Estimate round-trip transaction friction using entry and exit notionals.
    fees_quote = (trade["entry"]+executed_exit)*trade["units"]*(cost_bps/10000.0)
    pnl_nok = (gross_quote-fees_quote)*trade["fx_nok"]
    record = {
        "ID": trade["id"], "Instrument": trade["instrument"], "Retning": trade["side"],
        "Inngang": round(trade["entry"], 5), "Utgang": round(executed_exit, 5),
        "Enheter": round(trade["units"], 6), "Resultat NOK": round(pnl_nok, 2),
        "Årsak": reason, "Åpnet": trade["opened_at"],
        "Lukket": datetime.now().isoformat(timespec="seconds"), "Modus": trade["mode"]
    }
    st.session_state.paper_log.insert(0, record)
    st.session_state.equity += pnl_nok
    st.session_state.open_trades = [t for t in st.session_state.open_trades if t["id"] != trade["id"]]
    return pnl_nok

def refresh_open_trades(prices, cost_bps):
    updates = []
    for trade in list(st.session_state.open_trades):
        px = prices.get(trade["instrument"])
        if px is None:
            continue
        if trade["side"] == "BUY":
            if px <= trade["stop"]:
                pnl = close_trade(trade, trade["stop"], "Stop-loss", cost_bps)
                updates.append(f"{trade['instrument']}: stoppet ut ({pnl:+.2f} NOK).")
            elif px >= trade["tp2"]:
                pnl = close_trade(trade, trade["tp2"], "Take Profit 2", cost_bps)
                updates.append(f"{trade['instrument']}: TP2 truffet ({pnl:+.2f} NOK).")
        else:
            if px >= trade["stop"]:
                pnl = close_trade(trade, trade["stop"], "Stop-loss", cost_bps)
                updates.append(f"{trade['instrument']}: stoppet ut ({pnl:+.2f} NOK).")
            elif px <= trade["tp2"]:
                pnl = close_trade(trade, trade["tp2"], "Take Profit 2", cost_bps)
                updates.append(f"{trade['instrument']}: TP2 truffet ({pnl:+.2f} NOK).")
    return updates

init_state()
st.title("📈 AI Trading Pro 3.0")
st.caption("Quality-first market scanner · Manual or automatic Paper Trading · Risk controls")
st.warning("SIMULERING ONLY: Ingen ordre sendes til eToro eller andre meglere. Markedsdata kan være forsinket eller mangelfull. Paper Trading-data lagres i Streamlit-økten og kan forsvinne når økten starter på nytt.")

with st.sidebar:
    st.header("Strategi og risiko")
    st.metric("Startkapital", f"{START_CAPITAL:,.0f} NOK".replace(",", " "))
    st.metric("Risiko per handel", "0,5 %")
    st.metric("Risikobudsjett ved start", "500 NOK")
    mode = st.radio("Handelsmodus", ["Manuell godkjenning", "Automatisk Paper Trading"],
                    index=0 if st.session_state.mode == "Manuell godkjenning" else 1)
    st.session_state.mode = mode
    risk_pct = st.number_input("Risiko per handel (%)", min_value=0.1, max_value=1.0, value=0.5, step=0.1)/100
    max_exposure_pct = st.slider("Maks eksponering per handel (% av egenkapital)", 5, 50, 20)/100
    cost_bps = st.number_input("Estimert friksjon per side (bps)", min_value=0.0, max_value=100.0, value=5.0, step=1.0)
    st.caption("Kostnadsmodellen er et anslag. Faktiske spreader, kurtasje, finansiering og instrumentvilkår kan avvike.")
    interval_label = st.selectbox("Tradingintervall", ["5 minutter", "15 minutter", "30 minutter", "1 time", "1 dag"], index=1)
    mapping = {"5 minutter":("5m","5d"), "15 minutter":("15m","1mo"),
               "30 minutter":("30m","1mo"), "1 time":("60m","3mo"), "1 dag":("1d","1y")}
    interval, period = mapping[interval_label]

tabs = st.tabs(["Oversikt", "AI Scanner", "Trade Plan", "Paper Trading", "Handelslogg"])
with tabs[0]:
    st.subheader("Strategioversikt")
    c1,c2,c3 = st.columns(3)
    c1.metric("Simulert egenkapital", f"{st.session_state.equity:,.2f} NOK".replace(",", " "))
    c2.metric("Åpne handler", len(st.session_state.open_trades))
    c3.metric("Modus", st.session_state.mode)
    st.markdown("**Kvalitetsfilter:** BUY/SELL krever fullt teknisk samsvar (score +3 eller -3) og RSI mellom 35 og 65. Alle andre oppsett blir WAIT.")
    st.info("Signalene er regelbaserte, ikke en trent AI-modell. Automatisk modus utfører kun simulerte handler etter en ny skanning. Den kjører ikke kontinuerlig i bakgrunnen.")
    if st.session_state.paper_log:
        wins = sum(1 for x in st.session_state.paper_log if x["Resultat NOK"] > 0)
        total = len(st.session_state.paper_log)
        st.metric("Lukkede handler", total)
        st.metric("Treffprosent", f"{100*wins/total:.1f}%")

with tabs[1]:
    st.subheader("AI Market Scanner – kvalitet fremfor kvantitet")
    selected = st.multiselect("Velg instrumenter", list(ASSETS.keys()),
        default=["NVDA", "Tesla", "Nasdaq 100 (QQQ proxy)", "Gull", "Sølv", "Bitcoin", "EUR/USD"])
    if st.button("Kjør markedsskanning", type="primary"):
        results, errors, prices = [], [], {}
        progress = st.progress(0)
        for i, name in enumerate(selected):
            symbol, quote = ASSETS[name]
            raw = fetch_prices(symbol, interval, period)
            if raw is None or len(raw) < 60:
                errors.append(name)
            else:
                calc = add_indicators(raw)
                if len(calc) < 5:
                    errors.append(name)
                else:
                    a = analyze(calc)
                    a.update({"instrument":name, "symbol":symbol, "quote":quote})
                    results.append(a)
                    prices[name] = a["price"]
            progress.progress((i+1)/max(1,len(selected)))
        results.sort(key=lambda x: (x["signal"] in ("BUY","SELL"), abs(x["score"])), reverse=True)
        st.session_state.scan = results
        st.session_state.scan_errors = errors
        exit_updates = refresh_open_trades(prices, cost_bps)
        for msg in exit_updates:
            st.toast(msg)
        if st.session_state.mode == "Automatisk Paper Trading":
            opened = 0
            for a in results:
                if a["signal"] in ("BUY","SELL"):
                    fx = FX_TO_NOK_DEFAULT.get(a["quote"], 10.5)
                    ok, msg = open_trade(a, fx, risk_pct, max_exposure_pct, cost_bps, "Auto")
                    if ok:
                        opened += 1
                    if len(st.session_state.open_trades) >= MAX_OPEN_TRADES:
                        break
            if opened:
                st.success(f"Automatisk Paper Trading åpnet {opened} kvalifiserte simulert(e) handel(er).")
            else:
                st.info("Ingen nye handler åpnet. Ingen signaler bestod kvalitetsfilteret, eller risikogrensene var nådd.")
    if st.session_state.scan:
        rows = [{"Instrument":a["instrument"], "Signal":a["signal"], "Score":a["score"],
                 "Siste kurs":round(a["price"],5), "RSI":round(a["rsi"],1),
                 "ATR":round(a["atr"],5), "Datatid":a["timestamp"]} for a in st.session_state.scan]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption("Sterke signaler rangeres først. WAIT betyr at kvalitetsfilteret ikke er bestått.")
        for a in st.session_state.scan:
            with st.expander(f"{a['instrument']}: {a['signal']} · score {a['score']} · RSI {a['rsi']:.1f}"):
                st.write(a["status"])
                for reason in a["reasons"]:
                    st.write("• " + reason)
                st.caption("Datatid: " + a["timestamp"])
    if st.session_state.scan_errors:
        st.warning("Kunne ikke hente tilstrekkelige data for: " + ", ".join(st.session_state.scan_errors))
    if not st.session_state.scan:
        st.info("Velg instrumenter og kjør en skanning. I automatisk modus åpnes bare signaler som består kvalitetsfilteret.")

with tabs[2]:
    st.subheader("Trade Plan – manuell godkjenning")
    eligible = [a for a in st.session_state.scan if a["signal"] in ("BUY","SELL")]
    if not eligible:
        st.info("Ingen kvalifiserte BUY/SELL-signaler. Kjør en ny skanning og vent på sterke oppsett.")
    else:
        chosen = st.selectbox("Velg kvalifisert instrument", [a["instrument"] for a in eligible])
        a = next(x for x in eligible if x["instrument"] == chosen)
        fx_default = FX_TO_NOK_DEFAULT.get(a["quote"], 10.5)
        fx = st.number_input(f"Estimert {a['quote']} til NOK", min_value=0.00001,
                             value=float(fx_default), format="%.5f")
        stop,tp1,tp2,tp3 = make_plan(a, a["signal"])
        units, actual_risk, budget = calc_size(a["price"], stop, fx, st.session_state.equity,
                                               risk_pct, max_exposure_pct, cost_bps)
        st.metric("Siste kurs", f"{a['price']:.5f} {a['quote']}")
        st.write(f"**Signal:** {a['signal']} — {a['status']}")
        c1,c2,c3 = st.columns(3)
        c1.metric("Stop-loss (1,5 ATR)", f"{stop:.5f}")
        c2.metric("Take Profit 1", f"{tp1:.5f}")
        c3.metric("Take Profit 2", f"{tp2:.5f}")
        st.metric("Take Profit 3", f"{tp3:.5f}")
        st.metric("Estimert posisjonsstørrelse", f"{units:.6f} enheter")
        st.metric("Estimert risiko inkl. kostnadsbuffer", f"{actual_risk:.2f} NOK",
                  delta=f"Ramme {budget:.2f} NOK", delta_color="off")
        st.caption("FX-kursen i denne tradeplanen er et manuelt estimat. Auto-modus bruker standardkurser i appen; oppdater dem før simulering.")
        if st.session_state.mode == "Manuell godkjenning":
            if st.button("Godkjenn og åpne simulert handel", type="primary"):
                ok, msg = open_trade(a, fx, risk_pct, max_exposure_pct, cost_bps, "Manuell")
                (st.success if ok else st.warning)(msg)
        else:
            st.info("Automatisk modus åpner kvalifiserte handler etter at du kjører markedsskanning. Ingen ekte ordre sendes.")

with tabs[3]:
    st.subheader("Paper Trading – åpen simulering")
    st.caption("Posisjoner vurderes mot stop-loss og TP2 ved hver ny markedsskanning. Dette er ikke en kontinuerlig bakgrunnstjeneste.")
    if st.session_state.open_trades:
        for trade in list(st.session_state.open_trades):
            with st.container(border=True):
                st.write(f"**#{trade['id']} · {trade['instrument']} · {trade['side']}**")
                c1,c2,c3 = st.columns(3)
                c1.metric("Inngang", f"{trade['entry']:.5f} {trade['quote']}")
                c2.metric("Stop-loss", f"{trade['stop']:.5f}")
                c3.metric("Take Profit 2", f"{trade['tp2']:.5f}")
                st.write(f"Størrelse: {trade['units']:.6f} · Estimert risiko: {trade['risk_nok']:.2f} NOK · Modus: {trade['mode']}")
                if st.button(f"Lukk simulert handel #{trade['id']}", key=f"close_{trade['id']}"):
                    pnl = close_trade(trade, trade["reference_price"], "Manuell lukking", cost_bps)
                    st.success(f"Handel lukket. Resultat etter estimert friksjon: {pnl:+.2f} NOK")
                    st.rerun()
    else:
        st.info("Ingen åpne simulerte handler.")
    st.metric("Simulert egenkapital", f"{st.session_state.equity:,.2f} NOK".replace(",", " "))
    st.caption("Handelsstatus og logg ligger i Streamlit-økten. De er ikke en permanent database.")

with tabs[4]:
    st.subheader("Handelslogg")
    if st.session_state.paper_log:
        st.dataframe(pd.DataFrame(st.session_state.paper_log), use_container_width=True, hide_index=True)
        total_pnl = sum(x["Resultat NOK"] for x in st.session_state.paper_log)
        st.metric("Samlet realisert P/L", f"{total_pnl:+.2f} NOK")
    else:
        st.info("Ingen simulerte handler er lukket ennå.")

st.divider()
st.caption("AI Trading Pro 3.0 · Paper Trading only · Ingen eToro-integrasjon · Ikke investeringsråd")
