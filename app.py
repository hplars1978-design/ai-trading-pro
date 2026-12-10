

import math
import sqlite3
import json
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="AI Trading Pro 5.0", page_icon="📈", layout="wide")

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
FX_TO_NOK = {"USD": "USDNOK=X", "JPY": "JPYNOK=X"}

# SQLite gir varig lagring på servere med vedvarende disk. På enkelte gratis
# hosting-oppsett kan lokal disk nullstilles ved omstart; ta derfor CSV-eksport jevnlig.
DB_PATH = Path(__file__).with_name("ai_trading_pro.db")

def init_database():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS trades (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)")

def load_saved_trades():
    init_database()
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT payload FROM trades ORDER BY id").fetchall()
    result = []
    for (payload,) in rows:
        try:
            result.append(json.loads(payload))
        except (TypeError, json.JSONDecodeError):
            continue
    return result

def persist_trades():
    init_database()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM trades")
        conn.executemany(
            "INSERT INTO trades (id, payload) VALUES (?, ?)",
            [(int(t["id"]), json.dumps(t, ensure_ascii=False)) for t in st.session_state.trades]
        )

if "trades" not in st.session_state:
    st.session_state.trades = load_saved_trades()
for key, default in {"next_trade_id": max([int(t.get("id", 0)) for t in st.session_state.trades] + [0]) + 1,
                     "scan_results": [], "qualified": [], "last_scan_time": None,
                     "backtest_result": None, "backtest_error": None}.items():
    if key not in st.session_state:
        st.session_state[key] = default

@st.cache_data(ttl=60, show_spinner=False)
def load_data(ticker, interval):
    period = "5d" if interval in ("5m", "15m") else "3mo" if interval == "1h" else "5y" if interval == "1wk" else "2y" if interval == "1d" else "1y"
    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()

@st.cache_data(ttl=300, show_spinner=False)
def quote_to_nok(currency):
    if currency == "NOK":
        return 1.0
    ticker = FX_TO_NOK.get(currency)
    if not ticker:
        return None
    data = yf.download(ticker, period="5d", interval="1d", progress=False, auto_adjust=True)
    if data is None or data.empty:
        return None
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    value = float(data["Close"].dropna().iloc[-1])
    return value if math.isfinite(value) and value > 0 else None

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
    # Correct edge cases: a continuous rise should produce RSI=100, not NaN.
    d.loc[(loss == 0) & (gain > 0), "RSI"] = 100.0
    d.loc[(loss == 0) & (gain == 0), "RSI"] = 50.0
    tr = pd.concat([(h-low), (h-c.shift()).abs(), (low-c.shift()).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.rolling(14).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["MACD_H"] = macd - macd.ewm(span=9, adjust=False).mean()
    d["EMA20_SLOPE"] = d["EMA20"].diff(3)
    # ADX-style trend strength using directional movement.
    up = h.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr_smooth = tr.ewm(alpha=1/14, adjust=False).mean().replace(0, float("nan"))
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False).mean() / atr_smooth
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False).mean() / atr_smooth
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, float("nan"))
    d["ADX"] = dx.ewm(alpha=1/14, adjust=False).mean()
    return d.dropna()

def higher_timeframe_bias(ticker, interval):
    """Return a non-trading higher-timeframe trend context for scanner ranking."""
    try:
        if interval in ("5m", "15m", "1h"):
            hourly = load_data(ticker, "1h")
            if hourly.empty:
                return "Unavailable"
            # Resample hourly candles into 4-hour candles for a broader trend view.
            htf = hourly.resample("4h").agg({
                "Open": "first", "High": "max", "Low": "min",
                "Close": "last", "Volume": "sum"
            }).dropna()
            label = "4H"
        else:
            htf = load_data(ticker, "1wk")
            label = "1W"
        if htf.empty or len(htf) < 55:
            return "Unavailable"
        h = indicators(htf)
        if h.empty:
            return "Unavailable"
        last = h.iloc[-1]
        if last["EMA20"] > last["EMA50"] and last["EMA20_SLOPE"] > 0 and last["MACD_H"] > 0:
            return f"{label} UP"
        if last["EMA20"] < last["EMA50"] and last["EMA20_SLOPE"] < 0 and last["MACD_H"] < 0:
            return f"{label} DOWN"
        return f"{label} FLAT"
    except Exception:
        return "Unavailable"

def scan_one(label, interval, min_adx=18.0):
    name, ticker, ccy = ASSETS[label]
    raw = load_data(ticker, interval)
    if raw.empty or len(raw) < 60:
        return None
    d = indicators(raw)
    if d.empty:
        return None
    x = d.iloc[-1]
    score, reasons = 0, []
    trend_up = x.EMA20 > x.EMA50 and x.EMA20_SLOPE > 0
    trend_down = x.EMA20 < x.EMA50 and x.EMA20_SLOPE < 0
    if trend_up:
        score += 2; reasons.append("EMA-trend opp")
    elif trend_down:
        score -= 2; reasons.append("EMA-trend ned")
    else:
        reasons.append("EMA-trend blandet")
    if x.MACD_H > 0:
        score += 1; reasons.append("MACD positiv")
    else:
        score -= 1; reasons.append("MACD negativ")
    if x.Close > x.EMA20:
        score += 1; reasons.append("Kurs over EMA20")
    else:
        score -= 1; reasons.append("Kurs under EMA20")
    if 45 <= x.RSI <= 68:
        score += 1; reasons.append("RSI støtter momentum")
    elif 32 <= x.RSI < 45:
        score -= 1; reasons.append("RSI svak")
    elif x.RSI > 75:
        score -= 1; reasons.append("RSI svært høy")
    elif x.RSI < 25:
        score += 0; reasons.append("RSI ekstremt lav – avventer rekyl")
    if x.ADX >= min_adx:
        score += 1 if trend_up else -1 if trend_down else 0
        reasons.append(f"Trendstyrke ADX {x.ADX:.1f}")
    else:
        reasons.append(f"Svak trend ADX {x.ADX:.1f}")

    # Quality gate: trend, momentum and price structure must agree.
    buy_ok = score >= 4 and trend_up and x.MACD_H > 0 and x.Close > x.EMA20 and 35 <= x.RSI <= 72 and x.ADX >= min_adx
    sell_ok = score <= -4 and trend_down and x.MACD_H < 0 and x.Close < x.EMA20 and 28 <= x.RSI <= 65 and x.ADX >= min_adx
    signal = "BUY" if buy_ok else "SELL" if sell_ok else "WAIT"
    quality = "A" if abs(score) >= 5 and x.ADX >= 25 else "B" if abs(score) >= 4 and x.ADX >= min_adx else "—"
    htf_bias = higher_timeframe_bias(ticker, interval)
    htf_direction = "UP" if htf_bias.endswith("UP") else "DOWN" if htf_bias.endswith("DOWN") else "FLAT"
    agreement = "YES" if ((signal == "BUY" and htf_direction == "UP") or (signal == "SELL" and htf_direction == "DOWN")) else "NO" if signal in ("BUY", "SELL") else "—"
    return {"Instrument": label, "Name": name, "Ticker": ticker, "Signal": signal,
            "Score": int(score), "Quality": quality, "MTF Bias": htf_bias, "MTF Agreement": agreement,
            "Price": float(x.Close), "RSI": float(x.RSI), "ATR": float(x.ATR), "ADX": float(x.ADX),
            "EMA20": float(x.EMA20), "EMA50": float(x.EMA50), "Currency": ccy,
            "Reasons": "; ".join(reasons)}


def run_backtest(label, interval, initial_equity, risk_pct, max_exposure_pct, friction_bps, min_adx):
    """Enkel historisk simulering: signal på barens slutt, inngang på neste bars åpning."""
    name, ticker, ccy = ASSETS[label]
    raw = load_data(ticker, interval)
    if raw.empty or len(raw) < 100:
        return None, "For lite historikk til backtesting (minst 100 datapunkter kreves)."
    d = indicators(raw)
    if len(d) < 60:
        return None, "For få gyldige datapunkter etter indikatorberegning."
    fx = quote_to_nok(ccy)
    if fx is None:
        return None, f"Mangler valutakurs for {ccy} til NOK."
    trades = []
    equity_curve = []
    equity_now = float(initial_equity)
    position = None
    # Bruk signal fra forrige ferdige bar og åpne på nåværende bars Open.
    # Unngå urealistisk re-entry på samme candle som en posisjon ble lukket.
    for i in range(1, len(d)):
        prev = d.iloc[i-1]
        bar = d.iloc[i]
        exited_this_bar = False
        if position is not None:
            exit_price, reason = None, None
            if position["side"] == "BUY":
                stop_hit = float(bar["Low"]) <= position["stop"]
                target_hit = float(bar["High"]) >= position["target"]
            else:
                stop_hit = float(bar["High"]) >= position["stop"]
                target_hit = float(bar["Low"]) <= position["target"]
            # Konservativt: hvis begge nivåer treffes i samme candle, regnes stop først.
            if stop_hit:
                # Ved gap forbi stop brukes åpningskursen, som er mer realistisk enn stop-prisen.
                bar_open = float(bar["Open"])
                if position["side"] == "BUY" and bar_open < position["stop"]:
                    exit_price = bar_open
                elif position["side"] == "SELL" and bar_open > position["stop"]:
                    exit_price = bar_open
                else:
                    exit_price = position["stop"]
                reason = "Stop-loss / gap"
            elif target_hit:
                bar_open = float(bar["Open"])
                if position["side"] == "BUY" and bar_open > position["target"]:
                    exit_price = bar_open
                elif position["side"] == "SELL" and bar_open < position["target"]:
                    exit_price = bar_open
                else:
                    exit_price = position["target"]
                reason = "Take-profit"
            if exit_price is not None:
                direction = 1 if position["side"] == "BUY" else -1
                gross = (exit_price - position["entry"]) * position["quantity"] * direction
                costs = (position["entry"] + exit_price) * position["quantity"] * (friction_bps / 10000)
                pnl_nok = (gross - costs) * fx
                equity_now += pnl_nok
                trades.append({
                    "Instrument": label, "Side": position["side"],
                    "Entry time": str(position["time"]), "Exit time": str(d.index[i]),
                    "Entry": position["entry"], "Exit": exit_price,
                    "Quantity": position["quantity"], "P/L NOK": pnl_nok,
                    "Exit reason": reason
                })
                position = None
                exited_this_bar = True
        if position is None and not exited_this_bar:
            close = float(prev["Close"])
            trend_up = prev["EMA20"] > prev["EMA50"] and prev["EMA20_SLOPE"] > 0
            trend_down = prev["EMA20"] < prev["EMA50"] and prev["EMA20_SLOPE"] < 0
            score = 0
            score += 2 if trend_up else -2 if trend_down else 0
            score += 1 if prev["MACD_H"] > 0 else -1
            score += 1 if close > prev["EMA20"] else -1
            score += 1 if 45 <= prev["RSI"] <= 68 else -1 if 32 <= prev["RSI"] < 45 or prev["RSI"] > 75 else 0
            if prev["ADX"] >= min_adx:
                score += 1 if trend_up else -1 if trend_down else 0
            buy_ok = score >= 4 and trend_up and prev["MACD_H"] > 0 and close > prev["EMA20"] and 35 <= prev["RSI"] <= 72 and prev["ADX"] >= min_adx
            sell_ok = score <= -4 and trend_down and prev["MACD_H"] < 0 and close < prev["EMA20"] and 28 <= prev["RSI"] <= 65 and prev["ADX"] >= min_adx
            if buy_ok or sell_ok:
                side = "BUY" if buy_ok else "SELL"
                entry = float(bar["Open"]) if math.isfinite(float(bar["Open"])) else float(bar["Close"])
                atr = float(prev["ATR"])
                if atr > 0 and entry > 0:
                    stop = entry - 1.5*atr if side == "BUY" else entry + 1.5*atr
                    target = entry + 3*(1.5*atr) if side == "BUY" else entry - 3*(1.5*atr)
                    risk_quote = (equity_now * risk_pct / 100) / fx
                    qty_risk = risk_quote / abs(entry-stop)
                    qty_exposure = ((equity_now * max_exposure_pct / 100) / fx) / entry
                    qty = min(qty_risk, qty_exposure)
                    if qty > 0 and math.isfinite(qty):
                        position = {"side": side, "entry": entry, "stop": stop,
                                    "target": target, "quantity": qty, "time": d.index[i]}
        equity_curve.append({"Time": d.index[i], "Equity NOK": equity_now})
    # Lukk eventuell siste posisjon på siste sluttkurs, med kostnader.
    if position is not None:
        exit_price = float(d.iloc[-1]["Close"])
        direction = 1 if position["side"] == "BUY" else -1
        gross = (exit_price-position["entry"]) * position["quantity"] * direction
        costs = (position["entry"]+exit_price) * position["quantity"] * (friction_bps/10000)
        pnl_nok = (gross-costs)*fx
        equity_now += pnl_nok
        trades.append({"Instrument": label, "Side": position["side"],
                       "Entry time": str(position["time"]), "Exit time": str(d.index[-1]),
                       "Entry": position["entry"], "Exit": exit_price,
                       "Quantity": position["quantity"], "P/L NOK": pnl_nok,
                       "Exit reason": "Slutt på historikk"})
        if equity_curve:
            equity_curve[-1]["Equity NOK"] = equity_now
    result = pd.DataFrame(trades)
    curve = pd.DataFrame(equity_curve)
    return {"trades": result, "curve": curve, "final_equity": equity_now}, None

def open_trades():
    return [t for t in st.session_state.trades if t["status"] == "OPEN"]

def closed_trades():
    return [t for t in st.session_state.trades if t["status"] == "CLOSED"]

def daily_realized_pnl_nok():
    today = datetime.now(timezone.utc).date()
    total = 0.0
    for trade in closed_trades():
        stamp = trade.get("closed_at")
        if stamp:
            try:
                if datetime.fromisoformat(stamp).date() == today:
                    total += float(trade.get("pnl_nok") or 0)
            except (TypeError, ValueError):
                continue
    return total

def add_trade(sig, mode, equity, risk_pct, max_exposure_pct, friction_bps):
    max_open = int(st.session_state.get("max_open_trades", 3))
    daily_limit_pct = float(st.session_state.get("daily_loss_limit_pct", 2.0))
    daily_loss_limit_nok = equity * daily_limit_pct / 100
    if daily_realized_pnl_nok() <= -daily_loss_limit_nok:
        return False, f"Daglig tapsgrense nådd ({daily_limit_pct:.1f} %). Nye handler er sperret."
    if len(open_trades()) >= max_open:
        return False, f"Maksimalt antall åpne handler ({max_open}) er nådd."
    if sig["Signal"] not in ("BUY", "SELL"):
        return False, "WAIT-signaler kan ikke åpnes."
    if any(t["Ticker"] == sig["Ticker"] and t["status"] == "OPEN" for t in st.session_state.trades):
        return False, "Det finnes allerede en åpen simulert handel i dette instrumentet."
    if st.session_state.get("require_mtf_agreement", True) and sig.get("MTF Agreement") != "YES":
        return False, "Handelen mangler bekreftelse fra høyere tidsramme (MTF)."
    entry, atr = sig["Price"], sig["ATR"]
    if not math.isfinite(atr) or atr <= 0 or entry <= 0:
        return False, "Ugyldig kurs eller ATR – handelen ble ikke opprettet."
    fx = quote_to_nok(sig["Currency"])
    if fx is None:
        return False, f"Mangler valutakurs for {sig['Currency']} til NOK. Handelen ble ikke opprettet."
    side = sig["Signal"]
    stop = entry - 1.5*atr if side == "BUY" else entry + 1.5*atr
    target = entry + 2*atr if side == "BUY" else entry - 2*atr
    risk_budget_nok = equity * risk_pct / 100
    risk_budget_quote = risk_budget_nok / fx
    qty_by_risk = risk_budget_quote / abs(entry-stop)
    qty_by_exposure = ((equity * max_exposure_pct / 100) / fx) / entry
    qty = min(qty_by_risk, qty_by_exposure)
    estimated_risk_nok = qty * abs(entry-stop) * fx
    max_total_open_risk = equity * float(st.session_state.get("max_total_open_risk_pct", 2.0)) / 100
    current_open_risk = sum(float(t.get("risk_nok", 0)) for t in open_trades())
    if current_open_risk + estimated_risk_nok > max_total_open_risk:
        return False, f"Samlet åpen risiko ville overstige grensen på {st.session_state.get('max_total_open_risk_pct', 2.0):.1f} % av egenkapitalen."
    # Trade Plan viser tre delmål ved henholdsvis 1R, 2R og 3R.
    risk_distance = abs(entry-stop)
    tp1 = entry + risk_distance if side == "BUY" else entry - risk_distance
    tp2 = entry + 2*risk_distance if side == "BUY" else entry - 2*risk_distance
    target = entry + 3*risk_distance if side == "BUY" else entry - 3*risk_distance
    trade = {"id": st.session_state.next_trade_id, "Instrument": sig["Instrument"], "Ticker": sig["Ticker"],
        "side": side, "entry": entry, "stop": stop, "tp1": tp1, "tp2": tp2, "target": target, "quantity": qty,
        "risk_quote": qty * abs(entry-stop), "risk_nok": estimated_risk_nok, "fx_to_nok": fx,
        "currency": sig["Currency"], "status": "OPEN", "mode": mode,
        "friction_bps": friction_bps, "opened_at": datetime.now(timezone.utc).isoformat(),
        "closed_at": None, "exit_price": None, "pnl_quote": None, "pnl_nok": None,
        "note": sig["Reasons"]}
    st.session_state.trades.append(trade)
    st.session_state.next_trade_id += 1
    persist_trades()
    return True, "Simulert handel åpnet."

def close_trade(trade_id, price, reason="Manuell lukking"):
    for t in st.session_state.trades:
        if t["id"] == trade_id and t["status"] == "OPEN":
            direction = 1 if t["side"] == "BUY" else -1
            gross = (price-t["entry"]) * t["quantity"] * direction
            # Approximate round-trip friction on entry and exit notional.
            costs = (t["entry"] + price) * t["quantity"] * (t["friction_bps"] / 10000)
            net = gross - costs
            t["gross_pnl_quote"] = gross
            t["costs_quote"] = costs
            t["pnl_quote"] = net
            t["pnl_nok"] = net * t["fx_to_nok"]
            t["exit_price"] = price
            t["close_reason"] = reason
            t["closed_at"] = datetime.now(timezone.utc).isoformat()
            t["status"] = "CLOSED"
            persist_trades()
            return True
    return False

st.title("📈 AI Trading Pro 5.0")
st.caption("MTF-bekreftelse · Trade Plan med 3 kursmål · Samlet risikokontroll · SQLite-historikk · Backtesting")
st.warning("SIMULERING ONLY: Ingen ordre sendes til eToro eller andre meglere. Yahoo Finance-data kan være forsinket eller mangelfull. Signalene er regelbaserte tekniske filtre, ikke en prediktiv AI-modell eller investeringsråd. Handler lagres i en lokal SQLite-database; vedvarende lagring avhenger av hosting-leverandørens disk.")

with st.sidebar:
    st.header("Risikoinnstillinger")
    equity = st.number_input("Startkapital / egenkapital (NOK)", min_value=1000.0, value=100000.0, step=1000.0)
    risk_pct = st.number_input("Risiko per handel (%)", min_value=0.1, max_value=2.0, value=0.5, step=0.1)
    max_exposure = st.slider("Maks eksponering per handel (% av egenkapital)", 5, 100, 20)
    mode = st.radio("Handelsmodus", ["Manuell godkjenning", "Automatisk Paper Trading"])
    interval = st.selectbox("Tradingintervall", ["5m", "15m", "1h", "1d"], index=0,
        format_func=lambda x: {"5m":"5 minutter", "15m":"15 minutter", "1h":"1 time", "1d":"1 dag"}[x])
    friction_bps = st.number_input("Estimert friksjon per side (bps)", min_value=0.0, max_value=100.0, value=5.0, step=1.0)
    st.session_state.max_open_trades = st.number_input("Maksimalt antall åpne handler", min_value=1, max_value=10, value=3, step=1)
    st.session_state.daily_loss_limit_pct = st.number_input("Daglig tapsgrense (%)", min_value=0.5, max_value=10.0, value=2.0, step=0.5)
    st.session_state.max_total_open_risk_pct = st.number_input("Maks samlet åpen risiko (%)", min_value=0.5, max_value=10.0, value=2.0, step=0.5)
    st.session_state.require_mtf_agreement = st.checkbox("Krev bekreftelse fra høyere tidsramme", value=True)
    min_adx = st.number_input("Minimum ADX for signal", min_value=10.0, max_value=40.0, value=18.0, step=1.0)
    st.metric("Risikobudsjett per handel", f"{equity*risk_pct/100:,.2f} NOK")
    open_risk_now = sum(float(t.get("risk_nok", 0)) for t in open_trades())
    st.metric("Samlet åpen risiko", f"{open_risk_now:,.2f} NOK")
    st.caption("Risiko konverteres fra NOK til instrumentets noteringsvaluta. Valutakurs og friksjon er estimater; kontraktmultiplikatorer og faktiske meglerkostnader kan avvike.")

tabs = st.tabs(["Oversikt", "AI Scanner", "Trade Plan", "Paper Trading", "Handelslogg", "Resultatanalyse", "Backtesting"])

with tabs[0]:
    opened, closed = open_trades(), closed_trades()
    realized_nok = sum(t.get("pnl_nok") or 0 for t in closed)
    a,b,c,d = st.columns(4)
    a.metric("Startkapital", f"{equity:,.0f} NOK")
    b.metric("Åpne handler", len(opened))
    c.metric("Lukkede handler", len(closed))
    d.metric("Realisert netto P/L", f"{realized_nok:,.2f} NOK")
    st.metric("Realisert P/L i dag (UTC)", f"{daily_realized_pnl_nok():,.2f} NOK")
    st.subheader("Dagens beste muligheter")
    if st.session_state.qualified:
        top = sorted(st.session_state.qualified, key=lambda r: abs(r["Score"]), reverse=True)[:3]
        st.dataframe(pd.DataFrame(top)[["Instrument","Signal","Score","Price","Currency","RSI","ADX"]], use_container_width=True, hide_index=True)
    else:
        st.info("Kjør en markedsskanning for å fylle listen over beste muligheter.")
    st.subheader("Systemstatus")
    st.write("Lagring: **SQLite-database** – avhenger av at hosting-miljøet beholder lokal disk.")
    st.write("Modus:", mode, "· Risiko:", f"{risk_pct:.2f}%", "· Maks eksponering:", f"{max_exposure}%")
    st.write("Risikovern:", f"{st.session_state.max_open_trades} åpne handler maks · daglig tapsgrense {st.session_state.daily_loss_limit_pct:.1f}%")
    st.caption("Handler leses inn fra SQLite ved oppstart. På plattformer med midlertidig disk må du laste ned CSV-sikkerhetskopi jevnlig.")

with tabs[1]:
    st.subheader("AI Market Scanner – kvalitet fremfor kvantitet")
    chosen = st.multiselect("Velg instrumenter", list(ASSETS.keys()), default=list(ASSETS.keys()))
    if st.button("Kjør markedsskanning", type="primary"):
        rows = []
        with st.spinner("Henter data og vurderer trend, momentum og kvalitet..."):
            for label in chosen:
                try:
                    result = scan_one(label, interval, min_adx)
                    if result:
                        rows.append(result)
                except Exception as exc:
                    st.caption(f"{label}: data utilgjengelig ({exc})")
        st.session_state.scan_results = rows
        st.session_state.qualified = [r for r in rows if r["Signal"] in ("BUY","SELL") and
                                      (not st.session_state.require_mtf_agreement or r.get("MTF Agreement") == "YES")]
        st.session_state.last_scan_time = datetime.now(timezone.utc).isoformat()
        if mode == "Automatisk Paper Trading":
            opened_count = 0
            candidates = sorted(st.session_state.qualified, key=lambda r: (r.get("Quality") == "A", abs(r["Score"])), reverse=True)[:3]
            for candidate in candidates:
                ok, _ = add_trade(candidate, "Automatisk", equity, risk_pct, max_exposure, friction_bps)
                opened_count += int(ok)
            st.session_state.last_auto_opened = opened_count
    rows = st.session_state.scan_results
    if rows:
        ordered = sorted(rows, key=lambda r: abs(r["Score"]), reverse=True)
        st.dataframe(pd.DataFrame(ordered)[["Instrument","Signal","Score","Quality","MTF Bias","MTF Agreement","Price","Currency","RSI","ADX","ATR"]], use_container_width=True, hide_index=True)
        if st.session_state.require_mtf_agreement:
            st.caption("MTF-filter er aktivt: bare BUY/SELL-signaler med YES i MTF Agreement vises som kvalifiserte og kan åpnes.")
        st.subheader("Kvalifiserte signaler")
        if st.session_state.qualified:
            best = sorted(st.session_state.qualified, key=lambda r: (r.get("Quality") == "A", abs(r["Score"])), reverse=True)[:3]
            st.dataframe(pd.DataFrame(best)[["Instrument","Signal","Score","Quality","MTF Bias","MTF Agreement","Price","Currency","RSI","ADX","Reasons"]], use_container_width=True, hide_index=True)
            st.caption(f"Topp 3 rangeres etter kvalitet og score. Signal krever samstemt trend, MACD, kursstruktur, RSI og ADX ≥ {min_adx:.0f}. Når MTF-filteret er aktivert, må 4H/1W-trenden også støtte signalretningen.")
            if mode == "Automatisk Paper Trading":
                st.info(f"Automatisk Paper Trading: {st.session_state.get('last_auto_opened', 0)} simulert(e) handel(er) åpnet ved siste skanning. Maks tre kandidater per skanning.")
        else:
            st.info("Ingen signaler passerte kvalitetsfilteret og eventuelt MTF-filter. Det er normalt at skanneren står uten handler.")

with tabs[2]:
    st.subheader("Trade Plan")
    qualified = st.session_state.qualified
    if qualified:
        labels = [f'{s["Instrument"]} · {s["Signal"]} · score {s["Score"]}' for s in qualified]
        idx = st.selectbox("Velg kvalifisert signal", range(len(labels)), format_func=lambda i: labels[i])
        sig = qualified[idx]
        entry, atr, buy = sig["Price"], sig["ATR"], sig["Signal"] == "BUY"
        stop = entry - 1.5*atr if buy else entry + 1.5*atr
        one_r = abs(entry-stop)
        tp1 = entry + one_r if buy else entry - one_r
        tp2 = entry + 2*one_r if buy else entry - 2*one_r
        target = entry + 3*one_r if buy else entry - 3*one_r
        fx = quote_to_nok(sig["Currency"])
        if fx is None:
            st.error(f"Valutakurs for {sig['Currency']} til NOK er utilgjengelig. Størrelse kan ikke beregnes sikkert.")
        else:
            risk_nok = equity*risk_pct/100
            qty = min((risk_nok/fx)/abs(entry-stop), ((equity*max_exposure/100)/fx)/entry)
            st.metric("Siste observerte kurs", f'{entry:.5f} {sig["Currency"]}')
            x,y,z,w = st.columns(4)
            x.metric("Stop-loss (1,5 ATR)", f"{stop:.5f}")
            y.metric("TP1 (1R)", f"{tp1:.5f}")
            z.metric("TP2 (2R)", f"{tp2:.5f}")
            w.metric("TP3 (3R)", f"{target:.5f}")
            st.metric("Estimert størrelse", f"{qty:.5f}")
            st.write(f"Retning: **{sig['Signal']}** · Score: **{sig['Score']}** · Risiko: **{qty*abs(entry-stop)*fx:,.2f} NOK** · Potensiell gevinst til TP3: **{qty*abs(target-entry)*fx:,.2f} NOK** · R/R: **1:3**")
            if st.session_state.require_mtf_agreement and sig.get("MTF Agreement") != "YES":
                st.warning("MTF-filteret krever trendbekreftelse. Dette signalet kan ikke åpnes før høyere tidsramme støtter retningen.")
            st.caption("Beregningen omregner risikobudsjettet til noteringsvaluta. Den er fortsatt et estimat: kontraktmultiplikatorer, margin, spread, kurtasje, finansiering og faktisk slippage kan avvike.")
            if mode == "Manuell godkjenning":
                if st.button("Godkjenn og åpne simulert handel", type="primary"):
                    ok,msg = add_trade(sig,"Manuell",equity,risk_pct,max_exposure,friction_bps)
                    (st.success if ok else st.warning)(msg)
                    if ok: st.rerun()
            else:
                st.info("Automatisk modus åpner inntil tre kvalifiserte Paper Trading-handler ved hver ny markedsskanning. Risikovern og sperre mot doble posisjoner gjelder fortsatt.")
    else:
        st.info("Kjør markedsskanning. Trade Plan viser bare signaler som består kvalitetsfilteret.")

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
                    close_trade(trade["id"],trade["stop"],"Stop-loss"); closed_count += 1
                elif hit_target:
                    close_trade(trade["id"],trade["target"],"Take-profit"); closed_count += 1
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
            st.write(f'Inngang: {trade["entry"]:.5f} {trade["currency"]} · Stop: {trade["stop"]:.5f} · TP1: {trade.get("tp1", float("nan")):.5f} · TP2: {trade.get("tp2", float("nan")):.5f} · TP3: {trade["target"]:.5f}')
            st.write(f'Størrelse: {trade["quantity"]:.5f} · Estimert risiko: {trade["risk_nok"]:.2f} NOK · Modus: {trade["mode"]}')
            if st.button(f'Lukk simulert handel #{trade["id"]}',key=f'close_{trade["id"]}'):
                try:
                    data = load_data(trade["Ticker"],interval)
                    if not data.empty:
                        close_trade(trade["id"],float(data["Close"].iloc[-1]),"Manuell lukking")
                        st.success("Simulert handel lukket."); st.rerun()
                    else: st.error("Kunne ikke hente siste kurs. Handelen er fortsatt åpen.")
                except Exception as exc: st.error(f"Kunne ikke lukke handelen: {exc}")
    st.caption("TP1 og TP2 vises som planlagte referansenivåer; i denne versjonen realiseres ikke delvise uttak. Hele den simulerte posisjonen lukkes ved stop-loss, TP3 eller manuell lukking. Posisjoner kontrolleres bare når du trykker Oppdater – ingen kontinuerlig bakgrunnsovervåking.")

with tabs[4]:
    st.subheader("Handelslogg")
    if not st.session_state.trades:
        st.info("Ingen handler registrert ennå.")
    else:
        log = pd.DataFrame(st.session_state.trades)
        cols = [c for c in ["id","Instrument","side","entry","stop","target","quantity","risk_nok","currency","status","mode","opened_at","closed_at","exit_price","pnl_nok","close_reason"] if c in log.columns]
        st.dataframe(log[cols],use_container_width=True,hide_index=True)
        st.download_button("Last ned komplett handelslogg (CSV)", log.to_csv(index=False).encode("utf-8"),
                           file_name="ai_trading_pro_5_0_handelslogg.csv", mime="text/csv")
    st.caption("Handelsloggen lagres i SQLite på appens lokale disk. På hosting uten vedvarende disk kan databasen forsvinne ved omstart; bruk CSV-eksport som sikkerhetskopi.")

with tabs[5]:
    st.subheader("Resultatanalyse")
    closed = closed_trades()
    if not closed:
        st.info("Resultatanalyse vises når minst én simulert handel er lukket.")
    else:
        wins = [t for t in closed if (t.get("pnl_nok") or 0) > 0]
        losses = [t for t in closed if (t.get("pnl_nok") or 0) < 0]
        net = sum(t.get("pnl_nok") or 0 for t in closed)
        gross_profit = sum(t.get("pnl_nok") or 0 for t in wins)
        gross_loss = abs(sum(t.get("pnl_nok") or 0 for t in losses))
        profit_factor = gross_profit/gross_loss if gross_loss else float("inf")
        a,b,c,d = st.columns(4)
        a.metric("Treffprosent",f"{len(wins)/len(closed)*100:.1f}%")
        b.metric("Netto P/L",f"{net:,.2f} NOK")
        c.metric("Profit factor", "∞" if math.isinf(profit_factor) else f"{profit_factor:.2f}")
        d.metric("Lukkede handler",len(closed))
        curve = pd.Series([0]+[t.get("pnl_nok") or 0 for t in closed]).cumsum()
        drawdown = curve - curve.cummax()
        st.metric("Maks drawdown i lukket handelssekvens",f"{abs(float(drawdown.min())):,.2f} NOK")
        st.caption("Treffprosent og profit factor gjelder bare lukkede Paper Trading-handler i denne Streamlit-økten. Maks drawdown er beregnet fra lukkede handler i rekkefølge, ikke intradag mark-to-market. Historikken forsvinner ved ny økt.")
        by_ccy = pd.DataFrame(closed).groupby("currency").agg(handler=("id","count"), netto_resultat_quote=("pnl_quote","sum")).reset_index()
        st.write("Resultat per noteringsvaluta (ikke summer direkte på tvers av valutaer):")
        st.dataframe(by_ccy,use_container_width=True,hide_index=True)


with tabs[6]:
    st.subheader("Historisk backtesting")
    st.caption("Backtesting er en forenklet historisk simulering, ikke en garanti for fremtidig resultat. Datakvalitet, spread, slippage, skatt og instrumentenes kontraktstørrelser kan avvike.")
    bt_asset = st.selectbox("Instrument for backtest", list(ASSETS.keys()), key="bt_asset")
    bt_interval = st.selectbox("Historisk intervall", ["1d", "1h", "15m"], index=0,
        format_func=lambda x: {"1d":"1 dag", "1h":"1 time", "15m":"15 minutter"}[x], key="bt_interval")
    if st.button("Kjør backtest", type="primary"):
        with st.spinner("Kjører historisk simulering..."):
            bt, err = run_backtest(bt_asset, bt_interval, equity, risk_pct, max_exposure, friction_bps, min_adx)
        st.session_state["backtest_result"] = bt
        st.session_state["backtest_error"] = err
    if st.session_state.get("backtest_error"):
        st.warning(st.session_state["backtest_error"])
    bt = st.session_state.get("backtest_result")
    if bt:
        bt_trades = bt["trades"]
        total = len(bt_trades)
        wins = int((bt_trades["P/L NOK"] > 0).sum()) if total else 0
        net = float(bt_trades["P/L NOK"].sum()) if total else 0.0
        gross_win = float(bt_trades.loc[bt_trades["P/L NOK"] > 0, "P/L NOK"].sum()) if total else 0.0
        gross_loss = abs(float(bt_trades.loc[bt_trades["P/L NOK"] < 0, "P/L NOK"].sum())) if total else 0.0
        pf = gross_win/gross_loss if gross_loss else float("inf")
        a,b,c,dcol = st.columns(4)
        a.metric("Antall handler", total)
        b.metric("Treffprosent", f"{(wins/total*100):.1f}%" if total else "—")
        c.metric("Netto resultat", f"{net:,.2f} NOK")
        dcol.metric("Sluttkapital", f'{bt["final_equity"]:,.2f} NOK')
        st.metric("Profit factor", "∞" if math.isinf(pf) else f"{pf:.2f}")
        if not bt["curve"].empty:
            curve_values = bt["curve"]["Equity NOK"].astype(float)
            peaks = curve_values.cummax()
            dd_nok = curve_values - peaks
            dd_pct = (curve_values / peaks.replace(0, float("nan")) - 1.0) * 100
            q1, q2, q3 = st.columns(3)
            q1.metric("Maks drawdown", f"{abs(float(dd_nok.min())):,.2f} NOK")
            q2.metric("Maks drawdown (%)", f"{abs(float(dd_pct.min())):.2f}%")
            q3.metric("Forventning per handel", f"{(net/total):,.2f} NOK" if total else "—")
            st.line_chart(bt["curve"].set_index("Time")["Equity NOK"])
        if total:
            st.dataframe(bt_trades, use_container_width=True, hide_index=True)
            st.download_button("Last ned backtest-handelshistorikk (CSV)",
                               bt_trades.to_csv(index=False).encode("utf-8"),
                               file_name="ai_trading_pro_5_0_backtest.csv",
                               mime="text/csv")
        else:
            st.info("Ingen handler oppfylte signalfilteret i den tilgjengelige historikken.")
