import math
import sqlite3
import json
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
import yfinance as yf
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="AI Trading Pro 9.0", page_icon="📈", layout="wide")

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


def run_backtest(label, interval, initial_equity, risk_pct, max_exposure_pct, friction_bps, min_adx, stop_atr_mult=1.5, reward_r=3.0, data_override=None, start_time=None):
    """Enkel historisk simulering: signal på barens slutt, inngang på neste bars åpning."""
    name, ticker, ccy = ASSETS[label]
    raw = data_override.copy() if data_override is not None else load_data(ticker, interval)
    if raw.empty or len(raw) < 100:
        return None, "For lite historikk til backtesting (minst 100 datapunkter kreves)."
    d = indicators(raw)
    if len(d) < 60:
        return None, "For få gyldige datapunkter etter indikatorberegning."
    fx = quote_to_nok(ccy)
    if fx is None:
        return None, f"Mangler valutakurs for {ccy} til NOK."
    trades = []
    # Include starting capital so the curve and drawdown calculations have a true baseline.
    equity_now = float(initial_equity)
    equity_curve = [{"Time": d.index[0], "Equity NOK": equity_now}]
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
        # For a held-out test, calculate indicators using earlier warm-up bars but
        # prohibit entries before the chronological test boundary.
        entry_window_open = start_time is None or d.index[i] >= start_time
        if position is None and not exited_this_bar and entry_window_open:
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
                    stop = entry - float(stop_atr_mult)*atr if side == "BUY" else entry + float(stop_atr_mult)*atr
                    target = entry + float(reward_r)*float(stop_atr_mult)*atr if side == "BUY" else entry - float(reward_r)*float(stop_atr_mult)*atr
                    risk_quote = (equity_now * risk_pct / 100) / fx
                    qty_risk = risk_quote / abs(entry-stop)
                    qty_exposure = ((equity_now * max_exposure_pct / 100) / fx) / entry
                    qty = min(qty_risk, qty_exposure)
                    if qty > 0 and math.isfinite(qty):
                        position = {"side": side, "entry": entry, "stop": stop,
                                    "target": target, "quantity": qty, "time": d.index[i]}
        # Mark open positions to market at every bar close. This captures adverse
        # intratrade movement in the equity curve instead of showing realized P/L only.
        marked_equity = equity_now
        if position is not None:
            direction = 1 if position["side"] == "BUY" else -1
            mark_price = float(bar["Close"])
            unrealized_gross = (mark_price - position["entry"]) * position["quantity"] * direction
            estimated_round_trip_costs = (position["entry"] + mark_price) * position["quantity"] * (friction_bps / 10000)
            marked_equity += (unrealized_gross - estimated_round_trip_costs) * fx
        equity_curve.append({"Time": d.index[i], "Equity NOK": marked_equity})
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


def optimize_nvda_strategy(interval, initial_equity, risk_pct, max_exposure_pct, friction_bps, min_adx):
    """Chronological NVDA parameter sweep with warm-up data and a true holdout."""
    raw = load_data(ASSETS["NVDA"][1], interval)
    if raw.empty or len(raw) < 220:
        return None, "NVDA trenger minst 220 rå datapunkter for en meningsfull tidsdelt test. Velg gjerne 1 dag eller 1 time."
    split = int(len(raw) * 0.70)
    train_raw = raw.iloc[:split].copy()
    test_start = raw.index[split]
    test_rows = len(raw) - split
    if test_rows < 100:
        return None, "Testperioden trenger minst 100 datapunkter. Velg et intervall med mer historikk."

    def stats(frame, start_equity, curve_frame=None):
        pnl = frame["P/L NOK"].astype(float).reset_index(drop=True) if not frame.empty else pd.Series(dtype=float)
        gp = float(pnl[pnl > 0].sum()) if not pnl.empty else 0.0
        gl = abs(float(pnl[pnl < 0].sum())) if not pnl.empty else 0.0
        # Prefer bar-by-bar mark-to-market equity for drawdown; fall back to
        # closed-trade equity only if no curve is available.
        if curve_frame is not None and not curve_frame.empty:
            eq = curve_frame["Equity NOK"].astype(float).reset_index(drop=True)
            if len(eq) == 0 or eq.iloc[0] != float(start_equity):
                eq = pd.concat([pd.Series([float(start_equity)]), eq], ignore_index=True)
        else:
            eq = pd.Series([float(start_equity)] + (float(start_equity) + pnl).cumsum().tolist())
        peaks = eq.cummax()
        dd = eq - peaks
        dd_pct = eq.div(peaks.replace(0, float("nan"))).sub(1.0) * 100
        return {"trades": int(len(frame)), "net": float(pnl.sum()) if not pnl.empty else 0.0,
                "pf": gp / gl if gl > 0 else (99.0 if gp > 0 else 0.0),
                "win": float((pnl > 0).mean() * 100) if not pnl.empty else 0.0,
                "max_dd": abs(float(dd.min())) if not dd.empty else 0.0,
                "max_dd_pct": abs(float(dd_pct.min())) if dd_pct.notna().any() else 0.0,
                "avg_trade": float(pnl.mean()) if not pnl.empty else 0.0}

    rows = []
    test_curves = {}
    # Parameter ranking is performed ONLY on the training period.
    for stop_mult in (1.2, 1.5, 1.8):
        for reward_r in (1.5, 2.0, 3.0):
            train, train_err = run_backtest("NVDA", interval, initial_equity, risk_pct,
                max_exposure_pct, friction_bps, min_adx, stop_mult, reward_r, train_raw)
            # Full history is passed for indicator warm-up; entries are blocked before test_start.
            test, test_err = run_backtest("NVDA", interval, initial_equity, risk_pct,
                max_exposure_pct, friction_bps, min_adx, stop_mult, reward_r, raw, start_time=test_start)
            if train_err or test_err or train is None or test is None:
                continue
            a = stats(train["trades"], initial_equity, train["curve"])
            b = stats(test["trades"], initial_equity, test["curve"])
            train_score = (a["net"] / max(float(initial_equity), 1.0) * 100) + min(a["pf"], 3.0) * 4 + min(a["trades"], 30) * 0.15
            rows.append({"Stop ATR": stop_mult, "Mål (R)": reward_r,
                         "Treningshandler": a["trades"], "Trening netto (NOK)": a["net"],
                         "Trening PF": a["pf"], "Trening treff %": a["win"],
                         "Trening maks DD (NOK)": a["max_dd"],
                         "Testhandler": b["trades"], "Test netto (NOK)": b["net"],
                         "Test PF": b["pf"], "Test treff %": b["win"],
                         "Test maks DD (NOK)": b["max_dd"],
                         "Test maks DD %": b["max_dd_pct"],
                         "Test snitt/handel (NOK)": b["avg_trade"],
                         "Rangering (trening)": train_score})
            test_curves[(stop_mult, reward_r)] = test["curve"]

    if not rows:
        return None, "Ingen gyldige parameterkombinasjoner. Kontroller datatilgang og valutakurs."
    result = pd.DataFrame(rows).sort_values("Rangering (trening)", ascending=False).reset_index(drop=True)
    best = result.iloc[0]
    # Do not choose a different row by looking at holdout results: that would leak test data.
    approved = bool(best["Testhandler"] >= 5 and best["Test netto (NOK)"] > 0 and best["Test PF"] >= 1.20)
    selected_curve = test_curves.get((float(best["Stop ATR"]), float(best["Mål (R)"])), pd.DataFrame())
    if selected_curve is not None and not selected_curve.empty:
        selected_curve = selected_curve[selected_curve["Time"] >= test_start].copy()
    return {"table": result, "split_time": str(test_start),
            "train_rows": len(train_raw), "test_rows": test_rows,
            "selected_curve": selected_curve, "approved": approved,
            "approval_reason": ("Bestått foreløpig testfilter: minst 5 handler, positivt nettoresultat og test-PF minst 1,20."
                if approved else "Ikke godkjent: testperioden må ha minst 5 handler, positivt nettoresultat og test-PF minst 1,20.")}, None

def opportunity_score(row):
    """Transparent ranking score; it ranks technical setups, not predicted returns."""
    if row.get("Signal") not in ("BUY", "SELL"):
        return 0
    score = abs(float(row.get("Score", 0))) * 10
    score += 15 if row.get("Quality") == "A" else 7 if row.get("Quality") == "B" else 0
    score += 20 if row.get("MTF Agreement") == "YES" else 0
    score += min(float(row.get("ADX", 0)), 40) * 0.5
    rsi = float(row.get("RSI", 50))
    if row.get("Signal") == "BUY":
        score += max(0, 10 - abs(rsi - 55) * 0.35)
    else:
        score += max(0, 10 - abs(rsi - 45) * 0.35)
    return round(score, 1)

def nvda_strategy(interval, min_adx=20.0):
    """Dedicated stricter NVDA setup using the selected interval plus higher timeframe context."""
    result = scan_one("NVDA", interval, min_adx)
    if not result:
        return {"status": "UNAVAILABLE", "message": "Fant ikke nok NVDA-data for valgt intervall."}
    result["Opportunity Score"] = opportunity_score(result)
    if result["Signal"] == "WAIT":
        return {"status": "WAIT", "result": result,
                "message": "NVDA oppfyller ikke alle trend-, momentum- og styrkekravene akkurat nå."}
    if result.get("MTF Agreement") != "YES":
        return {"status": "WAIT", "result": result,
                "message": "NVDA-signalet mangler bekreftelse fra høyere tidsramme."}
    # NVDA-specific volatility guard: avoid chasing very extended RSI readings.
    rsi = result["RSI"]
    if result["Signal"] == "BUY" and rsi > 68:
        return {"status": "WAIT", "result": result,
                "message": "Kjøpssignalet er for utstrakt (RSI over 68); vent på bedre inngang."}
    if result["Signal"] == "SELL" and rsi < 32:
        return {"status": "WAIT", "result": result,
                "message": "Salgssignalet er for utstrakt (RSI under 32); vent på bedre inngang."}
    return {"status": result["Signal"], "result": result,
            "message": "NVDA-oppsettet består de strengere trend- og MTF-filtrene. Bekreft kurs og risiko før simulering."}

def open_trades():
    return [t for t in st.session_state.trades if t["status"] == "OPEN"]

def closed_trades():
    return [t for t in st.session_state.trades if t["status"] == "CLOSED"]

def daily_realized_pnl_nok():
    """Today's realized P/L without counting older partial exits again on final close."""
    today = datetime.now(timezone.utc).date()
    total = 0.0
    for trade in st.session_state.trades:
        fx = float(trade.get("fx_to_nok", 1.0))
        # Partial exits are timestamped individually and count on their own UTC date,
        # regardless of whether the remaining position is still open or later closed.
        for part in trade.get("partial_exits", []):
            try:
                if datetime.fromisoformat(part["time"]).date() == today:
                    total += float(part.get("pnl_quote", 0.0)) * fx
            except (KeyError, TypeError, ValueError):
                continue
        # pnl_nok includes both partial exits and the final close. Subtract the
        # partial component so only the final-close portion is attributed to closed_at.
        if trade.get("status") == "CLOSED":
            try:
                stamp = trade.get("closed_at")
                if stamp and datetime.fromisoformat(stamp).date() == today:
                    partial_nok = float(trade.get("realized_partial_nok", 0.0))
                    total += float(trade.get("pnl_nok") or 0.0) - partial_nok
            except (TypeError, ValueError):
                pass
    return total

def current_open_risk_nok():
    total = 0.0
    for trade in open_trades():
        remaining = float(trade.get("remaining_qty", trade.get("quantity", 0)))
        entry = float(trade.get("entry", 0))
        stop_distance = abs(entry - float(trade.get("stop", 0)))
        # Include estimated round-trip friction in the risk budget.
        bps = float(trade.get("friction_bps", 0.0)) / 10000
        per_unit_cost = (entry + float(trade.get("stop", entry))) * bps
        total += remaining * (stop_distance + per_unit_cost) * float(trade.get("fx_to_nok", 1))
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
    # Reserve for stop distance plus estimated entry/exit friction, not price risk alone.
    round_trip_cost_per_unit = (entry + stop) * (friction_bps / 10000)
    risk_per_unit_quote = abs(entry-stop) + round_trip_cost_per_unit
    qty_by_risk = risk_budget_quote / risk_per_unit_quote
    qty_by_exposure = ((equity * max_exposure_pct / 100) / fx) / entry
    qty = min(qty_by_risk, qty_by_exposure)
    estimated_risk_nok = qty * risk_per_unit_quote * fx
    max_total_open_risk = equity * float(st.session_state.get("max_total_open_risk_pct", 2.0)) / 100
    current_open_risk = current_open_risk_nok()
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
        "remaining_qty": qty, "tp1_done": False, "tp2_done": False,
        "realized_partial_quote": 0.0, "realized_partial_nok": 0.0,
        "currency": sig["Currency"], "status": "OPEN", "mode": mode,
        "friction_bps": friction_bps, "opened_at": datetime.now(timezone.utc).isoformat(),
        "closed_at": None, "exit_price": None, "pnl_quote": None, "pnl_nok": None,
        "note": sig["Reasons"]}
    st.session_state.trades.append(trade)
    st.session_state.next_trade_id += 1
    persist_trades()
    return True, "Simulert handel åpnet."

def realize_partial(trade, quantity_to_close, price, reason):
    remaining = float(trade.get("remaining_qty", trade.get("quantity", 0)))
    quantity_to_close = min(float(quantity_to_close), remaining)
    if quantity_to_close <= 0:
        return 0.0
    direction = 1 if trade["side"] == "BUY" else -1
    gross = (float(price) - float(trade["entry"])) * quantity_to_close * direction
    costs = (float(trade["entry"]) + float(price)) * quantity_to_close * (float(trade["friction_bps"]) / 10000)
    net = gross - costs
    trade["realized_partial_quote"] = float(trade.get("realized_partial_quote", 0.0)) + net
    trade["realized_partial_nok"] = float(trade.get("realized_partial_nok", 0.0)) + net * float(trade["fx_to_nok"])
    trade["remaining_qty"] = max(0.0, remaining - quantity_to_close)
    trade.setdefault("partial_exits", []).append({"quantity": quantity_to_close, "price": float(price),
                                                    "pnl_quote": net, "reason": reason,
                                                    "time": datetime.now(timezone.utc).isoformat()})
    persist_trades()
    return net

def close_trade(trade_id, price, reason="Manuell lukking"):
    for t in st.session_state.trades:
        if t["id"] == trade_id and t["status"] == "OPEN":
            remaining = float(t.get("remaining_qty", t.get("quantity", 0)))
            direction = 1 if t["side"] == "BUY" else -1
            gross = (float(price)-t["entry"]) * remaining * direction
            costs = (t["entry"]+float(price)) * remaining * (t["friction_bps"]/10000)
            final_net = gross-costs
            total_net = float(t.get("realized_partial_quote", 0.0)) + final_net
            t["gross_pnl_quote"] = float(t.get("realized_partial_quote", 0.0)) + gross
            t["costs_quote"] = costs
            t["pnl_quote"] = total_net
            t["pnl_nok"] = total_net * t["fx_to_nok"]
            t["exit_price"] = float(price)
            t["close_reason"] = reason
            t["closed_at"] = datetime.now(timezone.utc).isoformat()
            t["remaining_qty"] = 0.0
            t["status"] = "CLOSED"
            persist_trades()
            return True
    return False


def monitor_open_positions():
    """Kontroller siste tilgjengelige OHLC-bar. Stop prioriteres hvis stop og mål treffes i samme bar."""
    checked = closed_count = 0
    events = []
    for trade in list(open_trades()):
        try:
            data = load_data(trade["Ticker"], interval)
            if data.empty:
                continue
            bar = data.iloc[-1]
            low, high, close = float(bar["Low"]), float(bar["High"]), float(bar["Close"])
            checked += 1
            is_buy = trade["side"] == "BUY"
            stop_hit = low <= float(trade["stop"]) if is_buy else high >= float(trade["stop"])
            if stop_hit:
                # Bruk stop-pris som konservativ simulert utførelse; gap kan gi dårligere reell pris.
                close_trade(trade["id"], float(trade["stop"]), "Automatisk stop-loss")
                closed_count += 1
                events.append(f'#{trade["id"]} {trade["Instrument"]}: stop-loss')
                continue

            original_qty = float(trade.get("quantity", 0))
            if not trade.get("tp1_done", False):
                hit_tp1 = high >= float(trade["tp1"]) if is_buy else low <= float(trade["tp1"])
                if hit_tp1:
                    realize_partial(trade, original_qty / 3, float(trade["tp1"]), "TP1 – 1R")
                    trade["tp1_done"] = True
                    trade["stop"] = float(trade["entry"])
                    events.append(f'#{trade["id"]} {trade["Instrument"]}: TP1, stop flyttet til inngang')
            if not trade.get("tp2_done", False) and float(trade.get("remaining_qty", 0)) > 0:
                hit_tp2 = high >= float(trade["tp2"]) if is_buy else low <= float(trade["tp2"])
                if hit_tp2:
                    realize_partial(trade, original_qty / 3, float(trade["tp2"]), "TP2 – 2R")
                    trade["tp2_done"] = True
                    events.append(f'#{trade["id"]} {trade["Instrument"]}: TP2')
            if float(trade.get("remaining_qty", 0)) > 0:
                hit_tp3 = high >= float(trade["target"]) if is_buy else low <= float(trade["target"])
                if hit_tp3:
                    close_trade(trade["id"], float(trade["target"]), "TP3 – 3R")
                    closed_count += 1
                    events.append(f'#{trade["id"]} {trade["Instrument"]}: TP3, handel lukket')
                else:
                    persist_trades()
        except Exception as exc:
            events.append(f'#{trade.get("id", "?")}: overvåking feilet ({exc})')
    return checked, closed_count, events


def perform_market_scan(chosen, scan_interval, adx_floor, trading_mode,
                        account_equity, risk_fraction, exposure_cap, costs_bps):
    rows = []
    with st.spinner("Henter markedsdata og vurderer trend, momentum og kvalitet..."):
        for label in chosen:
            try:
                result = scan_one(label, scan_interval, adx_floor)
                if result:
                    result["Opportunity Score"] = opportunity_score(result)
                    rows.append(result)
            except Exception as exc:
                st.caption(f"{label}: data utilgjengelig ({exc})")
    qualified_rows = [
        r for r in rows if r["Signal"] in ("BUY", "SELL")
        and (not st.session_state.require_mtf_agreement or r.get("MTF Agreement") == "YES")
    ]
    for candidate in qualified_rows:
        candidate["Opportunity Score"] = opportunity_score(candidate)

    # Varsle bare når instrumentets retning endres eller et nytt kvalifisert signal oppstår.
    current_signature = sorted((r["Instrument"], r["Signal"]) for r in qualified_rows)
    previous_signature = st.session_state.get("alert_signature", [])
    new_signals = [item for item in current_signature if item not in previous_signature]
    if new_signals and previous_signature:
        for instrument, direction in new_signals:
            st.toast(f"Nytt {direction}-signal: {instrument}", icon="📈" if direction == "BUY" else "📉")
    st.session_state.alert_signature = current_signature
    st.session_state.scan_results = rows
    st.session_state.qualified = qualified_rows
    st.session_state.last_scan_time = datetime.now(timezone.utc).isoformat()

    if trading_mode == "Automatisk Paper Trading":
        opened_count = 0
        candidates = sorted(
            qualified_rows,
            key=lambda r: (r.get("Quality") == "A", r.get("Opportunity Score", 0)),
            reverse=True
        )[:3]
        for candidate in candidates:
            ok, _ = add_trade(candidate, "Automatisk", account_equity, risk_fraction,
                              exposure_cap, costs_bps)
            opened_count += int(ok)
        st.session_state.last_auto_opened = opened_count
    return len(rows), len(qualified_rows)


st.title("📈 AI Trading Pro 9.0")
st.caption("Automatisk overvåking · Smart rangering · NVDA-strategimotor · Varsler · Delvis gevinstsikring · Samlet risikokontroll · Backtesting")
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
    st.divider()
    st.subheader("Automatisk overvåking")
    auto_refresh = st.checkbox("Oppdater appen automatisk", value=False,
                               help="Oppdaterer visningen med valgt intervall. Markedsdata kan fortsatt være forsinket.")
    refresh_seconds = st.select_slider("Oppdateringsintervall", options=[60, 120, 180, 300],
                                       value=60, format_func=lambda x: f"{x} sekunder")
    auto_monitor = st.checkbox("Overvåk åpne Paper Trading-handler automatisk", value=False,
                               help="Kontrollerer siste tilgjengelige OHLC-bar for stop-loss og gevinstmål.")
    st.caption("Automatisk overvåking krever at appen er åpen. Dette er ikke push-varsling eller meglerutførelse.")
    min_adx = st.number_input("Minimum ADX for signal", min_value=10.0, max_value=40.0, value=18.0, step=1.0)
    st.metric("Risikobudsjett per handel", f"{equity*risk_pct/100:,.2f} NOK")
    st.caption("Versjon 9.0 inkluderer estimert rundtur-friksjon i posisjonsstørrelsen og samlet åpen risiko.")
    open_risk_now = current_open_risk_nok()
    st.metric("Samlet åpen risiko", f"{open_risk_now:,.2f} NOK")
    st.caption("Risiko konverteres fra NOK til instrumentets noteringsvaluta. Valutakurs og friksjon er estimater; kontraktmultiplikatorer og faktiske meglerkostnader kan avvike.")

if auto_refresh:
    st_autorefresh(interval=int(refresh_seconds * 1000), key="ai_trading_pro_9_refresh")

if auto_refresh and auto_monitor and open_trades():
    with st.spinner("Kontrollerer åpne Paper Trading-handler..."):
        monitor_open_positions()

tabs = st.tabs(["Oversikt", "AI Scanner", "Trade Plan", "Paper Trading", "Handelslogg", "Resultatanalyse", "Backtesting", "NVDA Lab", "NVDA Optimizer"])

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
        top = sorted(st.session_state.qualified, key=lambda r: r.get("Opportunity Score", opportunity_score(r)), reverse=True)[:3]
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
    auto_scan = st.checkbox("Skann automatisk ved hver oppdatering", value=False,
                            help="Krever at «Oppdater appen automatisk» er aktivert i risikoinnstillingene.")
    scan_clicked = st.button("Kjør markedsskanning", type="primary")
    should_auto_scan = False
    if auto_scan and auto_refresh:
        last_scan = st.session_state.get("last_scan_time")
        try:
            last_scan_dt = datetime.fromisoformat(last_scan) if last_scan else None
            should_auto_scan = (last_scan_dt is None or
                                (datetime.now(timezone.utc) - last_scan_dt).total_seconds() >= refresh_seconds)
        except (TypeError, ValueError):
            should_auto_scan = True
    if auto_scan and not auto_refresh:
        st.info("Slå på automatisk oppdatering i sidepanelet for å aktivere periodisk skanning.")
    if scan_clicked or should_auto_scan:
        count, qualified_count = perform_market_scan(
            chosen, interval, min_adx, mode, equity, risk_pct, max_exposure, friction_bps
        )
        st.success(f"Skanningen er ferdig: {count} instrumenter analysert, {qualified_count} kvalifiserte signaler.")
    rows = st.session_state.scan_results
    if rows:
        ordered = sorted(rows, key=lambda r: r.get("Opportunity Score", opportunity_score(r)), reverse=True)
        st.dataframe(pd.DataFrame(ordered)[["Instrument","Signal","Score","Quality","Opportunity Score","MTF Bias","MTF Agreement","Price","Currency","RSI","ADX","ATR"]], use_container_width=True, hide_index=True)
        if st.session_state.require_mtf_agreement:
            st.caption("MTF-filter er aktivt: bare BUY/SELL-signaler med YES i MTF Agreement vises som kvalifiserte og kan åpnes.")
        st.subheader("Kvalifiserte signaler")
        if st.session_state.qualified:
            best = sorted(st.session_state.qualified, key=lambda r: r.get("Opportunity Score", opportunity_score(r)), reverse=True)[:3]
            st.dataframe(pd.DataFrame(best)[["Instrument","Signal","Score","Quality","Opportunity Score","MTF Bias","MTF Agreement","Price","Currency","RSI","ADX","Reasons"]], use_container_width=True, hide_index=True)
            st.caption(f"Topp 3 rangeres etter Opportunity Score (teknisk rangering, ikke predikert avkastning). Signal krever samstemt trend, MACD, kursstruktur, RSI og ADX ≥ {min_adx:.0f}. Når MTF-filteret er aktivert, må 4H/1W-trenden også støtte signalretningen.")
            if mode == "Automatisk Paper Trading":
                st.info(f"Automatisk Paper Trading: {st.session_state.get('last_auto_opened', 0)} simulert(e) handel(er) åpnet ved siste skanning. Risikovern og sperre mot doble posisjoner gjelder fortsatt.")
        else:
            st.info("Ingen signaler passerte kvalitetsfilteret og eventuelt MTF-filter. Det er normalt at skanneren står uten handler.")
    if st.session_state.get("last_scan_time"):
        st.caption(f"Siste skanning: {st.session_state.last_scan_time} (UTC). Varsler vises i appen når et nytt kvalifisert signal oppstår.")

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
            estimated_round_trip_cost_per_unit = (entry + stop) * (friction_bps/10000)
            risk_per_unit = abs(entry-stop) + estimated_round_trip_cost_per_unit
            qty = min((risk_nok/fx)/risk_per_unit, ((equity*max_exposure/100)/fx)/entry)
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
                is_buy = trade["side"] == "BUY"
                hit_stop = (is_buy and price <= trade["stop"]) or ((not is_buy) and price >= trade["stop"])
                hit_tp1 = (is_buy and price >= trade.get("tp1", float("inf"))) or ((not is_buy) and price <= trade.get("tp1", -float("inf")))
                hit_tp2 = (is_buy and price >= trade.get("tp2", float("inf"))) or ((not is_buy) and price <= trade.get("tp2", -float("inf")))
                hit_tp3 = (is_buy and price >= trade["target"]) or ((not is_buy) and price <= trade["target"])
                if hit_stop:
                    close_trade(trade["id"], trade["stop"], "Stop-loss / break-even"); closed_count += 1
                else:
                    original_qty = float(trade.get("quantity", 0))
                    if hit_tp1 and not trade.get("tp1_done", False):
                        realize_partial(trade, original_qty / 3, trade["tp1"], "TP1 – 1R")
                        trade["tp1_done"] = True
                        trade["stop"] = trade["entry"]
                    if hit_tp2 and not trade.get("tp2_done", False) and trade.get("remaining_qty", 0) > 0:
                        realize_partial(trade, original_qty / 3, trade["tp2"], "TP2 – 2R")
                        trade["tp2_done"] = True
                    if hit_tp3 and trade.get("remaining_qty", 0) > 0:
                        close_trade(trade["id"], trade["target"], "TP3 – 3R"); closed_count += 1
                    else:
                        persist_trades()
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
            st.write(f'Opprinnelig størrelse: {trade["quantity"]:.5f} · Gjenstår: {trade.get("remaining_qty", trade["quantity"]):.5f} · Estimert risiko: {trade["risk_nok"]:.2f} NOK · Modus: {trade["mode"]}')
            st.write(f'TP-status: TP1 {"✓" if trade.get("tp1_done") else "venter"} · TP2 {"✓" if trade.get("tp2_done") else "venter"} · Realisert delgevinst/tap: {trade.get("realized_partial_nok", 0.0):,.2f} NOK')
            if st.button(f'Lukk simulert handel #{trade["id"]}',key=f'close_{trade["id"]}'):
                try:
                    data = load_data(trade["Ticker"],interval)
                    if not data.empty:
                        close_trade(trade["id"],float(data["Close"].iloc[-1]),"Manuell lukking")
                        st.success("Simulert handel lukket."); st.rerun()
                    else: st.error("Kunne ikke hente siste kurs. Handelen er fortsatt åpen.")
                except Exception as exc: st.error(f"Kunne ikke lukke handelen: {exc}")
    st.caption("Ved TP1 realiseres 1/3 og stop flyttes til inngang. Ved TP2 realiseres ytterligere 1/3. Resterende 1/3 lukkes ved TP3. Kontrollen kan kjøres manuelt eller automatisk hvis automatisk oppdatering og overvåking er aktivert. Appen må være åpen. Ved kursgap kan faktisk utførelse avvike.")

with tabs[4]:
    st.subheader("Handelslogg")
    if not st.session_state.trades:
        st.info("Ingen handler registrert ennå.")
    else:
        log = pd.DataFrame(st.session_state.trades)
        cols = [c for c in ["id","Instrument","side","entry","stop","target","quantity","risk_nok","currency","status","mode","opened_at","closed_at","exit_price","pnl_nok","close_reason"] if c in log.columns]
        st.dataframe(log[cols],use_container_width=True,hide_index=True)
        st.download_button("Last ned komplett handelslogg (CSV)", log.to_csv(index=False).encode("utf-8"),
                           file_name="ai_trading_pro_9_0_handelslogg.csv", mime="text/csv")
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
                               file_name="ai_trading_pro_9_0_backtest.csv",
                               mime="text/csv")
        else:
            st.info("Ingen handler oppfylte signalfilteret i den tilgjengelige historikken.")


with tabs[7]:
    st.subheader("NVDA Lab – dedikert strategi")
    st.caption("Egen, strengere NVDA-vurdering. Dette er et regelbasert oppsett, ikke en prediksjonsmodell.")
    nvda_interval = st.selectbox("NVDA-analyseintervall", ["15m", "1h", "1d"], index=1,
        format_func=lambda x: {"15m":"15 minutter", "1h":"1 time", "1d":"1 dag"}[x], key="nvda_interval")
    if st.button("Analyser NVDA", type="primary"):
        with st.spinner("Analyserer NVDA-trend, momentum, volatilitet og høyere tidsramme..."):
            st.session_state.nvda_result = nvda_strategy(nvda_interval, max(20.0, float(min_adx)))
    nvda = st.session_state.get("nvda_result")
    if nvda:
        status = nvda.get("status")
        if status == "BUY":
            st.success(nvda["message"])
        elif status == "SELL":
            st.warning(nvda["message"])
        else:
            st.info(nvda.get("message", "Ingen NVDA-vurdering tilgjengelig."))
        result = nvda.get("result")
        if result:
            a,b,c,d = st.columns(4)
            a.metric("Signal", result["Signal"])
            b.metric("Kurs", f'{result["Price"]:.2f} USD')
            c.metric("RSI", f'{result["RSI"]:.1f}')
            d.metric("ADX", f'{result["ADX"]:.1f}')
            buy = result["Signal"] == "BUY"
            entry, risk_distance = result["Price"], 1.5 * result["ATR"]
            stop = entry-risk_distance if buy else entry+risk_distance
            tp1 = entry+risk_distance if buy else entry-risk_distance
            tp2 = entry+2*risk_distance if buy else entry-2*risk_distance
            tp3 = entry+3*risk_distance if buy else entry-3*risk_distance
            x,y,z,w = st.columns(4)
            x.metric("Stop", f"{stop:.2f}")
            y.metric("TP1", f"{tp1:.2f}")
            z.metric("TP2", f"{tp2:.2f}")
            w.metric("TP3", f"{tp3:.2f}")
            st.write(f'MTF: **{result["MTF Bias"]}** · Bekreftelse: **{result["MTF Agreement"]}** · Teknisk rangering: **{result["Opportunity Score"]:.1f}**')
            st.caption("NVDA-strategien bruker samme signalmotor som markedsskanneren, men krever minimum ADX 20, MTF-bekreftelse og unngår svært utstrakt RSI. Den har ikke dokumentert lønnsomhet før separat historisk testing.")
    else:
        st.info("Trykk Analyser NVDA for å hente siste tilgjengelige data.")


with tabs[8]:
    st.subheader("NVDA Strategy Optimizer – historisk parameter-test")
    st.caption("Tester ulike ATR-stop og gevinstmål på NVDA. Historikken deles kronologisk: første 70 % brukes til rangering, siste 30 % holdes utenfor rangeringen og vises som separat testperiode.")
    opt_interval = st.selectbox("Historisk intervall for NVDA-optimalisering", ["1d", "1h"], index=0,
        format_func=lambda x: {"1d":"1 dag", "1h":"1 time"}[x], key="nvda_opt_interval")
    if st.button("Kjør NVDA-optimalisering", type="primary", key="run_nvda_optimizer"):
        with st.spinner("Tester NVDA-parametere på historiske data. Dette kan ta litt tid..."):
            opt, opt_err = optimize_nvda_strategy(opt_interval, equity, risk_pct, max_exposure,
                                                   friction_bps, max(18.0, float(min_adx)))
        st.session_state.nvda_optimizer_result = opt
        st.session_state.nvda_optimizer_error = opt_err
    if st.session_state.get("nvda_optimizer_error"):
        st.warning(st.session_state.nvda_optimizer_error)
    opt = st.session_state.get("nvda_optimizer_result")
    if opt:
        st.info(f"Treningsperiode: {opt['train_rows']} datapunkter · Separat testperiode: {opt['test_rows']} datapunkter · Testen starter {opt['split_time']}")
        table = opt["table"]
        best = table.iloc[0]
        test_trades = int(best["Testhandler"])
        a, b, c, dcol = st.columns(4)
        a.metric("Beste treningsoppsett", f"Stop {best['Stop ATR']:.1f} ATR / mål {best['Mål (R)']:.1f}R")
        b.metric("Testresultat", f"{best['Test netto (NOK)']:,.0f} NOK")
        c.metric("Test Profit Factor", f"{best['Test PF']:.2f}")
        dcol.metric("Testhandler", test_trades)
        e, f, g = st.columns(3)
        e.metric("Treffprosent i test", f"{best['Test treff %']:.1f}%")
        f.metric("Maks drawdown i test", f"{best['Test maks DD (NOK)']:,.0f} NOK")
        g.metric("Maks drawdown i test", f"{best['Test maks DD %']:.2f}%")
        if opt.get("approved"):
            st.success("Foreløpig testfilter bestått. " + opt["approval_reason"])
        else:
            st.warning("Strategien er ikke godkjent for videre bruk. " + opt["approval_reason"])
        st.subheader("Testperiodens egenkapitalkurve")
        curve = opt.get("selected_curve")
        if curve is not None and not curve.empty:
            st.line_chart(curve.set_index("Time")["Equity NOK"])
        else:
            st.info("Ingen kurve tilgjengelig for valgt oppsett.")
        st.subheader("Sammenligning av alle parameterkombinasjoner")
        st.dataframe(table.drop(columns=["Rangering (trening)"]), use_container_width=True, hide_index=True)
        st.caption("Viktig: Beste oppsett rangeres utelukkende etter treningsperioden. Testperioden brukes bare som en uavhengig kontroll; appen bytter ikke til en annen parameterkombinasjon basert på testresultatet. Indikatorene i testperioden får historiske oppvarmingsdata, men ingen handler åpnes før testgrensen. Resultatene er historiske simuleringer, ikke garanti for fremtidig avkastning. Kostnader, spread, slippage, valuta og Yahoo Finance-data kan avvike fra faktisk handel.")
        st.download_button("Last ned NVDA-optimalisering (CSV)", table.to_csv(index=False).encode("utf-8"),
                           file_name="ai_trading_pro_9_0_nvda_optimizer.csv", mime="text/csv")
    else:
        st.info("Velg intervall og kjør optimaliseringen for å sammenligne NVDA-oppsett på historiske data.")
