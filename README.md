# AI Trading Pro 3.0

Streamlit-based multi-market scanner and paper-trading prototype.

## Features
- Manual approval and automatic Paper Trading modes.
- Quality-first signals: full EMA/MACD/VWAP agreement and RSI 35–65.
- 0.5% risk budget per trade, with a 20% default notional exposure cap.
- ATR-based stop-loss and three take-profit levels.
- Paper positions close at stop-loss or TP2 when a new scan supplies prices, or can be closed manually.
- Estimated transaction friction buffer.

## Deploy
1. Upload `app.py`, `requirements.txt`, and `README.md` to the root of the GitHub repository.
2. In Streamlit Community Cloud, set the main file to `app.py`.
3. Reboot the app after deployment.

## Important limitations
- Paper trading only. No broker connection or live order execution.
- Data is supplied by Yahoo Finance through yfinance and may be delayed, incomplete, unavailable, or subject to provider restrictions.
- FX conversion defaults are estimates. Update them before simulation.
- Open positions and logs live in Streamlit session state and may be lost when the session restarts.
- Auto mode only evaluates and opens trades when the user runs a market scan; it is not a continuously running background bot.
- The friction model is a simplified estimate, not a broker-specific fee/spread model.
- The strategy is rule-based, not a trained AI model. Backtesting and forward testing are required before relying on it.
