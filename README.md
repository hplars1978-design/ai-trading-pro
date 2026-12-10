# AI Trading Pro 2.0

Streamlit MVP for multi-market technical scanning and ATR-based trade plans.

## Changes in 2.0
- User-selected 0.5% risk budget (500 NOK on a 100,000 NOK simulated account).
- Scans selected markets and ranks strongest BUY/SELL signals ahead of WAIT signals.
- Stronger signal threshold: at least 3 technical points.
- Reversal-aware RSI filter: blocks fresh BUY signals in oversold conditions and fresh SELL signals in overbought conditions; near-extreme readings require extra confirmation.
- ATR-based illustrative stop-loss and three take-profit levels.
- Indicative position-size calculation using a user-adjustable quote-currency-to-NOK conversion.
- 5m, 15m, 30m, 1h and daily analysis intervals.

## Run
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
Upload `app.py`, `requirements.txt`, and `README.md` to the root of the GitHub repository. In Streamlit, deploy the repository's `main` branch with `app.py` as the main file.

## Important limitations
- Market history is fetched from Yahoo Finance via yfinance. It is not guaranteed real-time, complete, or suitable for execution.
- Nasdaq 100 is represented by QQQ, an ETF proxy.
- This is a transparent rule-based technical scoring model, not a trained AI/ML prediction model.
- ATR levels are illustrative planning levels, not forecasts or guaranteed execution prices.
- Position sizing is only an estimate. It relies on manually editable currency conversion and does not model spreads, commissions, slippage, leverage, contract multipliers, margin, financing, or instrument-specific broker rules.
- No orders are sent to eToro. No real-money trading or broker API is implemented.
- Paper-trade order execution and persistent trade journaling are intentionally not enabled in this version.

Test thoroughly with historical data and demo/paper trading before considering any live trading.
