# AI Trading Pro — MVP

A local Streamlit prototype for multi-market technical scanning and simulated trading.

## Included
- Initial paper balance: 100,000 NOK
- Instruments: NVDA, TSLA, Nasdaq 100 proxy (QQQ), gold, silver, BTC, ETH, EUR/USD, GBP/USD, USD/JPY
- Indicators: EMA20/EMA50, RSI(14), MACD, optional VWAP
- Rule-based BUY / SELL / WAIT signal scoring
- Position sizing from a configurable risk percentage
- Local paper positions, close trades, and trade journal
- No live order execution and no eToro credentials required

## Run on a computer

1. Install Python 3.10 or newer.
2. Unzip this folder.
3. In a terminal, enter this folder and run:

   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   streamlit run app.py
   ```

4. The app opens in your browser, normally at http://localhost:8501.

## Data and limitations
- Historical prices are fetched from Yahoo Finance using `yfinance`; availability, intervals, symbols, and delays are controlled by that provider.
- QQQ is used as a Nasdaq-100 ETF proxy, not the index itself.
- This MVP's "AI" label refers to a transparent rule-based signal engine, not a trained machine-learning model.
- Paper trades are stored only in the current Streamlit session; they are not durable across server restarts or different sessions.
- The position sizing calculation is a simplified estimate. It does not model currency conversion, leverage, spread, commissions, slippage, overnight fees, contract multipliers, or instrument-specific trading rules.
- The daily loss limit is displayed as a risk setting but is not yet enforced against a persistent daily P/L ledger.

## eToro integration — next development phase
Official eToro API documentation:
- https://builders.etoro.com/
- https://api-portal.etoro.com/

Do not paste API keys into ChatGPT or commit them to source control. The next integration phase should:
1. Confirm API eligibility and scopes in the eToro API portal.
2. Add credentials as server-side environment variables (`ETORO_API_KEY`, `ETORO_USER_KEY`).
3. Implement read-only account and market-data calls first.
4. Validate the official demo trading environment and order schemas.
5. Add explicit demo-order confirmation, idempotency, audit logs, and hard risk limits.
6. Keep live trading disabled until separately reviewed and explicitly enabled.

No eToro endpoint is called by this MVP.
