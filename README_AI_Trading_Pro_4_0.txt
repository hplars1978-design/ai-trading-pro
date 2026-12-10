AI Trading Pro 4.0 – deployment notes

Files:
- app.py: Streamlit Cloud entry point; launches AI_Trading_Pro_4_0.py
- AI_Trading_Pro_4_0.py: application
- requirements.txt: Python dependencies

GitHub / Streamlit Cloud update:
1. Keep the repository name: ai-trading-pro.
2. Upload AI_Trading_Pro_4_0.py and requirements.txt to the repository root.
3. Replace the existing app.py with the app.py included here.
4. In Streamlit Cloud, confirm the main file is app.py, then reboot/redeploy the app.
5. Open the app and run the scanner and a backtest before enabling Automatic Paper Trading.

Version 4.0 changes:
- Adds 4-hour trend context for intraday scans and 1-week trend context for daily scans.
- Displays higher-timeframe bias and whether it agrees with the base-timeframe signal.
- Fixes RSI edge cases where a no-loss price series could result in missing RSI.
- Makes backtest stop/target handling more conservative around price gaps.
- Prevents a new position from being opened on the same candle that closed the previous position.
- Adds maximum drawdown in NOK and percent, plus expectancy per trade to backtest results.

Important:
- This remains simulation-only. No broker orders are sent.
- MTF bias is additional context, not a separate trade signal.
- The existing app stores trades in Streamlit session state; data can be lost when the session restarts.
- Yahoo Finance data can be delayed, incomplete, or unavailable. Backtests are simplified and do not guarantee future performance.
- Python syntax was checked in this environment. Streamlit and yfinance were not installed here, so a full live app run was not performed.
