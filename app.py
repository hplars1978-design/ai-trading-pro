import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime

st.set_page_config(page_title='AI Trading Pro 2.0', page_icon='📈', layout='wide')
START_CAPITAL = 100_000.0
RISK_PCT = 0.005
ASSETS = {
    'NVDA': ('NVDA', 'USD'), 'Tesla': ('TSLA', 'USD'),
    'Nasdaq 100 (QQQ proxy)': ('QQQ', 'USD'),
    'Gull': ('GC=F', 'USD'), 'Sølv': ('SI=F', 'USD'),
    'Bitcoin': ('BTC-USD', 'USD'), 'Ethereum': ('ETH-USD', 'USD'),
    'EUR/USD': ('EURUSD=X', 'USD'), 'GBP/USD': ('GBPUSD=X', 'USD'),
    'USD/JPY': ('JPY=X', 'JPY')
}
FX_TO_NOK_DEFAULT = {'USD': 10.5, 'JPY': 0.071, 'NOK': 1.0}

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
        needed = ['Close']
        if not all(c in raw.columns for c in needed):
            return None
        for col in ['Open', 'High', 'Low', 'Volume']:
            if col not in raw.columns:
                raw[col] = np.nan
        return raw.dropna(subset=['Close']).copy()
    except Exception:
        return None

def add_indicators(df):
    d = df.copy()
    c = d['Close'].astype(float)
    d['EMA20'] = c.ewm(span=20, adjust=False).mean()
    d['EMA50'] = c.ewm(span=50, adjust=False).mean()
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    d['RSI'] = 100 - 100/(1+rs)
    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    d['MACD'] = e12-e26
    d['MACDSignal'] = d['MACD'].ewm(span=9, adjust=False).mean()
    prev = c.shift(1)
    tr = pd.concat([(d['High']-d['Low']).abs(), (d['High']-prev).abs(), (d['Low']-prev).abs()], axis=1).max(axis=1)
    d['ATR'] = tr.ewm(alpha=1/14, adjust=False).mean()
    vol = d['Volume'].replace(0, np.nan)
    typical = (d['High'] + d['Low'] + c)/3
    d['VWAP20'] = (typical*vol).rolling(20).sum()/vol.rolling(20).sum()
    return d.dropna(subset=['EMA50','RSI','MACDSignal','ATR'])

def analyze(df):
    last = df.iloc[-1]
    score = 0
    reasons = []
    if last.EMA20 > last.EMA50:
        score += 1; reasons.append('EMA20 over EMA50: positiv trend')
    else:
        score -= 1; reasons.append('EMA20 under EMA50: negativ trend')
    if last.MACD > last.MACDSignal:
        score += 1; reasons.append('MACD over signallinjen: positivt momentum')
    else:
        score -= 1; reasons.append('MACD under signallinjen: negativt momentum')
    if pd.notna(last.VWAP20):
        if last.Close > last.VWAP20:
            score += 1; reasons.append('Kurs over rullerende VWAP')
        else:
            score -= 1; reasons.append('Kurs under rullerende VWAP')
    rsi = float(last.RSI)
    if rsi < 30:
        reasons.append('RSI oversolgt: mulig rekylfare')
    elif rsi > 70:
        reasons.append('RSI overkjøpt: mulig rekylfare')
    else:
        reasons.append('RSI i nøytralt område')
    # Reversal-aware filter: do not issue fresh directional signal into an extreme RSI.
    if score >= 2 and rsi < 30:
        signal, status = 'WAIT', 'Oversolgt – avvent bekreftelse før kjøp'
    elif score <= -2 and rsi > 70:
        signal, status = 'WAIT', 'Overkjøpt – avvent bekreftelse før salg'
    elif score >= 2 and rsi < 35:
        signal, status = 'WAIT', 'Nær oversolgt – krev ekstra bekreftelse'
    elif score <= -2 and rsi > 65:
        signal, status = 'WAIT', 'Nær overkjøpt – krev ekstra bekreftelse'
    elif score >= 3:
        signal, status = 'BUY', 'Sterkt positivt teknisk samsvar'
    elif score <= -3:
        signal, status = 'SELL', 'Sterkt negativt teknisk samsvar'
    else:
        signal, status = 'WAIT', 'Ikke nok samsvar mellom indikatorene'
    return {'signal':signal,'score':score,'status':status,'reasons':reasons,
            'price':float(last.Close),'rsi':rsi,'atr':float(last.ATR),
            'ema20':float(last.EMA20),'ema50':float(last.EMA50),
            'timestamp':str(df.index[-1])}

def make_plan(a, side):
    p, atr = a['price'], a['atr']
    if side == 'BUY':
        stop = p - 1.5*atr
        t1, t2, t3 = p+1.5*atr, p+2.0*atr, p+3.0*atr
    else:
        stop = p + 1.5*atr
        t1, t2, t3 = p-1.5*atr, p-2.0*atr, p-3.0*atr
    return stop, t1, t2, t3

st.title('📈 AI Trading Pro 2.0')
st.caption('Multi-market scanner · reversal-aware signals · ATR trade plans · Paper Trading only')
st.warning('SIMULERING: Ingen ordre sendes til eToro. Markedsdata fra Yahoo Finance kan være forsinket, ufullstendig eller utilgjengelig. Ikke bruk signalene alene som grunnlag for investeringer.')

with st.sidebar:
    st.header('Risikoinnstillinger')
    st.metric('Simulert startkapital', '100 000 NOK')
    st.metric('Risiko per handel', '0,5 %')
    st.metric('Risikobudsjett per handel', '500 NOK')
    st.caption('Posisjonsstørrelse er et estimat og må justeres for valuta, spread, kurtasje, gearing og instrumentvilkår.')
    interval_label = st.selectbox('Tradingintervall', ['5 minutter','15 minutter','30 minutter','1 time','1 dag'], index=1)
    mapping = {'5 minutter':('5m','5d'),'15 minutter':('15m','1mo'),'30 minutter':('30m','1mo'),'1 time':('60m','3mo'),'1 dag':('1d','1y')}
    interval, period = mapping[interval_label]
    st.caption('Intraday historikk har begrensninger hos dataleverandøren.')

if 'scan' not in st.session_state: st.session_state.scan = []
if 'paper_log' not in st.session_state: st.session_state.paper_log = []

tabs = st.tabs(['Oversikt','AI Scanner','Trade Plan','Paper Trading','Handelslogg'])
with tabs[0]:
    st.subheader('Strategioversikt')
    c1,c2,c3 = st.columns(3)
    c1.metric('Startkapital', '100 000 NOK')
    c2.metric('Risiko per handel', '500 NOK')
    c3.metric('Prioritet', 'Beste muligheter')
    st.markdown('**Signalfilosofi:** Færre, sterkere signaler. BUY/SELL krever minst tre tekniske poeng. RSI-ekstremer blokkerer nye signaler i samme retning til videre bekreftelse foreligger.')
    st.info('Dette er en transparent, regelbasert signalmodell – ikke en trent AI-modell. Resultater må testes med historiske data og papirhandel.')

with tabs[1]:
    st.subheader('AI Market Scanner')
    selected = st.multiselect('Velg markeder', list(ASSETS.keys()), default=['NVDA','Tesla','Nasdaq 100 (QQQ proxy)','Gull','Bitcoin','EUR/USD'])
    if st.button('Kjør markedsskanning', type='primary'):
        results, errors = [], []
        bar = st.progress(0)
        for i,name in enumerate(selected):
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
                    stop,t1,t2,t3 = make_plan(a, 'BUY' if a['signal']=='BUY' else 'SELL')
                    a.update({'instrument':name,'symbol':symbol,'quote':quote,'stop':stop,'tp1':t1,'tp2':t2,'tp3':t3})
                    results.append(a)
            bar.progress((i+1)/max(1,len(selected)))
        # Rank best opportunities first; WAITs remain visible but lower priority.
        results.sort(key=lambda x: (x['signal'] in ('BUY','SELL'), abs(x['score']), -abs(x['rsi']-50)), reverse=True)
        st.session_state.scan = results
        st.session_state.scan_errors = errors
    if st.session_state.scan:
        view = []
        for a in st.session_state.scan:
            view.append({'Instrument':a['instrument'],'Signal':a['signal'],'Score':a['score'],'Siste kurs':round(a['price'],5),'RSI':round(a['rsi'],1),'ATR':round(a['atr'],5),'Tid':a['timestamp']})
        st.dataframe(pd.DataFrame(view), use_container_width=True, hide_index=True)
        st.caption('Listen rangerer sterke signaler øverst. Kurs- og indikatorverdier er fra siste tilgjengelige datapunkt, ikke nødvendigvis sanntid.')
        for a in st.session_state.scan:
            with st.expander(f"{a['instrument']}: {a['signal']} · score {a['score']} · RSI {a['rsi']:.1f}"):
                st.write(a['status'])
                for r in a['reasons']: st.write('• '+r)
                st.caption('Datatid: '+a['timestamp'])
    if st.session_state.get('scan_errors'):
        st.warning('Kunne ikke hente tilstrekkelig data for: '+', '.join(st.session_state.scan_errors))
    if not st.session_state.scan:
        st.info('Velg instrumenter og trykk «Kjør markedsskanning».')

with tabs[2]:
    st.subheader('Smart Trade Plan')
    if not st.session_state.scan:
        st.info('Kjør en markedsskanning først for å lage en tradeplan.')
    else:
        names = [a['instrument'] for a in st.session_state.scan]
        chosen = st.selectbox('Velg instrument', names)
        a = next(x for x in st.session_state.scan if x['instrument']==chosen)
        st.metric('Siste kurs', f"{a['price']:.5f} {a['quote']}")
        st.write(f"Signal: **{a['signal']}** — {a['status']}")
        if a['signal'] in ('BUY','SELL'):
            side = a['signal']
            stop,t1,t2,t3 = make_plan(a, side)
            risk_per_unit = abs(a['price']-stop)
            fx = st.number_input(f"Omregning {a['quote']} til NOK (estimat)", min_value=0.00001, value=float(FX_TO_NOK_DEFAULT.get(a['quote'],10.5)), format='%.5f')
            units = (START_CAPITAL*RISK_PCT)/(risk_per_unit*fx) if risk_per_unit>0 else 0
            reward = abs(t2-a['price'])
            rr = reward/risk_per_unit if risk_per_unit else 0
            st.markdown(f"**Retning:** {side}")
            p1,p2,p3 = st.columns(3)
            p1.metric('Stop-loss (1,5 ATR)', f'{stop:.5f}')
            p2.metric('Take Profit 1 (1,5 ATR)', f'{t1:.5f}')
            p3.metric('Take Profit 2 (2 ATR)', f'{t2:.5f}')
            st.metric('Take Profit 3 (3 ATR)', f'{t3:.5f}')
            st.metric('Estimat posisjonsstørrelse', f'{units:.6f} enheter')
            st.metric('Forventet R/R til TP2', f'1:{rr:.2f}')
            st.caption(f'Risikobudsjett: 500 NOK. Størrelsen er kun et grovt estimat basert på ATR og manuelt angitt valutakurs. Kontraktstørrelse, gearing, spread, kurtasje og slippage er ikke modellert.')
        else:
            st.warning('Ingen tradeplan anbefales: signalet er WAIT. Vent på ny skanning og tydeligere bekreftelse.')

with tabs[3]:
    st.subheader('Paper Trading – planlagt simulering')
    st.info('I denne versjonen viser Trade Plan inngang, stop-loss, mål og estimert størrelse. Ordreutførelse og automatisk lukking er ikke koblet til broker ennå. Dette hindrer at forenklede beregninger blir forvekslet med en realistisk kontosimulering.')

with tabs[4]:
    st.subheader('Handelslogg')
    if st.session_state.paper_log:
        st.dataframe(pd.DataFrame(st.session_state.paper_log), use_container_width=True, hide_index=True)
    else:
        st.info('Ingen simulerte handler registrert ennå.')

st.divider()
st.caption('AI Trading Pro 2.0 · Ikke investeringsråd · Ingen eToro-integrasjon eller live ordreutførelse.')
