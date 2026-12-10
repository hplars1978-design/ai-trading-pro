# AI Trading Pro 3.2

Oppgradering av 3.1 med strengere signalkvalitet, rangering av de tre sterkeste mulighetene, NOK-basert risikoberegning via valutakurs og enkel resultatanalyse for lukkede Paper Trading-handler.

## Funksjoner
- Markedsskanner for NVDA, Tesla, Nasdaq 100 (QQQ), gull, sølv, Bitcoin, Ethereum, EUR/USD, GBP/USD og USD/JPY.
- Kvalitetsfilter som krever at trend, MACD og kursstruktur peker samme vei. RSI og ADX brukes som ekstra filtre.
- Topp 3 kvalifiserte muligheter rangeres etter absolutt score.
- Manuell godkjenning eller automatisk Paper Trading (maks tre nye handler per kjøring).
- Standard startkapital 100 000 NOK, risiko 0,5 % og maks eksponering 20 % per handel.
- Risikobudsjett konverteres fra NOK til noteringsvaluta ved hjelp av USD/NOK eller JPY/NOK-estimat.
- Estimert friksjon (bps per side) trekkes fra lukket Paper Trading-resultat.
- Resultatanalyse: treffprosent, netto P/L i NOK, profit factor og sekvensbasert drawdown.

## Kjør lokalt
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Publisering på Streamlit Community Cloud
Last opp `app.py` og `requirements.txt` til GitHub og velg `app.py` som hovedfil ved deploy.

## Lagring
Som avtalt er permanent database utsatt. Handler, skanneresultater og analyse ligger i `st.session_state` og kan forsvinne når Streamlit-økten avsluttes eller starter på nytt.

## Viktige begrensninger
- Kun simulering. Ingen tilkobling til eToro og ingen ekte ordre.
- Yahoo Finance-data kan være forsinket, mangelfull eller utilgjengelig.
- Signalene er regelbaserte tekniske filtre, ikke en trent AI-modell og ikke investeringsråd.
- NOK-risikoberegning bruker FX-estimater og forutsetter enkel enhetsmodell. Futures-/CFD-kontraktmultiplikatorer, margin, finansiering og faktiske meglerkostnader modelleres ikke fullt ut.
- Friksjon er et grovt estimat, ikke faktisk spread/kurtasje/slippage.
- Posisjoner vurderes bare når brukeren trykker på oppdateringsknappen; ingen kontinuerlig bakgrunnsovervåking.
- Treffprosent og resultatanalyse bygger bare på lukkede Paper Trading-handler i gjeldende Streamlit-økt.
