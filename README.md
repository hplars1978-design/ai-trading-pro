# AI Trading Pro 3.1 — midlertidig lagring

Denne utgaven støtter manuell godkjenning og automatisk Paper Trading via valgbryter.
Startkapital er 100 000 NOK, standardrisiko 0,5 % og standard maksimal eksponering 20 %.

## Kjør lokalt
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Publisering på Streamlit Community Cloud
Last opp `app.py` og `requirements.txt` til GitHub, og velg `app.py` som hovedfil ved deploy.

## Viktig om lagring
Denne versjonen lagrer handler i `st.session_state`. Data overlever vanlige reruns i samme Streamlit-økt, men kan forsvinne når økten avsluttes eller appen startes på nytt. Permanent database (for eksempel PostgreSQL/Supabase) er bevisst utsatt til en senere versjon.

## Begrensninger og risiko
- Kun simulering. Ingen tilkobling til eToro og ingen ekte ordre.
- Yahoo Finance-data kan være forsinket, ufullstendig eller utilgjengelig.
- Signalene er regelbaserte tekniske heuristikker, ikke en trent AI-modell.
- Risiko og posisjonsstørrelse vises i instrumentets noteringsvaluta. Valutakonvertering, kontraktmultiplikatorer, spread, kurtasje og slippage er ikke fullt modellert. Ikke bruk beregningene som ordregrunnlag.
- Åpne posisjoner vurderes bare når brukeren trykker «Oppdater posisjoner»; ingen kontinuerlig bakgrunnsovervåking.
- Eksisterende handler fra tidligere versjoner importeres ikke.
