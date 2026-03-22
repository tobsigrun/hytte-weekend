# NM i AI — Tripletex Agent

AI-drevet regnskapsagent for NM i AI Tripletex-konkurransen.

## Arkitektur

```
POST /solve
    |
    v
main.py          — FastAPI server, dekoder filer
    |
    v
agent.py         — Agentic loop: Claude + Tripletex tools
    |
    v
tripletex_client.py  — HTTP wrapper med logging
    |
    v
Tripletex v2 API
```

## Oppsett

```bash
pip install -r requirements.txt
```

## Kjoring

```bash
uvicorn main.py:app --host 0.0.0.0 --port 8000 --reload
```

Eksponering via HTTPS (kreves av konkurransen):
```bash
npx cloudflared tunnel --url http://localhost:8000
```

## Miljovariabler

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

## Scoring

| Scenario | Score |
|---|---|
| Alt feil | 0.0 |
| 80% korrekt, Tier 2 | 1.6 |
| Perfekt, mange feil/kall | ~2.1 |
| Perfekt, effektiv | ~3.5 |
| Perfekt, best efficiency, 0 feil | 4.0 (Tier 2) / 6.0 (Tier 3) |

## queries/ mappa

JSON-filer som dokumenterer alle API-momstre:
- `employees.json` — Ansatte, roller, ansettelsesdetaljer
- `customers.json` — Kunder og leverandorer
- `invoices_and_orders.json` — Faktura-flyt, kreditnoter, betaling
- `products.json` — Produkter, enheter, valuta
- `travel_expenses.json` — Reiseregninger
- `projects_and_departments.json` — Prosjekter og avdelinger
- `task_patterns.json` — Fullstendige oppgavemomstre + effektivitetsregler

## Viktige regler

1. Sandkassen starter ALLTID TOM
2. Aldri GET for aa sjekke eksistens ved opprettingsoppgaver
3. Les ID fra POST-respons, ikke GET om igjen
4. Hvert 4xx feil reduserer bonus
5. Les feilmeldingen og fiks i ETT retry