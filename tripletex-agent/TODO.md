# Tripletex Agent — Status & Gjenstående arbeid

## Hva som er ferdig

- [x] FastAPI-server med `/solve` og `/health` endepunkt
- [x] Pydantic-modeller for request/response
- [x] Tripletex HTTP-klient med Basic auth og kalleller
- [x] LLM-integrasjon (Claude) for oppgaveplanlegging
- [x] Agent-orkestrering med parallell stegutførelse
- [x] Referanseoppløsning mellom steg (`{{step_1.data.value.id}}`)
- [x] Automatisk LLM-korreksjon ved API-feil (én retry per steg)
- [x] Base64-dekoding av filvedlegg
- [x] System-prompt med Tripletex API-referanse
- [x] Dockerfile og Fly.io-konfigurasjon
- [x] Grunnleggende integrasjonstester


---

## Kritisk mangler (må fikses før konkurransen)

### 1. Sandbox-testing
- [ ] Skaff sandbox-konto fra konkurranseplattformen
- [ ] Test alle oppgavekategorier manuelt én gang mot sandkassen
- [ ] Verifiser at Basic auth fungerer med den gitte sessionToken-formaten
- [ ] Sjekk at baseUrl-formatet matcher (med eller uten `/v2` på slutten)

### 2. System-prompt må finjusteres
- [ ] Legg til eksakte feltnavn for alle 30 oppgavetyper etter sandbox-testing
- [ ] Sjekk hvilke felt Tripletex faktisk krever vs. hvilke som er valgfrie
- [ ] Legg til eksempler på riktige request-body for de vanligste oppgavene
- [ ] Test at LLM forstår norsk, nynorsk, engelsk, tysk, fransk, spansk, portugisisk

### 3. Deployment
- [ ] Opprett Fly.io-konto (fly.io) — gratis tier holder
- [ ] Kjør `fly launch` i prosjektmappen
- [ ] Sett miljøvariabler: `fly secrets set ANTHROPIC_API_KEY=...`
- [ ] Verifiser at HTTPS-endepunktet svarer: `curl https://din-app.fly.dev/health`
- [ ] Registrer endepunkt-URL på konkurranseplattformen


---

## Bør gjøres (forbedrer poengsum)

### Effektivitet (færre API-kall = høyere bonus)
- [ ] Prompt-engineering: instruer LLM eksplisitt om å slå sammen steg der mulig
- [ ] Legg til batch-endepunkter i system-prompten (f.eks. `POST /employee/list`)
- [ ] Mål gjennomsnittlig antall kall per oppgavetype og optimaliser

### Feilhåndtering
- [ ] Håndter 401 Unauthorized (token utløpt) — prøv re-autentisering
- [ ] Håndter 429 Too Many Requests — legg til ventetid
- [ ] Logg alle feil til fil så du kan analysere etter kjøring

### Oppgavetyper som trenger ekstra oppmerksomhet
- [ ] Reiseutgifter: kompleks struktur, test `POST /travelExpense` nøye
- [ ] Kreditnota: test `PUT /invoice/{id}/createCreditNote`
- [ ] Slette/reversere poster: finn ut hvilke felt Tripletex krever for sletting
- [ ] Avdelinger med regnskapsmodul: sjekk `PUT /companyaltinnmeta`

### Filvedlegg
- [ ] Test at PDF-vedlegg leses riktig av LLM
- [ ] Legg til støtte for å laste opp dokument til Tripletex via `POST /document`


---

## Fint å ha (lavere prioritet)

- [ ] Legg til `/metrics` endepunkt som viser antall løste oppgaver og suksessrate
- [ ] Skriv flere tester i `tests/test_agent.py` for kanttilfeller
- [ ] Legg til lokal testserver som simulerer konkurransesystemets POST-format
- [ ] Cache vanlige GET-resultater innen samme request (f.eks. liste over ansatte)


---

## Kjente begrensninger

| Problem | Konsekvens | Løsning |
|---|---|---|
| LLM kan hallusinere feltnavn | 4xx-feil → lavere effektivitetsbonus | Finjuster system-prompt med eksakte felt |
| Ingen retry på nettverksfeil | Task kan feile ved midlertidig nettverksproblem | Legg til `tenacity`-retry for 5xx/timeout |
| Filvedlegg: kun tekst leses | PDF-bilder / skannede vedlegg ignoreres | Legg til OCR eller vision-API for bilder |
| System-prompt er generell | LLM kan ta feil valg på uvanlige oppgaver | Lag oppgavespesifikke prompt-templates |


---

## Kommandoer du trenger

```bash
# Kjør lokalt
cd tripletex-agent
cp .env.example .env        # fyll inn ANTHROPIC_API_KEY
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# Test mot sandbox
export SESSION_TOKEN=din_sandbox_token
export BASE_URL=https://api-test.tripletex.tech/v2
python -m pytest tests/test_agent.py -v -s

# Deploy
fly launch                              # første gang
fly secrets set ANTHROPIC_API_KEY=...  # sett API-nøkkel
fly deploy                             # oppdater deployment

# Sjekk at det lever
curl https://din-app.fly.dev/health
```
