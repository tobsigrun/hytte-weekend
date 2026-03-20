"""
Simulerer hva konkurransesystemet sender til /solve-endepunktet.
Kjør dette mens serveren kjører (uvicorn app.main:app --port 8000)
"""
import httpx
import json

SESSION = "eyJ0b2tlbklkIjoyMTQ3Njg2NDQ1LCJ0b2tlbiI6IjY1MjUxMGJkLTFiMTMtNDc4Ni1iMTMwLTU2NjJmMDg3ZjgwYiJ9"
BASE = "https://kkpqfuj-amager.tripletex.dev/v2"

payload = {
    "prompt": "Create a new customer called Bergvik Handel AS with email post@bergvik.no",
    "tripletex_credentials": {
        "session_token": SESSION,
        "base_url": BASE,
    },
    "files": [],
}

response = httpx.post("http://localhost:8000/solve", json=payload, timeout=300)
print(f"Status: {response.status_code}")
print(json.dumps(response.json(), indent=2))
