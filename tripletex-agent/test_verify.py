import asyncio
from app.tripletex.client import TripletexClient

SESSION = "eyJ0b2tlbklkIjoyMTQ3Njg2NDQ1LCJ0b2tlbiI6IjY1MjUxMGJkLTFiMTMtNDc4Ni1iMTMwLTU2NjJmMDg3ZjgwYiJ9"
BASE = "https://kkpqfuj-amager.tripletex.dev/v2"

async def test():
    client = TripletexClient(BASE, SESSION)
    result = await client.get("/customer", params={"fields": "id,name,email", "count": 10})
    import json
    print(json.dumps(result, indent=2))

asyncio.run(test())
