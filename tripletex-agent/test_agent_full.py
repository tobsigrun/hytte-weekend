import asyncio
import os
from dotenv import load_dotenv
load_dotenv()

from app.agent import run_agent
from app.models import SolveRequest

SESSION = "eyJ0b2tlbklkIjoyMTQ3Njg2NDQ1LCJ0b2tlbiI6IjY1MjUxMGJkLTFiMTMtNDc4Ni1iMTMwLTU2NjJmMDg3ZjgwYiJ9"
BASE = "https://kkpqfuj-amager.tripletex.dev/v2"

async def test():
    request = SolveRequest(
        taskPrompt="Create a customer called Havfisk AS with email kontakt@havfisk.no",
        sessionToken=SESSION,
        baseUrl=BASE,
        files=None,
    )
    await run_agent(request)
    print("\nAgent ferdig!")

asyncio.run(test())
