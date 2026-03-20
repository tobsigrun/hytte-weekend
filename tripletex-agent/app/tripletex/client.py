import base64
import logging
import httpx

logger = logging.getLogger(__name__)


class TripletexClient:
    """HTTP client for the Tripletex API with Basic auth and call counting."""

    def __init__(self, base_url: str, session_token: str):
        self.base_url = base_url.rstrip("/")
        self.session_token = session_token
        self.call_count = 0
        self.error_count = 0

        credentials = base64.b64encode(f"0:{session_token}".encode()).decode()
        self._headers = {
            "Authorization": f"Basic {credentials}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    async def get(self, path: str, params: dict | None = None) -> dict:
        async with httpx.AsyncClient(timeout=30.0) as client:
            self.call_count += 1
            url = f"{self.base_url}{path}"
            logger.info(f"GET {url} params={params} (call #{self.call_count})")
            resp = await client.get(url, headers=self._headers, params=params)
            return self._handle(resp)

    async def post(self, path: str, json: dict) -> dict:
        async with httpx.AsyncClient(timeout=30.0) as client:
            self.call_count += 1
            url = f"{self.base_url}{path}"
            logger.info(f"POST {url} body={json} (call #{self.call_count})")
            resp = await client.post(url, headers=self._headers, json=json)
            return self._handle(resp)

    async def put(self, path: str, json: dict) -> dict:
        async with httpx.AsyncClient(timeout=30.0) as client:
            self.call_count += 1
            url = f"{self.base_url}{path}"
            logger.info(f"PUT {url} body={json} (call #{self.call_count})")
            resp = await client.put(url, headers=self._headers, json=json)
            return self._handle(resp)

    async def delete(self, path: str) -> dict:
        async with httpx.AsyncClient(timeout=30.0) as client:
            self.call_count += 1
            url = f"{self.base_url}{path}"
            logger.info(f"DELETE {url} (call #{self.call_count})")
            resp = await client.delete(url, headers=self._headers)
            return self._handle(resp)

    def _handle(self, resp: httpx.Response) -> dict:
        if resp.status_code >= 400:
            self.error_count += 1
            logger.warning(f"API error {resp.status_code}: {resp.text}")
        try:
            return {"status_code": resp.status_code, "data": resp.json()}
        except Exception:
            return {"status_code": resp.status_code, "data": resp.text}
