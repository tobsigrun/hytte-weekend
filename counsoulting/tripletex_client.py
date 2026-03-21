"""
Tripletex API client with call counting and error tracking.
Every call is logged for debugging and memory/learning.
"""

import logging
import requests
from typing import Any

logger = logging.getLogger("tripletex")


class TripletexClient:
    def __init__(self, base_url: str, session_token: str):
        self.base_url = base_url.rstrip("/")
        self.auth = ("0", session_token)
        self.call_log: list[dict] = []
        self.error_count = 0
        self.session = requests.Session()
        self.session.auth = self.auth
        self.session.headers.update({"Content-Type": "application/json"})

    def _request(self, method: str, endpoint: str, **kwargs) -> dict:
        url = f"{self.base_url}{endpoint}"
        logger.info(f"{method} {endpoint} | params={kwargs.get('params')} body_keys={list(kwargs.get('json', {}).keys()) if kwargs.get('json') else None}")

        try:
            resp = self.session.request(method, url, timeout=30, **kwargs)
            body = resp.json() if resp.content else {}
        except Exception as e:
            self.error_count += 1
            entry = {"method": method, "endpoint": endpoint, "status": 0, "error": str(e)}
            self.call_log.append(entry)
            logger.error(f"Request failed: {e}")
            return {"error": str(e)}

        status = resp.status_code
        entry = {"method": method, "endpoint": endpoint, "status": status}

        if status >= 400:
            self.error_count += 1
            error_msg = ""
            if isinstance(body, dict):
                # Tripletex error format
                error_msg = body.get("message", body.get("developerMessage", str(body)))
            entry["error"] = error_msg
            logger.warning(f"HTTP {status}: {error_msg[:200]}")
        else:
            logger.info(f"HTTP {status} OK")

        self.call_log.append(entry)
        body["_status"] = status
        return body

    def get(self, endpoint: str, params: dict | None = None, fields: str | None = None) -> dict:
        if params is None:
            params = {}
        if fields:
            params["fields"] = fields
        return self._request("GET", endpoint, params=params)

    def post(self, endpoint: str, json: dict | None = None) -> dict:
        return self._request("POST", endpoint, json=json or {})

    def put(self, endpoint: str, json: dict | None = None) -> dict:
        return self._request("PUT", endpoint, json=json or {})

    def delete(self, endpoint: str) -> dict:
        return self._request("DELETE", endpoint)

    def search(self, endpoint: str, params: dict, fields: str = "id,name") -> list[dict]:
        """Search and return values list."""
        resp = self.get(endpoint, params=params, fields=fields)
        return resp.get("values", [])

    def create(self, endpoint: str, data: dict) -> dict | None:
        """Create and return the created value."""
        resp = self.post(endpoint, json=data)
        return resp.get("value")

    def get_by_id(self, endpoint: str, entity_id: int, fields: str = "*") -> dict | None:
        """Get a single entity by ID."""
        resp = self.get(f"{endpoint}/{entity_id}", fields=fields)
        return resp.get("value")

    @property
    def stats(self) -> dict:
        return {
            "total_calls": len(self.call_log),
            "errors": self.error_count,
            "calls": self.call_log,
        }