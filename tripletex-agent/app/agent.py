import asyncio
import logging
import re

from app.file_handler import decode_files
from app.llm import correct_step, plan_task
from app.models import SolveRequest
from app.tripletex.client import TripletexClient

logger = logging.getLogger(__name__)


def _resolve(value, context: dict):
    """Recursively replace {{step_id.data.value.id}} placeholders with actual values."""
    if isinstance(value, str):
        def replace(match):
            path = match.group(1).split(".")
            obj = context
            for key in path:
                if isinstance(obj, dict):
                    obj = obj.get(key)
                elif isinstance(obj, list) and key.isdigit():
                    idx = int(key)
                    if idx >= len(obj):
                        return match.group(0)  # empty list — leave placeholder unresolved
                    obj = obj[idx]
                else:
                    return match.group(0)
            return str(obj) if obj is not None else match.group(0)

        result = re.sub(r"\{\{([\w\.]+)\}\}", replace, value)
        if result != value:
            try:
                return int(result)
            except ValueError:
                try:
                    return float(result)
                except ValueError:
                    pass
        return result

    if isinstance(value, dict):
        return {k: _resolve(v, context) for k, v in value.items()}

    if isinstance(value, list):
        return [_resolve(item, context) for item in value]

    return value


def _dependencies_met(step: dict, completed: set) -> bool:
    """Check if all dependencies for a step are completed."""
    deps = step.get("depends_on")
    if deps is None:
        return True
    if isinstance(deps, str):
        return deps in completed
    if isinstance(deps, list):
        return all(d in completed for d in deps)
    return True


async def _execute_step(step: dict, context: dict, client: TripletexClient) -> dict:
    """Execute a single plan step and return the API response."""
    method = step["method"].upper()
    path = _resolve(step["path"], context)
    body = _resolve(step.get("body", {}), context)

    # If path or body still contains unresolved placeholders, skip this step
    if "{{" in str(path):
        logger.warning(f"Step {step['id']} skipped — unresolved placeholder in path: {path}")
        return {"status_code": 400, "data": {"error": "unresolved placeholder in path"}}
    if "{{" in str(body):
        logger.warning(f"Step {step['id']} skipped — unresolved placeholder in body: {body}")
        return {"status_code": 400, "data": {"error": "unresolved placeholder in body"}}

    if method == "GET":
        result = await client.get(path, params=body if body else None)
    elif method == "POST":
        result = await client.post(path, json=body)
    elif method == "PUT":
        result = await client.put(path, json=body)
    elif method == "DELETE":
        result = await client.delete(path)
    else:
        raise ValueError(f"Unknown HTTP method: {method}")

    # If the call failed, ask LLM for a correction (only once)
    # Never retry on 403/401 — token/auth errors are unrecoverable
    if result["status_code"] >= 400 and result["status_code"] not in (401, 403):
        logger.warning(f"Step {step['id']} failed with {result['status_code']}, requesting correction")
        corrected = await correct_step(step, body, result)
        if corrected and "method" in corrected and "path" in corrected:
            corrected_body = _resolve(corrected.get("body", {}), context)
            corrected_method = corrected["method"].upper()
            corrected_path = _resolve(corrected["path"], context)
            if corrected_method == "POST":
                result = await client.post(corrected_path, json=corrected_body)
            elif corrected_method == "PUT":
                result = await client.put(corrected_path, json=corrected_body)
            elif corrected_method == "GET":
                result = await client.get(corrected_path, params=corrected_body)
            elif corrected_method == "DELETE":
                result = await client.delete(corrected_path)

    return result


async def run_agent(request: SolveRequest) -> None:
    """Main agent loop: plan → execute."""
    client = TripletexClient(
        request.tripletex_credentials.base_url,
        request.tripletex_credentials.session_token
    )
    files = decode_files(request.files)

    logger.info("Planning task...")
    plan = await plan_task(request.prompt, files)
    steps: list[dict] = plan.get("steps", [])
    logger.info(f"Plan has {len(steps)} step(s)")

    context: dict = {}
    completed: set = set()

    while len(completed) < len(steps):
        ready = [
            s for s in steps
            if s["id"] not in completed
            and _dependencies_met(s, completed)
        ]

        if not ready:
            logger.error("Deadlock in plan steps — aborting")
            break

        tasks = {s["id"]: _execute_step(s, context, client) for s in ready}
        results = await asyncio.gather(*tasks.values(), return_exceptions=True)

        for step_id, result in zip(tasks.keys(), results):
            if isinstance(result, Exception):
                logger.error(f"Step {step_id} raised exception: {result}")
                context[step_id] = {"status_code": 500, "data": {}}
            else:
                context[step_id] = result
                logger.info(f"Step {step_id} done — status {result['status_code']}")
            completed.add(step_id)

    logger.info(
        f"Agent finished. Total API calls: {client.call_count}, "
        f"errors: {client.error_count}"
    )
