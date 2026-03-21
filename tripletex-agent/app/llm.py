import json
import logging
import os
from pathlib import Path

import anthropic

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (Path(__file__).parent / "prompts" / "system_prompt.txt").read_text()


def _extract_json(text: str) -> dict:
    """Extract JSON from LLM response, handling markdown fences and surrounding text."""
    # Try direct parse first
    try:
        return json.loads(text)
    except Exception:
        pass

    # Strip ```json ... ``` fences
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            if part.startswith("json"):
                part = part[4:]
            part = part.strip()
            try:
                return json.loads(part)
            except Exception:
                continue

    # Find first { ... } block
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        try:
            return json.loads(text[start:end + 1])
        except Exception:
            pass

    logger.warning(f"Could not extract JSON from LLM response: {text[:200]}")
    return {"steps": []}


def _client() -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


async def plan_task(task_prompt: str, files: list[dict]) -> dict:
    """Ask the LLM to produce a JSON execution plan for the given task."""
    file_context = ""
    for f in files:
        file_context += f"\n\n--- Attachment: {f['filename']} ---\n{f['text'][:3000]}"

    user_message = f"TASK:\n{task_prompt}{file_context}"

    model = os.environ.get("LLM_MODEL", "claude-sonnet-4-6")
    max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "4096"))

    logger.info(f"Calling LLM to plan task (model={model})")

    client = _client()
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    raw = response.content[0].text.strip()
    logger.info(f"LLM plan response: {raw[:500]}")

    return _extract_json(raw)


async def correct_step(step: dict, payload: dict, error_response: dict) -> dict | None:
    """Ask the LLM to produce a corrected step after an API error."""
    model = os.environ.get("LLM_MODEL", "claude-sonnet-4-6")

    prompt = (
        f"An API call failed. Produce a corrected single step as JSON.\n\n"
        f"Failed step:\n{json.dumps(step, indent=2)}\n\n"
        f"Payload sent:\n{json.dumps(payload, indent=2)}\n\n"
        f"Error response:\n{json.dumps(error_response, indent=2)}\n\n"
        "CRITICAL RULES for correction:\n"
        "- Use ONLY literal IDs already resolved in the path/body — NEVER use {{placeholders}} in corrected steps\n"
        "- If the path already contains a numeric ID, keep it\n"
        "- Fix only what the error message indicates\n"
        "- Return a single corrected step object with: id, method, path, body, depends_on\n"
        "- Respond with ONLY raw JSON, no text outside the JSON"
    )

    client = _client()
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )

    raw = response.content[0].text.strip()
    try:
        return _extract_json(raw)
    except Exception:
        logger.warning("LLM correction response was not valid JSON")
        return None
