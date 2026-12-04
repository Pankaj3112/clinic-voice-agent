"""The "did the caller really say yes?" check before any write.

A separate, small LLM call (not the main agent judging itself). It sees only three things: what the
write will do (from the server, not from the agent), the agent's last line, and the caller's reply.
It returns yes / no / unclear. Only "yes" allows the write.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time

from google import genai
from google.genai import types

from . import config

log = logging.getLogger("confirm")

PROMPT = """\
You check one thing on a clinic phone call: did the caller clearly agree to this exact action?

Action the system is about to take: {action}
Agent's last words to the caller: {readback}
Caller's reply: {reply}

Answer "yes" only if ALL are true:
- the agent's last words clearly described this action (the same day and time, and the same kind of change: booking, cancelling or moving),
- the caller's reply clearly agrees, in any language,
- the reply has no correction, condition, doubt or new request ("yes but at 2", "wait", "is that with Dr. X?").
Answer "no" if the caller declines or corrects something.
Answer "unclear" for anything else (mm-hmm, silence, off-topic, half answers, the agent never described this action).
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["yes", "no", "unclear"]},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "reason"],
}

_client: genai.Client | None = None


def client() -> genai.Client:
    global _client
    if _client is None:
        if config.LLM_BACKEND == "vertex":
            _client = genai.Client(vertexai=True, project=config.GCP_PROJECT, location=config.GCP_LOCATION)
        else:
            _client = genai.Client()  # GOOGLE_API_KEY
    return _client


async def _openrouter(prompt: str) -> str:
    from openai import AsyncOpenAI

    global _or_client
    if _or_client is None:
        _or_client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    resp = await _or_client.chat.completions.create(
        model=config.OPENROUTER_CONFIRM_MODEL, temperature=0,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_schema", "json_schema": {"name": "verdict", "strict": True, "schema": {**SCHEMA, "additionalProperties": False}}},
        extra_body={"reasoning": {"effort": "minimal"}, "provider": {"order": ["google-ai-studio", "google-vertex"]}},
    )
    return resp.choices[0].message.content


_or_client = None


async def classify(action: str, readback: str, reply: str) -> dict:
    """Returns {"verdict": "yes"|"no"|"unclear", "reason": str, "ms": int}. Fails closed (unclear)."""
    t = time.perf_counter()
    if not readback.strip() or not reply.strip():
        return {"verdict": "unclear", "reason": "missing read-back or reply", "ms": 0}
    prompt = PROMPT.format(action=action, readback=json.dumps(readback), reply=json.dumps(reply))
    try:
        if config.LLM_BACKEND == "openrouter":
            text = await _openrouter(prompt)
            out = json.loads(text)
            if out.get("verdict") not in ("yes", "no", "unclear"):
                out = {"verdict": "unclear", "reason": f"bad output {text[:80]}"}
            out["ms"] = round((time.perf_counter() - t) * 1000)
            return out
        cfg = types.GenerateContentConfig(
            temperature=0, response_mime_type="application/json", response_schema=SCHEMA,
            thinking_config=types.ThinkingConfig(thinking_level="minimal"),
        )
        # A write waits on this, so it gets a hard budget: Vertex for up to 3 s (its shared capacity can answer 429
        # or stall), then OpenRouter (same model, other provider). If both fail, fail closed below.
        try:
            resp = await asyncio.wait_for(
                client().aio.models.generate_content(model=config.CONFIRM_MODEL, contents=prompt, config=cfg), 3.0)
            text = resp.text
        except Exception as e:
            if not os.environ.get("OPENROUTER_API_KEY"):
                raise
            log.warning("confirm classifier: vertex failed (%r), falling back to openrouter", e)
            text = await asyncio.wait_for(_openrouter(prompt), 4.0)
        resp = type("R", (), {"text": text})()
        out = json.loads(resp.text)
        if out.get("verdict") not in ("yes", "no", "unclear"):
            out = {"verdict": "unclear", "reason": f"bad output {resp.text[:80]}"}
    except Exception as e:  # any failure means no write
        log.warning("confirm classifier failed: %r", e)
        out = {"verdict": "unclear", "reason": f"classifier error: {type(e).__name__}"}
    out["ms"] = round((time.perf_counter() - t) * 1000)
    return out
