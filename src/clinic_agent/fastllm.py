"""One small, fast LLM call that returns JSON. Used by the server-side checks (yes-check, knowledge base), never by
the agent itself.

Vertex first with a hard time budget (its shared capacity sometimes answers 429 or stalls), then the same model on
OpenRouter. Callers decide what a failure means; this module only raises.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os

from . import config

log = logging.getLogger("fastllm")

_vertex = None
_openrouter = None


def _vertex_client():
    global _vertex
    if _vertex is None:
        from google import genai

        if config.LLM_BACKEND == "vertex":
            _vertex = genai.Client(vertexai=True, project=config.GCP_PROJECT, location=config.GCP_LOCATION)
        else:
            _vertex = genai.Client()  # GOOGLE_API_KEY
    return _vertex


async def _via_openrouter(prompt: str, schema: dict, name: str) -> str:
    from openai import AsyncOpenAI

    global _openrouter
    if _openrouter is None:
        _openrouter = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    resp = await _openrouter.chat.completions.create(
        model=config.OPENROUTER_CONFIRM_MODEL,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": name, "strict": True, "schema": {**schema, "additionalProperties": False}},
        },
        extra_body={"reasoning": {"effort": "minimal"}, "provider": {"order": ["google-ai-studio", "google-vertex"]}},
    )
    return resp.choices[0].message.content


async def _via_vertex(prompt: str, schema: dict) -> str:
    from google.genai import types

    cfg = types.GenerateContentConfig(
        temperature=0,
        response_mime_type="application/json",
        response_schema=schema,
        thinking_config=types.ThinkingConfig(thinking_level="minimal"),
    )
    resp = await _vertex_client().aio.models.generate_content(model=config.CONFIRM_MODEL, contents=prompt, config=cfg)
    return resp.text


async def json_call(prompt: str, schema: dict, name: str, budget_s: float = 3.0) -> dict:
    """Returns the parsed JSON object. Raises on any failure (timeout, provider error, bad JSON)."""
    budget_s *= config.FASTLLM_BUDGET_SCALE
    if config.LLM_BACKEND == "openrouter":
        text = await asyncio.wait_for(_via_openrouter(prompt, schema, name), budget_s + 1)
    else:
        try:
            text = await asyncio.wait_for(_via_vertex(prompt, schema), budget_s)
        except Exception as e:
            if not os.environ.get("OPENROUTER_API_KEY"):
                raise
            log.warning("%s: vertex failed (%r), falling back to openrouter", name, e)
            text = await asyncio.wait_for(_via_openrouter(prompt, schema, name), budget_s + 1)
    return json.loads(text)
