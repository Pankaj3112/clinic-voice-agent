"""Knowledge base: one markdown file (knowledge.md) plus the clinic's directory settings, searched by a small LLM
call. No vector search: the whole file is a few kilobytes, so the model reads all of it on every question.

The answer must come from the document. "Not found" is a real answer: the agent then says it doesn't know rather
than agreeing with whatever the caller suggested (a caller confidently naming a shop opposite the clinic).
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from . import config, fastllm

log = logging.getLogger("kb")

DOC = Path(__file__).with_name("knowledge.md")

PROMPT = """\
You answer one question for a clinic receptionist, using ONLY the clinic document below.

Rules:
- found = true only if the document states the answer. Quote or closely paraphrase it in one or two short spoken
  sentences in "answer".
- If the document doesn't mention the specific thing asked about, found = false and answer = "", even if it describes
  other things nearby. Never guess, never infer from general knowledge, never confirm or deny something just because
  the question assumes it ("is there a bank opposite you?" with no bank in the document is found = false).

Clinic document:
{doc}

Question: {question}
"""

SCHEMA = {
    "type": "object",
    "properties": {"found": {"type": "boolean"}, "answer": {"type": "string"}},
    "required": ["found", "answer"],
}


def document() -> str:
    directory = (f"Clinic: {config.CLINIC_NAME}\nAddress: {config.CLINIC_ADDRESS}\nPhone: {config.CLINIC_PHONE}\n"
                 f"Opening hours: {config.HOURS_SPOKEN}\nNew patients: {config.NEW_PATIENT_PREP}\n\n")
    return directory + DOC.read_text()


async def search(question: str) -> dict:
    """{"found": bool, "answer": str, "ms": int}. On any failure: found = false (the agent then hands off)."""
    t = time.perf_counter()
    try:
        out = await fastllm.json_call(PROMPT.format(doc=document(), question=json.dumps(question)), SCHEMA, "kb",
                                      budget_s=4.0)
        out = {"found": bool(out.get("found")) and bool(out.get("answer", "").strip()), "answer": out.get("answer", "")}
    except Exception as e:
        log.warning("kb search failed: %r", e)
        out = {"found": False, "answer": "", "error": type(e).__name__}
    out["ms"] = round((time.perf_counter() - t) * 1000)
    return out
