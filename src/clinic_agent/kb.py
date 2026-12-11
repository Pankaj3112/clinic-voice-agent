"""Knowledge base: one markdown file (knowledge.md) plus the clinic's directory settings, searched by a small LLM
call. No vector search: the whole file is a few kilobytes, so the model reads all of it on every question.

The answer must come from the document. "Not found" is a real answer: the agent then says it doesn't know rather
than agreeing with whatever the caller suggested (a caller confidently naming a shop opposite the clinic).
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

from . import config, fastllm

log = logging.getLogger("kb")

DOC = Path(__file__).with_name("knowledge.md")

PROMPT = """\
You answer one question for a clinic receptionist, using ONLY the clinic document below.

Rules:
- found = true only if the document states the answer. Quote or closely paraphrase it in one or two short spoken
  sentences in "answer", keeping the details a caller needs to act on it (which street the entrance is on, what to
  bring, the hours).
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
    settings = (f"Clinic: {config.CLINIC_NAME}\nAddress: {config.CLINIC_ADDRESS_SPOKEN}\nOther office: "
                f"{config.OTHER_OFFICE_SPOKEN}\nPhone: {config.CLINIC_PHONE}\nOpening hours: {config.HOURS_SPOKEN}\n"
                f"New patients: {config.NEW_PATIENT_PREP}\nRefill requests are usually handled {config.REFILL_WINDOW}.\n\n")
    return settings + re.sub(r"<!--.*?-->\s*", "", DOC.read_text(), flags=re.S)


async def search(question: str) -> dict:
    """{"found": bool, "answer": str, "ms": int}, plus "error" if the lookup failed: a failure is not "the document
    doesn't say" (the agent says it can't check right now instead)."""
    t = time.perf_counter()
    try:
        out = await fastllm.json_call(PROMPT.format(doc=document(), question=json.dumps(question)), SCHEMA, "kb",
                                      budget_s=3.0)
        out = {"found": bool(out.get("found")) and bool(out.get("answer", "").strip()), "answer": out.get("answer", "")}
    except Exception as e:
        log.warning("kb search failed: %r", e)
        out = {"found": False, "answer": "", "error": type(e).__name__}
    out["ms"] = round((time.perf_counter() - t) * 1000)
    return out
