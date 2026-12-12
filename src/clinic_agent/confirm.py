"""The "did the caller really say yes?" check before any write.

A separate, small LLM call (not the main agent judging itself). It sees only three things: what the
write will do (from the server, not from the agent), the agent's last line, and the caller's reply.
It returns yes / no / unclear. Only "yes" allows the write.
"""

from __future__ import annotations

import json
import logging
import re
import time

from . import fastllm

log = logging.getLogger("confirm")

PROMPT = """\
You check one thing on a clinic phone call: did the caller clearly agree to this exact action?

Action the system is about to take: {action}
Agent's last words to the caller: {readback}
Caller's reply: {reply}

Answer "yes" only if ALL are true:
- the agent's last words clearly described this action (the same day and time, and the same kind of change: \
booking, cancelling or moving; for a refill, the same medicine),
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


# Fallback when the classifier can't answer: an unconditional yes with nothing that could be a correction, a choice
# or a question. Anything else stays "unclear", so no write.
YES_WORDS = {"yes", "yeah", "yep", "yup", "correct", "perfect", "exactly", "sure"}
# Every word of a plain yes is from this list: "Yes, don't cancel it" or "Yes, the 2 pm one" is not a plain yes.
PLAIN_WORDS = YES_WORDS | set(
    "that thats is right sounds good great please go ahead do it ok okay thank thanks you absolutely and send book "
    "there".split()
)


def plain_yes(reply: str) -> bool:
    words = re.findall(r"[a-z]+", reply.lower().replace("'", ""))
    return "?" not in reply and bool(set(words) & (YES_WORDS | {"right"})) and set(words) <= PLAIN_WORDS


async def classify(action: str, readback: str, reply: str) -> dict:
    """Returns {"verdict": "yes"|"no"|"unclear", "reason": str, "ms": int}. If the classifier fails, only a plain yes
    (see plain_yes) counts; anything else is "unclear"."""
    t = time.perf_counter()
    if not readback.strip() or not reply.strip():
        return {"verdict": "unclear", "reason": "missing read-back or reply", "ms": 0}
    prompt = PROMPT.format(action=action, readback=json.dumps(readback), reply=json.dumps(reply))
    try:
        # A write waits on this, so it gets a hard budget (fastllm: Vertex 3 s, then OpenRouter; then a
        # strict plain-yes check, so a slow provider doesn't refuse a clear yes).
        out = await fastllm.json_call(prompt, SCHEMA, "verdict", budget_s=3.0)
        if out.get("verdict") not in ("yes", "no", "unclear"):
            out = {"verdict": "unclear", "reason": f"bad output {str(out)[:80]}"}
    except Exception as e:
        log.warning("confirm classifier failed: %r", e)
        out = (
            {"verdict": "yes", "reason": f"classifier error ({type(e).__name__}); plain yes in the reply"}
            if plain_yes(reply)
            else {"verdict": "unclear", "reason": f"classifier error: {type(e).__name__}"}
        )
    out["ms"] = round((time.perf_counter() - t) * 1000)
    return out
