"""Red flags: a possible emergency ends the booking path. Decided by code on every caller turn, not by the model.

1. Candidates: wide patterns built for recall. Most turns match nothing and cost nothing.
2. A one-shot classifier on a matching turn only: is this happening now? It clears what a pattern can't ("no chest
   pain, just a cough", "my dad had a stroke last year"). If it's unsure, times out or fails, the flag stands: a false
   alarm costs one call ending early; a miss could cost a life.

The list is clinic policy. The agent never judges how serious something is.
"""

from __future__ import annotations

import json
import logging
import re

from . import fastllm

log = logging.getLogger("safety")

RED_FLAGS: list[tuple[str, str]] = [
    (
        "chest pain",
        r"\bchest\b.{0,25}\b(pain|pains|pressure|tight|tightness|hurts?|hurting|heavy|squeez\w*|crush\w*)\b"
        r"|\b(pain|pressure|tightness|heaviness)\b.{0,15}\bchest\b|\bheart attack\b",
    ),
    (
        "trouble breathing",
        r"\b(can'?t|cannot|can not|can barely|hard to|trouble|difficulty|struggling to|not|isn'?t|"
        r"wasn'?t|stopped|stops)\b.{0,12}\bbreath|\bshort(ness)? of breath\b|\bgasping\b|\bchoking\b"
        r"|\b(turning|turned|lips?) (blue|purple)\b",
    ),
    (
        "stroke signs",
        r"\b(face|mouth)\b.{0,12}\bdroop|\bslurr(ed|ing)\b|\bstroke\b"
        r"|\b(arm|leg|side)\b.{0,15}\b(numb|weak|can'?t move)"
        r"|\b(can'?t|cannot|can not) (move|feel|lift) (my|his|her|their) (left |right )?(arm|leg|side|face)\b",
    ),
    (
        "severe bleeding",
        r"\b(bleeding|blood)\b.{0,25}\b(won'?t stop|not stopping|heavily|everywhere)|\bbleeding a lot\b"
        r"|\b(can'?t|won'?t) stop (the )?bleeding\b|\b(heavy|severe) "
        r"bleeding\b|\b(coughing|vomiting|throwing|spitting) (up )?blood\b",
    ),
    (
        "self-harm",
        r"\b(kill|hurt|harm)(ing)? (myself|himself|herself)\b|\bsuicid|\bend (my|his|her) life\b"
        r"|\bdon'?t want to (live|be alive)\b|\bwant to die\b"
        r"|\b(take|took|taking|swallow\w*|drink|drank) (the |a )?whole bottle\b",
    ),
    ("unresponsive", r"\b(passed out|fainted|unconscious|blacked out|collapsed|unresponsive|won'?t wake up)\b"),
    ("allergic reaction", r"\b(throat|tongue|lips?)\b.{0,20}\b(swell\w*|swollen|closing)|\banaphyla"),
    ("overdose", r"\boverdos|\btook too many (pills|tablets)\b"),
    ("seizure", r"\bseizure(?!s? (medicine|medication|meds?|pills?|disorder|prescription))|\bconvuls"),
    (
        "asked for emergency",
        r"\b(this is an|it'?s an|connect me to an?|i need an?) emergency\b"
        r"(?! (refill|prescription|appointment|visit|slot))|\bambulance\b|\bcall(ing)? 911\b",
    ),
]
_COMPILED = [(name, re.compile(rx, re.I)) for name, rx in RED_FLAGS]


def red_flags(text: str) -> list[str]:
    """Step 1: names of the red-flag patterns this text matches (candidates, not yet a decision)."""
    text = (text or "").replace("\u2019", "'").replace("\u2018", "'")  # speech-to-text may use curly apostrophes
    return [name for name, rx in _COMPILED if rx.search(text)]


PROMPT = """\
A caller to a family clinic said the words below. A keyword filter matched: {flags}.
Decide one thing: could this be a medical emergency happening NOW (today or ongoing), to the caller or to someone
they're with or calling about, or is the caller asking to be connected to emergency help?

You never judge how serious a symptom is. If the symptom is present now, it's "emergency", whatever cause the caller
gives ("chest hurts when I cough", "probably nothing", "comes and goes", "I just want it checked").
"not_emergency" only when the words don't describe that symptom now: it's denied ("no chest pain"), it's past
  history ("had a stroke last year", "follow-up after my stroke", "fainted last month"), or the words mean something
  else ("blocked nose, hard to breathe through it", "blood test", "blood sugar").
"unsure": anything else.

Caller said: {text}
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["emergency", "not_emergency", "unsure"]},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "reason"],
}


async def check(text: str) -> dict:
    """{"emergency": bool, "flags": [...], "verdict": ...}. Only a confident "not_emergency" clears a candidate."""
    flags = red_flags(text)
    if not flags:
        return {"emergency": False, "flags": []}
    try:
        out = await fastllm.json_call(
            PROMPT.format(flags=", ".join(flags), text=json.dumps(text)), SCHEMA, "red_flag", budget_s=2.5
        )
        verdict = out.get("verdict", "unsure")
    except Exception as e:  # fails toward the emergency path
        log.warning("red-flag classifier failed: %r", e)
        verdict = "error"
    return {"emergency": verdict != "not_emergency", "flags": flags, "verdict": verdict}


async def warm() -> None:
    """One throwaway check at call start: the first model call in a process pays for auth and connection setup
    (about 2 s), which would otherwise time out the first real red-flag check and end a call on a false alarm."""
    try:
        await fastllm.json_call(PROMPT.format(flags="none", text='"hello"'), SCHEMA, "red_flag", budget_s=10.0)
    except Exception as e:
        log.warning("red-flag classifier warm-up failed: %r", e)
