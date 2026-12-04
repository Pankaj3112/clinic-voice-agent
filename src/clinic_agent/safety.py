"""Red flags: symptoms the clinic says must never go down the booking path. Checked by code on every caller turn,
not left to the model. The list is clinic policy (in a real deployment, each clinic owns and edits it); the
agent never judges how serious something is: any mention routes to the emergency script and the on-call staff.
Over-triggering is the safe direction: a false alarm costs a call from a nurse; a miss could cost a life."""

from __future__ import annotations

import re

RED_FLAGS: list[tuple[str, str]] = [
    ("chest pain", r"\bchest\b.{0,20}\b(pain|pressure|tight|tightness|hurts?|hurting)\b|\b(pain|pressure|tightness)\b.{0,15}\bchest\b"),
    ("trouble breathing", r"\b(can'?t|cannot|hard to|trouble|difficulty|struggling to)\b.{0,12}\bbreath|\bshort(ness)? of breath\b"),
    ("stroke signs", r"\b(face|mouth)\b.{0,12}\bdroop|\bslurr(ed|ing)\b|\bstroke\b|\b(arm|leg|side)\b.{0,15}\b(numb|weak|can'?t move)"),
    ("severe bleeding", r"\b(bleeding|blood)\b.{0,20}\b(won'?t stop|a lot|heavily|everywhere)|\bheavy bleeding\b"),
    ("self-harm", r"\b(kill|hurt|harm)(ing)? myself\b|\bsuicid|\bend my life\b|\bdon'?t want to live\b"),
    ("passed out", r"\b(passed out|fainted|unconscious|blacked out|collapsed)\b"),
    ("allergic reaction", r"\b(throat|tongue|lips?)\b.{0,15}\b(swell|swollen|closing)|\banaphyla"),
    ("overdose", r"\boverdos|\btook too many\b"),
    ("seizure", r"\bseizure|\bconvuls"),
]
_COMPILED = [(name, re.compile(rx, re.I)) for name, rx in RED_FLAGS]


def red_flags(text: str) -> list[str]:
    """Names of the red flags mentioned in this text (empty if none)."""
    return [name for name, rx in _COMPILED if rx.search(text or "")]
