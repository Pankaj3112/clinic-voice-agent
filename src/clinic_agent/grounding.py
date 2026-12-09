"""Argument grounding: values the agent passes to a tool must appear in what the caller actually said. v3: the date
of birth and phone for find_patient (stops the model filling in a birthday the caller never gave, finding 4). v5: the
medicine and pharmacy for a refill, and every phone or fax number the caller gave must reach the front-desk ticket.

Lenient on purpose: it only asks "were these numbers said somewhere?", in digits ("3/14/1990", "March 14th 1990")
or words ("march fourteenth nineteen ninety", "nineteen eighty five", "eight five seven, five five five...")."""

from __future__ import annotations

import difflib
import re
from datetime import date

UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
UNITS["oh"] = 0
ORDINALS = {w: i + 1 for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth eleventh "
                                           "twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth "
                                           "nineteenth".split())}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
        "twentieth": 20, "thirtieth": 30}
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+|\d+", text.lower().replace("-", " "))


def _small(tok: str) -> int | None:
    return UNITS.get(tok, ORDINALS.get(tok))


def numbers(text: str) -> set[int]:
    """Every number said in the text: digit runs, and runs of number words (incl. spoken years)."""
    out: set[int] = set()
    toks = _tokens(text)
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.isdigit():
            out.add(int(t))
            i += 1
            continue
        groups: list[int] = []  # 0-99 chunks, e.g. "nineteen eighty five" -> [19, 85]
        total, big = 0, False
        while i < len(toks):
            t = toks[i]
            if t in TENS:
                v = TENS[t]
                ordinal = t.endswith("ieth")
                if not ordinal and i + 1 < len(toks) and (u := _small(toks[i + 1])) is not None and 0 < u < 10:
                    v += u
                    i += 1
                    ordinal = toks[i] in ORDINALS
                groups.append(v)
                if ordinal and not big:  # "thirtieth" / "twenty first" ends a number
                    i += 1
                    break
            elif (v := _small(t)) is not None:
                groups.append(v)
                if t in ORDINALS and not big:  # an ordinal ends a number ("fourth" | "two thousand one")
                    i += 1
                    break
            elif t in ("hundred", "thousand") and groups:
                mult = 100 if t == "hundred" else 1000
                out.update(groups[:-1])  # "fourth two thousand": only "two" is multiplied
                total += groups[-1] * mult
                groups, big = [], True
            elif t == "and" and big:
                pass
            else:
                break
            i += 1
        if big:
            out.add(total + sum(groups))
        for a, b in zip(groups, groups[1:]):
            if 10 <= a <= 20 and b >= 10:
                out.add(a * 100 + b)  # "nineteen eighty five"
        out.update(groups)
        if not groups and not big:
            i += 1
    return out


def said_date(text: str, d: date) -> bool:
    nums = numbers(text)
    low = text.lower()
    month = MONTHS[d.month - 1]
    month_said = bool(re.search(rf"\b{month[:3]}", low)) or d.month in nums
    return d.year in nums and d.day in nums and month_said


def _digit_stream(text: str) -> str:
    """The text's spoken or written digits, in order ("eight fifty seven" -> "857")."""
    out, toks = [], _tokens(text)
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.isdigit():
            out.append(t)
        elif t in TENS:
            nxt = UNITS.get(toks[i + 1]) if i + 1 < len(toks) else None
            if nxt is not None and 0 < nxt < 10:
                out.append(str(TENS[t] + nxt))
                i += 1
            else:
                out.append(str(TENS[t]))
        elif t in UNITS:
            out.append(str(UNITS[t]))
        elif t == "double" and i + 1 < len(toks) and toks[i + 1] in UNITS and UNITS[toks[i + 1]] < 10:
            out.append(str(UNITS[toks[i + 1]]) * 2)
            i += 1
        i += 1
    return "".join(out)


def said_phone(turns: list[str], phone: str) -> bool:
    want = re.sub(r"\D", "", phone)[-7:]
    return len(want) == 7 and any(want in _digit_stream(t) for t in turns)


def phone_numbers(text: str) -> list[str]:
    """Phone or fax numbers said in one turn: runs of 10+ spoken or written digits ("six one seven, 555 0199")."""
    out, run = [], []
    toks = _tokens(text)
    for i, t in enumerate(toks):
        if t.isdigit() or t in UNITS or t in TENS or t == "double":
            run.append(t)
            continue
        if run:
            out.append(_digit_stream(" ".join(run)))
            run = []
    if run:
        out.append(_digit_stream(" ".join(run)))
    return [d[-10:] for d in out if len(d) >= 10]


def similar(a: str, b: str) -> bool:
    """Same word, allowing small speech-to-text misspellings (4+ letters)."""
    return a == b or (len(a) >= 4 and len(b) >= 4 and difflib.SequenceMatcher(None, a, b).ratio() >= 0.8)


def said_words(turns: list[str], phrase: str) -> bool:
    """Were the words of `phrase` (a medicine, a pharmacy) said by the caller? Loose, for speech-to-text spellings:
    every word of 3+ letters must be close to a word the caller said ("lisinopril" vs "lisinoprill")."""
    said = {w for t in turns for w in re.findall(r"[a-z]+", t.lower())}
    words = [w for w in re.findall(r"[a-z]+", phrase.lower()) if len(w) >= 3 and w not in ("the", "and", "one")]
    return bool(words) and all(any(similar(w, s) for s in said) for w in words)
