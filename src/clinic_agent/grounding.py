"""Argument grounding: values the agent passes to a tool must appear in what the caller said.

Lenient on purpose: it only asks "was this said somewhere?", in digits ("3/14/1990", "March 14th 1990") or words
("march fourteenth nineteen ninety", "eight five seven, five five five...")."""

from __future__ import annotations

import difflib
import re
from datetime import date

UNITS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen".split()
    )
}
UNITS["oh"] = 0
ORDINALS = {
    w: i + 1
    for i, w in enumerate(
        "first second third fourth fifth sixth seventh eighth ninth tenth eleventh "
        "twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth "
        "nineteenth".split()
    )
}
TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "twentieth": 20,
    "thirtieth": 30,
}
MONTHS = ("january february march april may june july august september october november december").split()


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
        for j, (a, b) in enumerate(zip(groups, groups[1:], strict=False)):
            if 10 <= a <= 20 and b >= 10:
                out.add(a * 100 + b)  # "nineteen eighty five"
            elif 10 <= a <= 20 and b == 0 and j + 2 < len(groups) and groups[j + 2] < 10:
                out.add(a * 100 + groups[j + 2])  # "twenty oh one"
        out.update(groups)
        if not groups and not big:
            i += 1
    return out


def said_date(text: str, d: date) -> bool:
    nums = numbers(text)
    low = text.lower()
    month = MONTHS[d.month - 1]
    month_said = bool(re.search(rf"\b{month[:3]}", low)) or d.month in nums
    # A two-digit year ("3/14/90", "March fourteenth, ninety") only when no full year was said, and not when the
    # number is just the day ("12/19/1970" doesn't ground 2019-12-19).
    four_digit = any(n >= 1000 for n in nums)
    year_said = d.year in nums or (not four_digit and d.year % 100 in nums and d.year % 100 != d.day)
    return year_said and d.day in nums and month_said


def spoken_digits(text: str) -> str:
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
    """Did the caller give this number (and not correct it away)? Whole 10-digit numbers are compared with the
    area code; a 7-digit number only with what the caller said without one."""
    want = re.sub(r"\D", "", phone)
    want = want[-10:] if len(want) >= 10 else want
    if len(want) == 10:
        return want in numbers_given(turns)
    return len(want) == 7 and any(want in spoken_digits(t) for t in turns)


_HARD_STOP = re.compile(r"[;?!/:]|\.(?!\d)")  # sentence ends, dates (12/10/2026) and times (9:30) aren't phone numbers
_OPENS_WITH_CORRECTION = re.compile(
    r"\W*((oh|um|uh|ah|oops)\W+)?(no|sorry|actually|wait|oops|i mean|correction|my mistake"
    r"|my bad)\b",
    re.I,
)
_CORRECTION = re.compile(r"\b(sorry|no wait|wait|i mean|actually|correction|not that|scratch that)\b|^\s*no\b", re.I)


def _digit_groups(segment: str) -> list[list[str]]:
    """Runs of consecutive number tokens in a segment, each token turned into its digits."""
    runs, run = [], []
    for t in _tokens(segment):
        if t.isdigit() or t in UNITS or t in TENS or t == "double":
            run.append(t)
            continue
        if run:
            runs.append(run)
            run = []
    if run:
        runs.append(run)
    out = []
    for run in runs:
        groups, i = [], 0
        while i < len(run):  # keep "fifty seven" / "double five" as one group, like spoken_digits does
            if run[i] in TENS and i + 1 < len(run) and 0 < UNITS.get(run[i + 1], 0) < 10 or run[i] == "double":
                groups.append(spoken_digits(" ".join(run[i : i + 2])))
                i += 2
            else:
                groups.append(spoken_digits(run[i]))
                i += 1
        out.append([g for g in groups if g])
    return out


def phone_numbers(text: str) -> list[str]:
    """Phone or fax numbers said in one turn, in order: 10 digits made of whole spoken groups ("six one seven,
    555 0199",
    "1 800 555 0199" -> 8005550199). A run of digits that can't be cut into exactly 10 at group boundaries (a date of
    birth, "12 10 2026") isn't a phone number. If the caller corrects themselves ("0198, sorry, 0199"), only the
    corrected number is kept."""
    found: list[str] = []
    for segment in _HARD_STOP.split(text or ""):
        corrected = bool(_CORRECTION.search(segment))
        for groups in _digit_groups(segment):
            i = 0
            while i < len(groups):
                total, j = 0, i
                while j < len(groups) and total < 10:
                    total += len(groups[j])
                    j += 1
                if total == 10:
                    found.append("".join(groups[i:j]))
                    i = j
                else:
                    i += 1
        if corrected and len(found) >= 2 and found[-1][:3] == found[-2][:3]:
            found.pop(-2)  # "617 555 0198, sorry, 617 555 0199"
    return found


def numbers_given(turns: list[str]) -> list[str]:
    """Every phone or fax number the caller gave over the call, minus ones they corrected: a later turn that opens with
    a correction ("no, it's ...", "oh sorry, 617 555 0199") replaces the number from the turn before when both share
    the area code. "No, call me back on 857 ..." after a 617 fax number is a second number, and both are kept."""
    out: list[str] = []
    for t in turns:
        nums = phone_numbers(t)
        if nums and out and _OPENS_WITH_CORRECTION.match(t) and nums[0][:3] == out[-1][:3]:
            out.pop()
        out.extend(n for n in nums if n not in out)
    return out


_GENERIC = {
    "the",
    "and",
    "one",
    "pharmacy",
    "drugstore",
    "store",
    "street",
    "road",
    "avenue",
    "ave",
    "drive",
    "lane",
    "boulevard",
    "plaza",
    "center",
    "centre",
    "near",
    "next",
    "with",
    "its",
    "that",
}


def similar(a: str, b: str) -> bool:
    """Same word, allowing small speech-to-text misspellings (4+ letters)."""
    return a == b or (len(a) >= 4 and len(b) >= 4 and difflib.SequenceMatcher(None, a, b).ratio() >= 0.8)


def same_drug(a: str, b: str) -> bool:
    """Stricter than similar(): a refusal must not fire on a different medicine (hydrocortisone vs hydrocodone, 0.8)."""
    return a == b or (
        len(a) >= 5
        and a[:3] == b[:3]
        and abs(len(a) - len(b)) <= 2
        and difflib.SequenceMatcher(None, a, b).ratio() >= 0.85
    )


def _words(text: str) -> list[str]:
    """Words, with spelled-out letters joined back up ("t-i-z-a-n-i-d-i-n-e", "T I Z A N I D I N E")."""
    text = re.sub(r"\b([a-z])(?:[\s.-]+)(?=[a-z]\b)", r"\1", text.lower())
    return re.findall(r"[a-z0-9]+", text)


def said_name(turns: list[str], name: str) -> bool:
    """Was every part of this name said (or spelled) by the caller? Allows speech-to-text near misses ("Sha",
    "Shah")."""
    said = {w for t in turns for w in _words(t)}
    parts = [w for w in _words(name) if len(w) >= 2]
    return bool(parts) and all(
        any(w == s or difflib.SequenceMatcher(None, w, s).ratio() >= 0.75 for s in said) for w in parts
    )


def said_words(turns: list[str], phrase: str) -> bool:
    """Were the words of `phrase` (a medicine, a pharmacy) said by the caller? Loose, for speech-to-text spellings:
    every distinctive word must be close to a word the caller said ("lisinopril" vs "lisinoprill"). Generic words
    ("pharmacy", "street") don't count either way, so "Walgreens on Beacon Street" matches "the Walgreens on Beacon"."""
    said = {w for t in turns for w in _words(t)}
    words = [w for w in _words(phrase) if (len(w) >= 3 or any(c.isdigit() for c in w)) and w not in _GENERIC]
    return bool(words) and all(any(similar(w, s) for s in said) for w in words)


def local_numbers(turns: list[str]) -> list[str]:
    """Seven-digit numbers said without an area code ("555 0192"): whole groups of three then four digits that aren't
    the end of a ten-digit number the caller gave. Nobody can call them back without the area code."""
    full = numbers_given(turns)
    found: list[str] = []
    for turn in turns:
        for segment in _HARD_STOP.split(turn or ""):
            for groups in _digit_groups(segment):
                for i in range(len(groups) - 1):
                    if len(groups[i]) == 3 and len(groups[i + 1]) == 4:
                        n = groups[i] + groups[i + 1]
                        before = "".join(groups[max(0, i - 1) : i])
                        if len(before) != 3 and not any(f.endswith(n) for f in full) and n not in found:
                            found.append(n)
    return found
