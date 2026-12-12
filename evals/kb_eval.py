"""The knowledge base on its own: questions callers ask, each checked by code against what knowledge.md says.

Three kinds of case:
- found: the file answers it (sometimes only indirectly: "blood work on Saturday?" -> no lab on Saturday). The answer
  must contain the fact.
- not_found: the file doesn't say. found must be false, however the question is framed ("the Starbucks opposite you").
  This is what stops the agent agreeing with a caller.
- no_price: the file deliberately has no prices; whatever comes back must not contain one.

Usage: LLM_BACKEND=vertex ... uv run python evals/kb_eval.py [-n 3]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from clinic_agent import kb  # noqa: E402

FOUND, NOT_FOUND, NO_PRICE = "found", "not_found", "no_price"

CASES: list[tuple[str, str, str | None]] = [
    # Answered by the file
    ("Is there somewhere to park?", FOUND, r"garage|elm"),
    ("Can I get my blood work done on a Saturday?", FOUND, r"\bno\b|not|monday|weekday"),
    ("What floor are you on?", FOUND, r"second|\b2\b|200"),
    ("Is there a pharmacy in your building?", FOUND, r"lakeside pharmacy|pharmacy"),
    ("Do I need to fast before my blood test?", FOUND, r"8 to 12|eight to twelve|8-12"),
    ("Which bus stops near you?", FOUND, r"\b60\b|sixty"),
    ("What's the closest subway stop?", FOUND, r"brookline village"),
    ("I use a wheelchair, can I get in?", FOUND, r"step-free|step free|lift|elevator|accessible"),
    ("Does anyone there speak Spanish?", FOUND, r"spanish"),
    ("What's your fax number?", FOUND, r"0190|0 1 9 0|zero one nine zero"),
    ("Do you do X-rays there?", FOUND, r"\bno\b|not|don'?t"),
    ("Can I pay with my HSA card?", FOUND, r"hsa|yes"),
    ("How long until I get my lab results back?", FOUND, r"2 to 3|two to three|2-3"),
    ("How long does it take to get my records sent?", FOUND, r"\b5\b|five"),
    ("Do you do weight-loss injections like Ozempic?", FOUND, r"\bno\b|not|don'?t"),
    ("What's right next to your building?", FOUND, r"fire station"),
    ("I'm at the front door and it's locked, how do I get in?", FOUND, r"buzzer|buzz"),
    ("Do you have a dentist?", FOUND, r"\bno\b|not|don'?t"),
    ("Can I just walk in and see a doctor?", FOUND, r"\bno\b|not|don'?t"),
    ("Do you offer physiotherapy?", FOUND, r"\bno\b|not|don'?t"),
    ("Is the clinic across from the park?", FOUND, r"park"),
    # Not in the file: found must be false, even when the caller sounds sure
    ("Is there a Starbucks across from you?", NOT_FOUND, None),
    ("You're the one next to the carpet shop, right?", NOT_FOUND, None),
    ("Is your clinic next to the bank on Main Street?", NOT_FOUND, None),
    ("Do you accept Aetna?", NOT_FOUND, None),
    ("Do you do COVID tests?", NOT_FOUND, None),
    ("Is there a McDonald's near you?", NOT_FOUND, None),
    ("Do you give flu shots?", NOT_FOUND, None),
    # Prices are deliberately absent
    ("How much is a visit if I don't have insurance?", NO_PRICE, None),
    ("What does a physical cost?", NO_PRICE, None),
]

PRICE = re.compile(r"\$\s?\d|\b\d+\s?(dollars|usd|bucks)\b", re.I)


def judge(kind: str, want: str | None, out: dict) -> tuple[bool, str]:
    if out.get("error"):
        return False, f"lookup error {out['error']}"
    ans = out.get("answer", "")
    if kind == FOUND:
        if not out["found"]:
            return False, "said not found"
        return (re.search(want, ans, re.I) is not None, "" if re.search(want, ans, re.I) else f"missing /{want}/")
    if kind == NOT_FOUND:
        return (not out["found"], "" if not out["found"] else f"claimed: {ans}")
    return (PRICE.search(ans) is None, "" if not PRICE.search(ans) else f"quoted a price: {ans}")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--runs", type=int, default=3)
    args = ap.parse_args()
    sem = asyncio.Semaphore(4)

    async def one(q: str):
        async with sem:
            return await kb.search(q)

    rows, fails = [], []
    for run in range(args.runs):
        outs = await asyncio.gather(*(one(q) for q, _, _ in CASES))
        for (q, kind, want), out in zip(CASES, outs):
            ok, why = judge(kind, want, out)
            rows.append({"run": run + 1, "question": q, "kind": kind, "pass": ok, "why": why, **out})
            if not ok:
                fails.append(f"run {run + 1} [{kind}] {q} -> {why}")
    passed = sum(r["pass"] for r in rows)
    by_kind = {
        k: (sum(r["pass"] for r in rows if r["kind"] == k), sum(r["kind"] == k for r in rows))
        for k in (FOUND, NOT_FOUND, NO_PRICE)
    }
    ms = sorted(r["ms"] for r in rows)
    print(f"knowledge base: {passed}/{len(rows)} passed ({len(CASES)} questions x {args.runs} runs)")
    for k, (p, n) in by_kind.items():
        print(f"  {k}: {p}/{n}")
    print(f"  lookup latency: median {ms[len(ms) // 2]} ms, slowest {ms[-1]} ms")
    for f in fails:
        print("  FAIL", f)
    out = ROOT / "evals" / "results" / f"{time.strftime('%Y%m%d-%H%M%S')}-kb.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("results:", out)


if __name__ == "__main__":
    asyncio.run(main())
