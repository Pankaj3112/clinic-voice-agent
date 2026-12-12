"""Recent demo calls: when, from where, what the caller wanted and how it went.

Usage (on the server): python scripts/calls.py [--hours 48] [--full] [--geo]
  --full  print each transcript
  --geo   look up the city of each caller IP (ip-api.com)
"""

import argparse
import json
import time
from datetime import UTC, datetime

import httpx

from clinic_agent import config
from clinic_agent.store import Store


def city(ip: str) -> str:
    if not ip or ip.startswith(("127.", "10.", "192.168.", "172.")):
        return ip or "?"
    try:
        r = httpx.get(f"http://ip-api.com/json/{ip}?fields=city,country,isp", timeout=5).json()
        return f"{ip} ({r.get('city')}, {r.get('country')}; {r.get('isp')})"
    except Exception:
        return ip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=48)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--geo", action="store_true")
    args = ap.parse_args()
    db = Store(config.DB_PATH).db
    since = time.time() - args.hours * 3600
    calls = db.execute(
        "SELECT call_id, started_at, ended_at, patient_first_name FROM calls WHERE started_at > ? ORDER BY started_at",
        (since,),
    ).fetchall()
    print(f"{len(calls)} calls in the last {args.hours:g} h\n")
    for call_id, started, ended, first in calls:
        r = db.execute("SELECT value FROM call_state WHERE call_id=? AND key='caller_ip'", (call_id,)).fetchone()
        ip = json.loads(r[0]) if r else ""
        when = datetime.fromtimestamp(started, UTC).strftime("%a %d %b %H:%M UTC")
        length = f"{(ended - started) / 60:.1f} min" if ended else "no end recorded"
        tools = [
            f"{t}:{s}"
            for t, s in db.execute(
                "SELECT tool, status FROM audit WHERE call_id=? AND tool != 'note' ORDER BY id", (call_id,)
            )
        ]
        tasks = [k for (k,) in db.execute("SELECT kind FROM tasks WHERE call_id=?", (call_id,))]
        turns = db.execute("SELECT role, text FROM transcript WHERE call_id=? ORDER BY id", (call_id,)).fetchall()
        said = next((t for role, t in turns if role == "user"), "")
        print(f"{when}  {call_id}  {length}  from {city(ip) if args.geo else ip or '?'}")
        print(f"  verified as: {first or '-'}   tasks: {', '.join(tasks) or '-'}")
        print(f"  first words: {said[:120]}")
        print(f"  tools: {' > '.join(tools) or '-'}")
        if args.full:
            for role, text in turns:
                print(f"    {'Nora' if role == 'assistant' else 'Caller'}: {text}")
        print()


if __name__ == "__main__":
    main()
