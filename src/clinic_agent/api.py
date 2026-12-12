"""Clinic API: the only thing that talks to the EHR. The voice worker calls tools here over HTTP.

Also serves the demo page (voice call + live clinic calendar + tool log) and mints LiveKit tokens.

Run: uv run uvicorn clinic_agent.api:app --port 8791
"""

from __future__ import annotations

import inspect
import logging
import os
import re
import secrets
import time
from collections import defaultdict, deque
from datetime import date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, security, timeutil
from .ehr import EHRError, FhirEHR
from .service import ClinicService
from .store import Store

log = logging.getLogger(__name__)
SEEDED = re.compile(r"p\d+$")  # patient ids made by scripts/seed.py
STATIC = Path(__file__).parent / "static"
store = Store()
ehr = FhirEHR()
desk = ClinicService(ehr, store)

app = FastAPI(title="clinic-voice-agent", docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

# Tools the LLM may call. Some get `ctx` from the worker's code, never from the LLM: the read-back and the caller's
# reply (writes), and everything the caller said (argument grounding).
TOOLS = {
    "find_patient",
    "new_patient",
    "get_appointments",
    "find_slots",
    "check_insurance",
    "book",
    "cancel",
    "reschedule",
    "request_refill",
    "search_knowledge_base",
    "handoff",
    "red_flag",
}  # red_flag is called by the worker's code, never offered to the model
WRITES = {"book", "cancel", "reschedule", "request_refill"}  # need a read-back and a yes
TAKES_CTX = WRITES | {"find_patient", "new_patient", "find_slots", "check_insurance", "handoff"}


class ToolCall(BaseModel):
    args: dict = {}
    ctx: dict = {}  # filled by worker code, never by the LLM: {"readback", "reply", "turn"}


def worker_only(req: Request) -> None:
    if not security.is_worker(req.headers.get("authorization"), req.client.host if req.client else None):
        raise HTTPException(401, "worker token required")


def open_call(call_id: str) -> dict:
    call = store.call(call_id)
    if not call:
        raise HTTPException(404, "unknown call")
    if call["ended_at"]:
        raise HTTPException(409, "call has ended")
    return call


class CallStart(BaseModel):
    call_id: str | None = None


@app.post("/api/calls", dependencies=[Depends(worker_only)])
async def start_call(body: CallStart) -> dict:
    call_id = body.call_id or "call-" + secrets.token_hex(4)
    if store.call(call_id):
        raise HTTPException(409, "call id already used")
    store.start_call(call_id)
    try:
        doctors = await desk.doctors_block()
        names = [n.split()[-1] for n in (await ehr.practitioners()).values()]
    except EHRError:
        doctors, names = "", []
    # The per-call facts that go into the prompt (dynamic variables): date calendar, clinic directory, doctors.
    context = "\n\n".join(
        x for x in (timeutil.calendar_block(), desk.directory_block(), doctors, desk.visit_types_block()) if x
    )
    # Words speech-to-text should expect on this clinic's calls (the doctors' names).
    return {"call_id": call_id, "context": context, "clinic": config.CLINIC_NAME, "keyterms": names}


@app.post("/api/calls/{call_id}/end", dependencies=[Depends(worker_only)])
async def end_call(call_id: str) -> dict:
    store.end_call(call_id)
    return {"ok": True}


@app.post("/api/calls/{call_id}/tools/{name}", dependencies=[Depends(worker_only)])
async def call_tool(call_id: str, name: str, body: ToolCall) -> dict:
    if name not in TOOLS:
        raise HTTPException(404, f"unknown tool {name}")
    open_call(call_id)
    t = time.perf_counter()
    args = dict(body.args)
    fn = getattr(desk, name)
    kwargs = {**args, **({"ctx": body.ctx} if name in TAKES_CTX else {})}
    try:
        inspect.signature(fn).bind(call_id, **kwargs)  # only the arguments are checked here: a TypeError raised
    except TypeError as e:  # inside a tool is a bug and must not look like bad input
        result = {"status": "bad_input", "message": f"Wrong arguments: {e}"}
    else:
        try:
            result = await fn(call_id, **kwargs)
        except EHRError as e:
            result = {
                "status": "ehr_error",
                "message": "The clinic system isn't responding. Don't claim anything "
                "changed; offer a callback from the front desk (handoff).",
                "detail": str(e),
            }
        except Exception:
            log.exception("tool %s failed", name)  # a bug: the model gets the same safe answer, never a stack trace
            result = {
                "status": "error",
                "message": "Something went wrong on our side. Don't claim anything changed; "
                "offer a callback from the front desk (handoff).",
            }
    ms = round((time.perf_counter() - t) * 1000)
    # Audit: who (call), what (tool + args), result, how long. The classifier verdict is kept for writes.
    logged_args = {
        **args,
        **(
            {
                "confirmation": {k: body.ctx.get(k) for k in ("readback", "reply")},
                "classifier": body.ctx.get("classifier"),
            }
            if name in WRITES
            else {}
        ),
    }
    store.audit(call_id, name, logged_args, result, ms)
    return {**result, "ms": ms}


@app.post("/api/calls/{call_id}/transcript", dependencies=[Depends(worker_only)])
async def add_transcript(call_id: str, body: dict) -> dict:
    open_call(call_id)
    store.add_transcript(call_id, body.get("role", ""), body.get("text", ""))
    return {"ok": True}


@app.post("/api/calls/{call_id}/note", dependencies=[Depends(worker_only)])
async def add_note(call_id: str, body: dict) -> dict:
    """What code put in the model's context (a per-turn note, or the context size at call start): shown in the
    dashboard's log so you can see what the model saw, not only what it did."""
    store.audit(
        call_id, "note", {k: v for k, v in body.items() if k != "kind"}, {"status": body.get("kind", "note")}, 0
    )
    return {"ok": True}


# ---- dashboard data ---------------------------------------------------------------------------
_names: dict | None = None


@app.get("/api/dashboard")
async def dashboard(call_id: str | None = None, key: str | None = None, day: str | None = None) -> dict:
    # A browser sees only the call it started: the view key comes from /api/session.
    if call_id and not security.can_view(call_id, key):
        call_id = None
    try:
        d = date.fromisoformat(day) if day else timeutil.now().date()
    except ValueError:
        raise HTTPException(400, "day must be YYYY-MM-DD") from None
    while not timeutil.is_open_day(d):
        d += timedelta(days=1)
    start = datetime.combine(d, dtime(0), config.CLINIC_TZ)
    try:
        docs = await ehr.practitioners()
        sched = await ehr._schedule_map()
        r = await ehr._search(
            "/Slot",
            {
                "start": [f"ge{start.isoformat()}", f"lt{(start + timedelta(days=1)).isoformat()}"],
                "_sort": "start",
                "_count": 200,
            },
        )
        appts = await ehr._search(
            "/Appointment",
            {
                "date": [f"ge{start.isoformat()}", f"lt{(start + timedelta(days=1)).isoformat()}"],
                "status": "booked",
                "_count": 200,
            },
        )
    except EHRError:
        docs, sched, r, appts = {}, {}, [], []

    # Staff view: show who each booking is for (first name + last initial), like a front-desk calendar.
    def patient_of(a: dict) -> str:
        return next(
            (
                x["actor"]["reference"].split("/")[1]
                for x in a.get("participant", [])
                if x["actor"]["reference"].startswith("Patient/")
            ),
            "",
        )

    global _names
    if _names is None or any(patient_of(a) not in _names for a in appts):  # reload when a call registered someone
        try:
            _names = {
                p["id"]: " ".join(
                    filter(
                        None,
                        [
                            " ".join((p.get("name") or [{}])[0].get("given", [])),
                            ((p.get("name") or [{}])[0].get("family", "") or "")[:1] + ".",
                        ],
                    )
                )
                for p in await ehr._search("/Patient", {"_count": 500})
            }
        except EHRError:
            _names = {}
    log = store.audit_log(call_id, 50) if call_id else []
    mine = {a["result"].get("appointment_id") for a in log if a["result"].get("appointment_id")}
    by_slot = {}
    for a in appts:
        pid = patient_of(a)
        # Names only for the seeded fake patients (ids p01...) and this call's own bookings: someone who registers on
        # the public demo is never shown to other visitors.
        shown = SEEDED.match(pid) or a["id"] in mine
        for s in a.get("slot", []):
            by_slot[s["reference"].split("/")[1]] = {
                "name": (_names or {}).get(pid, "") if shown else "",
                "mine": a["id"] in mine,
                "type": (a.get("appointmentType") or {}).get("text", ""),
            }
    cols: dict[str, list] = {name: [] for name in docs.values()}
    for s in r:
        doc = docs.get(sched.get(s["schedule"]["reference"].split("/")[1], ""), "?")
        st = timeutil.parse(s["start"])
        cols.setdefault(doc, []).append(
            {
                "time": f"{st:%H:%M}",
                "status": s["status"],
                "slot": s["id"],
                "appt": by_slot.get(s["id"]),
                "mine": (by_slot.get(s["id"]) or {}).get("mine", False),
            }
        )
    return {
        "day": d.isoformat(),
        "day_label": f"{d:%A %-d %B}",
        "call_id": call_id,
        "call_started": (store.call(call_id) or {}).get("started_at") if call_id else None,
        "calendar": cols,
        "log": log,
        "transcript": store.transcript(call_id) if call_id else [],
        "call_tasks": store.call_tasks(call_id) if call_id else [],
    }


# ---- demo page + LiveKit tokens -----------------------------------------------------------------
@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": True}


_sessions_by_ip: dict[str, deque] = defaultdict(deque)
_sessions_today: deque = deque()
START_GRACE_SECONDS = 90  # the join token lasts 60 s, so a call that hasn't started by now never will
_rooms: dict[str, float] = {}  # sessions handed out: room -> time, until the call ends or could no longer be running


def _admit(ip: str) -> float:
    """Each call costs speech-to-text, TTS and LLM time: cap calls per IP, per day and at once."""
    now = time.time()
    for q, window in ((_sessions_by_ip[ip], 3600), (_sessions_today, 86400)):
        while q and q[0] < now - window:
            q.popleft()
    if len(_sessions_by_ip[ip]) >= config.CALLS_PER_IP_PER_HOUR or len(_sessions_today) >= config.CALLS_PER_DAY:
        raise HTTPException(429, "The demo's call limit is reached for now. Please try again later.")
    for room, at in list(_rooms.items()):
        call = store.call(room)
        never_started = call is None and at < now - START_GRACE_SECONDS
        if never_started or at < now - config.MAX_CALL_SECONDS - 60 or (call or {}).get("ended_at"):
            del _rooms[room]
    if len(_rooms) >= config.MAX_CONCURRENT_CALLS:  # counted when the session is handed out, not when the call starts
        raise HTTPException(429, "Nora is on other calls right now. Please try again in a few minutes.")
    _sessions_by_ip[ip].append(now)
    _sessions_today.append(now)
    return now


@app.post("/api/session")
async def create_session(req: Request) -> dict:
    from livekit import api as lkapi

    at = _admit(req.client.host if req.client else "")  # behind a proxy, uvicorn --proxy-headers sets the client
    room = "clinic-" + secrets.token_hex(4)
    _rooms[room] = at
    store.set_state(room, "caller_ip", req.client.host if req.client else "")  # who tried the demo, for the owner
    token = (
        lkapi.AccessToken()
        .with_identity("caller-" + secrets.token_hex(3))
        .with_name("Caller")
        .with_ttl(timedelta(seconds=60))
        .with_grants(
            lkapi.VideoGrants(room_join=True, room=room, can_publish=True, can_subscribe=True, can_publish_data=True)
        )
        .with_room_config(
            lkapi.RoomConfiguration(
                agents=[lkapi.RoomAgentDispatch(agent_name=config.AGENT_NAME)], empty_timeout=30, departure_timeout=5
            )
        )
        .to_jwt()
    )
    return {
        "url": os.environ["LIVEKIT_URL"],
        "token": token,
        "room": room,
        "key": security.view_key(room),
        "max_call_seconds": config.MAX_CALL_SECONDS,
    }
