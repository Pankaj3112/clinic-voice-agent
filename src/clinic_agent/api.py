"""Clinic API: the only thing that talks to the EHR. The voice worker calls tools here over HTTP.

Also serves the demo page (voice call + live clinic calendar + tool log) and mints LiveKit tokens.

Run: uv run uvicorn clinic_agent.api:app --port 8791
"""

from __future__ import annotations

import inspect
import os
import secrets
import time
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, timeutil
from .ehr import EHRError, FhirEHR
from .service import Receptionist
from .store import Store

STATIC = Path(__file__).parent / "static"
store = Store()
ehr = FhirEHR()
desk = Receptionist(ehr, store)

app = FastAPI(title="clinic-voice-agent", docs_url="/docs", redoc_url=None)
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


class CallStart(BaseModel):
    call_id: str | None = None


@app.post("/api/calls")
async def start_call(body: CallStart) -> dict:
    call_id = body.call_id or "call-" + secrets.token_hex(4)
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


@app.post("/api/calls/{call_id}/end")
async def end_call(call_id: str) -> dict:
    store.end_call(call_id)
    return {"ok": True}


@app.post("/api/calls/{call_id}/tools/{name}")
async def call_tool(call_id: str, name: str, body: ToolCall) -> dict:
    if name not in TOOLS:
        raise HTTPException(404, f"unknown tool {name}")
    if not store.call(call_id):
        raise HTTPException(404, "unknown call")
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


@app.post("/api/calls/{call_id}/transcript")
async def add_transcript(call_id: str, body: dict) -> dict:
    store.add_transcript(call_id, body.get("role", ""), body.get("text", ""))
    return {"ok": True}


@app.post("/api/calls/{call_id}/note")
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
async def dashboard(call_id: str | None = None, day: str | None = None) -> dict:
    call_id = call_id or store.latest_call()
    d = date.fromisoformat(day) if day else timeutil.now().date()
    while not timeutil.is_open_day(d):
        d += timedelta(days=1)
    start = datetime.combine(d, dtime(0), config.CLINIC_TZ)
    docs = await ehr.practitioners()
    sched = await ehr._schedule_map()
    try:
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
        r, appts = [], []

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
    by_slot = {}
    for a in appts:
        pid = patient_of(a)
        for s in a.get("slot", []):
            by_slot[s["reference"].split("/")[1]] = {
                "patient": pid,
                "name": (_names or {}).get(pid, ""),
                "id": a["id"],
                "type": (a.get("appointmentType") or {}).get("text", ""),
            }
    log = store.audit_log(call_id, 50) if call_id else []
    mine = {a["result"].get("appointment_id") for a in log if a["result"].get("appointment_id")}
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
                "mine": (by_slot.get(s["id"]) or {}).get("id") in mine,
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
        "tasks": store.tasks(10),
        "call_tasks": store.call_tasks(call_id) if call_id else [],
    }


# ---- demo page + LiveKit tokens -----------------------------------------------------------------
@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": True}


@app.post("/api/session")
async def create_session(req: Request) -> dict:
    from livekit import api as lkapi

    room = "clinic-" + secrets.token_hex(4)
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
    return {"url": os.environ["LIVEKIT_URL"], "token": token, "room": room, "max_call_seconds": config.MAX_CALL_SECONDS}
