"""Fill the local FHIR server with a fake clinic: 3 doctors, their schedules, 30-minute slots for the next
14 days, ~20 fake patients and a few existing appointments. All data is made up.

Tricky cases on purpose:
- two different patients named Maria Garcia with the same date of birth (needs a phone to tell apart)
- Siobhan O'Neill (speech-to-text will misspell it)
- Priya Shah has an appointment tomorrow-ish to reschedule
- Olivia Davis has one later today (inside the 24-hour cutoff: can't be changed by phone)
- Dr. Mehta also works Saturday mornings; the others don't

Usage: uv run python scripts/seed.py [--reset]
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clinic_agent import config, timeutil  # noqa: E402

TAG = {"system": "urn:clinic-voice-agent", "code": "demo-seed"}

DOCTORS = [
    ("mehta", "Anita", "Mehta"),
    ("carter", "James", "Carter"),
    ("alvarez", "Sofia", "Alvarez"),
]
# What each doctor does, stored in the EHR as a FHIR PractitionerRole (specialty is standard FHIR; the visit types
# and ages they see are extensions). key -> (specialty, visit types, min age, max age)
ROLES = {
    "mehta": (
        "Family medicine, adults",
        ["new patient", "sick visit", "follow-up", "chronic care", "annual physical"],
        18,
        120,
    ),
    "carter": (
        "Internal medicine, adults",
        ["new patient", "sick visit", "follow-up", "annual physical", "lab review"],
        18,
        120,
    ),
    "alvarez": (
        "Pediatrics and women's health",
        ["new patient", "sick visit", "follow-up", "well-child", "women's health"],
        0,
        120,
    ),
}
WORKS_SATURDAY = {"mehta"}
EXT = "urn:clinic-voice-agent:fhir"

# key, given, family, birthDate, phone, usual doctor
PATIENTS = [
    ("p01", "Priya", "Shah", "1985-04-12", "+1 617 555 0101", "mehta"),
    ("p02", "Maria", "Garcia", "1990-07-21", "+1 617 555 0102", "carter"),
    ("p03", "Maria", "Garcia", "1990-07-21", "+1 857 555 0193", "alvarez"),
    ("p04", "Siobhan", "O'Neill", "1978-11-03", "+1 617 555 0104", "mehta"),
    ("p05", "John", "Smith", "1962-02-14", "+1 617 555 0105", "carter"),
    ("p06", "Wei", "Chen", "1995-09-30", "+1 617 555 0106", "alvarez"),
    ("p07", "Robert", "Johnson", "1950-12-01", "+1 617 555 0107", "mehta"),
    ("p08", "Aisha", "Bello", "2001-05-17", "+1 617 555 0108", "carter"),
    ("p09", "Daniel", "Kowalski", "1988-08-08", "+1 617 555 0109", "alvarez"),
    ("p10", "Emily", "Nguyen", "1993-03-25", "+1 617 555 0110", "mehta"),
    ("p11", "Carlos", "Rivera", "1975-06-11", "+1 617 555 0111", "carter"),
    ("p12", "Hannah", "Schmidt", "1982-01-29", "+1 617 555 0112", "alvarez"),
    ("p13", "Michael", "Brown", "1969-10-10", "+1 617 555 0113", "mehta"),
    ("p14", "Fatima", "Khan", "1998-04-04", "+1 617 555 0114", "carter"),
    ("p15", "Liam", "Murphy", "2005-12-19", "+1 617 555 0115", "alvarez"),
    ("p16", "Grace", "Lee", "1987-07-07", "+1 617 555 0116", "mehta"),
    ("p17", "Arjun", "Patel", "1991-11-23", "+1 617 555 0117", "carter"),
    ("p18", "Olivia", "Davis", "1979-09-15", "+1 617 555 0118", "alvarez"),
    ("p20", "Noah", "Kim", "2019-03-03", "+1 617 555 0120", "alvarez"),  # a child: only Dr. Alvarez sees under-18s
]


def next_weekday(d: date, n: int = 1) -> date:
    while n:
        d += timedelta(days=1)
        if d.weekday() < 5:
            n -= 1
    return d


def slot_times(start_day: date, days: int, saturday: bool):
    for i in range(days):
        d = start_day + timedelta(days=i)
        if d.weekday() == 5 and not saturday:
            continue
        for h1, h2 in config.HOURS.get(d.weekday(), []):
            t = datetime.combine(d, time(h1), config.CLINIC_TZ)
            while t.hour < h2:
                yield t, t + timedelta(minutes=config.SLOT_MINUTES)
                t += timedelta(minutes=config.SLOT_MINUTES)


def tx(entries: list[dict]) -> dict:
    return {"resourceType": "Bundle", "type": "transaction", "entry": entries}


def put(rtype: str, rid: str, body: dict) -> dict:
    body = {"resourceType": rtype, "id": rid, "meta": {"tag": [TAG]}, **body}
    return {"resource": body, "request": {"method": "PUT", "url": f"{rtype}/{rid}"}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="delete earlier demo data first")
    ap.add_argument(
        "--demo-caller",
        action="store_true",
        help="add Elena Novak (born 14 March 1990) with Priya's 9:30 slot, for live demos; evals don't use it",
    )
    args = ap.parse_args()
    # no-cache: HAPI reuses cached search results for ~60 s, which made the reset miss fresh appointments.
    http = httpx.Client(
        base_url=config.FHIR_BASE,
        timeout=120,
        headers={"Content-Type": "application/fhir+json", "Cache-Control": "no-cache"},
    )

    if args.reset:
        # Appointments the agent created carry our idempotency identifier: mark them cancelled. The seed below
        # re-PUTs every slot and seeded appointment, which restores their original state.
        # Patients registered on calls (and their Coverage) can't be deleted while appointments point at them:
        # retire them instead (Patient.active = false, Coverage cancelled); lookups skip inactive patients.
        # Only the ones not retired yet, following every page: after ~500 eval runs one page no longer held them all,
        # and a booking from the previous run survived the reset (eval Fri 11 Dec).
        retire = {
            "Appointment": ("status", "cancelled", {"status": "booked,pending,proposed"}),
            "Patient": ("active", False, {"active": "true"}),
            "Coverage": ("status", "cancelled", {"status": "active"}),
        }
        for rtype, (field, value, live) in retire.items():
            made, url, params = [], f"/{rtype}", {"identifier": f"{config.IDENTIFIER_SYSTEM}|", "_count": 200, **live}
            while url:
                page = http.get(url, params=params).json()
                made += [e["resource"] for e in page.get("entry", [])]
                url = next((ln["url"] for ln in page.get("link", []) if ln.get("relation") == "next"), None)
                params = None
            for x in made:
                if x.get(field) != value:
                    x[field] = value
                    http.put(f"/{rtype}/{x['id']}", json=x).raise_for_status()
            print(f"reset: retired {len(made)} agent-made {rtype} resources")

    entries = []
    for key, given, family in DOCTORS:
        entries.append(
            put(
                "Practitioner",
                f"dr-{key}",
                {
                    "name": [{"given": [given], "family": family, "prefix": ["Dr."]}],
                },
            )
        )
        spec, vtypes, lo, hi = ROLES[key]
        entries.append(
            put(
                "PractitionerRole",
                f"role-{key}",
                {
                    "active": True,
                    "practitioner": {"reference": f"Practitioner/dr-{key}"},
                    "specialty": [{"text": spec}],
                    "extension": [{"url": f"{EXT}/visit-type", "valueString": v} for v in vtypes]
                    + [{"url": f"{EXT}/min-age", "valueInteger": lo}, {"url": f"{EXT}/max-age", "valueInteger": hi}],
                },
            )
        )
        entries.append(
            put(
                "Schedule",
                f"sched-{key}",
                {
                    "active": True,
                    "actor": [{"reference": f"Practitioner/dr-{key}"}],
                    "comment": f"Dr. {family}'s clinic calendar",
                },
            )
        )
    patients = PATIENTS + (
        [("p19", "Elena", "Novak", "1990-03-14", "+1 617 555 0119", "mehta")] if args.demo_caller else []
    )
    for key, given, family, dob, phone, doc in patients:
        entries.append(
            put(
                "Patient",
                key,
                {
                    "active": True,
                    "name": [{"given": [given], "family": family}],
                    "birthDate": dob,
                    "telecom": [{"system": "phone", "value": phone, "use": "mobile"}],
                    "generalPractitioner": [{"reference": f"Practitioner/dr-{doc}"}],
                },
            )
        )
    r = http.post("/", json=tx(entries))
    r.raise_for_status()
    print("people + schedules:", len(entries))

    today = timeutil.now().date()
    slot_entries = []
    slots: dict[tuple[str, datetime], str] = {}
    for key, _, _ in DOCTORS:
        for s, e in slot_times(today, config.BOOKING_HORIZON_DAYS + 7, key in WORKS_SATURDAY):
            sid = f"slot-{key}-{s:%Y%m%d%H%M}"
            slots[(key, s)] = sid
            slot_entries.append(
                put(
                    "Slot",
                    sid,
                    {
                        "schedule": {"reference": f"Schedule/sched-{key}"},
                        "status": "free",
                        "start": s.isoformat(),
                        "end": e.isoformat(),
                    },
                )
            )
    for i in range(0, len(slot_entries), 300):
        r = http.post("/", json=tx(slot_entries[i : i + 300]))
        r.raise_for_status()
    print("slots:", len(slot_entries))

    d1, d2, d3 = next_weekday(today), next_weekday(today, 2), next_weekday(today, 3)
    tz = config.CLINIC_TZ
    booked = [
        # (appointment id, patient, doctor, start, visit type)
        (
            "appt-priya",
            "p01",
            "mehta",
            datetime.combine(d1, time(11, 0) if args.demo_caller else time(9, 30), tz),
            "follow-up",
        ),
        *(
            [("appt-elena", "p19", "mehta", datetime.combine(d1, time(9, 30), tz), "follow-up")]
            if args.demo_caller
            else []
        ),
        ("appt-siobhan", "p04", "mehta", datetime.combine(d2, time(14, 0), tz), "annual physical"),
        ("appt-john-1", "p05", "carter", datetime.combine(d1, time(10, 0), tz), "follow-up"),
        ("appt-john-2", "p05", "carter", datetime.combine(d3, time(15, 30), tz), "lab review"),
        ("appt-maria2", "p02", "carter", datetime.combine(d2, time(9, 0), tz), "follow-up"),
        # Fill Dr. Mehta's whole morning on d3 so "that morning" has nothing free.
        *[
            (f"appt-fill-{h}{m}", "p13", "mehta", datetime.combine(d3, time(h, m), tz), "follow-up")
            for h in (9, 10, 11)
            for m in (0, 30)
        ],
    ]
    if today.weekday() < 5:  # later today, inside the cutoff (evals pin the clock to a weekday at 8 am)
        booked.append(("appt-olivia", "p18", "alvarez", datetime.combine(today, time(16, 0), tz), "follow-up"))
    entries = []
    for aid, pid, doc, start, vtype in booked:
        sid = slots[(doc, start)]
        entries.append(
            put(
                "Slot",
                sid,
                {
                    "schedule": {"reference": f"Schedule/sched-{doc}"},
                    "status": "busy",
                    "start": start.isoformat(),
                    "end": (start + timedelta(minutes=30)).isoformat(),
                },
            )
        )
        entries.append(
            put(
                "Appointment",
                aid,
                {
                    "status": "booked",
                    "appointmentType": {"text": vtype},
                    "start": start.isoformat(),
                    "end": (start + timedelta(minutes=30)).isoformat(),
                    "slot": [{"reference": f"Slot/{sid}"}],
                    "participant": [
                        {"actor": {"reference": f"Patient/{pid}"}, "status": "accepted"},
                        {"actor": {"reference": f"Practitioner/dr-{doc}"}, "status": "accepted"},
                    ],
                },
            )
        )
    r = http.post("/", json=tx(entries))
    r.raise_for_status()
    print("appointments:", len(booked), "| Priya's is", d1, "9:30 with Dr. Mehta")


if __name__ == "__main__":
    main()
