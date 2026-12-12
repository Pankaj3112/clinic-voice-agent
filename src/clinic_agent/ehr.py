"""EHR adapter layer. The agent's tools talk to `EHRAdapter`; each EHR gets one implementation.

Only FHIR R4 is implemented (HAPI FHIR locally). Real EHRs often read over FHIR but book through the
vendor's own scheduling API; that would be another adapter behind the same interface.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

import httpx

from . import config
from .timeutil import parse

log = logging.getLogger(__name__)


class EHRError(Exception):
    """The EHR failed or timed out. The outcome of a write may be unknown."""


def _ok(r: httpx.Response) -> None:
    """Any unexpected FHIR status is an EHRError, which the service turns into "ehr_error" for the caller."""
    if r.status_code >= 400:
        raise EHRError(f"{r.request.method} {r.request.url.path}: HTTP {r.status_code}")


class SlotTaken(Exception):
    """Someone else booked the slot first."""


@dataclass
class Patient:
    id: str
    first_name: str
    last_name: str
    birth_date: str
    phones: list[str] = field(default_factory=list)
    gp_id: str | None = None  # usual doctor (Practitioner id)


@dataclass
class Appointment:
    id: str
    start: datetime
    end: datetime
    practitioner_id: str
    practitioner_name: str
    visit_type: str
    slot_id: str | None
    status: str


@dataclass
class Slot:
    id: str
    start: datetime
    end: datetime
    practitioner_id: str
    practitioner_name: str


class EHRAdapter(Protocol):
    async def patient(self, patient_id: str) -> Patient: ...
    async def patients_by_birth_date(self, birth_date: str) -> list[Patient]: ...
    async def patients_by_last_name(self, last_name: str) -> list[Patient]: ...
    async def upcoming_appointments(self, patient_id: str, after: datetime) -> list[Appointment]: ...
    async def practitioners(self) -> dict[str, str]: ...
    async def roles(self) -> dict[str, dict]: ...
    async def free_slots(self, start: datetime, end: datetime, practitioner_id: str | None) -> list[Slot]: ...
    async def book(self, slot_id: str, patient_id: str, visit_type: str, idempotency_key: str) -> Appointment: ...
    async def cancel(self, appointment_id: str, reason: str) -> None: ...
    async def find_by_key(self, idempotency_key: str) -> Appointment | None: ...
    async def register_patient(
        self, first: str, last: str, birth_date: str, phone: str, carrier: str | None, idempotency_key: str
    ) -> str: ...


class FhirEHR:
    """FHIR R4 adapter. Uses two standard FHIR features for safe writes:
    - optimistic locking on the Slot (If-Match on its version), so two callers can't take the same slot;
    - conditional create on the Appointment (If-None-Exist on our idempotency identifier), so a retry
      can't create a second appointment."""

    def __init__(self, base: str = config.FHIR_BASE, timeout: float = config.FHIR_TIMEOUT_S) -> None:
        self.base = base.rstrip("/")
        self.http = httpx.AsyncClient(
            base_url=self.base,
            timeout=timeout,
            headers={
                "Accept": "application/fhir+json",
                "Content-Type": "application/fhir+json",
                # HAPI reuses cached search results for ~60 s; availability must be fresh.
                "Cache-Control": "no-cache",
            },
        )
        self._practitioners: dict[str, str] | None = None
        self._schedules: dict[str, str] | None = None  # schedule id -> practitioner id
        self._roles: dict[str, dict] | None = None

    async def _req(self, method: str, url: str, **kw) -> httpx.Response:
        try:
            r = await self.http.request(method, url, **kw)
        except httpx.HTTPError as e:
            raise EHRError(f"{method} {url}: {type(e).__name__}") from e
        if r.status_code >= 500:
            raise EHRError(f"{method} {url}: HTTP {r.status_code}")
        return r

    async def _search(self, url: str, params: dict) -> list[dict]:
        out: list[dict] = []
        r = await self._req("GET", url, params=params)
        _ok(r)
        bundle = r.json()
        while True:
            out += [e["resource"] for e in bundle.get("entry", [])]
            nxt = next((x["url"] for x in bundle.get("link", []) if x["relation"] == "next"), None)
            if not nxt or len(out) > 1000:
                return out
            r = await self._req("GET", nxt)
            _ok(r)
            bundle = r.json()

    # ---- reference data ------------------------------------------------------------------------
    async def practitioners(self) -> dict[str, str]:
        if not self._practitioners:
            res = await self._search("/Practitioner", {"_count": 100})
            self._practitioners = {p["id"]: "Dr. " + p["name"][0]["family"] for p in res if p.get("name")}
        return self._practitioners

    async def roles(self) -> dict[str, dict]:
        """What each doctor does (PractitionerRole): practitioner id -> specialty, visit types, ages seen."""
        if not self._roles:
            out = {}
            for r in await self._search("/PractitionerRole", {"active": "true", "_count": 100}):
                pid = r["practitioner"]["reference"].split("/")[1]
                ext = r.get("extension", [])
                out[pid] = {
                    "specialty": ((r.get("specialty") or [{}])[0]).get("text", ""),
                    "visit_types": [e["valueString"] for e in ext if e["url"].endswith("/visit-type")],
                    "min_age": next((e["valueInteger"] for e in ext if e["url"].endswith("/min-age")), 0),
                    "max_age": next((e["valueInteger"] for e in ext if e["url"].endswith("/max-age")), 200),
                }
            self._roles = out
        return self._roles

    async def _schedule_map(self) -> dict[str, str]:
        if not self._schedules:
            res = await self._search("/Schedule", {"_count": 100})
            self._schedules = {s["id"]: s["actor"][0]["reference"].split("/")[1] for s in res}
        return self._schedules

    # ---- patients ------------------------------------------------------------------------------
    @staticmethod
    def _to_patient(p: dict) -> Patient:
        n = (p.get("name") or [{}])[0]
        return Patient(
            id=p["id"],
            first_name=" ".join(n.get("given", [])),
            last_name=n.get("family", ""),
            birth_date=p.get("birthDate", ""),
            phones=[t["value"] for t in p.get("telecom", []) if t.get("system") == "phone"],
            gp_id=(p.get("generalPractitioner") or [{}])[0].get("reference", "/").split("/")[-1] or None,
        )

    async def patient(self, patient_id: str) -> Patient:
        r = await self._req("GET", f"/Patient/{patient_id}")
        _ok(r)
        return self._to_patient(r.json())

    async def patients_by_birth_date(self, birth_date: str) -> list[Patient]:
        res = await self._search("/Patient", {"birthdate": birth_date, "_count": 50})
        return [
            self._to_patient(p) for p in res if p.get("active") is not False
        ]  # agent-made patients are retired on reset

    async def patients_by_last_name(self, last_name: str) -> list[Patient]:
        res = await self._search("/Patient", {"family": last_name, "_count": 50})  # FHIR: starts-with, any case
        return [self._to_patient(p) for p in res if p.get("active") is not False]

    async def register_patient(
        self, first: str, last: str, birth_date: str, phone: str, carrier: str | None, idempotency_key: str
    ) -> str:
        """Create a new patient and their insurance (FHIR Coverage) in one transaction; returns the Patient id.
        Conditional create on our identifier, so a retry returns the same patient. carrier=None means self-pay."""
        ident = {"system": config.IDENTIFIER_SYSTEM, "value": idempotency_key}
        patient = {
            "resourceType": "Patient",
            "active": True,
            "identifier": [ident],
            "name": [{"given": [first], "family": last}],
            "birthDate": birth_date,
            "telecom": [{"system": "phone", "value": phone, "use": "mobile"}],
        }
        coverage = {
            "resourceType": "Coverage",
            "status": "active",
            "identifier": [{**ident, "value": idempotency_key + ":coverage"}],
            "beneficiary": {"reference": "urn:uuid:new-patient"},
        }
        if carrier:
            coverage["payor"] = [{"display": carrier}]
        else:  # self-pay: the patient is the payer (HL7 coverage-selfpay code system)
            coverage["type"] = {
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/coverage-selfpay",
                        "code": "pay",
                        "display": "PAY",
                    }
                ]
            }
            coverage["payor"] = [{"reference": "urn:uuid:new-patient"}]
        bundle = {
            "resourceType": "Bundle",
            "type": "transaction",
            "entry": [
                {
                    "fullUrl": "urn:uuid:new-patient",
                    "resource": patient,
                    "request": {
                        "method": "POST",
                        "url": "Patient",
                        "ifNoneExist": f"identifier={config.IDENTIFIER_SYSTEM}|{idempotency_key}",
                    },
                },
                {
                    "resource": coverage,
                    "request": {
                        "method": "POST",
                        "url": "Coverage",
                        "ifNoneExist": f"identifier={config.IDENTIFIER_SYSTEM}|{idempotency_key}:coverage",
                    },
                },
            ],
        }
        r = await self._req("POST", "/", json=bundle)
        _ok(r)
        return r.json()["entry"][0]["response"]["location"].split("/")[1]

    # ---- appointments --------------------------------------------------------------------------
    async def _to_appt(self, a: dict) -> Appointment:
        docs = await self.practitioners()
        prac = next(
            (
                x["actor"]["reference"].split("/")[1]
                for x in a.get("participant", [])
                if x.get("actor", {}).get("reference", "").startswith("Practitioner/")
            ),
            "",
        )
        return Appointment(
            id=a["id"],
            start=parse(a["start"]),
            end=parse(a["end"]),
            practitioner_id=prac,
            practitioner_name=docs.get(prac, "the doctor"),
            visit_type=(a.get("appointmentType") or {}).get("text", "appointment"),
            slot_id=(a.get("slot") or [{}])[0].get("reference", "/").split("/")[-1] or None,
            status=a.get("status", ""),
        )

    async def upcoming_appointments(self, patient_id: str, after: datetime) -> list[Appointment]:
        res = await self._search(
            "/Appointment",
            {
                "patient": f"Patient/{patient_id}",
                "date": f"ge{after.isoformat()}",
                "status": "booked",
                "_sort": "date",
                "_count": 20,
            },
        )
        return [await self._to_appt(a) for a in res]

    async def find_by_key(self, idempotency_key: str) -> Appointment | None:
        res = await self._search(
            "/Appointment", {"identifier": f"{config.IDENTIFIER_SYSTEM}|{idempotency_key}", "status": "booked"}
        )
        return await self._to_appt(res[0]) if res else None

    # ---- slots ---------------------------------------------------------------------------------
    async def free_slots(self, start: datetime, end: datetime, practitioner_id: str | None) -> list[Slot]:
        sched = await self._schedule_map()
        docs = await self.practitioners()
        params = {
            "status": "free",
            "start": [f"ge{start.isoformat()}", f"lt{end.isoformat()}"],
            "_sort": "start",
            "_count": 200,
        }
        if practitioner_id:
            ids = [s for s, p in sched.items() if p == practitioner_id]
            params["schedule"] = ",".join(f"Schedule/{s}" for s in ids)
        res = await self._search("/Slot", params)
        out = []
        for s in res:
            pid = sched.get(s["schedule"]["reference"].split("/")[1], "")
            out.append(
                Slot(
                    id=s["id"],
                    start=parse(s["start"]),
                    end=parse(s["end"]),
                    practitioner_id=pid,
                    practitioner_name=docs.get(pid, "the doctor"),
                )
            )
        return out

    # ---- writes --------------------------------------------------------------------------------
    async def book(self, slot_id: str, patient_id: str, visit_type: str, idempotency_key: str) -> Appointment:
        # A retry of a booking that already went through returns the same appointment.
        if existing := await self.find_by_key(idempotency_key):
            return existing
        r = await self._req("GET", f"/Slot/{slot_id}")
        _ok(r)
        slot = r.json()
        if slot.get("status") != "free":
            raise SlotTaken(slot_id)
        version = slot["meta"]["versionId"]
        # 1) Claim the slot. If-Match: fails with 412 if anyone changed it since we read it.
        slot["status"] = "busy"
        r = await self._req("PUT", f"/Slot/{slot_id}", json=slot, headers={"If-Match": f'W/"{version}"'})
        if r.status_code in (409, 412):
            raise SlotTaken(slot_id)
        _ok(r)
        # 2) Create the appointment, at most once per idempotency key.
        sched = await self._schedule_map()
        prac = sched.get(slot["schedule"]["reference"].split("/")[1], "")
        appt = {
            "resourceType": "Appointment",
            "status": "booked",
            "identifier": [{"system": config.IDENTIFIER_SYSTEM, "value": idempotency_key}],
            "appointmentType": {"text": visit_type},
            "start": slot["start"],
            "end": slot["end"],
            "slot": [{"reference": f"Slot/{slot_id}"}],
            "participant": [
                {"actor": {"reference": f"Patient/{patient_id}"}, "status": "accepted"},
                {"actor": {"reference": f"Practitioner/{prac}"}, "status": "accepted"},
            ],
        }
        try:
            r = await self._req(
                "POST",
                "/Appointment",
                json=appt,
                headers={
                    # Only an active booking counts: a cancelled one with the same key must not stand in for a new one.
                    "If-None-Exist": f"identifier={config.IDENTIFIER_SYSTEM}|{idempotency_key}&status=booked",
                    "Prefer": "return=representation",
                },
            )
            _ok(r)
        except EHRError:
            # A timeout may hide a create that went through: free the slot only if there is no appointment.
            try:
                if existing := await self.find_by_key(idempotency_key):
                    return existing
                await self._set_slot(slot_id, "free")
            except EHRError:
                log.warning("could not settle slot %s after a failed create", slot_id)
            raise
        made = r.json()
        if made.get("status") != "booked":
            raise EHRError(f"appointment {made.get('id')} came back {made.get('status')}")
        return await self._to_appt(made)

    async def _set_slot(self, slot_id: str, status: str) -> None:
        r = await self._req("GET", f"/Slot/{slot_id}")
        _ok(r)
        slot = r.json()
        slot["status"] = status
        r = await self._req("PUT", f"/Slot/{slot_id}", json=slot)
        _ok(r)

    async def cancel(self, appointment_id: str, reason: str) -> None:
        r = await self._req("GET", f"/Appointment/{appointment_id}")
        _ok(r)
        a = r.json()
        if a.get("status") != "cancelled":
            a["status"] = "cancelled"
            a["cancelationReason"] = {"text": reason}
            r = await self._req("PUT", f"/Appointment/{appointment_id}", json=a)
            _ok(r)
        # Also on a retry of a cancel that went through: a slot left busy by a failed release is freed now.
        for s in a.get("slot", []):
            await self._set_slot(s["reference"].split("/")[1], "free")
