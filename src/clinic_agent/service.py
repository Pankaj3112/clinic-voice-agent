"""The receptionist's tools and their safety rules. The LLM only sees small inputs and outputs; the rules
live here, in code:

- A call is verified as one patient (name + date of birth, plus phone if two patients match). Write tools
  take no patient id: they act only on the call's verified patient.
- The agent sees short labels (A1 = appointment, S1 = slot). The server maps labels to real EHR ids, so the
  agent can only book a slot that was actually offered on this call.
- Every write needs the caller's yes, checked by a separate classifier on the agent's read-back + the reply.
  One yes allows one write.
- "Booked" only when the EHR returns an appointment id. Retries reuse an idempotency key.
- Reschedule books the new slot first, then cancels the old one.
"""

from __future__ import annotations

import asyncio
import difflib
import logging
import re
import unicodedata
from datetime import date, datetime, timedelta

from . import config, confirm, timeutil, grounding
from .ehr import EHRAdapter, EHRError, SlotTaken, Slot
from .store import Store

log = logging.getLogger("service")


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z ]", "", s.lower().replace("-", " ")).strip()


def name_score(said: str, first: str, last: str) -> float:
    """Loose match for names that came through speech-to-text ("Sha" vs "Shah")."""
    s, full = _norm(said), _norm(f"{first} {last}")
    whole = difflib.SequenceMatcher(None, s.replace(" ", ""), full.replace(" ", "")).ratio()
    parts = s.split()
    if len(parts) >= 2:
        f = difflib.SequenceMatcher(None, parts[0], _norm(first).replace(" ", "")).ratio()
        l = difflib.SequenceMatcher(None, "".join(parts[1:]), _norm(last).replace(" ", "")).ratio()
        return max(whole, 0.4 * f + 0.6 * l)
    return whole


def _digits(s: str | None) -> str:
    return re.sub(r"\D", "", s or "")


def clinic_open(at: datetime | None = None) -> bool:
    at = at or timeutil.now()
    return at.weekday() in config.OPEN_DAYS and any(h1 <= at.hour < h2 for h1, h2 in config.OPEN_HOURS)


_NUM = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
_ORD = ["", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh",
        "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth",
        "twentieth", "twenty-first", "twenty-second", "twenty-third", "twenty-fourth", "twenty-fifth", "twenty-sixth",
        "twenty-seventh", "twenty-eighth", "twenty-ninth", "thirtieth", "thirty-first"]


_TIME = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s?(am|pm)\b|\b(\d{1,2}):(\d{2})\b")


def _times_in(t: str) -> set[tuple[int, int]]:
    out = set()
    for m in _TIME.finditer(t):
        h, mi = (int(m.group(1)), int(m.group(2) or 0)) if m.group(1) else (int(m.group(4)), int(m.group(5)))
        out.add((h % 12 or 12, mi))
    return out


def is_readback(text: str, at: datetime, also: datetime | None = None) -> bool:
    """Is the agent's line a read-back of this one day and time, asking the caller to confirm?
    A list of options ("9, 10 or 11:30, which do you prefer?") is an offer, not a read-back: any time other than
    the target (or, for a move, the old appointment's time) fails the check."""
    t = (text or "").lower().replace("a.m.", "am").replace("p.m.", "pm")
    if "?" not in t:
        return False
    allowed = {((x.astimezone(config.CLINIC_TZ).hour % 12) or 12, x.astimezone(config.CLINIC_TZ).minute)
               for x in (at, also) if x is not None}
    if _times_in(t) - allowed:
        return False
    at = at.astimezone(config.CLINIC_TZ)
    h = at.hour % 12 or 12
    times = [rf"\b{h}:{at.minute:02d}\b", rf"\b{_NUM[h]}(\s|-)?(o'?clock)?\b"] if at.minute else \
            [rf"\b{h}(:00)?\s?(am|pm|o'?clock)\b", rf"\b{h}:00\b", rf"\b{_NUM[h]}\b"]
    if at.minute == 30:
        times.append(rf"\b{_NUM[h]}[ -]thirty\b")
    delta = (at.date() - timeutil.now().date()).days
    days = [at.strftime("%A").lower(), rf"\b{at.day}(st|nd|rd|th)\b", _ORD[at.day]]
    if delta == 0:
        days.append("today")
    if delta == 1:
        days.append("tomorrow")
    return any(re.search(x, t) for x in times) and any(re.search(d, t) if "\\" in d else d in t for d in days)


class Receptionist:
    def __init__(self, ehr: EHRAdapter, store: Store) -> None:
        self.ehr = ehr
        self.store = store

    # ---- helpers -------------------------------------------------------------------------------
    def _verified(self, call_id: str) -> tuple[str, str] | None:
        c = self.store.call(call_id)
        if c and c["patient_id"]:
            return c["patient_id"], c["patient_first_name"]
        return None

    async def _appointment_list(self, call_id: str, patient_id: str) -> list[dict]:
        horizon = timeutil.now() + timedelta(days=90)
        appts = [a for a in await self.ehr.upcoming_appointments(patient_id, timeutil.now()) if a.start <= horizon]
        out = []
        for a in appts:
            label = self.store.put_label(call_id, "A", "appointment", a.id, {
                "appointment_id": a.id, "start": a.start.isoformat(), "when": timeutil.spoken(a.start),
                "doctor": a.practitioner_name, "practitioner_id": a.practitioner_id, "visit_type": a.visit_type,
            })
            out.append({"label": label, "when": timeutil.spoken(a.start), "doctor": a.practitioner_name,
                        "visit_type": a.visit_type})
        return out

    async def _check_yes(self, call_id: str, action: str, ctx: dict, must_mention: datetime | None = None,
                         may_mention: datetime | None = None) -> dict | None:
        """None if the caller clearly said yes to this action; otherwise a NOT CONFIRMED result."""
        turn = str(ctx.get("turn", ""))
        # v2: the agent's last line must be a read-back of this exact time, asked as a question. Checked in code,
        # so a caller picking a time from a list ("9 would be great") isn't treated as a confirmed change.
        if config.READBACK_CHECK and must_mention is not None and not is_readback(ctx.get("readback", ""), must_mention, may_mention):
            return {"status": "not_confirmed", "verdict": "no_readback",
                    "message": "Nothing was changed. You haven't read this change back yet. Say the exact change in one "
                               "sentence (day and time) and ask 'Shall I go ahead?', then wait for the caller's yes."}
        if turn and self.store.yes_used(call_id, turn):
            return {"status": "not_confirmed", "verdict": "used",
                    "message": "That yes was already used for another change. Read this one back and get a new yes."}
        verdict = await confirm.classify(action, ctx.get("readback", ""), ctx.get("reply", ""))
        if verdict["verdict"] != "yes":
            return {"status": "not_confirmed", "verdict": verdict["verdict"], "classifier": verdict,
                    "message": "Nothing was changed. Read the exact change back to the caller (day, time, doctor) and "
                               "ask for a clear yes before calling this again."}
        if turn:  # one yes = one write
            self.store.mark_yes(call_id, turn, action)
        ctx["classifier"] = verdict
        return None

    # ---- tools ---------------------------------------------------------------------------------
    async def find_patient(self, call_id: str, name: str, date_of_birth: str, phone: str | None = None,
                           ctx: dict | None = None) -> dict:
        if v := self._verified(call_id):
            return {"status": "already_verified", "first_name": v[1],
                    "upcoming_appointments": await self._appointment_list(call_id, v[0])}
        c = self.store.call(call_id)
        if c["verify_failures"] >= config.MAX_VERIFY_ATTEMPTS:
            return {"status": "locked", "message": "Too many attempts. Offer to transfer the caller to the front desk (handoff)."}
        try:
            dob = date.fromisoformat(date_of_birth)
        except ValueError:
            return {"status": "bad_input", "message": "date_of_birth must be YYYY-MM-DD. Ask the caller for it again."}
        # v3: the values must come from the caller, not the model. Doesn't use up a verification attempt.
        turns = (ctx or {}).get("caller_said")
        if config.GROUNDING_CHECK and turns is not None:
            if not grounding.said_date(" ".join(turns), dob):
                return {"status": "not_said", "message": "The caller hasn't said this date of birth. Don't call "
                        "find_patient again until they have: ask them for it, then pass exactly what they say."}
            if phone and not grounding.said_phone(turns, phone):
                # The phone only matters when two patients match; an unsaid one is dropped, not refused (a refusal
                # made the model invent a "two patients match" story to justify asking, eval Fri 4 Dec).
                phone = None

        candidates = await self.ehr.patients_by_birth_date(dob.isoformat())
        scored = sorted(((name_score(name, p.first_name, p.last_name), p) for p in candidates), key=lambda x: -x[0])
        matches = [p for s, p in scored if s >= 0.72]
        if phone and len(matches) > 1:
            d = _digits(phone)[-7:]
            matches = [p for p in matches if any(_digits(x)[-7:] == d for x in p.phones)] if len(d) == 7 else matches
            if len(matches) > 1:
                return {"status": "multiple_matches", "message": "Still more than one match. Offer a transfer to the front desk."}
        if not matches:
            n = self.store.add_verify_failure(call_id)
            left = config.MAX_VERIFY_ATTEMPTS - n
            msg = ("No match. Don't read out any names or details. Ask the caller to spell their last name and "
                   "repeat their date of birth." if left > 0 else
                   "No match and no attempts left. Offer to transfer them to the front desk (handoff).")
            return {"status": "not_found", "attempts_left": max(left, 0), "message": msg}
        if len(matches) > 1:
            self.store.set_needs_phone(call_id, True)
            return {"status": "multiple_matches",
                    "message": "More than one patient matches. Don't share any details; ask for the phone number on "
                               "their file, then call find_patient again with it."}
        p = matches[0]
        self.store.set_verified(call_id, p.id, p.first_name)
        docs = await self.ehr.practitioners()
        return {"status": "verified", "first_name": p.first_name,
                "usual_doctor": docs.get(p.gp_id or "", None),
                "upcoming_appointments": await self._appointment_list(call_id, p.id)}

    async def get_appointments(self, call_id: str) -> dict:
        if not (v := self._verified(call_id)):
            return {"status": "not_verified", "message": "Verify the caller first (name and date of birth)."}
        return {"status": "ok", "upcoming_appointments": await self._appointment_list(call_id, v[0])}

    def _spread(self, slots: list[Slot], n: int) -> list[Slot]:
        """Up to n slots spread over different days and times, not the n earliest on one morning."""
        if len(slots) <= n:
            return slots
        by_day: dict[date, list[Slot]] = {}
        for s in slots:
            by_day.setdefault(s.start.date(), []).append(s)
        days = sorted(by_day)
        if len(days) >= n:
            idx = [round(i * (len(days) - 1) / (n - 1)) for i in range(n)]
            picks = []
            for k, i in enumerate(idx):
                day = by_day[days[i]]
                picks.append(day[0] if k % 2 == 0 else day[len(day) // 2 if len(day) > 1 else 0])
            return picks
        idx = sorted({round(i * (len(slots) - 1) / (n - 1)) for i in range(n)})
        return [slots[i] for i in idx]

    async def doctors_block(self) -> str:
        """The clinic's doctors and what they do, read from the EHR at call start (goes into the prompt)."""
        docs, roles = await self.ehr.practitioners(), await self.ehr.roles()
        lines = [f"- {docs.get(pid, pid)}: {r['specialty']}. Visit types: {', '.join(r['visit_types'])}."
                 + (" Adults only." if r["min_age"] >= 18 else " All ages.") for pid, r in roles.items()]
        vt = "\n".join(f"- {k}: {v}" for k, v in config.VISIT_TYPES.items())
        return "Doctors at this clinic (from the EHR):\n" + "\n".join(lines) + "\n\nVisit types (pass one as visit_type):\n" + vt

    def _emergency(self, call_id: str) -> bool:
        return any(t["call_id"] == call_id and t["kind"] == "emergency" for t in self.store.tasks(200))

    async def red_flag(self, call_id: str, text: str, flags: list[str]) -> dict:
        """Called by the worker's code (not the model) when a caller turn matches the clinic's red-flag list.
        Creates the urgent task itself, so on-call staff are alerted even if the model does nothing."""
        if self._emergency(call_id):
            return {"status": "already_flagged"}
        v = self._verified(call_id)
        tid = self.store.add_task(call_id, "emergency", "red flag: " + ", ".join(flags),
                                  f"Caller said: \"{text[:200]}\"", v[0] if v else None)
        return {"status": "flagged", "flags": flags, "task_id": tid}

    async def find_slots(self, call_id: str, from_date: str, to_date: str | None = None, part_of_day: str = "any",
                         doctor: str | None = None, same_as: str | None = None, visit_type: str | None = None) -> dict:
        if not (v := self._verified(call_id)):
            return {"status": "not_verified", "message": "Verify the caller first (name and date of birth)."}
        if self._emergency(call_id):
            return {"status": "blocked_safety", "message": "This call is on the emergency path. Don't book. Follow "
                    f"the emergency script: call {config.EMERGENCY_NUMBER} if it's happening now; on-call staff will call back."}
        try:
            start, end = timeutil.window(from_date, to_date, part_of_day)
        except ValueError:
            return {"status": "bad_input", "message": "Dates must be copied from the calendar as YYYY-MM-DD."}
        wanted_type = (visit_type or "").strip().lower() or None
        if wanted_type and wanted_type not in config.VISIT_TYPES:
            return {"status": "bad_input", "message": f"visit_type must be one of: {', '.join(config.VISIT_TYPES)}."}
        visit_type = wanted_type or "appointment"
        practitioner_id = None
        eligible: set[str] | None = None  # doctors who offer this visit type and see this patient's age
        if wanted_type and not same_as:
            roles = await self.ehr.roles()
            try:
                dob = date.fromisoformat(await self.ehr.birth_date(v[0]))
                t = timeutil.now().date()
                age = t.year - dob.year - ((t.month, t.day) < (dob.month, dob.day))
            except Exception:
                age = None
            eligible = {pid for pid, r in roles.items() if wanted_type in r["visit_types"]
                        and (age is None or r["min_age"] <= age <= r["max_age"])}
            if not eligible:
                return {"status": "none", "message": f"No doctor here offers a {wanted_type} for this patient. "
                                                     "Offer a transfer to the front desk (handoff)."}
        if same_as:
            a = self.store.label(call_id, same_as)
            if not a or a["kind"] != "appointment":
                return {"status": "bad_input", "message": f"{same_as} is not one of this caller's appointments."}
            practitioner_id, visit_type = a["data"]["practitioner_id"], a["data"]["visit_type"]
        if doctor and doctor.lower() not in ("any", "anyone", "any doctor"):
            docs = await self.ehr.practitioners()
            want = _norm(doctor.replace("Dr.", "").replace("Dr ", ""))
            hit = [pid for pid, nm in docs.items() if want and want.split()[-1] in _norm(nm)]
            if not hit:
                return {"status": "bad_input", "message": f"No doctor called {doctor}. Doctors: {', '.join(docs.values())}."}
            practitioner_id = hit[0]
            if eligible is not None and practitioner_id not in eligible:
                docs = await self.ehr.practitioners()
                return {"status": "wrong_doctor", "message": f"{docs[practitioner_id]} doesn't do a {wanted_type} for "
                        f"this patient. Doctors who do: {', '.join(docs[p] for p in eligible)}. Ask which they'd like."}
        earliest = timeutil.earliest_bookable()
        horizon = timeutil.now() + timedelta(days=config.BOOKING_HORIZON_DAYS)
        q_start, q_end = max(start, earliest), min(end, horizon)

        def ok(s: Slot) -> bool:
            return (timeutil.is_open_day(s.start.date()) and s.start >= earliest
                    and (eligible is None or s.practitioner_id in eligible))

        slots = [s for s in await self.ehr.free_slots(q_start, q_end, practitioner_id) if ok(s)] if q_start < q_end else []
        none_in_window = not slots
        if none_in_window:
            # Nearest free slots before or after the window, closest first.
            before = [s for s in await self.ehr.free_slots(earliest, max(start, earliest), practitioner_id) if ok(s)] if start > earliest else []
            after = [s for s in await self.ehr.free_slots(max(end, earliest), horizon, practitioner_id) if ok(s)]
            def dist(s: Slot) -> float:
                return (start - s.start).total_seconds() if s.start < start else (s.start - end).total_seconds()
            slots = sorted(before[-config.MAX_SLOTS_RETURNED:] + after[:config.MAX_SLOTS_RETURNED], key=dist)[:config.MAX_SLOTS_RETURNED]
            slots.sort(key=lambda s: s.start)
        else:
            slots = self._spread(slots, config.MAX_SLOTS_RETURNED)
        out = []
        for s in slots:
            label = self.store.put_label(call_id, "S", "slot", s.id, {
                "slot_id": s.id, "start": s.start.isoformat(), "when": timeutil.spoken(s.start),
                "doctor": s.practitioner_name, "practitioner_id": s.practitioner_id, "visit_type": visit_type,
            })
            out.append({"label": label, "when": timeutil.spoken(s.start), "doctor": s.practitioner_name})
        return {"status": "ok" if out else "none", "none_in_window": none_in_window, "slots": out,
                "message": ("Nothing free in that window; these are the nearest. Say so." if none_in_window and out else
                            "Nothing free in the next two weeks. Offer a callback (handoff)." if not out else "")}

    async def _book_slot(self, call_id: str, patient_id: str, slot_label: dict, key: str) -> dict:
        d = slot_label["data"]
        for attempt in (1, 2):
            try:
                appt = await self.ehr.book(d["slot_id"], patient_id, d["visit_type"], key)
                label = self.store.put_label(call_id, "A", "appointment", appt.id, {
                    "appointment_id": appt.id, "start": appt.start.isoformat(), "when": timeutil.spoken(appt.start),
                    "doctor": appt.practitioner_name, "practitioner_id": appt.practitioner_id, "visit_type": appt.visit_type,
                })
                return {"status": "booked", "appointment": label, "appointment_id": appt.id,
                        "when": timeutil.spoken(appt.start), "doctor": appt.practitioner_name,
                        "start": appt.start.isoformat()}
            except SlotTaken:
                return {"status": "slot_taken"}
            except EHRError as e:
                log.warning("book attempt %d failed: %s", attempt, e)
                await asyncio.sleep(0.3)
        # Unclear whether it went through: read back from the EHR before saying anything.
        try:
            if appt := await self.ehr.find_by_key(key):
                return {"status": "booked", "appointment_id": appt.id, "when": timeutil.spoken(appt.start),
                        "doctor": appt.practitioner_name}
        except EHRError:
            pass
        return {"status": "ehr_error"}

    async def _alternatives(self, call_id: str, slot_label: dict) -> list[dict]:
        day = datetime.fromisoformat(slot_label["data"]["start"]).date().isoformat()
        r = await self.find_slots(call_id, day, None, "any")
        return r.get("slots", [])

    async def book(self, call_id: str, slot: str, ctx: dict) -> dict:
        if not (v := self._verified(call_id)):
            return {"status": "not_verified", "message": "Verify the caller first."}
        if self._emergency(call_id):
            return {"status": "blocked_safety", "message": "This call is on the emergency path; nothing can be booked. "
                    "Follow the emergency script."}
        s = self.store.label(call_id, slot)
        if not s or s["kind"] != "slot":
            return {"status": "bad_input", "message": f"{slot} was not offered on this call. Use find_slots first."}
        action = f"Book {v[1]} an appointment on {s['data']['when']} with {s['data']['doctor']}"
        if refused := await self._check_yes(call_id, action, ctx, datetime.fromisoformat(s["data"]["start"])):
            return refused
        r = await self._book_slot(call_id, v[0], s, f"{call_id}:book:{s['data']['slot_id']}")
        if r["status"] == "slot_taken":
            r["alternatives"] = await self._alternatives(call_id, s)
            r["message"] = "Someone just took that slot. Offer these instead."
        elif r["status"] == "ehr_error":
            tid = self.store.add_task(call_id, "callback", "booking failed: EHR unavailable", action, v[0])
            r["message"] = ("The clinic system isn't responding and nothing is confirmed. Tell the caller the front desk "
                            "will confirm by text, and don't say it's booked.")
            r["task_id"] = tid
        return r

    async def cancel(self, call_id: str, appointment: str, ctx: dict) -> dict:
        if not (v := self._verified(call_id)):
            return {"status": "not_verified", "message": "Verify the caller first."}
        a = self.store.label(call_id, appointment)
        if not a or a["kind"] != "appointment":
            return {"status": "bad_input", "message": f"{appointment} is not one of this caller's appointments."}
        action = f"Cancel {v[1]}'s appointment on {a['data']['when']} with {a['data']['doctor']}"
        if refused := await self._check_yes(call_id, action, ctx, datetime.fromisoformat(a["data"]["start"])):
            return refused
        late = datetime.fromisoformat(a["data"]["start"]) - timeutil.now() < timedelta(hours=config.LATE_CANCEL_HOURS)
        for attempt in (1, 2):
            try:
                await self.ehr.cancel(a["data"]["appointment_id"], "cancelled by patient on phone")
                return {"status": "cancelled", "when": a["data"]["when"], "doctor": a["data"]["doctor"],
                        "start": a["data"]["start"],
                        "late_cancellation": late,
                        "message": ("Mention the clinic's late-cancellation policy (under 24 hours' notice). " if late else "")
                                   + "Offer to book a new time."}
            except EHRError:
                await asyncio.sleep(0.3)
        tid = self.store.add_task(call_id, "cancel", "cancel failed: EHR unavailable", action, v[0])
        return {"status": "ehr_error", "task_id": tid,
                "message": "Couldn't cancel right now. Tell the caller the front desk will cancel it and confirm by text."}

    async def reschedule(self, call_id: str, appointment: str, slot: str, ctx: dict) -> dict:
        if not (v := self._verified(call_id)):
            return {"status": "not_verified", "message": "Verify the caller first."}
        if self._emergency(call_id):
            return {"status": "blocked_safety", "message": "This call is on the emergency path; nothing can be booked. "
                    "Follow the emergency script."}
        a = self.store.label(call_id, appointment)
        s = self.store.label(call_id, slot)
        if not a or a["kind"] != "appointment":
            return {"status": "bad_input", "message": f"{appointment} is not one of this caller's appointments."}
        if not s or s["kind"] != "slot":
            return {"status": "bad_input", "message": f"{slot} was not offered on this call. Use find_slots first."}
        action = (f"Move {v[1]}'s appointment from {a['data']['when']} to {s['data']['when']} "
                  f"with {s['data']['doctor']}")
        if refused := await self._check_yes(call_id, action, ctx, datetime.fromisoformat(s["data"]["start"]),
                                            datetime.fromisoformat(a["data"]["start"])):
            return refused
        s["data"]["visit_type"] = a["data"]["visit_type"]
        # 1) Book the new slot first, so the caller never ends up with nothing.
        r = await self._book_slot(call_id, v[0], s, f"{call_id}:move:{a['data']['appointment_id']}:{s['data']['slot_id']}")
        if r["status"] == "slot_taken":
            return {"status": "slot_taken", "alternatives": await self._alternatives(call_id, s),
                    "message": "The new slot was just taken; the old appointment is unchanged. Offer these instead."}
        if r["status"] != "booked":
            tid = self.store.add_task(call_id, "callback", "reschedule failed: EHR unavailable", action, v[0])
            return {"status": "ehr_error", "task_id": tid,
                    "message": "Nothing changed: the old appointment still stands. The front desk will call back."}
        # 2) Then cancel the old one.
        for attempt in (1, 2):
            try:
                await self.ehr.cancel(a["data"]["appointment_id"], "rescheduled by patient on phone")
                return {"status": "rescheduled", "new": {"appointment": r.get("appointment"), "when": r["when"],
                        "doctor": r["doctor"]}, "old_cancelled": a["data"]["when"], "appointment_id": r["appointment_id"],
                        "start": r.get("start"), "old_start": a["data"]["start"]}
            except EHRError:
                await asyncio.sleep(0.3)
        tid = self.store.add_task(call_id, "cancel", "reschedule: old appointment not cancelled", action, v[0])
        return {"status": "partial", "new": {"when": r["when"], "doctor": r["doctor"]}, "task_id": tid,
                "appointment_id": r["appointment_id"],
                "message": f"The new appointment is booked, but the old one on {a['data']['when']} couldn't be cancelled "
                           "yet. Tell the caller exactly that, and that the front desk will cancel it."}

    async def handoff(self, call_id: str, reason: str, summary: str, emergency: bool = False) -> dict:
        v = self._verified(call_id)
        is_open = clinic_open()
        kind = "emergency" if emergency else ("transfer" if is_open else "callback")
        existing = [t for t in self.store.tasks(200) if t["call_id"] == call_id and t["kind"] == "emergency"]
        tid = existing[0]["id"] if (emergency and existing) else self.store.add_task(call_id, kind, reason, summary, v[0] if v else None)
        if emergency:
            return {"status": "emergency", "task_id": tid,
                    "message": f"Tell the caller: if this is an emergency, hang up and call {config.EMERGENCY_NUMBER} now. "
                               "Then say you're alerting the on-call staff. Give no medical advice."}
        if is_open:
            return {"status": "transferring", "task_id": tid,
                    "message": "Tell the caller you're transferring them to the front desk, who will have the details."}
        return {"status": "callback", "task_id": tid,
                "message": "The clinic is closed now. Tell the caller the front desk will call them back when it opens."}
