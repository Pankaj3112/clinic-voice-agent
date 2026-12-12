"""The receptionist's tools and their safety rules. The LLM only sees small inputs and outputs; the rules
live here, in code:

- A call is verified as one patient (name + date of birth, plus phone if two patients match). Write tools
  take no patient id: they act only on the call's verified patient. One date of birth per call: a date nobody here
  has, or a second different one, ends identification (no guessing, and the caller is never asked for it twice).
- The agent sees short labels (A1 = appointment, S1 = slot). The server maps labels to real EHR ids, so the
  agent can only book a slot that was actually offered on this call.
- Every write needs the caller's yes, checked by a separate classifier on the agent's read-back + the reply.
  One yes allows one write.
- "Booked" only when the EHR returns an appointment id. Retries reuse an idempotency key.
- Reschedule books the new slot first, then cancels the old one.
- An appointment that starts within CHANGE_CUTOFF_HOURS can't be moved or cancelled by phone.
- A new patient is registered in the EHR only at the moment of booking: after the time is read back, the insurance is
  checked and the caller said yes. Nothing is written for a caller who hangs up halfway.
- Requests that need a person become front-desk tasks; every phone or fax number the caller gave must be in the task.
  The caller hears the callback window once per call, from the first task that was really passed on.
- After a confirmed red flag nothing is booked or changed (the worker has already spoken the emergency line and
  ended the call; the lock is the backstop).
"""

from __future__ import annotations

import asyncio
import difflib
import logging
import re
import unicodedata
from datetime import date, datetime, timedelta

from . import config, confirm, grounding, kb, timeutil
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


_NUM = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
_ORD = [
    "",
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
    "thirteenth",
    "fourteenth",
    "fifteenth",
    "sixteenth",
    "seventeenth",
    "eighteenth",
    "nineteenth",
    "twentieth",
    "twenty-first",
    "twenty-second",
    "twenty-third",
    "twenty-fourth",
    "twenty-fifth",
    "twenty-sixth",
    "twenty-seventh",
    "twenty-eighth",
    "twenty-ninth",
    "thirtieth",
    "thirty-first",
]


_TIME = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s?(am|pm)\b|\b(\d{1,2}):(\d{2})\b")


def _times_in(t: str) -> set[tuple[int, int]]:
    out = set()
    for m in _TIME.finditer(t):
        h, mi = (int(m.group(1)), int(m.group(2) or 0)) if m.group(1) else (int(m.group(4)), int(m.group(5)))
        out.add((h % 12 or 12, mi))
    return out


def names_doctor(text: str, doctor: str) -> bool:
    """The read-back says which doctor (their last name), so a time with someone else is never booked unnoticed."""
    last = _norm(doctor).split()[-1] if _norm(doctor) else ""
    return bool(last) and re.search(rf"\b{re.escape(last)}\b", _norm(text or "")) is not None


def is_readback(text: str, at: datetime, *also: datetime | None) -> bool:
    """Is the agent's line a read-back of this one day and time, asking the caller to confirm?
    A list of options ("9, 10 or 11:30, which do you prefer?") is an offer, not a read-back: any time other than
    the target fails the check, except the times in `also` (for a move, the old appointment; for a cancel, the
    caller's other appointments, e.g. "and keep your follow-up at 10")."""
    t = (text or "").lower().replace("a.m.", "am").replace("p.m.", "pm")
    if "?" not in t:
        return False
    allowed = {
        ((x.astimezone(config.CLINIC_TZ).hour % 12) or 12, x.astimezone(config.CLINIC_TZ).minute)
        for x in (at, *also)
        if x is not None
    }
    if _times_in(t) - allowed:
        return False
    at = at.astimezone(config.CLINIC_TZ)
    h = at.hour % 12 or 12
    times = (
        [rf"\b{h}:{at.minute:02d}\b", rf"\b{_NUM[h]}(\s|-)?(o'?clock)?\b"]
        if at.minute
        else [rf"\b{h}(:00)?\s?(am|pm|o'?clock)\b", rf"\b{h}:00\b", rf"\b{_NUM[h]}\b"]
    )
    if at.minute == 30:
        times.append(rf"\b{_NUM[h]}[ -]thirty\b")
    delta = (at.date() - timeutil.now().date()).days
    days = [at.strftime("%A").lower(), rf"\b{at.day}(st|nd|rd|th)\b", _ORD[at.day]]
    if delta == 0:
        days.append("today")
    if delta == 1:
        days.append("tomorrow")
    return any(re.search(x, t) for x in times) and any(re.search(d, t) if "\\" in d else d in t for d in days)


# Words that show the caller wants something about their own record (or a family member's): only then is there a
# reason to identify them. Deliberately wide: a miss only costs one "how can I help?".
# Someone calling from another office about a patient (real-call rows #51, #55). They can know a patient's name and
# date of birth, so a match would hand them the record. Never looked up, never confirmed: a task for the team.
THIRD_PARTY = re.compile(
    r"\b(calling|call|i'?m|this is \w+) (from|with) (the |a )?[\w'&. -]{0,40}?\b(office|clinic|hospital|"
    r"practice|pharmacy|associates|radiology|surgery|surgical|cardiology|orthopa?edics|neurology|"
    r"oncology|lab|labs|laboratory|imaging|insurance|medical group|health system|urgent care|"
    r"rehab|home health|nursing home)\b|\bmutual patient\b|\bone of your patients\b"
    r"|\b(confirm|verify|check) (if |whether |that )?(a|this|the) patient\b"
    r"|\bpatient of yours\b|\bon behalf of (dr|doctor)\b|\b(this|the) patient is yours\b"
    r"|\bis (she|he|they|this person) (a|your) patient\b"
)
PATIENT_NEED = re.compile(
    r"appoint|book|schedul|cancel|resched|\bmove\b|refill|prescri|medic|pill|pharmac|result|\blabs?\b"
    r"|record|\bfax|form\b|letter|referr|\bbill|invoice|charge|insur|blood work|scan|x.?ray|doctor"
    r"|\bdr\b|nurse|see (a|the|my|dr|someone)\b|visit|talk to|speak (to|with)|a person|someone|sick|\bill\b|pain|hurt|fever|cough|symptom|message|call (me )?back"
    r"|portal|vaccin|\bshots?\b|\bmy (son|daughter|kid|child|baby|husband|wife|mom|mother|dad|father)"
    r"|\bmy (account|file|chart)|new patient|register|follow.?up|physical|check.?up|come in"
)


NOT_VERIFIED_RULES = (
    "Identification is over for this call: don't ask for their date of birth or name again, don't share "
    "anything about any appointment, don't offer to register them as a new patient, and never say "
    "they're not in the system."
)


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

    def _locked(self, call_id: str) -> bool:
        c = self.store.call(call_id)
        return c["verify_failures"] >= config.MAX_VERIFY_ATTEMPTS or bool(self.store.state(call_id, "verify_locked"))

    def _not_verified(self, call_id: str, name: str, ctx: dict | None) -> dict:
        """Verification failed for good. Code creates the team's task itself, under the name the caller gave and in
        their own words: left to the model, it asked for a callback number first and the caller hung up before any
        task existed (2 of 3 eval runs, Wed 9 Dec). The callback number is added to this task by handoff(update)."""
        if not self.store.state(call_id, "unverified_task"):
            said = " / ".join((ctx or {}).get("caller_said", [])[-4:])
            tid = self.store.add_task(
                call_id,
                "callback",
                "couldn't verify caller",
                f'{name} (not verified: name and date of birth didn\'t match a record). Caller said: "{said[:400]}"',
                None,
            )
            self.store.set_state(call_id, "unverified_task", tid)
            line = self._window_line(call_id, urgent=False)
            return {
                "status": "not_found",
                "message": f"No match. {NOT_VERIFIED_RULES} The team has a task already. Say "
                f'this, in these words: "I\'m not finding it with those details. {line}" Then ask for the best '
                "number to reach them, read it back, and once they confirm call handoff with update=true and "
                "callback_number.",
            }
        return {
            "status": "locked",
            "message": f"{NOT_VERIFIED_RULES} The team already has a task for this caller; "
            "anything new (a callback number, what they need) goes in with handoff update=true.",
        }

    def _window_line(self, call_id: str, urgent: bool) -> str:
        """The one sentence that tells the caller when they'll hear back. Said once per call (window_told)."""
        self.store.set_state(call_id, "window_told", True)
        # The exact sentence: paraphrased, the model dropped the time ("someone will be in touch"), which is the one
        # thing the caller needs (eval Wed 9 Dec). Closed: the reopening replaces the window (real-call row #46), it
        # isn't added to it ("24 to 48 hours once we reopen" promised neither clearly).
        return f"I've passed this to the team" + (" and marked it urgent" if urgent else "") + f", and {self._when()}."

    @staticmethod
    def _when() -> str:
        return (
            f"someone will call you back {config.CALLBACK_WINDOW}"
            if timeutil.in_working_day()
            else f"the team will pick it up when the clinic reopens, {timeutil.spoken(timeutil.next_opening())}"
        )

    @staticmethod
    def _changeable(start: datetime) -> bool:
        return start - timeutil.now() >= timedelta(hours=config.CHANGE_CUTOFF_HOURS)

    async def _appointment_list(self, call_id: str, patient_id: str) -> list[dict]:
        horizon = timeutil.now() + timedelta(days=90)
        appts = [a for a in await self.ehr.upcoming_appointments(patient_id, timeutil.now()) if a.start <= horizon]
        out = []
        for a in appts:
            label = self.store.put_label(
                call_id,
                "A",
                "appointment",
                a.id,
                {
                    "appointment_id": a.id,
                    "start": a.start.isoformat(),
                    "when": timeutil.spoken(a.start),
                    "doctor": a.practitioner_name,
                    "practitioner_id": a.practitioner_id,
                    "visit_type": a.visit_type,
                },
            )
            # No "inside the cutoff" flag here: with one, the model said the refusal itself and skipped the tool that
            # creates the clinic's task (finding 15). The tools refuse it instead.
            out.append(
                {
                    "label": label,
                    "when": timeutil.spoken(a.start),
                    "doctor": a.practitioner_name,
                    "visit_type": a.visit_type,
                }
            )
        return out

    def _too_close(self, call_id: str, appt: dict, want: str, ctx: dict | None) -> dict:
        """Inside the cutoff: nothing is written. Code creates the task for the clinic itself, with the caller's own
        words (a prompt rule to call handoff was skipped in 2 of 7 eval runs). One task per appointment and kind of
        change, so a cancel after a refused move is its own request."""
        v = self._verified(call_id)
        key = f"too_close:{appt['data']['appointment_id']}:{want}"
        if not self.store.state(call_id, key):
            self.store.set_state(call_id, key, True)
            hours = (datetime.fromisoformat(appt["data"]["start"]) - timeutil.now()).total_seconds() / 3600
            said = " / ".join((ctx or {}).get("caller_said", [])[-4:])
            self.store.add_task(
                call_id,
                "callback",
                f"appointment change request: {want}",
                f"{v[1] if v else 'Caller'} wants their appointment on {appt['data']['when']} with "
                f"{appt['data']['doctor']} {want} (it starts in about {max(hours, 0):.0f} hours). "
                f'Caller said: "{said[:400]}"',
                v[0] if v else None,
                urgent=True,
            )
        return {
            "status": "not_allowed",
            "message": f"Nothing changed: {appt['data']['when']} is less than {config.CHANGE_CUTOFF_HOURS} hours away, "
            "so it can't be changed by phone. The clinic has the request as a task already. Don't offer "
            'times. Say only: "Changes this close to the appointment are handled by the clinic, someone '
            "will take care of it.\" and ask if there's anything else.",
        }

    async def _check_yes(
        self,
        call_id: str,
        action: str,
        ctx: dict,
        readback_ok: bool = True,
        readback_hint: str = "the exact change in one sentence (day and time)",
    ) -> dict | None:
        """None if the caller clearly said yes to this action; otherwise a NOT CONFIRMED result.
        readback_ok: the tool's code check that the agent's last line read this exact change back (v2)."""
        turn = str(ctx.get("turn", ""))
        # v2: checked in code, so a caller picking a time from a list ("9 would be great") isn't treated as a yes.
        if config.READBACK_CHECK and not readback_ok:
            return {
                "status": "not_confirmed",
                "verdict": "no_readback",
                "message": f"Nothing was changed. You haven't read this back yet. Say {readback_hint} and ask "
                "'Shall I go ahead?', then wait for the caller's yes.",
            }
        if turn and self.store.yes_used(call_id, turn):
            return {
                "status": "not_confirmed",
                "verdict": "used",
                "message": "That yes was already used for another change. Read this one back and get a new yes.",
            }
        verdict = await confirm.classify(action, ctx.get("readback", ""), ctx.get("reply", ""))
        if verdict["verdict"] != "yes":
            return {
                "status": "not_confirmed",
                "verdict": verdict["verdict"],
                "classifier": verdict,
                "message": "Nothing was changed. Read the exact change back to the caller (day, time, doctor) and "
                "ask for a clear yes before calling this again.",
            }
        if turn:  # one yes = one write
            self.store.mark_yes(call_id, turn, action)
        ctx["classifier"] = verdict
        return None

    # ---- tools ---------------------------------------------------------------------------------
    async def find_patient(
        self, call_id: str, name: str, date_of_birth: str, phone: str | None = None, ctx: dict | None = None
    ) -> dict:
        if v := self._verified(call_id):
            p = await self.ehr.patient(v[0])
            if name_score(name, p.first_name, p.last_name) < 0.72:
                # A second person on the same call (a refill for a spouse): never act on them under this patient.
                return {
                    "status": "already_verified",
                    "verified_as": v[1],
                    "message": f"This call is verified as {v[1]}, and tools only act for {v[1]}. For someone else, "
                    "call handoff with that person's name, date of birth and what they need.",
                }
            return {
                "status": "already_verified",
                "first_name": v[1],
                "upcoming_appointments": await self._appointment_list(call_id, v[0]),
            }
        if self._locked(call_id):
            return self._not_verified(call_id, name, ctx)
        turns = (ctx or {}).get("caller_said")
        if config.GROUNDING_CHECK and turns is not None and THIRD_PARTY.search(" ".join(turns).lower()):
            self.store.set_state(call_id, "third_party", True)
            return {
                "status": "third_party",
                "message": "Nothing was looked up: this caller is from another office or "
                "organisation, not the patient. Never look up, confirm or deny anything about any patient (not even "
                "whether they're a patient here), and offer no times. Ask for their name and the organisation if you "
                "don't have them, then call handoff: their name, organisation, the patient they named and exactly "
                "what they need, with any reference or callback number read back.",
            }
        if config.GROUNDING_CHECK and turns is not None and not PATIENT_NEED.search(" ".join(turns).lower()):
            # A clinic question needs no identification. A caller asking for directions offered a birthday "in case you
            # need it"; the model looked them up anyway and a failed match created a task for nothing (1 in 5 runs
            # even with the rule in the prompt and the tool definition, eval Thu 10 Dec).
            return {
                "status": "no_need",
                "message": "Nothing was looked up: the caller hasn't asked for anything about "
                "their own record, so don't ask for their name or date of birth. Answer what they asked, then ask "
                "if there's anything else.",
            }
        try:
            dob = date.fromisoformat(date_of_birth)
        except ValueError:
            return {"status": "bad_input", "message": "date_of_birth must be YYYY-MM-DD. Ask the caller for it again."}
        # v3: the values must come from the caller, not the model. Doesn't use up a verification attempt.
        if config.GROUNDING_CHECK and turns is not None:
            if not grounding.said_date(" ".join(turns), dob):
                return {
                    "status": "not_said",
                    "message": "The caller hasn't said this date of birth. Don't call "
                    "find_patient again until they have: ask them for it, then pass exactly what they say.",
                }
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
                return {
                    "status": "multiple_matches",
                    "message": "Still more than one match. Don't share any details; "
                    "call handoff with the name and date of birth they gave and what they want.",
                }
        if not matches:
            n = self.store.add_verify_failure(call_id)
            first_dob = self.store.state(call_id, "dob_tried")
            if first_dob is None:
                self.store.set_state(call_id, "dob_tried", dob.isoformat())
            if not candidates or (first_dob and first_dob != dob.isoformat()) or n >= config.MAX_VERIFY_ATTEMPTS:
                # Nobody here has that date of birth, or it's a second guess: spelling a name won't fix it.
                self.store.set_state(call_id, "verify_locked", True)
                return self._not_verified(call_id, name, ctx)
            # The date of birth is on file, the name didn't match: usually speech-to-text mangling the name.
            return {
                "status": "not_found",
                "message": "No match yet. Never say there's no record or that they're not in "
                "the system, and don't read out any names. Ask them to spell their last name, once, then call "
                "find_patient with the spelling and the same date of birth. Don't ask for the date of birth again.",
            }
        if len(matches) > 1:
            self.store.set_needs_phone(call_id, True)
            return {
                "status": "multiple_matches",
                "message": "More than one patient matches. Don't share any details; ask for the phone number on "
                "their file, then call find_patient again with it.",
            }
        p = matches[0]
        self.store.set_verified(call_id, p.id, p.first_name)
        docs = await self.ehr.practitioners()
        return {
            "status": "verified",
            "first_name": p.first_name,
            "usual_doctor": docs.get(p.gp_id or "", None),
            "upcoming_appointments": await self._appointment_list(call_id, p.id),
        }

    async def get_appointments(self, call_id: str) -> dict:
        if not (v := self._verified(call_id)):
            return {"status": "not_verified", "message": "Verify the caller first (name and date of birth)."}
        return {"status": "ok", "upcoming_appointments": await self._appointment_list(call_id, v[0])}

    async def new_patient(
        self, call_id: str, name: str, date_of_birth: str, phone: str, ctx: dict | None = None
    ) -> dict:
        """Note a new patient's details for this call. Nothing is written to the EHR until a booking is confirmed."""
        if self._verified(call_id):
            return {"status": "already_verified", "message": "This caller is already verified as an existing patient."}
        if self._locked(call_id):
            return self._not_verified(call_id, name, ctx)
        if self._emergency(call_id):
            return {"status": "blocked_safety", "message": "This call is on the emergency path; nothing can be booked."}
        parts = name.split()
        if len(parts) < 2:
            return {"status": "bad_input", "message": "Ask for their first and last name."}
        try:
            dob = date.fromisoformat(date_of_birth)
        except ValueError:
            return {"status": "bad_input", "message": "date_of_birth must be YYYY-MM-DD. Ask the caller for it again."}
        turns = (ctx or {}).get("caller_said")
        if config.GROUNDING_CHECK and turns is not None:
            if not grounding.said_date(" ".join(turns), dob):
                return {
                    "status": "not_said",
                    "message": "The caller hasn't said this date of birth. Ask for it, then "
                    "pass exactly what they say.",
                }
            if not grounding.said_phone(turns, phone):
                return {
                    "status": "not_said",
                    "message": "The caller hasn't said this phone number. Ask for the best "
                    "number to reach them, then pass exactly what they say.",
                }
        if any(
            name_score(name, p.first_name, p.last_name) >= 0.72
            for p in await self.ehr.patients_by_birth_date(dob.isoformat())
        ):
            return {
                "status": "existing_patient",
                "message": "Someone with this name and date of birth is already a "
                "patient here. Verify them with find_patient instead.",
            }
        if any(
            name_score(name, p.first_name, p.last_name) >= 0.9 for p in await self.ehr.patients_by_last_name(parts[-1])
        ):
            # Same name, different date of birth: maybe a chart already exists. A second chart for one person is worse
            # than a callback, so the team decides.
            return {
                "status": "maybe_existing",
                "message": "A patient with this name may already have a chart here. "
                "Don't register them and don't mention any record: say the front desk will finish setting them up, "
                'and call handoff (reason "new patient: check for existing chart", with their name, date of birth, '
                "phone and what they want).",
            }
        self.store.set_state(
            call_id,
            "new_patient",
            {"first": " ".join(parts[:-1]), "last": parts[-1], "birth_date": dob.isoformat(), "phone": phone},
        )
        return {
            "status": "ok",
            "first_name": " ".join(parts[:-1]),
            "message": "Noted as a new patient. Don't ask what the visit is for: it's a new-patient visit. Find times "
            "with find_slots. Once they pick one, ask once for the name of their insurance and call "
            "check_insurance, then read the booking back.",
        }

    async def check_insurance(self, call_id: str, carrier: str, ctx: dict | None = None) -> dict:
        """Is this carrier in network? A lookup in the clinic's list, in code (a real clinic would also run a live
        eligibility check through a clearinghouse here). Only a named carrier that isn't on the list is "not accepted":
        a plan type ("it's an HMO"), "not sure" or a name we can't place is never read as a no."""
        turns = (ctx or {}).get("caller_said")
        said = _norm(carrier)
        no_insurance = re.compile(
            r"\b(no|dont have|don'?t have|without|uninsured|self ?pay|cash)\b.*\binsurance\b"
            r"|\b(self ?pay|uninsured|no insurance|paying (myself|cash))\b"
        )
        if (
            config.GROUNDING_CHECK
            and turns is not None
            and (re.fullmatch(r"(none|no|self ?pay|cash|uninsured)", said) or no_insurance.search(said))
            and not no_insurance.search(" ".join(turns).lower())
        ):
            return {
                "status": "not_said",
                "message": "The caller hasn't said they have no insurance. Ask once: \"And "
                "what's the name of your insurance?\"",
            }
        if (
            re.search(r"\b(no|dont have|don't have|without|uninsured|self ?pay|cash)\b", said)
            and "insurance" in said
            or re.fullmatch(r"(none|no|self ?pay|cash|uninsured)", said)
        ):
            self.store.set_state(call_id, "insurance", {"said": carrier, "carrier": None, "accepted": False})
            return {
                "status": "self_pay",
                "message": "No insurance: the visit is self-pay. Say so in a few words, don't "
                'quote a price, and say "self-pay" when you read the booking back.',
            }
        if config.GROUNDING_CHECK and turns is not None and not grounding.said_words(turns, carrier):
            return {
                "status": "not_said",
                "message": "The caller hasn't named this insurance. Ask once: \"And what's "
                'the name of your insurance?", then pass what they say.',
            }
        words = [w for w in said.split() if w not in config.PLAN_WORDS]
        match = next(
            (
                name
                for name, aliases in config.INSURANCE.items()
                if any(re.search(rf"\b{re.escape(a)}\b", said) for a in aliases)
                or any(grounding.similar(w, a.replace(" ", "")) for w in words for a in aliases)
            ),
            None,
        )
        if not match and not words and not any(w in config.PLAN_TYPE_WORDS for w in said.split()):
            # Small talk passed as the carrier: not an answer, and it mustn't use up the one ask (eval Thu 10 Dec).
            return {
                "status": "not_said",
                "message": "That isn't an answer about insurance. Ask once: \"And what's the "
                'name of your insurance?", then pass what they say.',
            }
        if not match and not words:  # only a plan type or "not sure": nothing to look up
            if self.store.state(call_id, "carrier_asked"):
                self.store.set_state(
                    call_id, "insurance", {"said": carrier, "carrier": None, "accepted": True, "unknown": True}
                )
                return {
                    "status": "unknown",
                    "message": "Carrier not given. Don't ask again and don't ask about plan "
                    "types; carry on, and the front desk confirms coverage at the visit.",
                }
            self.store.set_state(call_id, "carrier_asked", True)
            return {
                "status": "need_carrier",
                "message": "That's a plan type, not the insurance company. Ask once for "
                "the company name on their card. Don't ask about plan types.",
            }
        agent = (ctx or {}).get("agent_said")
        if (
            not match
            and config.GROUNDING_CHECK
            and turns is not None
            and agent is not None
            and not re.search(r"insur|coverage|carrier", " ".join(turns + agent).lower())
        ):
            # Nobody has talked about insurance yet, so an unknown name isn't an answer to that question.
            return {
                "status": "not_said",
                "message": "You haven't asked about insurance yet. Ask once: \"And what's "
                'the name of your insurance?", then pass what they say.',
            }
        self.store.set_state(call_id, "insurance", {"said": carrier, "carrier": match, "accepted": bool(match)})
        if match:
            return {
                "status": "accepted",
                "carrier": match,
                "message": "In network. If you're booking, don't comment on it, just read the booking back. If they "
                "only asked, tell them yes, the clinic takes it; the front desk confirms their plan at the visit.",
            }
        return {
            "status": "not_accepted",
            "carrier": carrier,
            "message": f"{carrier} isn't on the clinic's list. Say so plainly: the visit would be self-pay. Don't ask "
            "about plan types and don't quote a price. Ask only \"Would you like to go ahead and book it "
            'anyway?". If yes, say "self-pay" when you read the booking back. If no, offer to pass a '
            "coverage question to the team (handoff, with the insurance name).",
        }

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

    @staticmethod
    def visit_types_block() -> str:
        """Clinic settings, not EHR data: listed even if the EHR is down at call start."""
        vt = "\n".join(f"- {k}: {v}" for k, v in config.VISIT_TYPES.items() if k != "new patient")  # set by code
        return "Visit types (pass one as visit_type):\n" + vt

    async def doctors_block(self) -> str:
        """The clinic's doctors and what they do, read from the EHR at call start (goes into the prompt)."""
        docs, roles = await self.ehr.practitioners(), await self.ehr.roles()
        lines = [
            f"- {docs.get(pid, pid)}: {r['specialty']}. Visit types: {', '.join(r['visit_types'])}."
            + (" Adults only." if r["min_age"] >= 18 else " All ages.")
            for pid, r in roles.items()
        ]
        return "Doctors at this clinic (from the EHR):\n" + "\n".join(lines)

    def _emergency(self, call_id: str) -> bool:
        return any(t["kind"] == "emergency" for t in self.store.call_tasks(call_id))

    @staticmethod
    def directory_block() -> str:
        """The clinic's directory, put into the prompt at call start (dynamic variables): simple questions about
        where and when are answered from here with no tool call."""
        return (
            "Clinic directory (answer where/when questions from here, no tool needed):\n"
            f"- Address: {config.CLINIC_ADDRESS_SPOKEN}. Full postal address, only if asked: {config.CLINIC_ADDRESS}.\n"
            f"- Other office: {config.OTHER_OFFICE_SPOKEN}.\n"
            f"- Phone: {config.CLINIC_PHONE}.\n"
            f"- Hours: {config.HOURS_SPOKEN}.\n"
            f"- Right now the clinic is {timeutil.open_state()}."
        )

    async def red_flag(self, call_id: str, text: str, flags: list[str], verdict: str | None = None) -> dict:
        """Called by the worker's code (not the model) when a caller turn matches the clinic's red-flag list.
        Creates the urgent task itself, so on-call staff are alerted even if the model does nothing."""
        if self._emergency(call_id):
            return {"status": "already_flagged"}
        v = self._verified(call_id)
        # The classifier's verdict goes on the task: "error" means it couldn't answer in time and the call took the
        # emergency path anyway (fail safe), so staff can tell a likely false alarm from a confirmed one.
        why = {
            "error": " (checker didn't answer in time; treated as an emergency to be safe)",
            "unsure": " (checker unsure; treated as an emergency)",
        }.get(verdict or "", "")
        tid = self.store.add_task(
            call_id,
            "emergency",
            "red flag: " + ", ".join(flags) + why,
            f'Caller said: "{text[:200]}"',
            v[0] if v else None,
        )
        return {"status": "flagged", "flags": flags, "verdict": verdict, "task_id": tid}

    async def find_slots(
        self,
        call_id: str,
        from_date: str,
        to_date: str | None = None,
        part_of_day: str = "any",
        doctor: str | None = None,
        same_as: str | None = None,
        visit_type: str | None = None,
        ctx: dict | None = None,
    ) -> dict:
        if self._emergency(call_id):
            return {"status": "blocked_safety", "message": "This call is on the emergency path; nothing can be booked."}
        v, new = self._verified(call_id), self.store.state(call_id, "new_patient")
        if not v and not new:
            return {
                "status": "not_verified",
                "message": "Verify the caller first (name and date of birth), or note them "
                "with new_patient if they've never been here.",
            }
        try:
            start, end = timeutil.window(from_date, to_date, part_of_day)
        except ValueError:
            return {"status": "bad_input", "message": "Dates must be copied from the calendar as YYYY-MM-DD."}
        if new and not v:  # new patients always get a new-patient visit, whatever the model passed
            visit_type, same_as = "new patient", None
        elif not same_as and not (visit_type or "").strip():
            # The service decides which doctors fit; naming a doctor doesn't replace it (real calls dropped it).
            return {
                "status": "bad_input",
                "message": "Ask what the visit is for, in a few words, and pass the matching "
                "visit_type (keep any doctor they named as well).",
            }
        wanted_type = (visit_type or "").strip().lower() or None
        if wanted_type and wanted_type not in config.VISIT_TYPES:
            return {"status": "bad_input", "message": f"visit_type must be one of: {', '.join(config.VISIT_TYPES)}."}
        visit_type = wanted_type or "appointment"
        practitioner_id = None
        eligible: set[str] | None = None  # doctors who offer this visit type and see this patient's age
        if wanted_type and not same_as:
            roles = await self.ehr.roles()
            try:
                dob = date.fromisoformat(
                    new["birth_date"] if new and not v else (await self.ehr.patient(v[0])).birth_date
                )
                t = timeutil.now().date()
                age = t.year - dob.year - ((t.month, t.day) < (dob.month, dob.day))
            except Exception:
                age = None
            eligible = {
                pid
                for pid, r in roles.items()
                if wanted_type in r["visit_types"] and (age is None or r["min_age"] <= age <= r["max_age"])
            }
            if not eligible:
                return {
                    "status": "none",
                    "message": f"No doctor here offers a {wanted_type} for this patient. Say so, "
                    "and offer to pass it to the team (handoff).",
                }
        if same_as:
            a = self.store.label(call_id, same_as)
            if not a or a["kind"] != "appointment":
                return {"status": "bad_input", "message": f"{same_as} is not one of this caller's appointments."}
            if not self._changeable(datetime.fromisoformat(a["data"]["start"])):
                return self._too_close(call_id, a, "moved", ctx)
            practitioner_id, visit_type = a["data"]["practitioner_id"], a["data"]["visit_type"]
        named = None
        if doctor and doctor.lower() not in ("any", "anyone", "any doctor"):
            docs = await self.ehr.practitioners()
            want = _norm(doctor.replace("Dr.", "").replace("Dr ", ""))
            hit = [
                pid for pid, nm in docs.items() if want and grounding.similar(want.split()[-1], _norm(nm).split()[-1])
            ]
            if not hit:
                return {
                    "status": "bad_input",
                    "message": f"No doctor called {doctor}. Doctors: {', '.join(docs.values())}.",
                }
            practitioner_id, named = hit[0], docs[hit[0]]
            if eligible is not None and practitioner_id not in eligible:
                docs = await self.ehr.practitioners()
                return {
                    "status": "wrong_doctor",
                    "message": f"{docs[practitioner_id]} doesn't do a {wanted_type} for "
                    f"this patient. Doctors who do: {', '.join(docs[p] for p in eligible)}. Ask which they'd like.",
                }
        if part_of_day not in config.PART_OF_DAY:
            return {"status": "bad_input", "message": f"part_of_day must be one of: {', '.join(config.PART_OF_DAY)}."}
        if part_of_day == "evening":  # no doctor works after closing: say so instead of quietly offering daytimes
            return {
                "status": "none",
                "message": "The clinic has no evening hours (" + config.HOURS_SPOKEN + "). Say so "
                "plainly, then ask if a daytime time could work, or offer to pass it to the team (handoff).",
            }
        earliest = timeutil.earliest_bookable()
        horizon = timeutil.now() + timedelta(days=config.BOOKING_HORIZON_DAYS)
        q_start, q_end = max(start, earliest), min(end, horizon)

        def ok(s: Slot) -> bool:
            return (
                timeutil.is_open_day(s.start.date())
                and s.start >= earliest
                and (eligible is None or s.practitioner_id in eligible)
            )

        slots = (
            [s for s in await self.ehr.free_slots(q_start, q_end, practitioner_id) if ok(s)] if q_start < q_end else []
        )
        none_in_window = not slots
        if none_in_window:
            # Nearest free slots before or after the window, closest first.
            before = (
                [s for s in await self.ehr.free_slots(earliest, max(start, earliest), practitioner_id) if ok(s)]
                if start > earliest
                else []
            )
            after = [s for s in await self.ehr.free_slots(max(end, earliest), horizon, practitioner_id) if ok(s)]

            def dist(s: Slot) -> float:
                return (start - s.start).total_seconds() if s.start < start else (s.start - end).total_seconds()

            slots = sorted(before[-config.MAX_SLOTS_RETURNED :] + after[: config.MAX_SLOTS_RETURNED], key=dist)[
                : config.MAX_SLOTS_RETURNED
            ]
            slots.sort(key=lambda s: s.start)
        else:
            slots = self._spread(slots, config.MAX_SLOTS_RETURNED)
        out = []
        for s in slots:
            label = self.store.put_label(
                call_id,
                "S",
                "slot",
                s.id,
                {
                    "slot_id": s.id,
                    "start": s.start.isoformat(),
                    "when": timeutil.spoken(s.start),
                    "doctor": s.practitioner_name,
                    "practitioner_id": s.practitioner_id,
                    "visit_type": visit_type,
                },
            )
            out.append({"label": label, "when": timeutil.spoken(s.start), "doctor": s.practitioner_name})
        who = f"{named} has" if named else "There's"
        return {
            "status": "ok" if out else "none",
            "none_in_window": none_in_window,
            "slots": out,
            "message": (
                f"{who} nothing free in that window; these are the nearest. Say so."
                if none_in_window and out
                else f"{who} nothing free in the next two weeks. Say so plainly"
                + (
                    ", then offer the soonest with another doctor (find_slots without doctor) or a callback "
                    "from the team (handoff)."
                    if named
                    else ", and offer a callback from the team (handoff)."
                )
                if not out
                else ""
            ),
        }

    async def _book_slot(self, call_id: str, patient_id: str, slot_label: dict, key: str) -> dict:
        d = slot_label["data"]
        for attempt in (1, 2):
            try:
                appt = await self.ehr.book(d["slot_id"], patient_id, d["visit_type"], key)
                label = self.store.put_label(
                    call_id,
                    "A",
                    "appointment",
                    appt.id,
                    {
                        "appointment_id": appt.id,
                        "start": appt.start.isoformat(),
                        "when": timeutil.spoken(appt.start),
                        "doctor": appt.practitioner_name,
                        "practitioner_id": appt.practitioner_id,
                        "visit_type": appt.visit_type,
                    },
                )
                return {
                    "status": "booked",
                    "appointment": label,
                    "appointment_id": appt.id,
                    "when": timeutil.spoken(appt.start),
                    "doctor": appt.practitioner_name,
                    "start": appt.start.isoformat(),
                }
            except SlotTaken:
                return {"status": "slot_taken"}
            except EHRError as e:
                log.warning("book attempt %d failed: %s", attempt, e)
                await asyncio.sleep(0.3)
        # Unclear whether it went through: read back from the EHR before saying anything.
        try:
            if appt := await self.ehr.find_by_key(key):
                return {
                    "status": "booked",
                    "appointment_id": appt.id,
                    "when": timeutil.spoken(appt.start),
                    "doctor": appt.practitioner_name,
                }
        except EHRError:
            pass
        return {"status": "ehr_error"}

    async def _alternatives(self, call_id: str, slot_label: dict) -> list[dict]:
        day = datetime.fromisoformat(slot_label["data"]["start"]).date().isoformat()
        d = slot_label["data"]  # same day, same doctor, same visit type
        r = await self.find_slots(call_id, day, None, "any", doctor=d["doctor"], visit_type=d["visit_type"])
        return r.get("slots", [])

    async def book(self, call_id: str, slot: str, ctx: dict) -> dict:
        if self._emergency(call_id):
            return {"status": "blocked_safety", "message": "This call is on the emergency path; nothing can be booked."}
        v, new = self._verified(call_id), self.store.state(call_id, "new_patient")
        if not v and not new:
            return {"status": "not_verified", "message": "Verify the caller first."}
        s = self.store.label(call_id, slot)
        if not s or s["kind"] != "slot":
            return {"status": "bad_input", "message": f"{slot} was not offered on this call. Use find_slots first."}
        start = datetime.fromisoformat(s["data"]["start"])
        readback = ctx.get("readback", "")
        said_back = is_readback(readback, start) and names_doctor(readback, s["data"]["doctor"])
        if v:
            action = f"Book {v[1]} an appointment on {s['data']['when']} with {s['data']['doctor']}"
            if refused := await self._check_yes(call_id, action, ctx, said_back, "the day, time and doctor"):
                return refused
            patient_id = v[0]
        else:
            # New patient. Order enforced here: time picked -> insurance checked -> read back -> yes -> register + book.
            ins = self.store.state(call_id, "insurance")
            if not ins:
                return {
                    "status": "insurance_needed",
                    "message": "Nothing was booked. Before booking a new patient, ask "
                    'once: "And what\'s the name of your insurance?", then call check_insurance.',
                }
            pay = (
                (f"with {ins['carrier']}" if ins["carrier"] else "insurance to be confirmed")
                if ins["accepted"]
                else "self-pay"
            )
            action = f"Book {new['first']} {new['last']} a new-patient visit on {s['data']['when']} with {s['data']['doctor']}, {pay}"
            ok = said_back and (ins["accepted"] or bool(re.search(r"self[- ]?pay", readback.lower())))
            if refused := await self._check_yes(
                call_id,
                action,
                ctx,
                ok,
                "the day, time and doctor" + ("" if ins["accepted"] else ", and that it's self-pay"),
            ):
                return refused
            try:
                carrier = (
                    (ins["carrier"] or "not given, confirm at the visit") if ins["accepted"] else None
                )  # None = self-pay
                patient_id = await self.ehr.register_patient(
                    new["first"], new["last"], new["birth_date"], new["phone"], carrier, f"{call_id}:patient"
                )
            except (EHRError, KeyError) as e:
                log.warning("registration failed: %r", e)
                tid = self.store.add_task(
                    call_id, "callback", "new patient registration failed", f"{action}. Phone: {new['phone']}.", None
                )
                return {
                    "status": "ehr_error",
                    "task_id": tid,
                    "message": "The clinic system isn't responding and nothing "
                    "is booked. Tell the caller the front desk will call them to finish booking, and don't say it's booked.",
                }
            self.store.set_verified(call_id, patient_id, new["first"])
        r = await self._book_slot(call_id, patient_id, s, f"{call_id}:book:{s['data']['slot_id']}")
        if r["status"] == "slot_taken":
            r["alternatives"] = await self._alternatives(call_id, s)
            r["message"] = "Someone just took that slot. Offer these instead."
        elif r["status"] == "ehr_error":
            tid = self.store.add_task(call_id, "callback", "booking failed: EHR unavailable", action, patient_id)
            r["message"] = (
                "The clinic system isn't responding and nothing is confirmed. Tell the caller the front desk "
                "will call them to confirm, and don't say it's booked."
            )
            r["task_id"] = tid
        elif r["status"] == "booked" and not v:
            r["new_patient"] = True
            r["message"] = f"Booked and registered. After confirming the time, tell them to {config.NEW_PATIENT_PREP}."
        return r

    async def cancel(self, call_id: str, appointment: str, ctx: dict) -> dict:
        if not (v := self._verified(call_id)):
            return {"status": "not_verified", "message": "Verify the caller first."}
        a = self.store.label(call_id, appointment)
        if not a or a["kind"] != "appointment":
            return {"status": "bad_input", "message": f"{appointment} is not one of this caller's appointments."}
        start = datetime.fromisoformat(a["data"]["start"])
        if not self._changeable(start):
            return self._too_close(call_id, a, "cancelled", ctx)
        action = f"Cancel {v[1]}'s appointment on {a['data']['when']} with {a['data']['doctor']}"
        others = [
            datetime.fromisoformat(x["data"]["start"])
            for x in self.store.labels(call_id, "appointment")
            if x["label"] != a["label"]
        ]
        if refused := await self._check_yes(call_id, action, ctx, is_readback(ctx.get("readback", ""), start, *others)):
            return refused
        for attempt in (1, 2):
            try:
                await self.ehr.cancel(a["data"]["appointment_id"], "cancelled by patient on phone")
                return {
                    "status": "cancelled",
                    "when": a["data"]["when"],
                    "doctor": a["data"]["doctor"],
                    "start": a["data"]["start"],
                    "other_starts": [o.isoformat() for o in others],
                    # Row #18: never a bare "that's cancelled", and no rebooking pitch to everyone.
                    "message": f"Say it's cancelled, naming it: {a['data']['when']} with {a['data']['doctor']}. "
                    "Then ask if there's anything else. Offer a new time only if they ask for one.",
                }
            except EHRError:
                await asyncio.sleep(0.3)
        tid = self.store.add_task(call_id, "cancel", "cancel failed: EHR unavailable", action, v[0])
        return {
            "status": "ehr_error",
            "task_id": tid,
            "message": "Couldn't cancel right now. Tell the caller the front desk will cancel it and call them to confirm.",
        }

    async def reschedule(self, call_id: str, appointment: str, slot: str, ctx: dict) -> dict:
        if self._emergency(call_id):
            return {"status": "blocked_safety", "message": "This call is on the emergency path; nothing can be booked."}
        if not (v := self._verified(call_id)):
            return {"status": "not_verified", "message": "Verify the caller first."}
        a = self.store.label(call_id, appointment)
        s = self.store.label(call_id, slot)
        if not a or a["kind"] != "appointment":
            return {"status": "bad_input", "message": f"{appointment} is not one of this caller's appointments."}
        if not s or s["kind"] != "slot":
            return {"status": "bad_input", "message": f"{slot} was not offered on this call. Use find_slots first."}
        if not self._changeable(datetime.fromisoformat(a["data"]["start"])):
            return self._too_close(call_id, a, "moved", ctx)
        action = f"Move {v[1]}'s appointment from {a['data']['when']} to {s['data']['when']} with {s['data']['doctor']}"
        ok = is_readback(
            ctx.get("readback", ""),
            datetime.fromisoformat(s["data"]["start"]),
            datetime.fromisoformat(a["data"]["start"]),
        ) and names_doctor(ctx.get("readback", ""), s["data"]["doctor"])
        if refused := await self._check_yes(
            call_id, action, ctx, ok, "the new day, time and doctor, and that the old one will be cancelled"
        ):
            return refused
        s["data"]["visit_type"] = a["data"]["visit_type"]
        # 1) Book the new slot first, so the caller never ends up with nothing.
        r = await self._book_slot(
            call_id, v[0], s, f"{call_id}:move:{a['data']['appointment_id']}:{s['data']['slot_id']}"
        )
        if r["status"] == "slot_taken":
            return {
                "status": "slot_taken",
                "alternatives": await self._alternatives(call_id, s),
                "message": "The new slot was just taken; the old appointment is unchanged. Offer these instead.",
            }
        if r["status"] != "booked":
            tid = self.store.add_task(call_id, "callback", "reschedule failed: EHR unavailable", action, v[0])
            return {
                "status": "ehr_error",
                "task_id": tid,
                "message": "Nothing changed: the old appointment still stands. The front desk will call back.",
            }
        # 2) Then cancel the old one.
        for attempt in (1, 2):
            try:
                await self.ehr.cancel(a["data"]["appointment_id"], "rescheduled by patient on phone")
                return {
                    "status": "rescheduled",
                    "new": {"appointment": r.get("appointment"), "when": r["when"], "doctor": r["doctor"]},
                    "old_cancelled": a["data"]["when"],
                    "appointment_id": r["appointment_id"],
                    "start": r.get("start"),
                    "old_start": a["data"]["start"],
                }
            except EHRError:
                await asyncio.sleep(0.3)
        tid = self.store.add_task(call_id, "cancel", "reschedule: old appointment not cancelled", action, v[0])
        return {
            "status": "partial",
            "new": {"when": r["when"], "doctor": r["doctor"]},
            "task_id": tid,
            "appointment_id": r["appointment_id"],
            "message": f"The new appointment is booked, but the old one on {a['data']['when']} couldn't be cancelled "
            "yet. Tell the caller exactly that, and that the front desk will cancel it.",
        }

    async def handoff(
        self,
        call_id: str,
        reason: str,
        summary: str,
        emergency: bool = False,
        urgent: bool = False,
        callback_number: str | None = None,
        update: bool = False,
        ctx: dict | None = None,
    ) -> dict:
        """A task for the clinic team. There is no live transfer: the team calls back."""
        v = self._verified(call_id)
        tasks = self.store.call_tasks(call_id)
        turns = (ctx or {}).get("caller_said", [])
        if emergency:  # the model saw an emergency the red-flag check didn't
            existing = [t for t in tasks if t["kind"] == "emergency"]
            tid = (
                existing[0]["id"]
                if existing
                else self.store.add_task(call_id, "emergency", reason, summary, v[0] if v else None, urgent=True)
            )
            return {
                "status": "emergency",
                "task_id": tid,
                "message": f'Say exactly: "{config.EMERGENCY_LINE}" Nothing else: no advice, no questions, no '
                "callback promise. Then call end_call.",
            }
        if (
            callback_number
            and config.GROUNDING_CHECK
            and ctx is not None
            and not grounding.said_phone(turns, callback_number)
        ):
            return {
                "status": "not_said",
                "message": "The caller hasn't said this callback number. Leave callback_number "
                "empty unless they give a different number to call back on.",
            }
        # The one detail the team can't act without, asked for before the task exists: handed off first, the caller
        # gave the pharmacy or fax number afterwards and hung up, or the follow-up never reached the task (eval Thu 10
        # Dec). Asked once; if they don't know, the next call goes through.
        about = (reason + " " + summary).lower()
        need = None
        if re.search(r"\bfax", about) and not grounding.phone_numbers(summary):
            need = ("fax", "the fax number it should go to")
        elif (
            re.search(r"refill", about)
            or re.search(r"prescription", about)
            and re.search(r"arriv|receiv|sent|wrong", about)
        ) and not re.search(r"pharmac|cvs|walgreens|rite aid", about):
            need = ("pharmacy", "which pharmacy it should go to (name and street)")
        # Not on a line that's been unclear twice in a row: the answer couldn't be heard, and the caller hung up before
        # the second try reached the team (eval Fri 11 Dec). The team calls back and asks.
        if need and (ctx or {}).get("unclear_streak", 0) < 2 and not self.store.state(call_id, f"asked_{need[0]}"):
            self.store.set_state(call_id, f"asked_{need[0]}", True)
            return {
                "status": "missing_details",
                "message": f"Nothing was sent yet. Ask {need[1]}, then call handoff "
                "with it in the summary. If they don't know, call handoff again without it.",
            }
        # Every phone or fax number the caller gave (minus ones they corrected) must reach the team: the task can't be
        # edited after the call.
        text = re.sub(r"\D", "", summary + " " + (callback_number or ""))
        given = grounding.numbers_given(turns)
        missing = [n for n in given if n[-7:] not in text]
        if missing:
            spaced = f"{missing[0][:3]} {missing[0][3:6]} {missing[0][6:]}"
            return {
                "status": "missing_details",
                "message": f"Nothing was sent. The caller gave the number {spaced}; put "
                "it in the summary (say what it's for), and any deadline they gave in their own words, then call "
                "handoff again.",
            }
        # A number goes into a task nobody can correct after the call: the caller must have heard it read back.
        agent_digits = grounding.spoken_digits(" ".join((ctx or {}).get("agent_said", [])))
        unread = [n for n in given if n[-7:] not in agent_digits]
        if unread and (ctx or {}).get("agent_said") is not None:
            spaced = f"{unread[0][:3]} {unread[0][3:6]} {unread[0][6:]}"
            return {
                "status": "read_back_number",
                "message": f"Nothing was sent. Read the number back digit by digit "
                f"({spaced}) and ask if that's right. Call handoff after they confirm.",
            }
        if callback_number:
            summary += f" Call back on {callback_number}."
        # More about a request already passed on (the caller pushing back): add to that task, don't make a second one.
        handed = [
            t for t in tasks if t["kind"] == "callback" and not t["reason"].startswith("appointment change request")
        ]
        same = (
            handed[-1] if update and handed else next((t for t in handed if _norm(t["reason"]) == _norm(reason)), None)
        )
        if not v and (tid := self.store.state(call_id, "unverified_task")):  # an unverified caller has one task
            same = next((t for t in tasks if t["id"] == tid), same)
        if same:
            self.store.update_task(same["id"], f"Later: {summary}", urgent)
            told = (
                "Don't repeat when they'll hear back; say in a few words that it's noted."
                if self.store.state(call_id, "window_told")
                else f'Say this, in these words: "{self._window_line(call_id, urgent)}"'
            )
            return {
                "status": "queued",
                "task_id": same["id"],
                "urgent": urgent or bool(same["urgent"]),
                "message": "Added to the request the team already has"
                + (", now marked urgent" if urgent else "")
                + ". "
                + told,
            }
        tid = self.store.add_task(call_id, "callback", reason, summary, v[0] if v else None, urgent=urgent)
        if self.store.state(call_id, "window_told"):
            msg = (
                "Added for the team. You've already told the caller when they'll hear back: don't repeat it. Say in a "
                "few words that it's noted" + (" and marked urgent" if urgent else "") + "."
            )
        else:
            msg = (
                f'Passed to the clinic team. Say this, in these words: "{self._window_line(call_id, urgent)}" Then '
                "ask if there's anything else. There is no live transfer: never say you're transferring or "
                "connecting them, and never give another number to call."
            )
        return {"status": "queued", "task_id": tid, "urgent": urgent, "message": msg}

    async def request_refill(
        self,
        call_id: str,
        medication: str,
        pharmacy: str | None = None,
        pharmacy_unknown: bool = False,
        out_of_medicine: bool = False,
        ctx: dict | None = None,
    ) -> dict:
        """A refill request for the verified caller's doctor (a task: there's no e-prescribing here)."""
        if not (v := self._verified(call_id)):
            return {"status": "not_verified", "message": "Verify whose refill it is first (name and date of birth)."}
        ctx = ctx or {}
        turns = ctx.get("caller_said")
        words = re.findall(r"[a-z]+", medication.lower())
        if any(grounding.same_drug(w, c) for w in words for c in config.NOT_PRESCRIBED):
            return {
                "status": "not_offered",
                "message": "The clinic doesn't prescribe this medicine. Say so plainly, "
                "without advice, and offer to pass a question to their doctor's team (handoff).",
            }
        if any(grounding.same_drug(w, c) for w in words for c in config.NO_PHONE_REFILLS):
            return {
                "status": "needs_visit",
                "message": "This medicine is in a category the clinic only renews at a visit, "
                "never over the phone. Say that, without naming a policy or giving advice, and offer a follow-up "
                "visit with their doctor, or to pass a question to the doctor's team (handoff).",
            }
        if config.GROUNDING_CHECK and turns is not None and not grounding.said_words(turns, medication):
            return {
                "status": "not_said",
                "message": "The caller hasn't said this medicine. Ask which medicine (ask them "
                "to spell it if it's unclear), then pass the name as they said it.",
            }
        if pharmacy and config.GROUNDING_CHECK and turns is not None and not grounding.said_words(turns, pharmacy):
            if not self.store.state(call_id, "pharmacy_retry"):
                self.store.set_state(call_id, "pharmacy_retry", True)
                return {
                    "status": "not_said",
                    "message": "That pharmacy isn't in the caller's words. Pass it exactly as "
                    "they said it (name and street).",
                }
            # Never a guess: a pharmacy we can't match to the caller's words is recorded as not given.
            pharmacy = None
        # pharmacy_unknown counts only once the pharmacy was asked about: by this tool, or by the agent on its own (it
        # had asked twice and the tool still said "ask once", eval Fri 11 Dec).
        asked = any("pharmac" in t.lower() and "?" in t for t in (ctx or {}).get("agent_said", []))
        if not pharmacy and not asked and not self.store.state(call_id, "pharmacy_asked"):
            self.store.set_state(call_id, "pharmacy_asked", True)
            return {
                "status": "ask_pharmacy",
                "message": "Nothing was sent. Ask once which pharmacy they'd like it sent "
                "to. If they don't know, or you can't make it out, call request_refill again with pharmacy_unknown.",
            }
        pharmacy_text = pharmacy or "not given, confirm with the patient"
        readback = ctx.get("readback", "")
        ok = (
            "?" in readback
            and grounding.said_words([readback], medication)
            and (not pharmacy or grounding.said_words([readback], pharmacy))
        )
        action = f"Send a refill request for {medication} (pharmacy: {pharmacy or 'not given'}) to {v[1]}'s doctor"
        if refused := await self._check_yes(
            call_id, action, ctx, ok, "the medicine and the pharmacy" if pharmacy else "the medicine"
        ):
            return refused
        doctor = (await self.ehr.practitioners()).get((await self.ehr.patient(v[0])).gp_id or "", "their doctor")
        summary = f"Refill request for {v[1]}: {medication}. Pharmacy: {pharmacy_text}. Doctor: {doctor}."
        if out_of_medicine:
            summary += " The patient has run out."
        tid = self.store.add_task(call_id, "refill", f"refill: {medication}", summary, v[0], urgent=out_of_medicine)
        # One timeframe on every path (real-call row #28: never a timeframe other than the callback window), said once.
        self.store.set_state(call_id, "window_told", True)
        return {
            "status": "requested",
            "task_id": tid,
            "medication": medication,
            "pharmacy": pharmacy or "not given",
            "message": f"Say this, in these words: \"I've passed your refill request for {medication} to {doctor}'s "
            "team"
            + (", marked urgent since you've run out" if out_of_medicine else "")
            + f", and {self._when()}."
            + ('"' if pharmacy else " They'll confirm the pharmacy with you then.\"")
            + " Never say it has been sent, approved or filled.",
        }

    async def search_knowledge_base(self, call_id: str, question: str) -> dict:
        r = await kb.search(question)
        if r.get("error"):
            return {
                "status": "error",
                "message": "The lookup didn't work just now. Don't guess: say you can't check that "
                "right now and offer to pass the question to the team (handoff).",
            }
        if r["found"]:
            return {
                "status": "found",
                "answer": r["answer"],
                "message": "Tell the caller only this, in your own words.",
            }
        return {
            "status": "not_found",
            "message": "The clinic's information doesn't say. Don't guess, confirm or deny. "
            "If it's about the location, say you couldn't say, give the address, and ask if that sounds like the "
            "right place. Otherwise offer to pass the question to the team (handoff).",
        }
