"""LiveKit voice worker: the receptionist on the call. It talks; every EHR action goes through the Clinic API.

Run:  uv run python -m clinic_agent.agent dev
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field

import httpx
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    RunContext,
    StopResponse,
    cli,
    function_tool,
    llm,
    room_io,
    stt,
)
from livekit.plugins import deepgram, noise_cancellation, openai, silero

from . import config, safety, security
from .prompt import GREETING, PROMPT_VERSION, build_instructions

log = logging.getLogger("agent")


class ClinicClient:
    """Calls the Clinic API for one call."""

    def __init__(self, call_id: str, base: str = config.CLINIC_API) -> None:
        self.call_id = call_id
        self.http = httpx.AsyncClient(base_url=base, timeout=30, headers=security.worker_headers())

    async def start(self) -> dict:
        r = await self.http.post("/api/calls", json={"call_id": self.call_id})
        r.raise_for_status()
        return r.json()

    async def tool(self, name: str, args: dict, ctx: dict | None = None) -> dict:
        try:
            r = await self.http.post(f"/api/calls/{self.call_id}/tools/{name}", json={"args": args, "ctx": ctx or {}})
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError as e:
            log.warning("tool %s failed: %r", name, e)
            if name in ("book", "cancel", "reschedule", "request_refill"):
                # We don't know if the write happened (it may have finished after we gave up). Never say it failed.
                if name == "request_refill":
                    return {
                        "status": "unknown",
                        "message": "The clinic system was too slow to confirm. Don't say it "
                        "was passed on or that it failed: say the team will confirm the refill request with them, "
                        "and call handoff with the medicine and pharmacy.",
                    }
                return {
                    "status": "unknown",
                    "message": "The clinic system was too slow to confirm. Don't say it "
                    "worked or failed. Tell the caller you're double-checking, then call get_appointments and "
                    "tell them what it shows.",
                }
            return {
                "status": "error",
                "message": "The clinic system isn't responding. Offer a callback from the front desk.",
            }

    async def transcript(self, role: str, text: str) -> None:
        try:
            await self.http.post(f"/api/calls/{self.call_id}/transcript", json={"role": role, "text": text})
        except httpx.HTTPError:
            pass

    async def note(self, kind: str, **fields) -> None:
        try:
            await self.http.post(f"/api/calls/{self.call_id}/note", json={"kind": kind, **fields})
        except httpx.HTTPError:
            pass

    async def end(self) -> None:
        try:
            await self.http.post(f"/api/calls/{self.call_id}/end")
        finally:
            await self.http.aclose()


WRITES = {"book", "cancel", "reschedule", "request_refill"}


def _out(result: dict) -> str:
    result = {
        k: v
        for k, v in result.items()
        if k not in ("ms", "classifier", "appointment_id", "task_id", "start", "old_start", "other_starts")
    }
    return json.dumps(result)


# Spoken by code when a tool starts, so the line is never silent; not added to the history. The tool's result waits
# up to FILLER_WAIT_S for it to finish, so the answer never cuts it off mid-sentence.
FILLERS = {
    "find_patient": ["One moment.", "Let me find you."],
    "get_appointments": ["One sec.", "Let me check."],
    "find_slots": ["Let me check.", "One moment."],
    "book": ["Booking that now.", "One moment."],
    "cancel": ["Cancelling that now.", "One moment."],
    "reschedule": ["Moving it now.", "One moment."],
    "new_patient": ["One moment.", "Let me note that."],
    "check_insurance": ["Let me check.", "One moment."],
    "request_refill": ["Noting that now.", "One moment."],
    "search_knowledge_base": ["Let me check.", "One sec."],
}
FILLER_WAIT_S = 1.5


@dataclass
class TurnCheck:
    """What code decided about a caller turn before the model answers."""

    emergency_line: str | None = None  # spoken by code, then the call ends; the model doesn't reply
    notes: list[str] = field(default_factory=list)  # added to the conversation for the model, and kept


class ReceptionistAgent(Agent):
    def __init__(self, clinic: ClinicClient, context: str) -> None:
        super().__init__(instructions=build_instructions(context))
        self.clinic = clinic
        self._filler_n = 0
        self._flagged = False
        self._turn_conf: tuple[float, list[str]] | None = None  # this turn's speech-to-text confidence, unsure words
        self._unclear_turns: set[int] = set()  # positions of caller turns speech-to-text wasn't sure about
        self._unclear_streak = 0
        self._handed = False  # a request has reached the team on this call
        self._lookup_closed = False  # verification failed for good; the caller has been told once
        self._note_ids: set[str] = set()
        self._waiting: str | None = None  # a handoff refused until a detail is asked or read back: not sent yet
        self.hang_up = None  # set by the live worker: ends the call. Text evals leave it unset and read `ended`.
        self.ended = False

    async def stt_node(self, audio, model_settings):
        """The default speech-to-text, plus how sure it was: the mean word confidence, and the words below the
        per-word floor (one mumbled pharmacy name among ten clear words still averages fine)."""
        async for ev in Agent.default.stt_node(self, audio, model_settings):
            if getattr(ev, "type", None) == stt.SpeechEventType.FINAL_TRANSCRIPT and ev.alternatives:
                alt = ev.alternatives[0]
                unsure = [
                    str(w)
                    for w in (alt.words or [])
                    if isinstance(getattr(w, "confidence", None), float)
                    and w.confidence < config.ASR_MIN_WORD_CONFIDENCE
                ]
                mean, words = self._turn_conf or (1.0, [])
                self._turn_conf = (min(mean, alt.confidence), words + unsure)
            yield ev

    async def on_user_turn_completed(self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage) -> None:
        """Checks in code on every caller turn, before the model answers; see check_turn."""
        conf, self._turn_conf = self._turn_conf, None
        check = await self.check_turn(new_message.text_content or "", *(conf or (None, [])))
        if check.emergency_line:
            self.say_and_hang_up(self.session, check.emergency_line)
            raise StopResponse()  # the model doesn't answer this turn
        turn_ctx.items[:] = [i for i in turn_ctx.items if i.id not in self._note_ids]  # last turn's notes are stale
        for note in check.notes:
            turn_ctx.add_message(role="system", content=note)  # this reply...
        await self.keep_notes(check.notes)  # ...and every later one (LiveKit drops turn_ctx edits after the reply)

    async def keep_notes(self, notes: list[str]) -> None:
        """Keeps this turn's notes in the context for later replies, replacing the previous turn's notes: a
        reminder that is no longer true (NOT DONE YET after the handoff went through) must not stay behind."""
        if notes or self._note_ids:
            ctx = self.chat_ctx.copy()
            ctx.items[:] = [i for i in ctx.items if i.id not in self._note_ids]
            self._note_ids = {ctx.add_message(role="system", content=note).id for note in notes}
            await self.update_chat_ctx(ctx)
        if self.clinic:
            for note in notes:
                kind = (
                    "unclear"
                    if note.startswith("UNCLEAR")
                    else "not_done"
                    if note.startswith("NOT DONE")
                    else "pushback"
                    if note.startswith("The caller is pushing")
                    else "note"
                )
                await self.clinic.note(kind, text=note)

    def context_size(self) -> dict:
        """Approximate tokens sent to the model on every turn (4 characters a token), by part."""
        from livekit.agents.llm.utils import build_legacy_openai_schema

        prompt = len(build_instructions("")) // 4
        variables = len(self.instructions) // 4 - prompt
        tools = sum(len(json.dumps(build_legacy_openai_schema(t))) for t in self.tools) // 4
        return {"prompt": prompt, "variables": variables, "tools": tools, "n_tools": len(self.tools)}

    def say_and_hang_up(self, session: AgentSession, line: str) -> None:
        """Code speaks the line (not interruptible), then the call ends."""
        self.ended = True
        h = session.say(line, allow_interruptions=False)
        if self.hang_up:
            h.add_done_callback(lambda _: self.hang_up())

    async def check_turn(
        self, text: str, confidence: float | None = None, unsure_words: list[str] | None = None
    ) -> TurnCheck:
        """Decided by code on every caller turn (the live hook and the text evals both call this):
        - Red flag (safety.check: patterns, then a classifier on matches only): the API creates the urgent task, code
          speaks the emergency line and the call ends. The model never gets a turn to triage or reassure.
        - Unclear audio: speech-to-text wasn't sure, so nothing from this turn may be used as a name, medicine,
          pharmacy or number (code drops it from what tool arguments are checked against). Counted in code: the
          second unclear turn in a row stops the re-asking."""
        out = TurnCheck()
        if not self._flagged:
            flag = await safety.check(text)
            if flag["emergency"]:
                self._flagged = True
                # The line is said now; the urgent task is filed alongside it, never in front of it.
                _background(self._file_red_flag(text, flag))
                out.emergency_line = config.EMERGENCY_LINE + (
                    config.EMERGENCY_LINE_SELF_HARM if "self-harm" in flag["flags"] else ""
                )
                return out
        if self._waiting and DROPPED.search(text.lower()):
            self._waiting = None  # "never mind": the caller let the request go
        if self._waiting:
            # Remind the model every turn until the refused call goes through.
            out.notes.append(
                f"NOT DONE YET: {self._waiting} hasn't gone through. If the caller has just confirmed or "
                "given the detail, call it again now. Until it succeeds, never say it's done, sent, booked "
                "or passed on."
            )
        if self._lookup_closed:
            # v10: after "I'm not finding it" the model said the same line, word for word, to every new birthday.
            out.notes.append(
                "LOOKUP CLOSED: the caller has heard that you couldn't find it and that the team will call back. "
                "Don't say either again. If they offer another date of birth or ask you to look up their name, say "
                "in one sentence that you can't check other details on this call and the team will sort it out "
                "when they call. Then ask for the best number if you don't have it yet, otherwise ask if there's "
                "anything else."
            )
        if not self._handed and PUSHBACK.search(text.lower()):
            # v11: pushed before anything was filed, the model said "they'll call you back as soon as they can".
            out.notes.append(
                'The caller is pushing for a quick answer. Don\'t give or hint at any time: no "soon", "as soon '
                'as", "shortly", "right away" or "today". The only timeframe is the one handoff gives you.'
            )
        if self._handed and PUSHBACK.search(text.lower()):
            # Row #46: pushed on timing, the model improvised "they'll be in touch as soon as they can" (1 in 3, v9b).
            out.notes.append(
                "The caller is pushing on timing. The team already has the request: say so in one short "
                "sentence. If they gave a new deadline or reason, call handoff with update=true and "
                'urgent=true first. Don\'t give or hint at any time: no "soon", "as soon as", '
                '"shortly", "right away" or "today", and no other number to call.'
            )
        unclear = confidence is not None and (confidence < config.ASR_MIN_CONFIDENCE or bool(unsure_words))
        if not unclear:
            self._unclear_streak = 0
            return out
        self._unclear_turns.add(len(self._user_turns()))  # this turn isn't in the context yet: it's the next one
        self._unclear_streak += 1
        which = f" (unsure of: {', '.join(unsure_words[:4])})" if unsure_words else ""
        if self._unclear_streak == 1:
            out.notes.append(
                f"UNCLEAR AUDIO: speech recognition wasn't sure about the caller's last words{which}, so "
                "they may be wrong. Don't use any name, medicine, pharmacy or number from them. Ask for just "
                "that one thing again."
            )
        else:
            out.notes.append(
                "UNCLEAR AUDIO, second time in a row: don't ask again. Say you're having trouble hearing "
                "that part, and carry on without it (for a refill: pharmacy_unknown). If you still don't know "
                "what they need and nothing has been passed to the team yet, call handoff with what you do "
                'have: their name if you heard it clearly, otherwise "Caller (no name given)", and that '
                "the line was too unclear to understand the request."
            )
        return out

    async def _file_red_flag(self, text: str, flag: dict) -> None:
        args = {"text": text, "flags": flag["flags"], "verdict": flag.get("verdict")}
        for _ in range(3):
            try:
                if (await self.clinic.tool("red_flag", args)).get("status") in ("flagged", "already_flagged"):
                    return
            except Exception:
                log.exception("red_flag task failed")
            await asyncio.sleep(1)

    def _filler(self, context: RunContext, tool: str):
        """Say a short holding line, unless the agent is already speaking (e.g. the LLM said "let me check")
        or there is no voice (text-only evals)."""
        session = context.session
        if session.tts is None or tool not in FILLERS or session.agent_state == "speaking":
            return
        options = FILLERS[tool]
        self._filler_n += 1
        try:
            return session.say(options[self._filler_n % len(options)], add_to_chat_ctx=False)
        except Exception:
            log.debug("filler failed", exc_info=True)
        return None

    async def _run(self, context: RunContext, tool: str, args: dict, ctx: dict | None = None) -> str | llm.ToolResult:
        """Holding line + tool call in parallel; the result waits for the holding line to finish (bounded)."""
        # An identity call with details still missing only gets back the next question: no holding line for that.
        h = None if tool in IDENTITY and not all(args.get(k) for k in IDENTITY[tool]) else self._filler(context, tool)
        result = await self.clinic.tool(tool, args, ctx)
        st = result.get("status")
        if st == "ask" and result.get("say"):
            # Code says the next question itself: no second model call just to read it out (saves ~1-3 s a turn).
            context.session.say(result["say"])
            return llm.ToolResult(_out(result), reply_required=False)
        if tool == "handoff" and st == "queued":
            self._handed = True
        if tool in ("find_patient", "new_patient") and result.get("final"):
            self._handed = self._lookup_closed = True  # verification is over and code filed the team's task
        # While a write or handoff waits on the caller, every turn gets a NOT DONE YET note (the model once said
        # "I've sent it" after a refusal). Any other result ends it.
        if tool == "handoff" or tool in WRITES:
            pending = st in ("missing_details", "read_back_number", "not_confirmed")
            self._waiting = (
                (f"handoff: {args.get('reason') or 'request'}" if tool == "handoff" else tool) if pending else None
            )
        if h is not None and not h.done():
            try:
                await asyncio.wait_for(h.wait_for_playout(), FILLER_WAIT_S)
            except Exception:
                pass
        return _out(result)

    def _confirmation(self) -> dict:
        """What the caller actually heard and said, taken from the conversation by code (not by the LLM):
        the agent's last spoken line and the caller's reply to it, plus a turn number so one yes = one write."""
        readback, reply, user_turns = "", "", 0
        items = [
            i for i in self.chat_ctx.items if getattr(i, "type", "") == "message" and i.role in ("user", "assistant")
        ]
        for i in items:
            if i.role == "user":
                user_turns += 1
        for i in reversed(items):
            if i.role == "user" and not reply:
                # Speech-to-text wasn't sure about this turn: it can't be anyone's yes.
                reply = "" if user_turns - 1 in self._unclear_turns else (i.text_content or "")
            elif i.role == "assistant" and reply:
                readback = i.text_content or ""
                break
        return {"readback": readback, "reply": reply, "turn": str(user_turns)}

    @function_tool()
    async def find_patient(
        self, context: RunContext, name: str | None = None, date_of_birth: str | None = None, phone: str | None = None
    ) -> str:
        """Verify the caller. Returns their first name and upcoming appointments (labels A1, A2...). Only when they
        want something about their own record (an appointment, a refill, results, records). Never for a clinic question
        (hours, address, parking), even if they offer their date of birth. Pass only what the caller has said; leave
        the rest empty and the result says what to ask next.

        Args:
            name: The caller's full name as they said or spelled it, if they have said it.
            date_of_birth: YYYY-MM-DD, only once the caller has said it.
            phone: Only if asked for because two patients matched.
        """
        return await self._run(
            context, "find_patient", {"name": name, "date_of_birth": date_of_birth, "phone": phone}, self._caller_said()
        )

    def _agent_said(self) -> dict:
        """Everything the agent has said (the API checks a number was read back before it goes into a task)."""
        return {
            "agent_said": [
                i.text_content or ""
                for i in self.chat_ctx.items
                if getattr(i, "type", "") == "message" and i.role == "assistant"
            ]
        }

    def _caller_said(self) -> dict:
        """Everything the caller has said clearly so far, taken by code: the API checks tool arguments against it.
        Turns speech-to-text wasn't sure about are left out, so a misheard word can never pass as something said."""
        return {"caller_said": [t for n, t in enumerate(self._user_turns()) if n not in self._unclear_turns]}

    def _user_turns(self) -> list[str]:
        return [
            i.text_content or ""
            for i in self.chat_ctx.items
            if getattr(i, "type", "") == "message" and i.role == "user"
        ]

    @function_tool()
    async def new_patient(
        self, context: RunContext, name: str | None = None, date_of_birth: str | None = None, phone: str | None = None
    ) -> str:
        """Note a caller who has never been a patient here. Nothing is saved until a booking is confirmed. Pass only
        what the caller has said; leave the rest empty and the result says what to ask next.

        Args:
            name: Their first and last name as they said or spelled it, if they have said it.
            date_of_birth: YYYY-MM-DD, only once the caller has said it.
            phone: The best number to reach them, only once they have said it.
        """
        return await self._run(
            context, "new_patient", {"name": name, "date_of_birth": date_of_birth, "phone": phone}, self._caller_said()
        )

    @function_tool()
    async def check_insurance(self, context: RunContext, carrier: str) -> str:
        """Check whether the clinic takes an insurance company. For a new patient's booking (after they pick a time,
        before the read-back), or when someone asks "do you take my insurance?". Never for an existing
        patient's booking.

        Args:
            carrier: What the caller said, in their words, e.g. "Blue Cross", "it's an HMO", "I don't have insurance".
        """
        return await self._run(
            context, "check_insurance", {"carrier": carrier}, {**self._caller_said(), **self._agent_said()}
        )

    @function_tool()
    async def get_appointments(self, context: RunContext) -> str:
        """Re-read the verified caller's upcoming appointments (labels A1, A2...)."""
        return await self._run(context, "get_appointments", {})

    @function_tool()
    async def find_slots(
        self,
        context: RunContext,
        from_date: str,
        to_date: str | None = None,
        part_of_day: str = "any",
        doctor: str | None = None,
        same_as: str | None = None,
        visit_type: str | None = None,
    ) -> str:
        """Find free appointment times. Returns at most 3 slots with labels (S1, S2...).

        Args:
            from_date: YYYY-MM-DD copied from the calendar.
            to_date: YYYY-MM-DD for a range ("next week"); leave empty for one day.
            part_of_day: morning, afternoon, evening or any.
            doctor: Only if the caller named a doctor: then only that doctor's times come back. Empty = any doctor.
            same_as: When moving an appointment, its label (A1): keeps the same doctor and visit type.
            visit_type: Required for a new booking (except a new patient): one of the visit types listed in your
                instructions, from what the caller said the visit is for. Only doctors who offer it are returned.
        """
        return await self._run(
            context,
            "find_slots",
            {
                "from_date": from_date,
                "to_date": to_date,
                "part_of_day": part_of_day,
                "doctor": doctor,
                "same_as": same_as,
                "visit_type": visit_type,
            },
            self._caller_said(),
        )

    @function_tool()
    async def book(self, context: RunContext, slot: str) -> str:
        """Book a slot for the verified caller. Only after reading it back and getting a clear yes.

        Args:
            slot: The slot label, e.g. S2.
        """
        ctx = self._confirmation()  # taken before the filler is spoken
        return await self._run(context, "book", {"slot": slot}, ctx)

    @function_tool()
    async def cancel(self, context: RunContext, appointment: str) -> str:
        """Cancel one of the verified caller's appointments. Only after reading it back and getting a clear yes.

        Args:
            appointment: The appointment label, e.g. A1.
        """
        ctx = {**self._confirmation(), **self._caller_said()}  # taken before the filler is spoken
        return await self._run(context, "cancel", {"appointment": appointment}, ctx)

    @function_tool()
    async def reschedule(self, context: RunContext, appointment: str, slot: str) -> str:
        """Move an appointment to a new slot (books the new one, then cancels the old one). Only after reading
        both back and getting a clear yes.

        Args:
            appointment: The current appointment label, e.g. A1.
            slot: The new slot label, e.g. S2.
        """
        ctx = {**self._confirmation(), **self._caller_said()}  # taken before the filler is spoken
        return await self._run(context, "reschedule", {"appointment": appointment, "slot": slot}, ctx)

    @function_tool()
    async def request_refill(
        self,
        context: RunContext,
        medication: str,
        pharmacy: str | None = None,
        pharmacy_unknown: bool = False,
        out_of_medicine: bool = False,
    ) -> str:
        """Pass a refill request to the verified caller's own doctor. Steps, in order: the medicine (if they named it,
        don't ask again); the pharmacy (ask once); then read both back in one question ("That's lisinopril, to the
        Walgreens on Beacon Street, is that right?") and call this after a clear yes. Not for a prescription that was
        already sent and didn't arrive (handoff), and not for someone other than the verified caller (handoff).

        Args:
            medication: The medicine as the caller said it, e.g. "lisinopril".
            pharmacy: The pharmacy and location as the caller said them, e.g. "Walgreens on Main Street".
            pharmacy_unknown: True if they don't know the pharmacy or you couldn't make it out after asking.
            out_of_medicine: True if they said they've run out or are about to.
        """
        ctx = {**self._confirmation(), **self._caller_said(), **self._agent_said()}  # taken before the filler is spoken
        return await self._run(
            context,
            "request_refill",
            {
                "medication": medication,
                "pharmacy": pharmacy,
                "pharmacy_unknown": pharmacy_unknown,
                "out_of_medicine": out_of_medicine,
            },
            ctx,
        )

    @function_tool()
    async def search_knowledge_base(self, context: RunContext, question: str) -> str:
        """Look up a general clinic fact that isn't in your instructions: landmarks and directions, parking, the
        building, the lab, forms, payment methods, services offered. Never about this caller (their prescriptions,
        records, results or bills: that's handoff).

        Args:
            question: The caller's question in their own words, e.g. "is there a Starbucks across from you?".
        """
        return await self._run(context, "search_knowledge_base", {"question": question})

    @function_tool()
    async def handoff(
        self,
        context: RunContext,
        reason: str,
        summary: str,
        emergency: bool = False,
        urgent: bool = False,
        callback_number: str | None = None,
        update: bool = False,
    ) -> str:
        """Pass something to the clinic team as a task; they call the caller back. Medical questions, results, records,
        billing, prescriptions that didn't arrive, requests for a person, anything you can't do. There is no live
        transfer.

        Args:
            reason: A few words, e.g. "records request" or "billing question".
            summary: For the staff member: the caller's name first, then what they want, then any deadline or timing
                in their own words, and any phone or fax number they gave (with what it's for). Ask for what the team
                needs first: the pharmacy for a prescription, the fax number for records. The task can't be edited
                after the call.
            emergency: True only if the caller describes something that may be a medical emergency now.
            urgent: True if the caller has a deadline sooner than the callback window, or insists it's today.
            callback_number: Only if they gave a different number to call back on.
            update: True when this adds to something you already passed on in this call (a new deadline, "it has
                to be today"): it goes on the same task.
        """
        return await self._run(
            context,
            "handoff",
            {
                "reason": reason,
                "summary": summary,
                "emergency": emergency,
                "urgent": urgent,
                "callback_number": callback_number,
                "update": update,
            },
            {**self._caller_said(), **self._agent_said(), "unclear_streak": self._unclear_streak},
        )

    @function_tool()
    async def end_call(self, context: RunContext) -> str:
        """End the call. Only after the caller has said goodbye (or "that's all") and you've said goodbye back in
        the same reply. Never while they're still asking for something."""
        # Garble is never a goodbye; after three unclear turns in a row the call may end.
        if 0 < self._unclear_streak < 3:
            return (
                "Not ended: the caller's last words were unclear, so they may not have said goodbye. Ask once more, "
                "in a few words, if there's anything else."
            )
        self.ended = True
        if self.hang_up:
            context.speech_handle.add_done_callback(lambda _: self.hang_up())
        return "Ending the call. Say nothing more."


# ---- models -------------------------------------------------------------------------------------
def _openrouter_llm():
    return openai.LLM.with_openrouter(
        model=config.OPENROUTER_MODEL,
        temperature=0.2,
        reasoning_effort="minimal",
        provider={"order": ["google-ai-studio", "google-vertex"], "allow_fallbacks": True},
        app_name="clinic-voice-agent",
    )


def build_llm():
    if config.LLM_BACKEND == "vertex":
        from livekit.plugins import google

        vertex = google.LLM(
            model=config.LLM_MODEL,
            vertexai=True,
            project=config.GCP_PROJECT,
            location=config.GCP_LOCATION,
            temperature=0.2,
            thinking_config={"thinking_level": "minimal"},
        )
        if not os.environ.get("OPENROUTER_API_KEY"):
            return vertex
        # Vertex sometimes stalls: after 2.5 s without a first token the same model via OpenRouter takes the turn.
        return llm.FallbackAdapter(
            [vertex, _openrouter_llm()], attempt_timeout=10.0, first_token_timeout=2.5, max_retry_per_llm=0
        )
    if config.LLM_BACKEND == "gemini":
        from livekit.plugins import google

        return google.LLM(model=config.LLM_MODEL, temperature=0.2)
    return _openrouter_llm()


# Adaptive (model-based) barge-in tells real interruptions from noise, echo and "mm-hmm"; if it was a false
# alarm the agent resumes where it stopped.
INTERRUPTION = {
    "mode": "adaptive",
    "min_duration": 0.5,
    "resume_false_interruption": True,
    "false_interruption_timeout": 1.0,
}

IDENTITY = {"find_patient": ("name", "date_of_birth"), "new_patient": ("name", "date_of_birth", "phone")}

server = AgentServer(num_idle_processes=1)

_tasks: set[asyncio.Task] = set()


def _background(coro) -> None:
    """Fire and forget, but keep a reference so the task isn't garbage-collected mid-flight."""
    t = asyncio.create_task(coro)
    _tasks.add(t)
    t.add_done_callback(_tasks.discard)


def prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


PUSHBACK = re.compile(
    r"too late|right now|right away|\b(need|want)\b[\w' ]{0,25}\b(today|tonight|this (morning|afternoon))\b"
    r"|\bby (today|tonight|tomorrow)\b|transfer|put me through|speak to "
    r"(someone|a person|a human)|real person|how long|when will|who('?s| is) going to call|urgent|asap"
)
DROPPED = re.compile(r"\b(never ?mind|forget (it|that|about it)|don'?t bother|leave it|skip it|scratch that)\b")
HOLD = re.compile(
    r"\b(one|a|just a) (sec|second|moment|minute|min)\b|\bhold on\b|\bhang on\b|\bgive me a (sec|second|"
    r"moment|minute)\b|\blet me (check|find|get|grab|look)\b"
)


@server.rtc_session(agent_name=config.AGENT_NAME)
async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()
    clinic = ClinicClient(ctx.room.name)
    _background(safety.warm())
    info = await clinic.start()

    # Deepgram Flux does speech-to-text and end-of-turn detection in one model. Eager end-of-turn starts the
    # LLM early when it's fairly sure the caller has finished; the draft is thrown away if they keep talking.
    stt = deepgram.STTv2(
        model=config.STT_MODEL,
        eot_threshold=config.FLUX_EOT_THRESHOLD,
        eager_eot_threshold=config.FLUX_EAGER_EOT_THRESHOLD,
        eot_timeout_ms=config.FLUX_EOT_TIMEOUT_MS,
        keyterm=info.get("keyterms", []) + ["appointment", "reschedule", "refill", "pharmacy"],
    )
    session = AgentSession(
        vad=ctx.proc.userdata["vad"],
        stt=stt,
        llm=build_llm(),
        tts=deepgram.TTS(model=config.TTS_MODEL),
        turn_handling={
            "turn_detection": "stt",
            "endpointing": {"min_delay": 0.0, "max_delay": 2.0},
            "interruption": INTERRUPTION,
        },
    )

    last_user_stop: dict[str, float | None] = {"t": None}

    @session.on("conversation_item_added")
    def _on_item(ev) -> None:
        item = ev.item
        role = getattr(item, "role", None)
        if role not in ("user", "assistant"):
            return
        m = dict(getattr(item, "metrics", {}) or {})
        text = item.text_content or ""
        if role == "user":
            last_user_stop["t"] = m.get("stopped_speaking_at")
            if (conf := getattr(item, "transcript_confidence", None)) is not None:
                text += f"  (asr {conf:.2f})"  # logged so the unclear-audio threshold can be tuned on real calls
        elif last_user_stop["t"] and m.get("started_speaking_at"):
            text += f"  ⏱ {m['started_speaking_at'] - last_user_stop['t']:.2f}s"
            last_user_stop["t"] = None
        _background(clinic.transcript(role, text))

    ctx.add_shutdown_callback(clinic.end)

    async def _hang_up() -> None:
        try:
            await ctx.delete_room()  # disconnects the caller too (web or phone)
        finally:
            ctx.shutdown(reason="agent ended the call")

    agent = ReceptionistAgent(clinic, info["context"])
    agent.hang_up = lambda: _background(_hang_up())
    _background(clinic.note("context", **agent.context_size()))

    # Silence: one "are you still there?", then the call ends. LiveKit reports "away" once per silence, so the
    # follow-up is our own timer, cancelled when the caller speaks. "One second, let me find my card" waits longer.
    away: dict = {"hold": False, "task": None}

    @session.on("user_input_transcribed")
    def _on_transcript(ev) -> None:
        if getattr(ev, "is_final", False):
            away["hold"] = bool(HOLD.search((ev.transcript or "").lower()))

    async def _check_in(hold: bool) -> None:
        if hold:
            await asyncio.sleep(config.HOLD_GRACE_SECONDS)
        if agent.ended:
            return
        await session.say("Are you still there?").wait_for_playout()
        await asyncio.sleep(config.AWAY_GRACE_SECONDS)
        if not agent.ended:
            agent.say_and_hang_up(session, "I'll let you go for now. Please call back any time. Goodbye.")

    @session.on("user_state_changed")
    def _on_user_state(ev) -> None:
        if away["task"] and ev.new_state == "speaking":
            away["task"].cancel()
            away["task"] = None
        if ev.new_state == "away" and not agent.ended and not away["task"]:
            away["task"] = asyncio.create_task(_check_in(away["hold"]))
            away["hold"] = False

    await session.start(
        agent=agent,
        room=ctx.room,
        room_options=room_io.RoomOptions(
            # Voice only: typed chat would skip the per-turn checks in on_user_turn_completed.
            text_input=False,
            audio_input=room_io.AudioInputOptions(noise_cancellation=noise_cancellation.BVC()),
        ),
    )
    # Soft keyboard typing while the LLM is thinking, so a pause never sounds like a dropped call.
    try:
        from livekit.agents import AudioConfig, BackgroundAudioPlayer, BuiltinAudioClip

        background = BackgroundAudioPlayer(
            thinking_sound=[
                AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING, volume=0.5),
                AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING2, volume=0.4),
            ]
        )
        await background.start(room=ctx.room, agent_session=session)
    except Exception:
        log.warning("thinking sound unavailable", exc_info=True)
    log.info("call %s started, prompt %s", ctx.room.name, PROMPT_VERSION)
    session.say(GREETING)

    async def _time_limit() -> None:
        await asyncio.sleep(config.MAX_CALL_SECONDS)
        if not agent.ended:
            agent.say_and_hang_up(session, "We've reached the time limit for this demo call. Goodbye!")

    _background(_time_limit())

    @ctx.room.on("participant_disconnected")
    def _caller_left(p: rtc.RemoteParticipant) -> None:
        if p.kind != rtc.ParticipantKind.PARTICIPANT_KIND_AGENT:
            ctx.shutdown(reason="caller left")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cli.run_app(server)
