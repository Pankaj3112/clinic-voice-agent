"""LiveKit voice worker: the receptionist on the call. It talks; every EHR action goes through the Clinic API.

Run:  uv run python -m clinic_agent.agent dev
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time

import httpx
from livekit import rtc
from livekit.agents import Agent, llm, stt, AgentServer, AgentSession, JobContext, JobProcess, RunContext, cli, function_tool, room_io
from livekit.plugins import deepgram, noise_cancellation, openai, silero

from . import config, safety
from .prompt import GREETING, PROMPT_VERSION, build_instructions

log = logging.getLogger("agent")


class ClinicClient:
    """Calls the Clinic API for one call."""

    def __init__(self, call_id: str, base: str = config.CLINIC_API) -> None:
        self.call_id = call_id
        self.http = httpx.AsyncClient(base_url=base, timeout=30)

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
                return {"status": "unknown", "message": "The clinic system was too slow to confirm. Don't say it "
                        "worked or failed. Tell the caller you're double-checking, then call get_appointments and "
                        "tell them what it shows."}
            return {"status": "error", "message": "The clinic system isn't responding. Offer a callback from the "
                                                  "front desk."}

    async def transcript(self, role: str, text: str) -> None:
        try:
            await self.http.post(f"/api/calls/{self.call_id}/transcript", json={"role": role, "text": text})
        except httpx.HTTPError:
            pass

    async def end(self) -> None:
        try:
            await self.http.post(f"/api/calls/{self.call_id}/end")
        finally:
            await self.http.aclose()


def _out(result: dict) -> str:
    result = {k: v for k, v in result.items()
              if k not in ("ms", "classifier", "appointment_id", "task_id", "start", "old_start", "other_starts")}
    return json.dumps(result)


# Spoken by code the moment a tool starts, so the caller never sits in silence while the EHR and the second LLM
# trip run. Fixed text (no LLM), a few variants so it doesn't sound robotic. Not added to the chat history.
# Kept short, and the tool waits for it to finish (up to FILLER_WAIT_S) before returning, so the answer never
# cuts the holding line off mid-sentence (seen on a live call, Fri 4 Dec).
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


class Receptionist(Agent):
    def __init__(self, clinic: ClinicClient, context: str) -> None:
        super().__init__(instructions=build_instructions(context))
        self.clinic = clinic
        self._filler_n = 0
        self._flagged = False
        self._turn_confidence: float | None = None  # lowest speech-to-text confidence in the current caller turn

    async def stt_node(self, audio, model_settings):
        """The default speech-to-text, plus a note of how sure it was (Deepgram's mean word confidence)."""
        async for ev in Agent.default.stt_node(self, audio, model_settings):
            if getattr(ev, "type", None) == stt.SpeechEventType.FINAL_TRANSCRIPT and ev.alternatives:
                c = ev.alternatives[0].confidence
                self._turn_confidence = c if self._turn_confidence is None else min(self._turn_confidence, c)
            yield ev

    async def on_user_turn_completed(self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage) -> None:
        """Checks in code on every caller turn, before the model answers; see check_turn."""
        confidence, self._turn_confidence = self._turn_confidence, None
        for note in await self.check_turn(new_message.text_content or "", confidence):
            turn_ctx.add_message(role="system", content=note)

    async def check_turn(self, text: str, confidence: float | None = None) -> list[str]:
        """Notes for the model about this caller turn. Also called by the text evals (they don't run the voice
        pipeline's hook).
        - Red flag: the API creates the urgent task itself (on-call alerted even if the model does nothing), writes
          are blocked for the rest of the call, and the model gets an instruction it can't miss for this reply.
        - Unclear audio: speech-to-text wasn't sure, so nothing from this turn may be recorded as a name, medicine,
          pharmacy or number."""
        notes = []
        flags = safety.red_flags(text)
        if flags and not self._flagged:
            self._flagged = True
            await self.clinic.tool("red_flag", {"text": text, "flags": flags})
            notes.append(f"SAFETY: the caller mentioned {', '.join(flags)}. Clinic protocol, follow it now, before "
                         f"anything else: don't book or ask more about symptoms. Tell them: if it's happening now or it's "
                         f"severe, hang up and call {config.EMERGENCY_NUMBER}. Then say the on-call team has been alerted "
                         f"and will call them back shortly.")
        if confidence is not None and confidence < config.ASR_MIN_CONFIDENCE:
            notes.append("UNCLEAR AUDIO: speech recognition wasn't sure about the caller's last words, so they may be "
                         "wrong. Don't use any name, medicine, pharmacy or number from them. Ask for just that one thing "
                         "again. If it's still unclear after two tries, say you're having trouble hearing them and record "
                         "it as not given.")
        return notes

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

    async def _run(self, context: RunContext, tool: str, args: dict, ctx: dict | None = None) -> str:
        """Holding line + tool call in parallel; the result waits for the holding line to finish (bounded)."""
        h = self._filler(context, tool)
        result = await self.clinic.tool(tool, args, ctx)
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
        items = [i for i in self.chat_ctx.items if getattr(i, "type", "") == "message" and i.role in ("user", "assistant")]
        for i in items:
            if i.role == "user":
                user_turns += 1
        for i in reversed(items):
            if i.role == "user" and not reply:
                reply = i.text_content or ""
            elif i.role == "assistant" and reply:
                readback = i.text_content or ""
                break
        return {"readback": readback, "reply": reply, "turn": str(user_turns)}

    @function_tool()
    async def find_patient(self, context: RunContext, name: str, date_of_birth: str, phone: str | None = None) -> str:
        """Verify the caller. Returns their first name and upcoming appointments (labels A1, A2...).

        Args:
            name: The caller's full name as they said or spelled it.
            date_of_birth: YYYY-MM-DD.
            phone: Only if asked for because two patients matched.
        """
        return await self._run(context, "find_patient", {"name": name, "date_of_birth": date_of_birth, "phone": phone},
                               self._caller_said())

    def _caller_said(self) -> dict:
        """Everything the caller has said so far, taken by code: the API checks tool arguments against it."""
        return {"caller_said": [i.text_content or "" for i in self.chat_ctx.items
                                if getattr(i, "type", "") == "message" and i.role == "user"]}

    @function_tool()
    async def new_patient(self, context: RunContext, name: str, date_of_birth: str, phone: str) -> str:
        """Note a caller who has never been a patient here. Nothing is saved until a booking is confirmed.

        Args:
            name: Their first and last name as they said or spelled it.
            date_of_birth: YYYY-MM-DD.
            phone: The best number to reach them, as they said it.
        """
        return await self._run(context, "new_patient", {"name": name, "date_of_birth": date_of_birth, "phone": phone},
                               self._caller_said())

    @function_tool()
    async def check_insurance(self, context: RunContext, carrier: str) -> str:
        """Check whether the clinic takes an insurance carrier. For a new patient's booking (after they pick a time,
        before the read-back), or when someone asks "do you take my insurance?".

        Args:
            carrier: The insurance name in the caller's own words, e.g. "Blue Cross" or "Christus Health".
        """
        return await self._run(context, "check_insurance", {"carrier": carrier})

    @function_tool()
    async def get_appointments(self, context: RunContext) -> str:
        """Re-read the verified caller's upcoming appointments (labels A1, A2...)."""
        return await self._run(context, "get_appointments", {})

    @function_tool()
    async def find_slots(self, context: RunContext, from_date: str, to_date: str | None = None,
                         part_of_day: str = "any", doctor: str | None = None, same_as: str | None = None,
                         visit_type: str | None = None) -> str:
        """Find free appointment times. Returns at most 3 slots with labels (S1, S2...).

        Args:
            from_date: YYYY-MM-DD copied from the calendar.
            to_date: YYYY-MM-DD for a range ("next week"); leave empty for one day.
            part_of_day: morning, afternoon or any.
            doctor: A doctor's name, or "any". Leave empty for the caller's usual doctor.
            same_as: When moving an appointment, its label (A1): keeps the same doctor and visit type.
            visit_type: For a new booking: one of the visit types listed in your instructions, picked from what the
                caller said the visit is for. Only doctors who offer it are returned.
        """
        return await self._run(context, "find_slots", {"from_date": from_date, "to_date": to_date,
                                                       "part_of_day": part_of_day, "doctor": doctor, "same_as": same_as,
                                                       "visit_type": visit_type}, self._caller_said())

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
        ctx = self._confirmation()  # taken before the filler is spoken
        return await self._run(context, "cancel", {"appointment": appointment}, ctx)

    @function_tool()
    async def reschedule(self, context: RunContext, appointment: str, slot: str) -> str:
        """Move an appointment to a new slot (books the new one, then cancels the old one). Only after reading
        both back and getting a clear yes.

        Args:
            appointment: The current appointment label, e.g. A1.
            slot: The new slot label, e.g. S2.
        """
        ctx = self._confirmation()  # taken before the filler is spoken
        return await self._run(context, "reschedule", {"appointment": appointment, "slot": slot}, ctx)

    @function_tool()
    async def request_refill(self, context: RunContext, medication: str, pharmacy: str | None = None) -> str:
        """Send a refill request to the verified caller's doctor. Steps, in order: the medicine (if they named it, don't
        ask again); the pharmacy (ask once; "don't know" is fine, then leave it empty); then read both back in one
        question ("That's lisinopril, to the Walgreens on Beacon Street, is that right?") and call this after a clear yes.

        Args:
            medication: The medicine as the caller said it, e.g. "lisinopril".
            pharmacy: The pharmacy and location as the caller said them, e.g. "Walgreens on Main Street". Leave empty
                if they didn't give one or you couldn't make it out.
        """
        ctx = {**self._confirmation(), **self._caller_said()}  # taken before the filler is spoken
        return await self._run(context, "request_refill", {"medication": medication, "pharmacy": pharmacy}, ctx)

    @function_tool()
    async def search_knowledge_base(self, context: RunContext, question: str) -> str:
        """Look up a clinic fact that isn't in your instructions: directions and landmarks, parking, the lab,
        prescriptions policy, records and forms, billing basics, services offered.

        Args:
            question: The caller's question in their own words, e.g. "is there a Starbucks across from you?".
        """
        return await self._run(context, "search_knowledge_base", {"question": question})

    @function_tool()
    async def handoff(self, context: RunContext, reason: str, summary: str, emergency: bool = False,
                      urgent: bool = False, callback_number: str | None = None) -> str:
        """Pass something to the clinic team as a task; they call the caller back. Emergencies, medical questions,
        requests for a person, anything you can't do. There is no live transfer.

        Args:
            reason: A few words, e.g. "records request" or "billing question".
            summary: For the staff member: the caller's name first, then what they want, then any deadline or timing
                in their own words, and any phone or fax number they gave (with what it's for).
            emergency: True for anything that may be a medical emergency.
            urgent: True if the caller has a deadline sooner than the callback window, or insists it's today.
            callback_number: Only if they gave a different number to call back on.
        """
        return await self._run(context, "handoff", {"reason": reason, "summary": summary, "emergency": emergency,
                                                    "urgent": urgent, "callback_number": callback_number},
                               self._caller_said())


# ---- models -------------------------------------------------------------------------------------
def _openrouter_llm():
    return openai.LLM.with_openrouter(model=config.OPENROUTER_MODEL, temperature=0.2, reasoning_effort="minimal",
                                      provider={"order": ["google-ai-studio", "google-vertex"], "allow_fallbacks": True},
                                      app_name="clinic-voice-agent")


def build_llm():
    if config.LLM_BACKEND == "vertex":
        from livekit.plugins import google

        vertex = google.LLM(model=config.LLM_MODEL, vertexai=True, project=config.GCP_PROJECT,
                            location=config.GCP_LOCATION, temperature=0.2,
                            thinking_config={"thinking_level": "minimal"})
        if not os.environ.get("OPENROUTER_API_KEY"):
            return vertex
        # Vertex's shared capacity sometimes answers 429 or stalls (seen live, Fri 4 Dec: 8-24 s replies). Same model
        # through a second provider: if Vertex hasn't started answering in 2.5 s, or errors, the turn moves over.
        return llm.FallbackAdapter([vertex, _openrouter_llm()], attempt_timeout=10.0, first_token_timeout=2.5,
                                   max_retry_per_llm=0)
    if config.LLM_BACKEND == "gemini":
        from livekit.plugins import google

        return google.LLM(model=config.LLM_MODEL, temperature=0.2)
    return _openrouter_llm()


# Adaptive (model-based) barge-in tells real interruptions from noise, echo and "mm-hmm"; if it was a false
# alarm the agent resumes where it stopped.
INTERRUPTION = {"mode": "adaptive", "min_duration": 0.5, "resume_false_interruption": True, "false_interruption_timeout": 1.0}

server = AgentServer(num_idle_processes=1)


def prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name=config.AGENT_NAME)
async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()
    clinic = ClinicClient(ctx.room.name)
    info = await clinic.start()

    # Deepgram Flux does speech-to-text and end-of-turn detection in one model. Eager end-of-turn starts the
    # LLM early when it's fairly sure the caller has finished; the draft is thrown away if they keep talking.
    stt = deepgram.STTv2(model=config.STT_MODEL, eot_threshold=config.FLUX_EOT_THRESHOLD,
                         eager_eot_threshold=config.FLUX_EAGER_EOT_THRESHOLD, eot_timeout_ms=config.FLUX_EOT_TIMEOUT_MS,
                         keyterm=["Mehta", "Carter", "Alvarez", "Novak", "appointment", "reschedule", "refill", "pharmacy"])
    session = AgentSession(
        vad=ctx.proc.userdata["vad"], stt=stt, llm=build_llm(), tts=deepgram.TTS(model=config.TTS_MODEL),
        turn_handling={"turn_detection": "stt", "endpointing": {"min_delay": 0.0, "max_delay": 2.0},
                       "interruption": INTERRUPTION},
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
        elif last_user_stop["t"] and m.get("started_speaking_at"):
            text += f"  ⏱ {m['started_speaking_at'] - last_user_stop['t']:.2f}s"
            last_user_stop["t"] = None
        asyncio.create_task(clinic.transcript(role, text))

    async def _shutdown() -> None:
        await clinic.end()

    ctx.add_shutdown_callback(_shutdown)

    await session.start(
        agent=Receptionist(clinic, info["context"]), room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(noise_cancellation=noise_cancellation.BVC())),
    )
    # Soft keyboard typing while the LLM is thinking, so a pause never sounds like a dropped call.
    try:
        from livekit.agents import AudioConfig, BackgroundAudioPlayer, BuiltinAudioClip

        background = BackgroundAudioPlayer(thinking_sound=[
            AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING, volume=0.5),
            AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING2, volume=0.4),
        ])
        await background.start(room=ctx.room, agent_session=session)
    except Exception:
        log.warning("thinking sound unavailable", exc_info=True)
    log.info("call %s started, prompt %s", ctx.room.name, PROMPT_VERSION)
    session.say(GREETING)

    async def _time_limit() -> None:
        await asyncio.sleep(config.MAX_CALL_SECONDS)
        h = session.say("We've reached the time limit for this demo call. Goodbye!", allow_interruptions=False)
        try:
            await asyncio.wait_for(h.wait_for_playout(), timeout=10)
        except Exception:
            pass
        ctx.shutdown(reason="time limit")

    asyncio.create_task(_time_limit())

    @ctx.room.on("participant_disconnected")
    def _caller_left(p: rtc.RemoteParticipant) -> None:
        if p.kind != rtc.ParticipantKind.PARTICIPANT_KIND_AGENT:
            ctx.shutdown(reason="caller left")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cli.run_app(server)
