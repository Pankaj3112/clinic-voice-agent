# Clinic voice receptionist

A voice receptionist ("Nora") for an outpatient clinic. It verifies the caller, finds free times, and books,
moves or cancels appointments in the clinic's EHR over FHIR R4. It registers new patients (with their insurance),
takes refill requests, answers questions about the clinic from a knowledge base, and passes everything else to the
clinic team as a callback task. **Fake patients only**, on a local HAPI FHIR server.

How each of the real-call scenarios is handled, and where each rule lives: [SCENARIOS.md](SCENARIOS.md). All 80
rows of the list, mapped to where they'd be handled (and what isn't built): [COVERAGE.md](COVERAGE.md).

## How it works

```
Caller (browser now; phone via LiveKit SIP later)
  │ audio
LiveKit ── voice worker (agent.py): noise cancel → Deepgram Flux (STT + end of turn) → LLM → Deepgram Aura TTS
  │ tool calls over HTTP (labels only: A1, S2)
Clinic API (api.py + service.py): per-call state, safety rules, yes-check, audit log, front-desk tasks (SQLite),
  │                                  knowledge base (kb.py: knowledge.md + one small LLM call)
  │
EHRAdapter (ehr.py) ── FhirEHR → HAPI FHIR R4 (Docker)      [one adapter per EHR]
Dashboard (/): live call, the doctors' calendars from FHIR, the tool log, handoff tasks
```

## Safety rules (in code, not the prompt)

| Rule | Where |
|---|---|
| Caller verified by name + date of birth (+ phone if two patients match); one date of birth per call, one spelling retry, then a person | `service.find_patient` |
| Write tools take no patient id: they act only on the call's verified patient | `service.book/cancel/reschedule` |
| The LLM sees labels (A1, S2); the server maps them to EHR ids, so it can only book a slot it was offered | `store.labels` |
| Every write needs a yes: a separate classifier reads the agent's last line + the caller's reply → yes/no/unclear | `confirm.py` |
| One yes = one write | `store.yes_used` |
| "Booked" only when the EHR returns an appointment id | `service._book_slot` |
| No double booking: the slot is claimed with `If-Match` (optimistic lock); the appointment is created with `If-None-Exist` on an idempotency key | `ehr.FhirEHR.book` |
| Reschedule books the new slot first, then cancels the old one; a failed cancel is reported honestly and becomes a front-desk task | `service.reschedule` |
| Minimum data to the LLM: first name, upcoming appointments (next 90 days), no visit reasons or chart | `service._appointment_list` |
| The LLM never does date math: it copies dates from a calendar in the prompt; code makes exact times in the clinic's time zone | `timeutil.py` |
| Every tool call is in the audit log with arguments, result, yes-check and latency | `store.audit` |
| A date of birth, phone, medicine or pharmacy the model passes must appear in what the caller said | `grounding.py` |
| A new patient is written to the EHR (Patient + Coverage, one transaction) only at booking: time picked, insurance checked, read back, yes | `service.book`, `ehr.register_patient` |
| Accepted insurance is a lookup in code, not the model's opinion | `service.check_insurance`, `config.INSURANCE` |
| An appointment less than 24 hours away can't be moved or cancelled by phone: it becomes a task | `service._changeable` |
| Controlled medicines are never renewed by phone (exact list, no fuzzy look-alikes) | `service.request_refill`, `config.NO_PHONE_REFILLS` |
| Every phone or fax number the caller gave must be in the task for the team | `service.handoff` |
| A caller from another office or organisation is never looked up, so nothing about a patient is confirmed to them | `service.find_patient` (`THIRD_PARTY`) |
| Garble is never a goodbye: `end_call` is refused right after an unclear turn | `agent.end_call` |
| The callback window is said once per call; the same request again updates the task; there is no live transfer | `service.handoff` |
| A red flag on any caller turn (patterns, then a classifier that clears denials and history): urgent task, code speaks the emergency line, the call ends | `agent.check_turn`, `safety.py` |
| A caller turn speech-to-text wasn't sure about can't be recorded as a name, medicine, pharmacy or number | `agent.stt_node`, `agent.check_turn` |
| Silence: one "are you still there?", then the call ends | `agent.entrypoint` |

## Run it

```bash
docker compose up -d                                   # HAPI FHIR on :8080
uv run python scripts/seed.py --reset                  # fake clinic: 3 doctors, 14 days of slots, 18 patients
uv run uvicorn clinic_agent.api:app --port 8791        # Clinic API + dashboard on http://127.0.0.1:8791
uv run python -m clinic_agent.agent dev                # voice worker (needs LiveKit + Deepgram keys)
LABEL=v9 scripts/eval_vertex.sh                        # simulated callers, 39 scenarios x 3 runs, clinic clock pinned
uv run python evals/kb_eval.py                         # the knowledge base alone: 30 questions, found / not found / no price
```

Secrets are read from `~/.config/clinic-voice-agent/.env` (LiveKit, Deepgram, OpenRouter). Never commit them.

## Not built yet (known gaps)

- Real phone line (LiveKit SIP + Twilio), real warm transfer, a real EHR (athena, eCW, Epic sandbox) adapter.
- A live insurance eligibility check (X12 270/271 through a clearinghouse): `check_insurance` only checks the carrier
  against the clinic's list. No e-prescribing: a refill is a task for the doctor's team. No holiday calendar.
- The speech-to-text confidence floors for "unclear audio" (0.6 mean, 0.35 per word) are untuned; evals simulate low
  confidence. Each caller turn's confidence is logged with the transcript so they can be tuned on real calls.
- Strong verification for sensitive requests (a link texted to the number on file, or a callback).
- HIPAA for real patients: BAAs with every vendor (cloud, telephony, STT, TTS, LLM), encryption at rest,
  access control on the dashboard, retention rules for transcripts. This demo uses fake data only.
- Running the yes-check in parallel with the main LLM (to hide its ~0.8 s).
