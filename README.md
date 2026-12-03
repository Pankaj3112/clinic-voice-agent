# Clinic voice receptionist

A voice receptionist ("Nora") for an outpatient clinic. It verifies the caller, finds free times, and books,
moves or cancels appointments in the clinic's EHR over FHIR R4. It hands off to a person for emergencies,
medical questions or anything it can't do. **Fake patients only**, on a local HAPI FHIR server.

## How it works

```
Caller (browser now; phone via LiveKit SIP later)
  │ audio
LiveKit ── voice worker (agent.py): noise cancel → Deepgram Flux (STT + end of turn) → LLM → Deepgram Aura TTS
  │ tool calls over HTTP (labels only: A1, S2)
Clinic API (api.py + service.py): per-call state, safety rules, yes-check, audit log, front-desk tasks (SQLite)
  │
EHRAdapter (ehr.py) ── FhirEHR → HAPI FHIR R4 (Docker)      [one adapter per EHR]
Dashboard (/): live call, the doctors' calendars from FHIR, the tool log, handoff tasks
```

## Safety rules (in code, not the prompt)

| Rule | Where |
|---|---|
| Caller verified by name + date of birth (+ phone if two patients match); 3 tries, then a person | `service.find_patient` |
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

## Run it

```bash
docker compose up -d                                   # HAPI FHIR on :8080
uv run python scripts/seed.py --reset                  # fake clinic: 3 doctors, 14 days of slots, 18 patients
uv run uvicorn clinic_agent.api:app --port 8791        # Clinic API + dashboard on http://127.0.0.1:8791
uv run python -m clinic_agent.agent dev                # voice worker (needs LiveKit + Deepgram keys)
uv run python evals/sim.py                             # simulated callers, 10 scenarios x 3 runs
```

Secrets are read from `~/.config/clinic-voice-agent/.env` (LiveKit, Deepgram, OpenRouter). Never commit them.

## Not built yet (known gaps)

- Real phone line (LiveKit SIP + Twilio), real warm transfer, a real EHR (athena, eCW, Epic sandbox) adapter.
- Strong verification for sensitive requests (a link texted to the number on file, or a callback).
- HIPAA for real patients: BAAs with every vendor (cloud, telephony, STT, TTS, LLM), encryption at rest,
  access control on the dashboard, retention rules for transcripts. This demo uses fake data only.
- Running the yes-check in parallel with the main LLM (to hide its ~0.8 s).
