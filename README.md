# Clinic voice receptionist

A voice receptionist ("Nora") for an outpatient clinic. It verifies the caller, finds free times, and books, moves or
cancels appointments in the clinic's EHR over FHIR R4. It registers new patients with their insurance, takes refill
requests, answers questions about the clinic from a knowledge base, and passes everything else to the clinic team as
a callback task. **Fake patients only**, on a local HAPI FHIR server.

The design rule: **rules live in code, the model routes.** Anything that must always hold (who the caller is, what
gets written, what reaches the team, the emergency exit) is checked by code; the prompt only says how to talk and which
tool handles what.

- [docs/SCENARIOS.md](docs/SCENARIOS.md): ten scenarios from real clinic calls, and where each part of their
  handling lives (code check, tool result, tool definition, prompt, per-call variables, knowledge base).
- [docs/COVERAGE.md](docs/COVERAGE.md): all 80 scenarios of that list, mapped to where they're handled, and what
  isn't built.
- [docs/EVAL_LOG.md](docs/EVAL_LOG.md): how it got here, one measured change at a time.

## Architecture

```
Caller (browser; a phone line would come in through LiveKit SIP)
  │ audio
LiveKit ── voice worker (agent.py): noise cancellation → Deepgram Flux (speech-to-text + end of turn)
  │                                  → Gemini 3.1 Flash-Lite → Deepgram Aura (text-to-speech)
  │ tool calls over HTTP; the model only ever sees labels (A1, S2), never EHR ids
Clinic API (api.py, service.py): per-call state, the safety rules, the yes-check, audit log, front-desk tasks (SQLite),
  │                                 knowledge base (kb.py: knowledge.md read by a small model)
EHRAdapter (ehr.py) ── FhirEHR → HAPI FHIR R4                [one adapter per EHR]
Demo page (/): the call, the doctors' calendars live from FHIR, the tool log, the tasks created
```

## Safety rules, in code

**Identity**
- The caller is verified by name and date of birth (plus phone when two patients match): one date of birth per call,
  one spelled retry of the name, then a person. A different first name never matches, even with the right surname and
  birthday (`service.find_patient`, `service.name_score`).
- Write tools take no patient id: they act only on the call's verified patient. The model sees labels (A1, S2) that
  the server maps to EHR ids, so it can only book a slot it was offered (`store.labels`).
- A caller from another office is never looked up, so nothing about a patient is confirmed to them
  (`service.THIRD_PARTY`).

**Writes**
- Every write needs the agent's last line to read back that exact day, time and doctor as a question
  (`service.is_readback`), then a yes from a separate classifier reading that line and the caller's reply
  (`confirm.py`). One yes = one write, claimed atomically (`store.claim_yes`).
- "Booked" only when the EHR returns an appointment. No double booking: the slot is claimed with `If-Match`
  (optimistic lock) and the appointment created with `If-None-Exist` on an idempotency key (`ehr.FhirEHR.book`).
- A reschedule books the new slot first, then cancels the old one; a failed cancel becomes a task.
- A new patient is written (Patient + Coverage, one FHIR transaction) only at booking, after the time is picked,
  insurance checked, read back and confirmed. Accepted insurance is a lookup in code (`service.check_insurance`).
- Inside 24 hours an appointment can't be changed by phone; the refusal creates the clinic's task itself.
- Controlled medicines are never renewed by phone (an exact list: hydrocortisone isn't hydrocodone).

**Grounding**
- A date of birth, phone, medicine, pharmacy or insurance the model passes must appear in what the caller clearly said
  (`grounding.py`). Turns speech-to-text wasn't sure about don't count.
- Every phone or fax number the caller gave must reach the task for the team (`service.handoff`).
- The model never does date math: it copies dates from a calendar in its context; code turns them into exact times in
  the clinic's time zone (`timeutil.py`).

**Emergency**
- Every caller turn is checked for red flags: wide patterns, then a classifier on matching turns only that clears
  denials and history, and fails toward the emergency. A confirmed flag creates the urgent task, code speaks the
  emergency line and the call ends; the model never gets that turn (`safety.py`, `agent.check_turn`).

**Audio and the call**
- Garble is never a goodbye; after two unclear turns the agent hands off with what it has.
- Silence: one "are you still there?", then the call ends. A caller who asked for a moment gets longer.
- Minimum data to the model: first name and upcoming appointments, no visit reasons or chart.
- Every tool call is in the audit log with its arguments, result, yes-check and latency.

## Run it

```bash
cp .env.example .env                                   # then fill in the keys
docker compose up -d                                   # HAPI FHIR on :8080
uv run python scripts/seed.py --reset                  # fake clinic: 3 doctors, 3 weeks of slots, 19 patients
uv run uvicorn clinic_agent.api:app --port 8791        # Clinic API + demo page on http://127.0.0.1:8791
uv run python -m clinic_agent.agent dev                # voice worker (LiveKit + Deepgram keys)
```

Tests and evals:

```bash
uv run pytest -q                                       # unit tests: the code checks, no model needed
LABEL=dev scripts/eval_vertex.sh                       # simulated callers: every scenario x 3, clinic clock pinned
uv run python evals/kb_eval.py                         # the knowledge base alone: 30 questions
```

`deploy/compose.vm.yaml` runs the API and the worker on a VM next to HAPI FHIR. On a public deployment set
`CLINIC_WORKER_TOKEN` (the worker authenticates to the API with it) and the call limits in `.env.example`.

## Results

39 simulated-caller scenarios × 3 runs, judged by code against the EHR's final state, the task log and what the agent
said, plus 30 knowledge-base questions × 3. Latest full run: 115/117 (v11); the two failures (a "soon" under
pushback, a withdrawn pharmacy recorded) were fixed in code and their scenarios rerun 24/24. Knowledge base 89/90
(one provider timeout). Live calls: p50 2.6 s from the caller stopping to the answer starting, 1.2 s with no tool. See
[docs/EVAL_LOG.md](docs/EVAL_LOG.md).

## Known gaps

- No phone line yet (LiveKit SIP + Twilio), no warm transfer, and one EHR adapter (FHIR); a real EHR often books
  through its own scheduling API, which would be another adapter.
- Insurance is checked against the clinic's list, not a live eligibility check (X12 270/271). No e-prescribing: a
  refill is a task for the doctor's team. No holiday calendar.
- The speech-to-text confidence floors for "unclear audio" (0.6 mean, 0.35 per word) come from Deepgram's docs, not
  real calls. Each turn's confidence is logged so they can be tuned.
- "Never say it's done without a success" and "no time words under pushback" are notes to the model before its reply,
  not filters on what it says.
- The simulated callers are text: no speech-to-text errors on names and dates, no noise, no barge-in. Unclear audio is
  simulated with a low-confidence tag. Real audio needs test-line calls graded one by one.
- Latency: turns that chain two tools take 3.6-5.5 s (each model call is about 1-1.5 s); a holding line covers it.
- The red-flag classifier adds about 1.5 s, on matching turns only. If it can't answer, the call takes the emergency
  path: a false alarm over a missed emergency.
- Returned calls, referrals, keypresses and wrong-practice calls aren't handled yet ([docs/COVERAGE.md](docs/COVERAGE.md)).
- Real patients would need BAAs with every vendor, encryption at rest, staff login on the dashboard and retention
  rules for transcripts. This demo uses fake data only.

## License

MIT
