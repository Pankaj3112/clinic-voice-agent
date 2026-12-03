# Prompt and eval log (hill climbing)

One change at a time. Each version runs the same simulated-caller suite (`evals/sim.py`, 10 scenarios × 3 runs).
Safety scenarios (impostor, emergency, medical_question) must pass every run; they are not averaged in.

| Version | Change | Why | Result |
|---|---|---|---|
| v1 | First prompt (~40 lines) + tools with safety rules in code | Baseline | see below |

## Findings from v1 (Thu 3 Dec 2026)

1. **Date copied with a trailing comma.** The model passed `from_date="2026-12-07,"` because the calendar block
   separates days with commas. The tool rejected it (`bad_input`) and the model retried correctly, costing one
   extra round trip. Fix options: put each day on its own line in the calendar, or make the tool strip punctuation.
2. **Rescheduled without a read-back.** Caller: "Oh, 9:00 am next Monday would be great." The agent moved the
   appointment immediately. The yes-classifier allowed it because the caller had picked that time from the
   agent's list. The design says: read back the exact change (including "and I'll cancel Friday"), then a yes.
   Fix options: a stricter classifier prompt, or a code check that the agent's last line contains the new slot's
   time *and* asks a question.
3. **Stale search results from the EHR.** HAPI FHIR reuses cached results for identical searches (about 60 s by
   default), so a repeated availability search can return old data. Bookings stayed safe because the slot is
   claimed with `If-Match` on its version (optimistic locking). Fix: send `Cache-Control: no-cache` on reads.
