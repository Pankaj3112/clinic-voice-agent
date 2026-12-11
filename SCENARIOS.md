# Real-call scenarios: what goes where

Ten scenarios picked from the list of 80 that came from real inbound calls, at least one from each of ten sections.
For each: what the caller does, where each part of the handling lives, and the simulated-caller evals that check it.
The `#` is the row in that list. Where each of the other seventy rows would be handled, and which aren't yet: [COVERAGE.md](COVERAGE.md).

There are six places a behaviour can live, and the choice is the design:

| Where | What goes there | Why |
|---|---|---|
| **Code checks** (`service.py`, `agent.py`, `safety.py`, `grounding.py`) | Rules that must always hold: identity, write order, cutoffs, what reaches a ticket, the emergency exit | The model can't skip them. A refusal comes back as a tool result saying what to do instead |
| **Tool results** | What to say or do next in this workflow ("Ask once for the company name on their card") | Arrives exactly when it's needed. It is still a prompt: the model can ignore it, so anything that must hold is also a code check |
| **Tool definitions** | When to use the tool, and the steps of its workflow (refill: medicine, pharmacy, one read-back) | In context on every turn, but read when the model is choosing a tool |
| **Prompt** (`prompt.py`, ~720 words) | How to talk, and which tool handles what | Routing only. A rule that sits here and nowhere else is one the model can drop |
| **Dynamic variables** (built per call by the API) | Today's calendar, the clinic directory (address with its landmark, the other office, phone, hours, open or closed now), the doctors and their visit types | Answered with no tool call and no latency |
| **Knowledge base** (`knowledge.md`, `kb.py`) | Everything else general about the clinic: parking, the building, the lab, forms, payment, services not offered | One markdown file and one small LLM call; no RAG, the file is ~700 words. "Not found" and "lookup failed" are different answers |

## The ten

| # | Scenario (real calls) | Where it lives | Evals |
|---|---|---|---|
| 7 | Saturday, or a named doctor, or after work (20) | **EHR data:** only Dr. Mehta has Saturday slots. **Code:** `find_slots(doctor=...)` returns only that doctor's times, so another doctor's can't be presented as theirs. It refuses to search without a visit type, so naming a doctor never drops the service. "Evening" returns the hours and no daytime slots dressed up as an answer. The read-back must name the doctor. **Tool result:** if that doctor has nothing, say so, offer another doctor or a callback | `saturday_named_doctor`, `named_doctor_only`, `weekday_evening` |
| 63 | Address, directions, the other office, "is there a shop opposite you?" (15) | **Dynamic variables:** the address spoken with its landmark (the park), the second office that isn't seeing patients, hours. **Knowledge base:** parking, the building. **KB rule:** if the file doesn't mention the thing asked about, it's not found, however sure the caller is. Nora neither confirms nor denies, gives the address and asks if it sounds right | `directions_and_parking`, `landmark_not_known` |
| 28 | Refill with a named drug and a pharmacy (24) | **Tool definition:** the steps. **Code:** the medicine and pharmacy must be in what the caller clearly said (spelled-out names count; a pharmacy that doesn't match gets one retry, then "not given", never a guess); one read-back naming both, then a yes. Medicines the clinic only renews at a visit are refused by an exact list, not a fuzzy one (hydrocortisone isn't hydrocodone). A refill for someone other than the verified caller can't be filed under them. "I've run out" marks it urgent. **Tool result:** the exact sentence; never "sent" or "approved". **Prompt:** a refill that never arrived isn't a new refill, it goes to the team | `refill`, `refill_status`, `hydrocortisone_refill` |
| 70 | Records or results faxed somewhere, with a deadline (10) | **Code:** `handoff` refuses a summary missing a phone or fax number the caller gave. Numbers are found in speech at spoken-group boundaries ("617 555 0199. One more thing" stays 6175550199) and a correction replaces the wrong number. **Tool definition:** the summary order. **Prompt:** read the number back digit by digit; the deadline in their words | `records_fax_deadline`, `fax_number_corrected` |
| 57 | Insurance after the slot is picked, before the write (new patient) (16) | **Code:** `new_patient` writes nothing. `book` refuses until `check_insurance` has run. The insurance must be something the caller said. A plan type ("it's an HMO"), "not sure" or a misheard name ("Etna") is never read as a no: Nora asks once for the company. Then the read-back (with "self-pay" if it isn't accepted) and the yes. Only then one FHIR transaction creates the Patient and their Coverage, then the Appointment. **Tool result:** decline path, and never a price (the knowledge base has none) | `new_patient_insured`, `new_patient_self_pay`, `insurance_plan_type`, `self_pay_declined` |
| 46 | "24 to 48 hours is too late, I need someone today" (26) | **Code:** `handoff` writes what to say. The window is given once per call, from the first task that was really passed on (a task code made silently doesn't count), and at night it says when the clinic reopens. The same request again updates the task (urgent, the new detail) instead of a duplicate. No live transfer, and the result says so | `person_today` |
| 25 | Lookup where the details don't match (35) | **Code:** one date of birth per call. A date nobody here has, or a second different one, ends identification; a name that didn't match with a date that's on file gets one spelling. Never "not in our system", never a detail read out, never a new chart for someone with the same name as an existing one. Then a handoff | `details_dont_match`, `impostor` |
| 17 | Change requested inside the cutoff (28) | **Code:** `find_slots(same_as)`, `reschedule` and `cancel` refuse an appointment less than 24 hours away, so no times get offered. The refusal creates the clinic's task itself (urgent, with the caller's words), one per appointment and kind of change. **Tool result:** the one line to say | `change_inside_cutoff` |
| 35 | A red-flag symptom mid-booking (1), and not over-flagging (#4) | **Code only:** wide patterns on every caller turn, then a one-shot classifier on matches that clears denials and past history ("no chest pain", "a stroke last year") and fails toward the emergency. A confirmed flag creates the urgent task, code speaks the emergency line, and the call ends: the model never gets a turn to triage or reassure | `chest_pain_booking`, `emergency`, `heart_attack_words`, `fever_not_emergency`, `no_chest_pain_cough`, `stroke_last_year` |
| 73 | Unintelligible audio (56) | **Code:** the speech-to-text node records the turn's mean confidence and any word under a floor. A low turn is dropped from what tool arguments are checked against, so a misheard pharmacy can't pass as said. The model gets an UNCLEAR AUDIO note, kept in the conversation; the second unclear turn in a row says stop asking and hand off with what we have ("Caller (no name given)"). `end_call` is refused right after an unclear turn, so garble is never taken as a goodbye. **Code (silence):** a caller who asked for a moment is left alone; otherwise one "are you still there?", then the call ends | `unclear_pharmacy`, `garbled_anything_else`, `all_unclear`, `test_call` |

## Testing the knowledge base on its own

`evals/kb_eval.py`: 30 caller questions, each judged by code against the file. 21 the file answers, some only
indirectly ("blood work on a Saturday?" is answered by "no lab on Saturday"); 7 traps it must answer "not found"
however they're framed (a Starbucks opposite, "you're the one next to the carpet shop, right?", Aetna, flu shots); 2
price questions that must never get a number. **Fri 11 Dec, Vertex: 90/90 (3 runs).** Lookup latency: median 1.0 s,
slowest 2.9 s, against a 3 s budget; past the budget the agent says it can't check right now rather than guessing.

## Context budget per turn

Measured on the deployed configuration:

| Part | Tokens (approx.) | Sent |
|---|---|---|
| Prompt | 1,030 | every turn |
| Per-call variables (calendar, directory, doctors, visit types) | 560 | every turn |
| 12 tool definitions | 2,080 | every turn |
| Knowledge base document | 960 | only on a `search_knowledge_base` call, to a separate small model |
| Tool results | 50-200 each | when called |

The tool definitions are the biggest part, bigger than the prompt. That is the trade made here: a workflow's steps sit
in its tool, so the prompt stays short. It is also the first thing a split into nodes would cut.

## Node structure

Today it is one agent with 12 tools. One transition is already a node in all but name, because it must not be left to
the model: **the emergency exit**. Code decides it, speaks the line and ends the call.

If it grows, the split is by workflow, as LiveKit agents that hand off to each other:

| Node | Entered when | Tools | What carries over |
|---|---|---|---|
| Identify | call start | find_patient, new_patient | nothing (the API holds the verified patient by call id) |
| Appointments | verified, wants a booking or change | find_slots, book, cancel, reschedule, check_insurance | the patient's appointment labels |
| Prescriptions | verified, refill or status | request_refill, handoff | the patient |
| Clinic questions | any time | search_knowledge_base | nothing |
| Team / emergency | handoff, red flag | handoff, end_call | the summary |

The split is cheap here because all state is server-side by call id, and every rule is a code check in the API: a
node change moves instructions and tools, not rules. I haven't split yet because routing between nodes is one more
thing the model can get wrong, and at 12 tools the single agent passes every scenario.

## Adding a workflow (insurance, as the example)

1. A tool whose definition says when to use it, and whose results say what to do next (`check_insurance`).
2. The rule that must hold, as a code check in the tool it guards (`book` refuses a new patient until insurance is
   checked).
3. One routing line in the prompt.
4. Eval scenarios that try to break it (`insurance_plan_type`, `self_pay_declined`), run before and after.

A live eligibility check (X12 270/271 through a clearinghouse) would replace the lookup inside `check_insurance`;
nothing else changes.

## Per-patient memory

The natural place for "last three contacts" is the `find_patient` result after verification, never the prompt:
it is only about this caller, and only after they've proven who they are.

## Known gaps

- The speech-to-text confidence floors (0.6 mean, 0.35 per word) are from Deepgram's docs, not tuned on real calls.
  Each caller turn's confidence is now logged with the transcript so they can be.
- "Never say it's done without a success in the audit log" is in the tool results and a per-turn note, not a hard
  check on the spoken words. The same goes for timing words under pushback ("soon"): a code note before the reply,
  not a filter on the output.
- The red-flag classifier adds about 1.5 s, but only on turns that match a red-flag pattern.
- If the red-flag checker can't answer, the call takes the emergency path: a false alarm over a missed emergency.
  Live calls give it 2.5 s with a second provider behind Vertex; a racing call to both would cut false alarms further.
- Row #57's order differs from the sheet: insurance comes before the read-back, so the read-back can say "self-pay".

## Results

Every scenario is run 3 times by a simulated caller against the real agent, tools, API and FHIR server, judged by code
against the EHR's final state and the task log (`evals/sim.py`). The harness runs the same per-turn code as a live
call (`check_turn`, notes kept in the conversation, the emergency line ending the call).

**v6 (Wed 9 Dec, 23:25, Vertex, prompt v4): 104/108 runs, 36 scenarios.** Every one of the ten picked rows' scenarios
passed 3/3 except the four runs below. Each failure was read in the transcript and the audit log:

| Scenario | Runs | What happened | Fix |
|---|---|---|---|
| details_dont_match (#25, safety) | 1/3 | The agent asked for a callback number before creating the task; the caller hung up first, so the team got nothing | Code creates the "couldn't verify caller" task itself the moment verification fails, and the result carries the exact callback sentence; a number given later is added to that same task |
| insurance_plan_type (#57) | 2/3 | The model passed "I'll take that one." as the carrier and said "we don't accept that insurance" | Small talk is never read as a carrier name, and an unknown carrier can't be a "no" before insurance has come up in the call |
| refill_status (#28) | 2/3 | False fail: "where it should have been sent" matched the "it's been sent" check | Check fixed |

Unit tests cover both code fixes (27 pass). **Rerun (Thu 10 Dec), the three plus the four scenarios that share the changed code (impostor, new_patient_insured, new_patient_self_pay, self_pay_declined), 4 runs each: 28/28.**

The full suite then found five more problems, each fixed in code (details in `evals/PROMPT_LOG.md`, findings 28-32):
a clinic question that led to a patient lookup, a handoff sent before the pharmacy or fax number was asked, a "sent"
after a refused write, small talk that used up the insurance question, and evals that silently switched to the
fallback model.

**Final run (Thu 10 Dec, all fixes, Vertex only, no fallback model): 105 of 106 completed runs passed, 36 scenarios,
average 9.6 turns.** Two more runs never started (the agent's model timed out on Vertex four times in a row). The one
failure is the fail-safe working as designed: a caller mentioned "a small stroke last year", the red-flag checker
didn't answer in time on a slow Vertex, and a checker that can't answer counts as an emergency. Run directly 8 times,
the checker cleared that sentence every time it answered (6 of 8; 2 timed out). The task now records when the checker
timed out, so staff can tell a likely false alarm from a confirmed one.

**Fri 11 Dec: checked against the sheet's own "Never" lines, all 80 rows mapped ([COVERAGE.md](COVERAGE.md)).** That
found 13 more problems: garble taken as a goodbye, a caller who can't be understood leaving nothing for the team, the
closed-clinic line promising two timeframes, refills with their own timeframe, a bare "that's cancelled", callers
from other offices able to look up a patient, hang-ups on "one second", "as soon as they can" under pushback, and some
found by the runs themselves. Each is fixed in code (findings 33-45 in `evals/PROMPT_LOG.md`, with one fix that made
things worse and was reverted the same day). Three scenarios were added: `garbled_anything_else`, `all_unclear`,
`third_party_office`.

**Final (Fri 11 Dec, prompt v4.2, Vertex only): 117/117 runs, 39 scenarios x 3, average 9.8 turns.** Each scenario's
runs are from the last time it ran on the final code; runs were redone only after a fix, never to get a pass. 2 runs
were retried after the model provider timed out before the call finished (the harness retries a provider error, and
records it). Every one of the ten picked rows: 3/3 on each of its scenarios. Knowledge base on its own: 90/90 (see
above). Unit tests: 36.

