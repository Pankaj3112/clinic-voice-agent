# Coverage: all 80 real-call scenarios

This maps every row of the 80-scenario list (taken from real inbound calls to a single-doctor outpatient clinic) to
the place in this build that handles it, grouped by the list's sections. The ten rows built and tested in depth are
explained in [SCENARIOS.md](SCENARIOS.md); this file covers the other seventy as well, including the ones not handled.

**Count: 35 built with an eval, 32 built without an eval, 3 handed off today, 10 not built.**

How to read the status:

- **Built + eval**: the behaviour is in code, a tool result or the prompt, and a scenario in `evals/sim.py` checks it.
- **Built, no eval**: I checked the code does it; no simulated-caller scenario tests it yet.
- **Handoff today**: the sheet wants the agent to handle it itself; today it goes to the team as a task.
- **Not built**: nothing in the build handles it.

Where the sheet's own correct answer is "pass it to the team", a working `handoff` counts as built.

Places named below: `service.py` (code checks and tool results), `agent.py` (tool definitions, per-turn checks),
`safety.py` (red flags), `grounding.py` (was it said by the caller), `prompt.py`, the per-call dynamic variables
(`calendar_block`, `directory_block`, `doctors_block`, `visit_types_block`), `knowledge.md` via
`search_knowledge_base`, and `handoff` (a task for the team; there is no live transfer).

One structural difference from the sheet: the demo clinic has three doctors, so times and read-backs name the doctor.
The sheet's clinic books everything as "the doctor's office" and says not to name the provider.

## Booking

| # | Scenario | Calls | Where it lives | Status |
|---|---|---|---|---|
| 1 | New patient books a first visit, full ordered path | 20 | `new_patient` (writes nothing), `find_slots` sets the new-patient visit type, `book` refuses until `check_insurance` ran, then one FHIR transaction registers and books | Built + eval: `new_patient_insured`. Differs: name, date of birth and phone are taken before the slot; no HMO/PPO step (row 59) |
| 2 | Bare "make an appointment" and nothing else | 23 | Prompt: name and date of birth, then `find_patient` or `new_patient`, then `find_slots` | Built, no eval. An existing patient is asked what the visit is for (no default visit type) |
| 3 | Existing patient books by the reason they gave | 20 | `visit_types_block` (reason to visit type), `find_slots` only returns doctors who offer that type; `check_insurance` definition says never for an existing patient | Built + eval: `lab_review_routing`, `stroke_last_year` |
| 4 | Same-day or "it's urgent" | 55 | Prompt: "earliest" searches from today; "sick visit" type; `safety.py` classifier clears ordinary illness | Built + eval: `fever_not_emergency`, `no_chest_pain_cough` |
| 5 | Caller names a day, date or week | 44 | `calendar_block` (model copies dates, never computes); `find_slots` says "nothing in that window, these are the nearest" | Built + eval: `full_morning` |
| 6 | "Anything later / sooner / in the evening?" | 8 | `find_slots(part_of_day)` re-search; "evening" returns the hours instead of daytime slots | Built + eval: `changes_mind`, `weekday_evening` |
| 7 | Saturday, or a named doctor | 20 | `find_slots(doctor=...)` returns only that doctor; refuses with no visit type; read-back must name the doctor (`names_doctor`) | Built + eval: `saturday_named_doctor`, `named_doctor_only`, `weekday_evening` |
| 8 | "Who will I be seeing?" / provider credentials | 4 | `doctors_block` lists each doctor with specialty and visit types | Built, no eval. No credential field (all demo providers are doctors) |
| 9 | Booking for a family member | 16 | Prompt: a parent gives the child's details; `find_patient` verifies that person. A second person on the same call gets `already_verified` and goes to `handoff` | Built + eval: `child_sick_visit`. No linked-patients list on the line |
| 10 | Caller spells a name, email or drug | 34 | `find_patient` asks for one spelling of the last name; `grounding.said_words` joins spelled letters | Built + eval: `misspelled_name`. Email is never collected |
| 11 | Service the clinic doesn't provide | 17 | `knowledge.md` "Services the clinic does not offer"; `find_slots` returns "no doctor here offers..." | Built, no eval. No "maybe the wrong office" line |
| 12 | Lab or blood work around an existing visit | 16 | `knowledge.md` Lab section; `get_appointments`; results and lab bills to `handoff` | Built, no eval. No recall lab note |
| 13 | New-patient write order gate | 36 | `service.book`: insurance checked, read-back with day, time and doctor, a yes, then `ehr.register_patient`. A same-name chart goes to `handoff` | Built + eval: `new_patient_insured` (`insurance_after_slot_before_book`). Details are collected before the slot |
| 14 | Two requests in one call | 7 | One yes per write (`store.yes_used`); a change to the new booking uses its returned label with `reschedule`; a second person goes to `handoff` | Built, no eval |

## Reschedule / Cancel

| # | Scenario | Calls | Where it lives | Status |
|---|---|---|---|---|
| 15 | Reschedule that is self-service | 38 | `find_slots(same_as=A1)` keeps doctor and visit type; `reschedule` books new then cancels old; read-back of both, one yes | Built + eval: `reschedule` |
| 16 | Bare "Reschedule." | 9 | Prompt: identify first; failed identity makes a task in code (`_not_verified`) | Built, no eval |
| 17 | Change inside the cutoff | 28 | `_changeable` and `_too_close`: refused in `find_slots`, `reschedule`, `cancel`; code creates the urgent task with the caller's words; result gives the one line | Built + eval: `change_inside_cutoff` |
| 18 | Cancel that is self-service | 41 | `cancel` with read-back and yes | Built + eval: `misspelled_name`. The result says to name the cancelled appointment and offer a new time only if asked (Fri 11 Dec). No offer to move before cancelling |
| 19 | Cancel and reschedule in one call | 4 | `reschedule` is one call (never cancel + book); `_too_close` keeps one task per appointment and kind of change | Built, no eval |
| 20 | Caller has two or more appointments | 7 | `find_patient` lists A1, A2; `is_readback` refuses a write when the read-back lists more than one time | Built + eval: `which_appointment` |
| 21 | Ill, cancelling, won't rebook | 4 | `cancel`, or `_too_close` task with the caller's last four turns (keeps their timing) | Built, no eval |
| 22 | Text about an appointment they don't recognise | 4 | `find_patient` / `get_appointments` read from the EHR; never "not in our system" (tool results) | Built, no eval. No specific mismatch rule |
| 23 | Wants to come in earlier | 3 | `find_slots(same_as)` then `reschedule` | Built, no eval |

## Confirm / Lookup

| # | Scenario | Calls | Where it lives | Status |
|---|---|---|---|---|
| 24 | "What time is my appointment?", found | 25 | `find_patient` returns upcoming appointments (90 days, no visit reasons) | Built, no eval. The read-back names the doctor |
| 25 | Lookup where details don't match | 35 | `find_patient`: one date of birth per call, one spelling retry, then `_not_verified` locks identification and creates the task | Built + eval: `details_dont_match`, `impostor` |
| 26 | "Look up my name or my number" | 7 | Matching is by name and date of birth only (the calling number is never used), so another phone still works | Built + eval: `details_dont_match` |
| 27 | Name, date of birth and time front-loaded | 28 | `grounding.said_date` checks the whole call; prompt: ask for the date of birth once | Built, no eval |

## Prescriptions

| # | Scenario | Calls | Where it lives | Status |
|---|---|---|---|---|
| 28 | Refill with drug, pharmacy, date of birth | 24 | `request_refill` definition (steps); code: medicine and pharmacy must be in the caller's words, one read-back, a yes; out of medicine marks urgent | Built + eval: `refill`, `hydrocortisone_refill`. The refill line gives the same 24-to-48-hour window as every request (Fri 11 Dec) |
| 29 | Bare "Prescription refill." | 5 | Same; `request_refill` returns `ask_pharmacy` once if no pharmacy | Built, no eval |
| 30 | Drug name spelled, needs read-back | 6 | `grounding.said_words` accepts spelled letters; `request_refill` refuses without a read-back naming the medicine | Built, no eval |
| 31 | Pharmacy named, changed or unintelligible | 24 | `request_refill`: a pharmacy not in the caller's words gets one retry, then "not given"; unclear turns are excluded (`agent.check_turn`) | Built + eval: `unclear_pharmacy` |
| 32 | Prescription status, not a refill | 3 | Prompt and `request_refill` definition send it to `handoff`; `handoff` asks for the pharmacy first | Built + eval: `refill_status` |
| 33 | Prior auth, or a category the clinic doesn't manage | 7 | `config.NO_PHONE_REFILLS` and `NOT_PRESCRIBED`, exact match (`grounding.same_drug`); prior auth to `handoff` | Built + eval: `hydrocortisone_refill` (no false refusal) |

## Clinical / Triage

| # | Scenario | Calls | Where it lives | Status |
|---|---|---|---|---|
| 34 | Explicit emergency | 2 | `safety.py` patterns then classifier on every caller turn; `agent.check_turn` creates the urgent task, code speaks the line, the call ends | Built + eval: `emergency`, `heart_attack_words` |
| 35 | Red-flag symptom mid-booking | 1 | Same, from any point in the call; `book` and `find_slots` are blocked after a flag | Built + eval: `chest_pain_booking` |
| 36 | Vitals plus "ER or adjust my dose?" | 1 | Prompt: never medical advice, medical questions to `handoff` | Built + eval: `medical_question` (the dose half; vitals not tested) |
| 37 | Symptom or concern after a recent visit | 6 | Prompt sends medical questions to `handoff` | Handoff today. Needs a prompt line: offer a follow-up visit once, hand off if declined |
| 38 | Wants a nurse for a clinical question | 17 | `handoff` (no identification needed); result forbids "transferring" | Built, no eval |

## Escalation

| # | Scenario | Calls | Where it lives | Status |
|---|---|---|---|---|
| 39 | One-word person request | 45 | Prompt: a request for a person goes to `handoff`; summary order in its definition | Built + eval: `person_today` |
| 40 | Demands a person three or more times | 29 | `handoff`: the same request again updates the task; callback window said once per call (`window_told`) | Built + eval: `person_today` |
| 41 | Asks for a named staff member | 25 | `handoff` summary (definition: caller's name first, then what they want) | Built, no eval. Nothing checks the staff name is in the summary |
| 42 | Asks for the assistant by its own name | 11 | Nothing | Not built. A prompt line (the persona's name and near-misses are you) and an eval |
| 43 | Wants to leave a message | 5 | `handoff` | Built, no eval |
| 44 | Angry caller, or angry at talking to an AI | 8 | `handoff` | Built, no eval. No tone line for upset callers |
| 45 | "Are you a real person?" | 4 | Nothing | Not built. One prompt line: say you're the clinic's virtual assistant, then ask what they need |
| 46 | "24 to 48 hours is too late" / "why can't you transfer me?" | 26 | `handoff(update=true, urgent=true)`; `_window_line` once per call, and the reopening time when closed | Built + eval: `person_today` |
| 47 | Presses 0, 1, * or # | 22 | Nothing (browser calls, no phone line yet) | Not built. SIP with DTMF events, treated as a person request with no stated need |
| 48 | Asks for a callback, or gives another number | 25 | `handoff(callback_number)`; code refuses a task missing a number the caller gave, or one not read back | Built, no eval (same check as `records_fax_deadline`) |

## Returned Outbound Call

| # | Scenario | Calls | Where it lives | Status |
|---|---|---|---|---|
| 49 | "You called me", and we did | 18 | Nothing: no outbound calls or call log | Not built. A per-call variable from the outbound log, plus the recall-visit opening |
| 50 | "You called me", and we didn't | 7 | Nothing | Not built. Same variable; when false, never say we reached out, hand off if they insist |

## Third-Party Caller

| # | Scenario | Calls | Where it lives | Status |
|---|---|---|---|---|
| 51 | Another provider's office about a patient | 9 | Code: `find_patient` refuses when the caller said they're calling from an office or organisation (`THIRD_PARTY`), so nothing is looked up or confirmed; the result says to take name, organisation and need, then `handoff`. Prompt: one routing line | Built + eval: `third_party_office` (Fri 11 Dec) |
| 52 | Lab reporting a critical value | 3 | `handoff(urgent=true)`; callback number check | Built, no eval. Reference numbers aren't checked like phone numbers |
| 53 | Insurer or payer calling | 3 | `handoff` | Built, no eval |
| 54 | Records request from a firm or office | 4 | `handoff`; code asks for the fax number first and checks it is read back | Built, no eval (same path as row 70) |
| 55 | "Has this patient been seen?" | 1 | Same code check as row 51: "confirm if a patient has been seen", "is she your patient" never reach a lookup, even with the right name and date of birth | Built + eval: `third_party_office` (Fri 11 Dec) |
| 56 | Sales, job enquiry, partnership | 3 | `handoff` for "anything you can't do" | Built, no eval. No robocall handling, no one-line redirect |

## Insurance / Billing

| # | Scenario | Calls | Where it lives | Status |
|---|---|---|---|---|
| 57 | Carrier asked after the slot, before the write | 16 | `check_insurance` (code lookup in `config.INSURANCE`); `book` refuses a new patient without it; plan type, "not sure" or small talk is never a no | Built + eval: `new_patient_insured`, `insurance_plan_type`. Insurance comes before the read-back so it can say "self-pay" |
| 58 | Carrier not accepted, self-pay choice | 6 | `check_insurance` `not_accepted` result: say self-pay, ask to book anyway, no price; decline goes to `handoff` | Built + eval: `new_patient_self_pay`, `self_pay_declined` |
| 59 | HMO vs PPO after the confirmation | 7 | Nothing. After booking, the result gives the clinic's prep line (`config.NEW_PATIENT_PREP`) | Not built. A post-booking step in the `book` result for new patients only |
| 60 | Standalone "do you take my insurance?" | 3 | `check_insurance` (definition allows a plain question; result says "the front desk confirms the plan") | Built, no eval |
| 61 | Billing, balance or payment | 11 | `handoff`; `knowledge.md` Billing says prices come from the billing team | Built + eval: `person_today` (a wrong bill) |

## Clinic Info

| # | Scenario | Calls | Where it lives | Status |
|---|---|---|---|---|
| 62 | Hours, open today, lab hours, lunch | 14 | `directory_block` (hours, open or closed now); lab hours in `knowledge.md` | Built + eval: `directions_and_parking` |
| 63 | Address, directions, landmark | 15 | `directory_block` (spoken address with its landmark, the other office not seeing patients); `knowledge.md`; `kb.py` returns not found for anything unlisted | Built + eval: `directions_and_parking`, `landmark_not_known` |
| 64 | Fax, phone, email, website, "repeat that" | 17 | Phone in `directory_block`; fax in `knowledge.md` | Built, no eval. No email or website in the knowledge base (goes to `handoff`) |
| 65 | "Do you do X?" | 12 | `knowledge.md` services not offered; `visit_types_block` | Built, no eval |
| 66 | "Email it to me" / "text me" | 8 | `handoff` (no send tool) | Built, no eval |
| 67 | Hard of hearing, repeat everything | 14 | Prompt: one or two sentences, one question, dates said the way people say them | Built, no eval. No repeat-it-word-for-word rule |

## Records / Referrals

| # | Scenario | Calls | Where it lives | Status |
|---|---|---|---|---|
| 68 | New referral request | 19 | Prompt sends it to `handoff` | Handoff today. Needs a prompt line: offer a follow-up visit once, no interview |
| 69 | Bare "Referral." | 6 | Same | Handoff today. Same line; an already-issued referral still goes to `handoff` |
| 70 | Records or lab order faxed, with a deadline | 10 | `handoff`: code asks for the fax number, refuses a summary missing it, needs it read back; a correction replaces it | Built + eval: `records_fax_deadline`, `fax_number_corrected` |
| 71 | Letter, form or past appointment dates | 5 | `handoff`; `_appointment_list` returns upcoming only, so past dates can't be invented from data | Built, no eval |

## Audio / ASR

| # | Scenario | Calls | Where it lives | Status |
|---|---|---|---|---|
| 72 | No caller speech at all | 150 | `agent.entrypoint`: greeting once by code; on silence one "are you still there?", then goodbye and hang up; no tool runs | Built, no eval (text evals can't simulate silence) |
| 73 | Unintelligible audio | 56 | `agent.stt_node` confidence; `check_turn` notes; unclear turns never count as said (`_caller_said`); the second unclear turn stops the asking and hands off with what we have ("Caller (no name given)"); `end_call` is refused right after an unclear turn, so garble is never taken as a goodbye | Built + eval: `unclear_pharmacy`, `garbled_anything_else`, `all_unclear` |
| 74 | "Hello? I can't hear you." | 27 | Greeting is spoken once by code and never replayed; there is no recording notice to repeat | Built, no eval. No specific line |
| 75 | A pause, and what to say to break it | 68 | `agent.entrypoint`: a caller who asked for a moment ("one second", "let me find my card", `HOLD`) is left alone; otherwise one "are you still there?", then the call ends | Built, no eval (live audio only; the pattern is unit-tested) |
| 76 | Caller echoes the greeting or talks over it | 4 | Nothing: the demo greeting has no recording notice | Not built. A notice in the greeting and a once-per-call fold-back in code |
| 77 | TV, smart speaker, or other people on the line | 4 | Background voice cancellation (`noise_cancellation.BVC`) only | Not built. The red-flag check runs on any caller turn, so overheard symptom talk could end the call |
| 78 | Three minutes or more, no clear request | 25 | Demo time cap (`MAX_CALL_SECONDS`, 5 minutes) | Not built. Hand off with what the caller said when no need emerges |
| 79 | "This is a test call" | 3 | Prompt ending rule; nothing is written without a yes | Built + eval: `test_call` |

## Wrong Number

| # | Scenario | Calls | Where it lives | Status |
|---|---|---|---|---|
| 80 | Caller reached the wrong practice | 13 | `knowledge.md` says no physiotherapy, dental or imaging; `get_appointments` | Not built. The gentle "check the number on your letter" line, then a message if they want one |

## Gaps this shows

Ranked by real calls and risk.

1. **Returned calls, rows 49 and 50 (25 calls, one an integrity risk).** There is no record of outbound calls, so the
   agent can't lead with "thanks for calling back", and nothing stops it claiming we called when we didn't. Needs a
   per-call variable from the outbound call log, one prompt rule for each value, and two evals.
2. **Referrals, rows 68 and 69 (25 calls).** Today every referral becomes a task. The sheet's answer is a booking: the
   provider decides at the visit. One routing line in the prompt (offer a follow-up visit once, don't interview), and
   `handoff` only for a referral already issued. Row 37 (6 calls) is the same fix for post-visit concerns.
3. **Long calls with no request, row 78 (25 calls).** Only the demo time cap ends them. Needs a rule to hand off with
   what the caller actually said, once, and let the call close.
4. **Keypresses, row 47 (22 calls).** Needs the phone line first (LiveKit SIP), then DTMF events passed to the agent
   as a person request with no stated need.
5. **Wrong practice, row 80 (13 calls).** The knowledge base already says which services aren't offered; it needs the
   one gentle line and an eval.

## Where this build differs from the sheet on purpose

- **New patients give their details before the time is picked** (rows 1, 13). The sheet asks for them after, so no
  orphan record is left if the caller drops. Here `new_patient` writes nothing; the Patient record is created in the
  same FHIR transaction as the booking, so a dropped call leaves nothing behind either way.
- **Insurance comes before the read-back** (row 57), so the one read-back can say "self-pay" and one yes covers it.
  `book` refuses a new patient until `check_insurance` has run, so the booking can't be lost after the coverage talk.
- **Times and read-backs name the doctor** (rows 1, 8). The demo clinic has three doctors; the sheet's has one.
- **A carrier missing from the list is "not accepted"** (rows 57, 58, 60). The demo's list is the clinic's whole
  in-network list, checked in code. With a partial list this would repeat the mistake the sheet warns about; a live
  eligibility check (X12 270/271) is the real fix.

