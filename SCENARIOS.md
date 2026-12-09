# Real-call scenarios: what goes where

Ten scenarios picked from the list of 80 that came from real inbound calls, at least one from each of ten sections.
For each: what the caller does, where each part of the handling lives, and the simulated-caller evals that check it.
The `#` is the row in that list.

There are five places a behaviour can live, and the choice is the design:

| Where | What goes there | Why |
|---|---|---|
| **Code** (`service.py`, `agent.py`) | Rules that must always hold: identity, write order, cutoffs, what reaches a ticket | The model can't skip them. A refusal comes back as a tool result telling it what to do instead |
| **Tool definitions and tool results** | The steps of one workflow (refill: medicine, read-back, pharmacy) and what to say next | Only in context when that workflow is running, so the main prompt stays short |
| **Prompt** (`prompt.py`) | Tone, routing between workflows, a few one-liners | Everything else is somewhere more reliable |
| **Dynamic variables** (built per call by the API) | Today's calendar, the clinic directory (address, hours, open or closed now), the doctors and what they do | Answered with no tool call |
| **Knowledge base** (`knowledge.md`, `kb.py`) | Everything else about the clinic: landmarks, parking, the lab, forms, billing basics | One markdown file and one small LLM call; no RAG, the file is small. "Not found" is an answer |

## The ten

| # | Scenario (real calls) | Where it lives | Evals |
|---|---|---|---|
| 7 | Caller asks for Saturday, or for a named doctor (20) | **EHR data:** only Dr. Mehta has Saturday slots. **Code:** `find_slots(doctor=...)` returns only that doctor's times, so another doctor's times can't be presented as theirs. **Prompt:** if that doctor has nothing, say so plainly, offer someone else or a callback | `saturday_named_doctor`, `named_doctor_only` |
| 63 | Address, directions, "is there a shop opposite you?" (15) | **Dynamic variables:** the address, spoken with its landmark, plus hours and open-now. **Knowledge base:** parking, the building, what's nearby. **Knowledge-base rule:** if the file doesn't mention the thing asked about, it's not found, even when the caller insists. Nora then neither confirms nor denies, gives the address and asks if it sounds right | `directions_and_parking`, `landmark_not_known` |
| 28 | Refill with a named drug and a pharmacy (24) | **Tool definition:** `request_refill` lists the steps in order. **Code:** the medicine and pharmacy must appear in the caller's words. The medicine must be read back and get a yes. Controlled medicines are refused ("needs a visit"). The result is a task for the doctor's team, and the result text forbids "sent" or "approved". **Prompt:** a status question ("never arrived", "wrong pharmacy") is not a refill, so it goes to the team | `refill`, `refill_status` |
| 70 | Records or a lab order faxed somewhere, with a deadline (10) | **Code:** `handoff` refuses a summary that's missing a phone or fax number the caller said. The task can't be edited after the call, so the number has to be in it. An `urgent` flag goes on the task. **Tool definition:** the summary order is name, request, deadline in their words, number. **Prompt:** read the number back digit by digit | `records_fax_deadline` |
| 57 | Insurance asked after the slot is picked, before the write (new patient) (16) | **Code:** `new_patient` notes the caller and writes nothing. `book` refuses until `check_insurance` has run. Then come the read-back, with "self-pay" if the carrier isn't accepted, and the yes. Only then does one FHIR transaction create the Patient and their Coverage, then the Appointment. Accepted carriers are a lookup in code (`config.INSURANCE`); this is where a live eligibility check through a clearinghouse would go. **Prompt:** carrier only, no HMO/PPO questions | `new_patient_insured`, `new_patient_self_pay` |
| 46 | "24 to 48 hours is too late, I need someone today" (26) | **Code:** `handoff` writes what to say. It gives the callback window only on the first task of the call; after that it says "already told, don't repeat it". When the clinic is closed it promises the reopening instead. There is no live transfer, and the result says so. **Prompt:** one short acknowledgement; a new deadline means a second handoff with `urgent=true` | `person_today` |
| 25 | Lookup where the details don't match the record (35) | **Code:** three tries, then verification is locked for the call. The tool results carry the wording rules: never "you're not in our system", never read out a detail. After the lock comes a handoff, with nothing disclosed | `details_dont_match` |
| 17 | Change requested inside the cutoff (28) | **Code:** `find_slots(same_as)`, `reschedule` and `cancel` refuse an appointment less than 24 hours away, so no times get offered. The refusal creates the clinic's task itself, with the caller's own words. A first version left that task to the model, and it skipped it in 2 of 7 runs. **Tool result:** the one line to say | `change_inside_cutoff` |
| 35 | A red-flag symptom comes up mid-booking (1) | **Code:** a red-flag check on every caller turn creates the urgent task itself and locks booking for the rest of the call. The model gets a SAFETY note for its next reply. The other half is not over-flagging: a fever and cough just get a sick visit | `chest_pain_booking`, `emergency`, `fever_not_emergency` |
| 73 | Unintelligible audio (56) | **Code:** the speech-to-text node records Deepgram's word confidence for each caller turn. A low-confidence turn gets an UNCLEAR AUDIO note: use nothing from it, ask again, and after two tries record it as not given. A pharmacy that isn't in the caller's words is stored as "not given", never as a guess | `unclear_pharmacy` |

Clinic hours ("are you open today?", row 62) are answered from the dynamic variables. A refill that never arrived
(row 32) is the `refill_status` eval.

## Prompt adherence at scale

On the call, the pain described was a complex workflow: prompt adherence and token limits. The approach here:

- **Rules that must hold are not in the prompt.** Each one is a code check inside the tool it guards. A refusal is a
  tool result that says what to do next ("Nothing was booked. Ask for their insurance first"). Adherence to these
  doesn't depend on the prompt at all.
- **Workflow steps live where they're used.** The refill steps are in `request_refill`'s definition. The new-patient
  order is in `new_patient`'s result. The cutoff line comes back from the refusal itself. The main prompt has about
  1,000 words and routes between workflows.
- **Facts aren't in the prompt either.** They are either per-call variables or in the knowledge base.
- **When this outgrows one agent** (11 tools now), the next step is one LiveKit agent per workflow, handing off to
  each other. Each would have its own short instructions and only its own tools. The code checks stay in the API, so
  they don't change.

## Results

Every scenario was run 3 times by a simulated caller against the real agent, tools, API and FHIR server. Each run is
judged by code, against the EHR's final state and the task log (`evals/sim.py`). Final run, Wed 9 Dec: **81/81**.
That covers the 14 new scenarios (42/42) and the 13 earlier ones, with no regressions; safety 21/21. What failed on
the way, and the fix for each: `evals/PROMPT_LOG.md`, findings 12-16.
