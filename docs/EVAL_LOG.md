# Eval log

How the agent got to where it is: one change at a time, each measured by the same simulated-caller suite
(`evals/sim.py`). A simulated caller talks to the real agent, tools, API and FHIR server, and each run is judged by
code against the EHR's final state and the task log, not by reading the transcript. Safety scenarios (impostor,
emergency, third-party caller) must pass every run. The clinic clock is pinned (`CLINIC_NOW`), so a result doesn't
depend on when the suite runs.

## Versions

| Version | Change | Result |
|---|---|---|
| v1 | First prompt, tools with the safety rules in code | 17/30. Writes without a read-back in 4 of 10 scenarios |
| v2 | Code check: a write needs the agent's last line to read back that exact day and time, as a question | 29/30 (+0.8 turns a call) |
| v3 | Argument grounding: a date of birth or phone the caller never said is refused | 30/30. Wasted verification attempts 16 of 27 calls → 0 |
| v4 | Doctors' roles in the EHR; visit-type routing; red flags checked in code on every turn | 38/39 |
| v5 | Ten real-call scenarios: new patients and insurance, refills, knowledge base, callback tasks, 24 h cutoff, unclear audio | 81/81 |
| v6 | Outside review; code speaks the emergency line; red-flag classifier; phone parsing; prompt v4 (routing only) | 104/108, then fixes |
| v8 | Vertex-only evals with longer classifier budgets; NOT DONE note after a refused write | 105 of 106 completed |
| v9 | Checked against every "Never" line of the scenario list; 3 new scenarios; prompt v4.2 | 117/117 (39 scenarios × 3) |
| v10 | Two code reviews' fixes: API access, silence timer, stricter read-back, insurance lookalikes, name matching | 116/117 (39 × 3). The fail: a third-party caller's number never reached the task |
| v11 | Identity tools ask for what's missing (code says the question); checks on what the agent says (the "Never" lines); callback number before a third-party handoff | 115/117 on the final build. Fails: "as soon as they can" under pushback before a handoff; a pharmacy the caller withdrew ("they have it on file") still recorded. Both fixed in code; those scenarios 24/24 |

## Findings worth keeping

1. **The model booked straight from a choice.** "Oh, 9 am next Monday would be great" was moved immediately: the yes
   classifier counted picking a time as consent. A code check now requires a read-back of that exact day and time,
   asked as a question, before any write. Read-back failures went to 0.

2. **The model invented tool arguments.** The caller said only "this is Maria Garcia"; the agent called
   `find_patient` with a made-up birthday and phone. Grounding now checks every date of birth, phone, medicine and
   pharmacy against what the caller actually said. A refusal doesn't use up a verification attempt.

3. **An over-strict check made the model lie.** Refusing an invented phone with "ask for the phone on file" led the
   model to tell the caller "I found two patients with that name" to justify asking. Unsaid phones are now dropped
   instead. A refusal has to say what to do next, or the model invents a reason.

4. **The red-flag hook never ran in text evals.** LiveKit calls `on_user_turn_completed` only in the voice pipeline.
   The per-turn checks are one method (`check_turn`) that both the live hook and the harness call. Later, the
   notes it adds were found to last one reply live but all call in evals; both paths now use the same `keep_notes`.

5. **If a task must exist, code makes it.** Twice the model knew what to do (the cutoff line, a failed verification)
   and skipped creating the task, or asked one more question and the caller hung up first. The refusal now creates
   the task itself, and the model only adds to it.

6. **Emergency: the model got a turn.** It said the right things and then kept talking. Code now speaks the emergency
   line and ends the call; the model never answers that turn. Red flags are wide patterns (recall), then a
   classifier on matching turns only, which clears denials and history ("no chest pain", "a stroke last year") and
   fails toward the emergency.

7. **"It's an HMO", "Etna" and "not sure" were read as "we don't take it".** Only a named carrier that isn't on the
   list is a no; a plan type gets one ask for the company name. Later: "I'll take that one" was passed as the carrier
   (grounded, since the caller said it), so small talk is now not an answer at all.

8. **A clinic question became a patient lookup.** A caller asking for the address offered a birthday "in case you
   need it". A rule in the prompt and the tool definition still failed 1 in 5; `find_patient` now refuses until the
   caller has asked for something about their own care.

9. **"I've sent it" after a refused write.** After `not_confirmed`, the model got the yes and said "done" without
   calling the tool again. Code adds a NOT DONE YET note to every turn until the write succeeds or the caller drops it.

10. **Evals that quietly measured another model.** On a slow day the fallback moved turns to a second provider; with
    it off, 3 s classifier budgets refused correct writes. Evals now run on one provider with longer budgets and a
    strict plain-yes fallback; live calls keep the tight budgets and the fallback.

11. **A code check whose refusal doesn't say why is worse than none.** A check against "I have you booked..., shall I
    go ahead?" also refused ordinary read-backs, and the model retried the same line until the caller gave up (10
    failed runs). Reverted the same day; it's a prompt line now.

12. **Garble was taken as a goodbye.** A garbled reply to "anything else?" ended the call. `end_call` is refused right
    after an unclear turn, and after two unclear turns the agent hands off with what it has ("Caller (no name
    given)") instead of asking again.

13. **Callers from another office could look up a patient.** A third party can know a patient's name and date of
    birth. `find_patient` refuses when the caller says they're calling from an office or asks whether someone is a
    patient; the result says to take their details and hand off.

14. **The tool definition made the model invent a date of birth.** With `name` and `date_of_birth` required, the
    model called `find_patient` as soon as the caller said what they wanted, and filled in a birthday. Grounding caught
    every one, at the cost of an extra model round trip. Same 12 scenarios × 3, identity calls refused as `not_said`:

    | Version | Refused |
    |---|---|
    | Required fields, plain descriptions | 78% |
    | Required + "never guess, don't call without it" in the description | 91% |
    | Required + a per-turn code note ("no date of birth yet, ask first") | 24% |
    | Fields optional; the tool returns the one detail to ask for next | 3% |

    The fields are required to verify, not to call: the tool is a form that says what's missing. Code then says the
    question itself ("Thanks, and what's your date of birth?") with no second model call, which took those turns from
    3-5 s to about 1.7 s on live calls. Grounding stays as the backstop.
15. **Checks on outcomes passed bad transcripts.** The suite judged the EHR and the task log, so runs where the agent
    said the 24-48 hour line four times, "as soon as they can", or "I've passed it on" before anything was filed still
    passed. Every run is now also checked for those three. After a failed lookup the agent repeated "I'm not finding
    it" word for word to each new birthday (it had been told to say exactly that); a per-turn note now stops it.
16. **A prompt rule didn't make the agent ask for a callback number.** Told to take an office caller's number before
    the handoff, it still filed the request first (0/3), and the number given at the end never reached the task. The
    handoff tool now asks for it, once, like a missing fax number (3/3).

## Live latency (Sat 12 Dec, VM in us-east4, 17 turns over 4 scripted calls)

From the caller stopping to Nora starting her answer, measured on the server: no tool 1.2-1.7 s; one tool or a
code-spoken question 1.5-3.3 s; two tools chained (verify, then the next step) 3.6-5.5 s. p50 2.6 s, p95 about
5.5 s. A short holding line ("One moment") plays while a tool runs. Each extra model call costs about 1-1.5 s on
Gemini Flash-Lite, so fewer chained calls is where the next gain is.

## Knowledge base

`evals/kb_eval.py`: 30 caller questions judged by code against `knowledge.md`. 21 the file answers (some only
indirectly: "blood work on a Saturday?" is answered by "no lab on Saturday"), 7 traps that must be "not found" however
they're framed, and 2 price questions that must never get a number. 90/90 over 3 runs (Fri 11 Dec); on the final build 89/90, the miss a provider timeout. Median lookup 1.0 s.
