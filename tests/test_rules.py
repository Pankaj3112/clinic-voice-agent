"""Rules added for the real-call scenarios (v5) that don't need a model or a FHIR server."""

import asyncio
from datetime import datetime

from conftest import MemStore

from clinic_agent import config, grounding, timeutil
from clinic_agent.service import ClinicService

TZ = config.CLINIC_TZ


def test_phone_and_fax_numbers_in_speech():
    assert grounding.phone_numbers("the fax is six one seven, five five five, oh one nine nine") == ["6175550199"]
    assert grounding.phone_numbers("fax 617-555-0199 before tomorrow") == ["6175550199"]
    assert grounding.phone_numbers("I was born April twelfth nineteen eighty five") == []


def test_medicine_and_pharmacy_must_be_said():
    said = ["I need a refill on my lisinoprill", "the CVS on Harvard Street"]
    assert grounding.said_words(said, "lisinopril")
    assert grounding.said_words(said, "CVS on Harvard Street")
    assert not grounding.said_words(said, "Walgreens")
    assert not grounding.said_words(["uh carino sauce on kusum"], "Costco Pharmacy")


def test_opening_hours():
    monday_8 = datetime(2026, 12, 14, 8, 0, tzinfo=TZ)
    assert not timeutil.is_open(monday_8)
    assert timeutil.next_opening(monday_8) == datetime(2026, 12, 14, 9, 0, tzinfo=TZ)
    assert not timeutil.is_open(datetime(2026, 12, 14, 12, 30, tzinfo=TZ))  # lunch
    saturday_11, saturday_13 = datetime(2026, 12, 19, 11, 0, tzinfo=TZ), datetime(2026, 12, 19, 13, 0, tzinfo=TZ)
    assert timeutil.is_open(saturday_11) and not timeutil.is_open(saturday_13)
    assert timeutil.next_opening(saturday_13) == datetime(2026, 12, 21, 9, 0, tzinfo=TZ)  # closed Sunday


def test_insurance_is_a_lookup_in_code():
    desk = ClinicService(ehr=None, store=MemStore())
    check = lambda carrier: asyncio.run(desk.check_insurance("c", carrier))  # noqa: E731
    assert check("BCBS")["carrier"] == "Blue Cross Blue Shield"
    assert check("United Healthcare")["status"] == "accepted"
    assert check("Medicare and TriCare")["status"] == "accepted"
    assert check("United American")["status"] == "not_accepted"
    assert check("Medica")["status"] == "not_accepted"
    assert check("Christus Health")["status"] == "not_accepted"


# ---- review fixes (Wed 9 Dec) ---------------------------------------------------------------------------------
def test_phone_numbers_cut_at_spoken_groups():
    assert grounding.phone_numbers("It's 617 555 0199. One more thing") == ["6175550199"]
    assert grounding.phone_numbers("617 555 0199, 08/08/1988") == ["6175550199"]
    assert grounding.phone_numbers("617 555 0142, 19 October 1989") == ["6175550142"]
    assert grounding.phone_numbers("1 800 555 0199") == ["8005550199"]
    assert grounding.phone_numbers("12/10/2026 9:30") == []


def test_corrected_number_replaces_the_wrong_one():
    assert grounding.phone_numbers("617 555 0198, sorry, 617 555 0199") == ["6175550199"]
    assert grounding.numbers_given(["fax is 617 555 0198", "no, it's 617 555 0199"]) == ["6175550199"]
    assert grounding.numbers_given(["617 555 0199", "and my cell is 857 555 0193"]) == ["6175550199", "8575550193"]


def test_pharmacy_and_spelled_medicine():
    assert grounding.said_words(["the Walgreens on Beacon"], "Walgreens on Beacon Street")
    assert grounding.said_words(["it's t-i-z-a-n-i-d-i-n-e"], "tizanidine")
    assert grounding.said_words(["vitamin B12 please"], "B12")


def test_controlled_check_doesnt_fire_on_lookalikes():
    assert not grounding.same_drug("hydrocortisone", "hydrocodone")
    assert not grounding.same_drug("toradol", "tramadol")
    assert grounding.same_drug("zolpidam", "zolpidem")


def test_insurance_never_reads_a_plan_type_as_a_no():
    def check(carrier):
        return asyncio.run(ClinicService(ehr=None, store=MemStore()).check_insurance("c", carrier))["status"]

    assert check("Etna") == "accepted"  # misheard carrier
    assert check("HMO") == "need_carrier"
    assert check("it's a PPO I think") == "need_carrier"
    assert check("I don't have insurance") == "self_pay"
    assert check("Blue Cross PPO") == "accepted"


def test_doctor_must_be_in_the_read_back():
    from clinic_agent.service import names_doctor

    assert names_doctor("Monday at 9 with Dr. Carter, shall I go ahead?", "Dr. James Carter")
    assert not names_doctor("Monday at 9, shall I go ahead?", "Dr. James Carter")


def _desk(tmp_path):
    from clinic_agent.store import Store

    store = Store(tmp_path / "t.db")
    store.start_call("c")
    return ClinicService(ehr=None, store=store), store


def test_callback_window_said_once_and_not_skipped(tmp_path, monkeypatch):
    desk, store = _desk(tmp_path)
    monkeypatch.setattr(timeutil, "now", lambda: datetime(2026, 12, 14, 12, 30, tzinfo=TZ))  # lunch: staff are in
    # a code-made task (e.g. the cutoff) didn't tell the caller any window
    store.add_task("c", "callback", "appointment change request: moved", "x", None)
    first = asyncio.run(desk.handoff("c", "billing question", "Liam: bill looks wrong", ctx={"caller_said": []}))
    assert "within 24 to 48 hours" in first["message"] and "reopens" not in first["message"]
    second = asyncio.run(desk.handoff("c", "records request", "Liam: records", ctx={"caller_said": []}))
    assert "don't repeat" in second["message"]


def test_same_request_again_updates_the_task(tmp_path):
    desk, store = _desk(tmp_path)
    asyncio.run(desk.handoff("c", "billing question", "Liam: bill looks wrong", ctx={"caller_said": []}))
    r = asyncio.run(desk.handoff("c", "billing question", "Needs it today.", urgent=True, ctx={"caller_said": []}))
    tasks = store.call_tasks("c")
    assert len(tasks) == 1 and tasks[0]["urgent"] == 1 and "today" in tasks[0]["summary"] and r["urgent"]


def test_handoff_needs_the_corrected_fax_number(tmp_path):
    desk, _ = _desk(tmp_path)
    said = ["the fax is 617 555 0198", "sorry, no, 617 555 0199"]
    r = asyncio.run(desk.handoff("c", "records", "Fax results to 617 555 0198", ctx={"caller_said": said}))
    assert r["status"] == "missing_details" and "0199" in r["message"]
    r = asyncio.run(desk.handoff("c", "records", "Fax results to 617 555 0199 today", ctx={"caller_said": said}))
    assert r["status"] == "queued"


def test_number_must_be_read_back_before_the_task(tmp_path):
    desk, _ = _desk(tmp_path)
    ctx = {"caller_said": ["their fax is 617 555 0199"], "agent_said": ["What's the fax number?"]}
    r = asyncio.run(desk.handoff("c", "records", "Fax to 617 555 0199 today", ctx=ctx))
    assert r["status"] == "read_back_number"
    ctx["agent_said"].append("That's six one seven, five five five, zero one nine nine, is that right?")
    assert asyncio.run(desk.handoff("c", "records", "Fax to 617 555 0199 today", ctx=ctx))["status"] == "queued"


# ---- v6 eval fixes (Thu 10 Dec) ------------------------------------------------------------------------------
def test_unverified_caller_gets_a_task_from_code(tmp_path, monkeypatch):
    desk, store = _desk(tmp_path)
    monkeypatch.setattr(timeutil, "now", lambda: datetime(2026, 12, 14, 10, 0, tzinfo=TZ))
    ctx = {"caller_said": ["I'm Priya Shah, what time is my appointment?", "13 April 1985"]}
    r = desk._not_verified("c", "Priya Shah", ctx)
    tasks = store.call_tasks("c")
    assert r["status"] == "not_found" and "within 24 to 48 hours" in r["message"]
    assert len(tasks) == 1 and tasks[0]["summary"].startswith("Priya Shah")
    assert desk._not_verified("c", "Priya Shah", ctx)["status"] == "locked" and len(store.call_tasks("c")) == 1
    # the callback number goes into that task, whatever reason the model gives
    ctx = {
        "caller_said": ctx["caller_said"] + ["call me on 617 555 0142"],
        "agent_said": ["That's 617 555 0142, is that right?"],
    }
    r = asyncio.run(
        desk.handoff("c", "callback", "Priya Shah wants her appointment time", callback_number="617 555 0142", ctx=ctx)
    )
    tasks = store.call_tasks("c")
    assert len(tasks) == 1 and "0142" in tasks[0]["summary"] and "don't repeat" in r["message"].lower()


def test_insurance_needs_an_answer_not_small_talk():
    def check(carrier, caller, agent):
        ctx = {"caller_said": caller, "agent_said": agent}
        return asyncio.run(ClinicService(ehr=None, store=MemStore()).check_insurance("c", carrier, ctx))["status"]

    picked = ["I'd like a new patient visit", "I'll take that one."]
    assert check("I'll take that one.", picked, ["Monday at 1 or Wednesday at 1:30?"]) == "not_said"
    assert check("Christus", picked + ["Christus"], ["Which?"]) == "not_said"  # insurance never came up
    assert check("Christus", picked + ["Christus"], ["What's the name of your insurance?"]) == "not_accepted"
    assert check("Aetna", ["do you take Aetna?"], ["Hi"]) == "accepted"


def test_clinic_questions_need_no_identification(tmp_path):
    desk, store = _desk(tmp_path)
    said = [
        "Is this the clinic with a Starbucks across the street?",
        "My birthday is 14 October 1988 if you need it",
        "Sarah Jenkins",
    ]
    r = asyncio.run(desk.find_patient("c", "Sarah Jenkins", "1988-10-14", ctx={"caller_said": said}))
    assert r["status"] == "no_need" and not store.call_tasks("c")
    from clinic_agent.service import PATIENT_NEED

    for need in [
        "I need to move my appointment",
        "my metformin refill",
        "I need to talk to a person",
        "can I see a doctor today",
        "my daughter has a fever",
        "fax my lab results",
    ]:
        assert PATIENT_NEED.search(need.lower()), need
    for question in ["what are your hours?", "I see it on my map now", "is there parking?", "this was a test call"]:
        assert not PATIENT_NEED.search(question.lower()), question


def test_handoff_asks_for_what_the_team_needs_first(tmp_path):
    desk, store = _desk(tmp_path)
    r = asyncio.run(
        desk.handoff("c", "refill issue", "Hannah: metformin refill never arrived", ctx={"caller_said": []})
    )
    assert r["status"] == "missing_details" and "pharmacy" in r["message"] and not store.call_tasks("c")
    r = asyncio.run(
        desk.handoff("c", "refill issue", "Hannah: metformin refill never arrived", ctx={"caller_said": []})
    )
    assert r["status"] == "queued"  # asked once; they didn't know
    desk, store = _desk(tmp_path / "b")
    r = asyncio.run(
        desk.handoff("c", "records request", "Daniel: fax lab results to his cardiologist", ctx={"caller_said": []})
    )
    assert r["status"] == "missing_details" and "fax number" in r["message"]
    q = asyncio.run(
        desk.handoff("c", "medical question", "Ana asks if ibuprofen is ok with her medicine", ctx={"caller_said": []})
    )
    assert q["status"] == "queued"  # not a refill: nothing extra to ask
    desk, store = _desk(tmp_path / "c")
    r = asyncio.run(
        desk.handoff(
            "c",
            "refill request",
            "Caller (no name given): refill, line too unclear",
            ctx={"caller_said": [], "unclear_streak": 3},
        )
    )
    assert r["status"] == "queued"  # an unclear line: don't hold the task for a pharmacy nobody can hear


def test_small_talk_doesnt_use_up_the_insurance_ask():
    desk = ClinicService(ehr=None, store=MemStore())
    ctx = {"caller_said": ["I'll take that one.", "It's an HMO through work"], "agent_said": ["What's your insurance?"]}
    assert asyncio.run(desk.check_insurance("c", "I'll take that one.", ctx))["status"] == "not_said"
    assert asyncio.run(desk.check_insurance("c", "HMO through work", ctx))["status"] == "need_carrier"


def test_plain_yes_only_when_the_classifier_cant_answer():
    from clinic_agent.confirm import plain_yes

    for yes in ["Yes, that's correct. Please go ahead and send it there.", "Yeah, go ahead.", "That's right, thanks."]:
        assert plain_yes(yes), yes
    for other in [
        "Yes but make it 2 pm",
        "Yes, is that with Dr. Carter?",
        "Wait, no",
        "Mm-hmm",
        "Actually Tuesday",
        "Okay",
        "Yes, don't cancel it",
        "Yes, the 2 pm one",
        "Yes. No wait, Thursday",
    ]:
        assert not plain_yes(other), other


def test_closed_clinic_promises_the_reopening_not_the_window(tmp_path, monkeypatch):
    desk, store = _desk(tmp_path)
    monkeypatch.setattr(timeutil, "now", lambda: datetime(2026, 12, 19, 13, 0, tzinfo=TZ))  # Saturday after closing
    r = asyncio.run(desk.handoff("c", "records request", "Liam: records", ctx={"caller_said": []}))
    assert "when the clinic reopens, Monday the 21st of December at 9 am" in r["message"]
    assert "24 to 48" not in r["message"]


def test_garble_never_ends_the_call():
    """Row #73: a garbled reply to "anything else?" isn't a goodbye; code refuses end_call until a clear turn (or a
    third unclear one in a row)."""
    from clinic_agent.agent import ReceptionistAgent

    agent = ReceptionistAgent(clinic=None, context="")
    asyncio.run(agent.check_turn("no that's uh mm", confidence=0.3, unsure_words=[]))
    assert "Not ended" in asyncio.run(agent.end_call(None)) and not agent.ended
    asyncio.run(agent.check_turn("no, that's all, bye", confidence=0.95, unsure_words=[]))
    asyncio.run(agent.end_call(None))
    assert agent.ended


def test_callers_from_other_offices_are_never_looked_up(tmp_path):
    from clinic_agent.service import THIRD_PARTY

    for said in [
        "Hi, I'm calling from Riverside Neurology about a mutual patient",
        "This is Joel with Radiology Associates, returning a call",
        "I need to confirm if a patient has been seen",
        "Can you verify this patient is yours?",
    ]:
        assert THIRD_PARTY.search(said.lower()), said
    for said in [
        "I need to book an appointment",
        "Can you send my refill to the pharmacy on Elm",
        "I'm a patient of Dr. Mehta",
        "I got a call from your office about my results",
        "I'm calling with a question about my lab results",
        "I'm calling from my car, sorry",
        "Calling about my insurance, is Aetna in network?",
    ]:
        assert not THIRD_PARTY.search(said.lower()), said
    desk, store = _desk(tmp_path)
    r = asyncio.run(
        desk.find_patient(
            "c",
            "Maria Garcia",
            "1980-02-02",
            ctx={
                "caller_said": [
                    "Hi, this is Liz from Bayside Surgery, calling about a mutual patient, Maria Garcia, born "
                    "February 2nd 1980"
                ]
            },
        )
    )
    assert r["status"] == "third_party"


def test_a_caller_asking_for_a_moment_is_left_alone():
    from clinic_agent.agent import HOLD

    assert HOLD.search("one second, let me find my insurance card")
    assert HOLD.search("hold on")
    assert not HOLD.search("i'd like the second one")


def test_pushing_on_timing_after_a_handoff_gets_a_note():
    from clinic_agent.agent import ReceptionistAgent

    agent = ReceptionistAgent(clinic=None, context="")
    early = asyncio.run(agent.check_turn("That's too late, I need someone today.")).notes  # nothing handed over yet
    assert len(early) == 1 and "quick answer" in early[0]
    agent._handed = True
    notes = asyncio.run(agent.check_turn("That's too late, I need someone today. Why can't you transfer me?")).notes
    assert notes and "soon" in notes[0]
    assert not asyncio.run(agent.check_turn("No, that's everything, thanks.")).notes


def test_readback_must_match_day_and_time():
    from clinic_agent.service import is_readback

    tz = config.CLINIC_TZ
    a, c = datetime(2026, 12, 15, 10, 30, tzinfo=tz), datetime(2026, 12, 1, 9, 0, tzinfo=tz)
    assert is_readback("Tuesday the 15th at 10:30 with Dr. Lee, shall I book it?", a)
    assert is_readback("Tuesday at ten thirty, shall I go ahead?", a)
    assert not is_readback("Tuesday at ten, shall I go ahead?", a)
    assert not is_readback("Tuesday the 16th at 10:30, shall I go ahead?", a)
    assert is_readback("the first at 9 am, okay?", c)
    assert not is_readback("the twenty first at 9 am, okay?", c)


def test_a_different_first_name_never_verifies():
    from clinic_agent.service import name_score

    assert name_score("Lily Murphy", "Liam", "Murphy") < 0.72
    assert name_score("Jane Smith", "John", "Smith") < 0.72
    assert name_score("Liz Brown", "Elizabeth", "Brown") >= 0.72
    assert name_score("Maria Garsia", "Maria", "Garcia") >= 0.72


def test_readback_rejects_any_conflicting_date_part():
    from clinic_agent.service import is_readback

    a = datetime(2026, 12, 15, 10, 30, tzinfo=config.CLINIC_TZ)
    assert is_readback("Tuesday, December 15 at 10:30 am, shall I go ahead?", a)
    assert is_readback("Tuesday at ten thirty, may I book it?", a)
    assert not is_readback("Wednesday the 15th at 10:30, okay?", a)
    assert not is_readback("Tuesday December 22 at 10:30, okay?", a)
    assert not is_readback("Tuesday at 10:30 pm, okay?", a)


def test_a_lookalike_carrier_the_caller_said_is_never_in_network():
    def check(carrier, said):
        r = asyncio.run(
            ClinicService(ehr=None, store=MemStore()).check_insurance(
                "c", carrier, {"caller_said": [said], "agent_said": ["What's the name of your insurance?"]}
            )
        )
        return r["status"], r.get("carrier")

    assert check("United", "It's United American") == ("not_accepted", "United American")
    assert check("Medicare", "I have Medica") == ("not_accepted", "Medica")
    assert check("Blue Cross Blue Shield", "Anthem") == ("accepted", "Blue Cross Blue Shield")


def test_identity_tools_ask_for_what_is_missing_one_thing_at_a_time(desk):
    desk, store = desk
    said = {"caller_said": ["Hi, I need to move my appointment."]}
    r = asyncio.run(desk.find_patient("c", None, None, ctx=said))
    assert r["status"] == "ask" and "first and last name" in r["message"]
    r = asyncio.run(desk.find_patient("c", "Priya Shah", None, ctx=said))
    assert r["status"] == "ask" and "date of birth" in r["message"]
    assert not store.state("c", "dob_tried")  # asking uses up nothing
    r = asyncio.run(desk.new_patient("c", "Ann Lee", "1990-01-02", "", ctx=said))
    assert r["status"] == "ask" and "number" in r["message"]


def test_a_number_without_an_area_code_gets_asked_for_once(desk):
    desk, _ = desk
    said = {"caller_said": ["Please have them call me at 555 0192."], "agent_said": []}
    r = asyncio.run(desk.handoff("c", "billing question", "Liam: bill looks wrong", ctx=said))
    assert r["status"] == "missing_details" and "area code" in r["message"]


def test_a_caller_from_another_office_is_asked_for_a_callback_number_first(desk):
    desk, _ = desk
    said = {"caller_said": ["Hi, this is Liz calling from Bayside Surgery about a mutual patient."], "agent_said": []}
    r = asyncio.run(desk.handoff("c", "records request", "Liz from Bayside Surgery wants visit dates", ctx=said))
    assert r["status"] == "missing_details" and "call them back" in r["message"]


def test_a_number_without_an_area_code_is_asked_for_even_if_it_is_in_the_summary(desk):
    desk, _ = desk
    said = {"caller_said": ["You can reach me at 555-0199."], "agent_said": []}
    r = asyncio.run(desk.handoff("c", "medical question", "Grace asks about ibuprofen. Call 555-0199.", ctx=said))
    assert r["status"] == "missing_details" and "area code" in r["message"]


def test_a_pharmacy_withdrawn_as_on_file_is_not_recorded():
    from clinic_agent.service import PHARMACY_ON_FILE

    assert PHARMACY_ON_FILE.search("never mind the pharmacy, they have it on file.")
    assert not PHARMACY_ON_FILE.search("the walgreens on beacon street")
