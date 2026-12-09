"""Rules added for the real-call scenarios (v5) that don't need a model or a FHIR server."""

import asyncio
from datetime import datetime

from clinic_agent import config, grounding, timeutil
from clinic_agent.service import Receptionist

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
    class NoStore:
        def set_state(self, *a):
            pass

    desk = Receptionist(ehr=None, store=NoStore())
    check = lambda carrier: asyncio.run(desk.check_insurance("c", carrier))  # noqa: E731
    assert check("BCBS")["carrier"] == "Blue Cross Blue Shield"
    assert check("United Healthcare")["status"] == "accepted"
    assert check("Medicare and TriCare")["status"] == "accepted"
    assert check("Christus Health")["status"] == "not_accepted"
