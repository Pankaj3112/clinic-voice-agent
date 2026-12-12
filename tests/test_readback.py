from datetime import datetime

from clinic_agent import config
from clinic_agent.service import is_readback

TZ = config.CLINIC_TZ
MON9 = datetime(2026, 12, 7, 9, 0, tzinfo=TZ)
MON1130 = datetime(2026, 12, 7, 11, 30, tzinfo=TZ)
FRI930 = datetime(2026, 12, 4, 9, 30, tzinfo=TZ)


def test_offer_list_is_not_a_readback():
    assert not is_readback("For Monday I have 9 am, 10 am, or 11:30 am. Which would you prefer?", MON9)


def test_plain_readback():
    assert is_readback("So that's Monday the 7th at 9 am with Dr. Mehta. Shall I go ahead?", MON9)


def test_statement_without_question_fails():
    assert not is_readback("I've moved your appointment to Monday at 9 am.", MON9)


def test_words():
    assert is_readback("Just to confirm, Monday the seventh at eleven thirty?", MON1130)


def test_reschedule_mentions_old_time():
    line = "So Monday the 7th at 9 am, and I'll cancel Friday at 9:30. Shall I go ahead?"
    assert is_readback(line, MON9, FRI930)
    assert not is_readback(line, MON9)


def test_cancel_readback_may_mention_the_callers_other_appointment():
    # Finding 7: "cancel the lab review at 3:30 and keep your follow-up at 10" is a read-back, not an offer.
    lab, follow_up = datetime(2026, 12, 17, 15, 30, tzinfo=TZ), datetime(2026, 12, 15, 10, 0, tzinfo=TZ)
    line = (
        "I will cancel your lab review on Thursday the 17th at 3:30 pm, and keep your follow-up on Tuesday the "
        "15th at 10 am. Shall I go ahead?"
    )
    assert is_readback(line, lab, follow_up)
    assert not is_readback(line, lab)
