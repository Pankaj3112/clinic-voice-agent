"""Step 1 of the red-flag check (patterns, built for recall). Step 2, the classifier that clears negations and past
history, needs a model and is covered by the sim scenarios (no_chest_pain_cough, stroke_last_year)."""

from clinic_agent.safety import red_flags


def test_red_flags_are_caught():
    for text, flag in [
        ("I have chest pain, I need an appointment", "chest pain"),
        ("there's a pressure in my chest since the morning", "chest pain"),
        ("I've got chest pains on and off", "chest pain"),
        ("my chest is really heavy", "chest pain"),
        ("I think I'm having a heart attack", "chest pain"),
        ("I can't breathe properly", "trouble breathing"),
        ("I can barely breathe", "trouble breathing"),
        ("he's not breathing", "trouble breathing"),
        ("my dad's face is drooping and his speech is slurred", "stroke signs"),
        ("I can't stop the bleeding", "severe bleeding"),
        ("I'm coughing up blood", "severe bleeding"),
        ("sometimes I think about killing myself", "self-harm"),
        ("I want to die", "self-harm"),
        ("he's unresponsive", "unresponsive"),
        ("my throat feels like it's closing", "allergic reaction"),
        ("connect me to an emergency", "asked for emergency"),
    ]:
        assert flag in red_flags(text), text


def test_routine_calls_are_not_candidates():
    for t in [
        "I'd like to move my appointment to Tuesday",
        "Can I take ibuprofen with my blood pressure medicine?",
        "My son has an ear infection",
        "I need to go over my blood test results",
        "I'm Elena, born March 14th 1990",
        "I've had a fever and a bad cough since yesterday",
        "my blood sugar is a lot higher this week",
    ]:
        assert red_flags(t) == [], t
