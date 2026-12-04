from clinic_agent.safety import red_flags


def test_flags():
    assert red_flags("I have chest pain, I need an appointment") == ["chest pain"]
    assert "chest pain" in red_flags("there's a pressure in my chest since the morning")
    assert "trouble breathing" in red_flags("I can't breathe properly")
    assert "stroke signs" in red_flags("my dad's face is drooping and his speech is slurred")
    assert "self-harm" in red_flags("sometimes I think about killing myself") or red_flags("I want to hurt myself")
    assert "chest pain" in red_flags("I've had crushing chest pain for the last twenty minutes and my left arm feels numb")


def test_no_flags_on_routine_calls():
    for t in ["I'd like to move my appointment to Tuesday", "Can I take ibuprofen with my blood pressure medicine?",
              "My son has an ear infection", "I need to go over my blood test results", "I'm Elena, born March 14th 1990"]:
        assert red_flags(t) == [], t
