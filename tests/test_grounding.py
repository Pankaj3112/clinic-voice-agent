from datetime import date

from clinic_agent.grounding import said_date, said_phone

D = date(1990, 3, 14)


def test_dates_said_in_many_ways():
    for t in [
        "I'm Elena, born March 14th 1990",
        "march fourteenth nineteen ninety",
        "3/14/1990",
        "03-14-1990",
        "the fourteenth of March, nineteen ninety",
        "March 14, 1990.",
    ]:
        assert said_date(t, D), t
    assert said_date("born twelve april nineteen eighty five", date(1985, 4, 12))
    assert said_date("December 1st, 1950", date(1950, 12, 1))
    assert said_date("twenty first of July nineteen ninety", date(1990, 7, 21))
    # Eval v3, Fri 4 Dec: this was wrongly refused 4 times
    assert said_date("Sure, my date of birth is September thirtieth, nineteen ninety-five.", date(1995, 9, 30))
    assert said_date("july twenty first nineteen ninety", date(1990, 7, 21))
    assert said_date("born on the twentieth of march nineteen ninety three", date(1993, 3, 20))
    assert said_date("october tenth nineteen sixty nine", date(1969, 10, 10))
    assert said_date("3/14/90", D)
    assert said_date("march fourteenth, ninety", D)
    assert said_date("march fourteenth twenty oh one", date(2001, 3, 14))


def test_invented_or_partial_dates_rejected():
    assert not said_date("this is Maria Garcia", date(1985, 5, 15))
    assert not said_date("born in March 1990", D)  # no day
    assert not said_date("March 14th", D)  # no year
    assert not said_date("March 14th 1992", D)
    assert not said_date("March 15th 1990", D)


def test_phones():
    assert said_phone(["my number is 857 555 0193"], "+1 857 555 0193")
    assert said_phone(["eight five seven, five five five, oh one nine three"], "8575550193")
    assert said_phone(["eight fifty seven, five fifty five, zero one nine three"], "857-555-0193")
    assert not said_phone(["this is Maria Garcia"], "555-0123")
    assert not said_phone(["857 555 0102"], "857 555 0193")


def test_phone_corrections():
    from clinic_agent.grounding import numbers_given

    assert numbers_given(["the fax is 617 555 0199", "No, call me back on 857 555 0193"]) == [
        "6175550199",
        "8575550193",
    ]
    assert numbers_given(["it's 617 555 0198", "oh sorry, it's 617 555 0199"]) == ["6175550199"]
    assert numbers_given(["it's 617 555 0198", "my mistake, 617 555 0199"]) == ["6175550199"]


def test_local_numbers_without_area_code():
    from clinic_agent.grounding import local_numbers

    assert local_numbers(["call me at 555 0192"]) == ["5550192"]
    assert local_numbers(["617 555 0192"]) == []
    assert local_numbers(["born March 14 1990", "12 10 2026"]) == []
