"""Dates and times. Code does all date math; the LLM only copies dates from the calendar block."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

from . import config


def now() -> datetime:
    if config.CLINIC_NOW:  # pinned clock for reproducible evals
        return datetime.fromisoformat(config.CLINIC_NOW).replace(tzinfo=config.CLINIC_TZ)
    return datetime.now(config.CLINIC_TZ)


def parse(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(config.CLINIC_TZ)


def _ordinal(n: int) -> str:
    if 11 <= n % 100 <= 13:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def spoken_time(dt: datetime) -> str:
    """9:00 -> '9 am', 11:30 -> '11:30 am'."""
    h = dt.hour % 12 or 12
    ampm = "am" if dt.hour < 12 else "pm"
    return f"{h} {ampm}" if dt.minute == 0 else f"{h}:{dt.minute:02d} {ampm}"


def spoken(dt: datetime, ref: datetime | None = None) -> str:
    """'Monday the 7th of December at 11:30 am' (adds 'today'/'tomorrow' when it applies)."""
    dt = dt.astimezone(config.CLINIC_TZ)
    ref = (ref or now()).astimezone(config.CLINIC_TZ)
    day = f"{dt:%A} the {_ordinal(dt.day)} of {dt:%B}"
    delta = (dt.date() - ref.date()).days
    prefix = "today, " if delta == 0 else "tomorrow, " if delta == 1 else ""
    return f"{prefix}{day} at {spoken_time(dt)}"


def is_open_day(d: date) -> bool:
    return d.weekday() in config.OPEN_DAYS


def is_open(at: datetime | None = None) -> bool:
    at = (at or now()).astimezone(config.CLINIC_TZ)
    return any(h1 <= at.hour < h2 for h1, h2 in config.HOURS.get(at.weekday(), []))


def in_working_day(at: datetime | None = None) -> bool:
    """Between today's first opening and last closing, lunch included (staff are in: the callback window applies)."""
    at = (at or now()).astimezone(config.CLINIC_TZ)
    hours = config.HOURS.get(at.weekday(), [])
    return bool(hours) and hours[0][0] <= at.hour < hours[-1][1]


def next_opening(at: datetime | None = None) -> datetime:
    """The next time the clinic opens (after `at`)."""
    at = (at or now()).astimezone(config.CLINIC_TZ)
    for i in range(8):
        d = at.date() + timedelta(days=i)
        for h1, _ in config.HOURS.get(d.weekday(), []):
            t = datetime.combine(d, time(h1), config.CLINIC_TZ)
            if t > at:
                return t
    raise ValueError("no opening hours configured")


def open_state(at: datetime | None = None) -> str:
    """'open' or 'closed, opens again Monday the 14th of December at 9 am' (goes into the prompt at call start)."""
    at = at or now()
    return "open" if is_open(at) else f"closed, opens again {spoken(next_opening(at), at)}"


def calendar_block(ref: datetime | None = None) -> str:
    """The small calendar put into the prompt at the start of each call. Weeks are labelled by code,
    so 'next week' means the same thing on every call."""
    ref = (ref or now()).astimezone(config.CLINIC_TZ)
    today = ref.date()
    monday = today - timedelta(days=today.weekday())
    lines = [
        f"Today is {ref:%A %-d %B %Y}, {spoken_time(ref)} clinic time ({config.CLINIC_TZ.key}).",
        "Calendar (copy dates from here; never work dates out yourself):",
    ]
    labels = ["This week", "Next week", "Week after next"]
    for w, label in enumerate(labels):
        days = []
        for i in range(7):
            d = monday + timedelta(days=7 * w + i)
            if d < today:
                continue
            hours = config.HOURS.get(d.weekday(), [])
            tag = " (closed)" if not hours else " (morning only)" if max(h2 for _, h2 in hours) <= 12 else ""
            days.append(f"{d:%a %-d %b} = {d.isoformat()}{tag}")
        if days:
            lines.append(f"{label}: " + ", ".join(days))
    return "\n".join(lines)


def window(from_date: str, to_date: str | None, part_of_day: str) -> tuple[datetime, datetime]:
    """Turn the LLM's copied dates + 'morning'/'afternoon'/'any' into an exact time window in clinic time."""
    d1 = date.fromisoformat(from_date)
    d2 = date.fromisoformat(to_date) if to_date else d1
    if d2 < d1:
        d1, d2 = d2, d1
    h1, h2 = config.PART_OF_DAY.get(part_of_day, config.PART_OF_DAY["any"])
    start = datetime.combine(d1, time(h1 % 24), config.CLINIC_TZ)
    end = datetime.combine(d2, time(0), config.CLINIC_TZ) + timedelta(hours=h2)
    return start, end


def earliest_bookable(ref: datetime | None = None) -> datetime:
    return (ref or now()) + timedelta(minutes=config.MIN_NOTICE_MINUTES)
