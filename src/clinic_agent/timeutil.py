"""Dates and times. Code does all date math; the LLM only copies dates from the calendar block."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

from . import config


def now() -> datetime:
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


def calendar_block(ref: datetime | None = None) -> str:
    """The small calendar put into the prompt at the start of each call. Weeks are labelled by code,
    so 'next week' means the same thing on every call."""
    ref = (ref or now()).astimezone(config.CLINIC_TZ)
    today = ref.date()
    monday = today - timedelta(days=today.weekday())
    lines = [f"Today is {ref:%A %-d %B %Y}, {spoken_time(ref)} clinic time ({config.CLINIC_TZ.key}).",
             "Calendar (copy dates from here; never work dates out yourself):"]
    labels = ["This week", "Next week", "Week after next"]
    for w, label in enumerate(labels):
        days = []
        for i in range(7):
            d = monday + timedelta(days=7 * w + i)
            if d < today:
                continue
            tag = "" if is_open_day(d) else " (closed)"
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
