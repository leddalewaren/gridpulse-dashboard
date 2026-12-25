"""Time helpers. Rule: every `datetime` column in GridPulse is UTC, stored without a zone marker.

Each grid operator publishes in its own local time. Clients convert on the way in with `to_utc`, and
only the page and the agent turn it back into a local clock.
"""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import pandas as pd


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


def to_utc(local, tz: str) -> pd.Series:
    """Local clock times (text or timestamps) as UTC. Unreadable values become missing.

    In the hour that happens twice when daylight saving ends, times are read in order if they are sorted,
    and otherwise as standard time. The hour that is skipped in spring moves forward.
    """
    times = pd.Series(pd.to_datetime(local, errors="coerce"))
    try:
        aware = times.dt.tz_localize(tz, ambiguous="infer", nonexistent="shift_forward")
    except Exception:  # pandas raises a different error type in each major version
        first, second = (
            times.dt.tz_localize(tz, ambiguous=[summer] * len(times), nonexistent="shift_forward")
            for summer in (True, False)
        )
        ahead = pd.Timestamp(utc_now(), tz="UTC") + pd.Timedelta(minutes=15)
        aware = second.where(second <= ahead, first)  # the second 1:30 can't have been published before it came
    return aware.dt.tz_convert("UTC").dt.tz_localize(None)


def to_local(when, tz: str) -> dt.datetime:
    """One UTC time on the region's own clock."""
    return pd.Timestamp(when).to_pydatetime().replace(tzinfo=dt.timezone.utc).astimezone(ZoneInfo(tz))


def clock(when, tz: str) -> str:
    """A UTC time the way a person there would say it: "5:45 PM PST on Dec 24"."""
    local = to_local(when, tz)
    return f"{local.hour % 12 or 12}:{local:%M %p %Z} on {local:%b} {local.day}"


def age_hours(when) -> float:
    """Hours since a UTC time. Negative for the future."""
    return (utc_now() - pd.Timestamp(when).to_pydatetime()).total_seconds() / 3600


def age_text(when) -> str:
    """How old a reading is, in words: "7 minutes old", "1.6 hours old", "2.1 days old"."""
    hours = age_hours(when)
    if hours < -0.25:
        return "a forecast for a time still to come"
    hours = max(0, hours)  # some markets stamp a price with the end of the five minutes that are running now
    if hours < 1.5:
        minutes = round(hours * 60)
        return f"{minutes} minute{'' if minutes == 1 else 's'} old"
    if hours < 48:
        return f"{hours:.1f} hours old"
    return f"{hours / 24:.1f} days old"


def iso_z(when) -> str:
    """A UTC time as text that browsers read correctly."""
    return pd.Timestamp(when).strftime("%Y-%m-%dT%H:%M:%SZ")
