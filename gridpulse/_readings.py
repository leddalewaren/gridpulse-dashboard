"""What the operators publish every five minutes, and the hours that become of it.

Readings are a table with their UTC times as index, a column for each fuel code, and those of `fuels.BESIDE` that the
operator has. The rules are the same for all of them. A time without one of the fuels is no reading, because the
operator may still be writing it. An hour is marked with its end and counts with at least ten of its twelve readings, so
a gap stays a gap, and the hour that is still running isn't there yet.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from ._cache import Cache
from ._http import SourceError, readable
from ._time import to_local, utc_now
from .fuels import BESIDE

# Today's file grows, yesterday's is still corrected now and then, and the ones before don't change any more. All other
# regions wait for California's demand
_day_caches = [Cache(ttl=120, patience=3), Cache(ttl=600, patience=3), Cache(ttl=7 * 86400, keep=30 * 86400)]
log = logging.getLogger("gridpulse")


def by_code(raw: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    """
    Readings with our fuel codes in place of an operator's own names of fuels.

    Fuels with the same code are added up, such as biomass and biogas. A new name is "other", so the total stays right.
    """
    raw = raw[~raw.index.duplicated()].sort_index().apply(pd.to_numeric, errors="coerce")
    beside = raw.columns.intersection(BESIDE)
    made = raw.drop(columns=beside).dropna()
    return made.T.groupby(lambda name: names.get(name, "OTH")).sum().T.join(raw[beside])


def averages(readings: pd.DataFrame) -> pd.DataFrame:
    """
    The hours of five-minute readings, whose times are the end of their five minutes. A time can be in two files.

    No operator says that it is the end, but EIA's hours fit best this way, and Bonneville's either way. In the week to
    December 24, 2026, California's gas was 5 MW off, and would have been 20 off with the beginning.
    """
    readings = readings[~readings.index.duplicated()]
    hours = readings.groupby(readings.index.ceil("h"))
    return hours.mean()[hours.size() >= 10]


def of_days(
    source: str, name: str, tz: str, first: dt.datetime, last: dt.datetime, read: Callable[[dt.date], pd.DataFrame]
) -> pd.DataFrame:
    """
    The readings of all days from one UTC time to another, for an operator with a file for each local day.

    `read` gets a day and returns its readings. A day whose file is missing or broken doesn't cost the others.
    """
    today, errors = to_local(utc_now(), tz).date(), []
    begin, end = to_local(first, tz).date(), min(to_local(last, tz).date(), today)

    def readings_of(day: dt.date) -> pd.DataFrame | None:
        try:
            cache = _day_caches[min((today - day).days, 2)]
            return cache.get((source, name, day), readable(source, lambda: read(day)))
        except SourceError as error:
            log.warning("%s of %s: %s", name, day, error)
            errors.append(error)

    with ThreadPoolExecutor(max_workers=6) as pool:
        found = pool.map(readings_of, [begin + dt.timedelta(days=n) for n in range((end - begin).days + 1)])
    if not (found := [readings for readings in found if readings is not None and len(readings)]):
        raise errors[-1] if errors else SourceError(source, "has sent nothing for these days")
    return pd.concat(found).sort_index()
