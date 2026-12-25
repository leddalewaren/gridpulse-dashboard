"""Day-ahead prices: what each market settled for every hour of today, and once it is out, of tomorrow.

Every operator's client reads its own file. What they share is here: a market's day, the numbers of its hours, the
memory, and the check that no hour is missing. A price in the wrong hour would look just as good as a right one.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Iterable

import pandas as pd

from . import prices
from ._cache import Cache
from ._http import SourceError, readable
from ._time import to_local, to_utc, utc_now
from .regions import REGIONS

# When the prices of the next day are usually there, from the times of the operators' files in 2026. California's
# file has no time, so that one is from the operator's schedule. PJM is missing: its data service wants an account.
COME_OUT = {
    "caiso": "at about 1 PM Pacific time",
    "ercot": "between 12:30 and 1:00 PM Central time",
    "miso": "at about 1 PM Central time",
    "nyiso": "at about 9:30 AM Eastern time",
    "isone": "at about 1 PM Eastern time",
    "spp": "between 1:00 and 2:00 PM Central time",
}
HOUR = pd.Timedelta(hours=1)
PATIENCE = 20  # seconds. The file of the Great Plains has 4 MB, and the agent can wait longer than the page

# A published day doesn't change, so it is kept. One that isn't out yet is asked for again after two minutes
_cache = Cache(ttl=12 * 3600, keep=48 * 3600, retry=120)


def _clock(iso: str) -> str:
    return "Etc/GMT+5" if iso == "miso" else REGIONS[iso].tz  # MISO stays on Eastern Standard Time all year


def days(iso: str) -> tuple[dt.date, dt.date]:
    """Today and tomorrow on the market's own clock."""
    today = to_local(utc_now(), _clock(iso)).date()
    return today, today + dt.timedelta(days=1)


def hours(iso: str, day: dt.date) -> pd.DatetimeIndex:
    """The ends of a day's hours in UTC. There are 24 of them, and 23 or 25 when the clocks change."""
    midnight, next_midnight = to_utc([day, day + dt.timedelta(days=1)], _clock(iso))
    return pd.date_range(midnight, next_midnight, freq="h")[1:]


def ends(iso: str, day: dt.date, numbers: Iterable[int], second: Iterable[bool]) -> list[pd.Timestamp]:
    """
    The same for hours that a file only numbers, from 1 for the one that ends at 1 AM to 24. In autumn two hours end at
    2 AM, and `second` is true for the later one. A number that the day doesn't have is an error.
    """
    known = {}
    for end in hours(iso, day):
        number = to_local(end - HOUR, _clock(iso)).hour + 1
        known[number, (number, False) in known] = end  # True if the number was there before
    return [known[int(number), bool(later)] for number, later in zip(numbers, second, strict=True)]


def one_day(iso: str, day: dt.date, fetch: Callable[[dt.date], pd.DataFrame | None]) -> pd.DataFrame:
    """One day in the shape of `prices.py`, hour by hour. Empty if it isn't out yet."""

    def read() -> pd.DataFrame:
        try:
            rows = fetch(day)
        except SourceError as error:
            if error.status != 404:
                raise
            rows = None  # most operators make the file only when they have the prices
        df, expected = prices.table(rows, iso, "day-ahead, hourly"), list(hours(iso, day))
        if any(sorted(zone) != expected for _, zone in df.groupby("zone")["datetime"]):
            raise SourceError(REGIONS[iso].label, f"sent day-ahead prices that don't fit the hours of {day}")
        return df.sort_values("datetime", kind="stable", ignore_index=True)

    return _cache.get((iso, day), readable(REGIONS[iso].label, read))
