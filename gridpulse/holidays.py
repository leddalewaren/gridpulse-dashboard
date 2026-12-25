"""Days on which people use power differently.

Two things make a holiday special for the demand forecast. On six holidays most offices and factories are
closed, so they count as Sundays. The smaller federal holidays, such as Columbus Day, look like any workday.
And on ten days people do something else at every hour: they cook, travel or go to bed late. What that does to
demand was learned from eight years of data with `scripts/holidays.py` and is stored in holidays.json.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.offsets import Easter

STORED = Path(__file__).with_name("holidays.json")
HOUR, DAY = pd.Timedelta(hours=1), pd.Timedelta(days=1)
MONDAY, THURSDAY, SATURDAY, SUNDAY = 0, 3, 5, 6


def _next(weekday: int, day: pd.Timestamp) -> pd.Timestamp:
    """The first such weekday on or after `day`."""
    return day + (weekday - day.day_of_week) % 7 * DAY


def special_days(year: int) -> dict[str, pd.Timestamp]:
    """The ten days with a daily curve of their own."""
    thanksgiving = _next(THURSDAY, pd.Timestamp(year, 11, 22))
    easter = pd.Timestamp(year, 1, 1) + Easter()
    return {
        "New Year's Day": pd.Timestamp(year, 1, 1),
        "Good Friday": easter - 2 * DAY,
        "Easter": easter,
        "July 4": pd.Timestamp(year, 7, 4),
        "Thanksgiving": thanksgiving,
        "Day after Thanksgiving": thanksgiving + DAY,
        "Christmas Eve": pd.Timestamp(year, 12, 24),
        "Christmas": pd.Timestamp(year, 12, 25),
        "Day after Christmas": pd.Timestamp(year, 12, 26),
        "New Year's Eve": pd.Timestamp(year, 12, 31),
    }


def days_off(year: int) -> set[pd.Timestamp]:
    """Holidays on which most workplaces are closed, and the workday that replaces one on a weekend."""
    days = {_next(MONDAY, pd.Timestamp(year, 5, 25)), _next(MONDAY, pd.Timestamp(year, 9, 1))}  # Memorial, Labor Day
    days.add(_next(THURSDAY, pd.Timestamp(year, 11, 22)))
    for month, number in ((1, 1), (7, 4), (12, 25)):
        day = pd.Timestamp(year, month, number)
        days |= {day, day - DAY if day.day_of_week == SATURDAY else day + DAY if day.day_of_week == SUNDAY else day}
    return days


@lru_cache
def stored_curves() -> dict[str, list[float]]:
    """For each special day, by how much demand differs from an ordinary day at each hour: -0.08 is 8% less."""
    return json.loads(STORED.read_text())


def is_day_off(days: pd.DatetimeIndex) -> np.ndarray:
    """Which of these local dates are holidays."""
    years = range(days.min().year, days.max().year + 2)  # January 1 can be made up for on December 31
    return np.asarray(days.isin(list(set().union(*(days_off(year) for year in years)))))


def fading(value, local: pd.DatetimeIndex) -> np.ndarray:
    """The average of `value` over the two hours before and after, so that nothing jumps at midnight."""
    return np.mean([value(local + shift * HOUR) for shift in range(-2, 3)], axis=0)


def effect(local: pd.DatetimeIndex, curves: dict[str, list[float]]) -> np.ndarray:
    """What special days add to the logarithm of demand at each local hour. Zero on ordinary days."""

    def value(hours: pd.DatetimeIndex) -> np.ndarray:
        out, days = np.zeros(len(hours)), hours.normalize()
        for year in range(days.min().year, days.max().year + 1):
            for name, day in special_days(year).items():
                if name in curves:
                    there = np.asarray(days == day)
                    out[there] = np.asarray(curves[name])[np.asarray(hours.hour)[there]]
        return out

    return fading(value, local)
