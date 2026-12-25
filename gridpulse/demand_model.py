"""GridPulse's own forecast of hourly electricity demand, up to 48 hours ahead.

It is a regression, refitted every time from the newest data:

1. Take the last 56 days of demand, and the weather over the same days: the average of two to five large cities
   in the region. The Lower 48 total uses these averages of all eight regions, and of the Southeast and Florida.
2. Explain demand by three things: the hour of the day, the kind of day (workday, Saturday, or Sunday and
   holiday), and the weather. Weather means how cold or hot it is now, was in the last 12 hours and in the
   last two days, because buildings cool down and heat up slowly. It also means sunlight, because solar
   panels on roofs lower what the grid has to deliver. Recent days count more than old ones. Ten days a
   year, such as Thanksgiving, also follow a curve learned from past years (see holidays.py).
3. Put the weather forecast into that formula to get the coming hours.
4. Correct it by how far the formula has just been off. The miss of the last hour counts fully at first and
   fades out over the next hours. What stays is part of yesterday's miss, above all at the same hour.

How good it is has been measured with `scripts/backtest.py`, and the result is in backtest.json.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import holidays

DAYS = 56  # how much history the regression sees
HALF_LIFE = 28  # days after which an hour counts half as much
MOST_HOURS = 48

# Below the first temperature people heat, above the second they cool. The outer pair lets the effect of
# real cold and real heat be stronger. In °F.
COMFORT = ((60, 65), (45, 78))
AVERAGES = (1, 12, 48)  # temperature now, and its average over the last 12 and 48 hours
SHRINK = 0.1  # keeps the regression from reading too much into a few odd hours

STORED = Path(__file__).with_name("backtest.json")


def _local(times: pd.DatetimeIndex, tz: str) -> pd.DatetimeIndex:
    """The hour on the local clock that each row stands for. `times` are UTC and mark the end of the hour."""
    return (times - pd.Timedelta(hours=1)).tz_localize("UTC").tz_convert(tz).tz_localize(None).floor("h")


def _day_off(local: pd.DatetimeIndex) -> np.ndarray:
    days = local.normalize()
    return np.asarray(days.day_of_week == 6) | holidays.is_day_off(days)


def _features(times: pd.DatetimeIndex, temps: pd.DataFrame, sun: pd.DataFrame, tz: str) -> np.ndarray:
    """One row per hour."""
    local = _local(times, tz)
    hour_of_day = np.asarray(local.hour)
    sunday = holidays.fading(_day_off, local)
    saturday = holidays.fading(lambda t: np.asarray(t.day_of_week == 5) & ~_day_off(t), local)
    hour = np.eye(24)[hour_of_day]
    # Weekends get their own daily curve on top of the common one, held closer to it by the smaller scale
    columns = [hour, 0.6 * hour * saturday[:, None], 0.6 * hour * sunday[:, None], sun.reindex(times).to_numpy() / 500]

    def cold_and_hot(values: np.ndarray, low: float, high: float) -> list[np.ndarray]:
        return [np.clip(low - values, 0, None) / 20, np.clip(values - high, 0, None) / 20]

    every_hour = pd.date_range(temps.index.min(), temps.index.max(), freq="h")
    temps = temps.reindex(every_hour).interpolate(limit=6)
    for hours in AVERAGES:
        average = temps.rolling(hours, min_periods=1).mean().reindex(times).to_numpy()
        for low, high in COMFORT:
            columns += cold_and_hot(average, low, high)
    # Heat at 5 PM moves demand more than the same heat at 5 AM, so each quarter of the day has its own slope
    typical = temps.rolling(3, min_periods=1).mean().reindex(times).mean(axis=1).to_numpy()
    for quarter in range(4):
        now = hour_of_day // 6 == quarter
        columns += [(part * now)[:, None] for part in cold_and_hot(typical, *COMFORT[0])]
    return np.hstack(columns)


def forecast(
    demand: pd.Series,
    temps: pd.DataFrame,
    sun: pd.DataFrame,
    tz: str,
    until: pd.Timestamp,
    curves: dict[str, list[float]] | None = None,
) -> pd.Series:
    """
    Expected demand in MW for every hour after the last one in `demand`, up to `until`.

    demand : MW by hour, UTC, each time marking the end of its hour. Gaps are fine.
    temps  : °F by hour, UTC, reaching from the first day of demand to `until`. One column, or one per region
             for a total.
    sun    : sunlight in W/m², in the same shape.
    tz     : the clock people live by, because demand follows it.
    curves : what special days do to demand. Only scripts/holidays.py gives its own, to learn them.
    """
    curves = holidays.stored_curves() if curves is None else curves
    demand = demand.dropna().sort_index()
    demand = demand[demand > 0]
    if len(demand) < 24 * 14:
        raise ValueError("The forecast needs at least 14 days of demand")
    last = demand.index[-1]
    demand = demand[demand.index > last - pd.Timedelta(days=DAYS)]
    ahead = pd.date_range(last + pd.Timedelta(hours=1), until, freq="h")
    if len(demand) < 24 * 14 or ahead.empty:
        raise ValueError("The forecast needs at least 14 days of demand, and an hour to come")
    past, future = _features(demand.index, temps, sun, tz), _features(ahead, temps, sun, tz)
    if np.isnan(past).any() or np.isnan(future).any():
        raise ValueError("The forecast needs the weather for every hour")

    # Weighted ridge regression on the logarithm of demand, so effects are percentages. What special days are
    # known to do is taken out first and put back at the end, or a Thanksgiving would bend every Sunday after it
    target = np.log(demand.to_numpy(float)) - holidays.effect(_local(demand.index, tz), curves)
    middle = target.mean()
    age_days = np.asarray((last - demand.index) / pd.Timedelta(days=1))
    weight = np.sqrt(0.5 ** (age_days / HALF_LIFE))[:, None]
    size = past.shape[1]
    left = np.vstack([past * weight, np.sqrt(SHRINK) * np.eye(size)])
    right = np.concatenate([(target - middle) * weight[:, 0], np.zeros(size)])
    effect = np.linalg.lstsq(left, right, rcond=None)[0]

    # Step 4: what the formula has just missed
    missed = pd.Series(target - middle - (past * effect).sum(axis=1), index=demand.index)
    recent = missed.reindex(pd.date_range(last - pd.Timedelta(hours=23), last, freq="h"))
    recent = recent.fillna(missed.iloc[-24:].mean()).to_numpy()
    # The miss at each hour of the day, averaged with the two hours on either side. The day is treated as a
    # circle, so there is no jump where the newest hour meets the one from a day earlier
    by_hour = np.mean([np.roll(recent, shift) for shift in range(-2, 3)], axis=0)
    steps = np.arange(len(ahead))
    lasting = 0.4 * by_hour[steps % 24] + 0.4 * recent.mean()
    correction = lasting + (missed.iloc[-1] - lasting[0]) * np.exp(-steps / 8)
    expected = middle + (future * effect).sum(axis=1) + correction + holidays.effect(_local(ahead, tz), curves)
    return pd.Series(np.exp(expected), index=ahead, name="mw")


# ── What the backtest found ──────────────────────────────────────────────────


@lru_cache
def backtest() -> dict:
    """The stored result of scripts/backtest.py, or an empty dict if it hasn't been run."""
    return json.loads(STORED.read_text()) if STORED.exists() else {}


def likely_range(region: str, hours_ahead: float) -> float:
    """Half the width of the range that held the true value 8 times out of 10, as a share: 0.05 is ±5%."""
    row = backtest().get("regions", {}).get(region, {})
    return row.get("range_80_day_1" if hours_ahead <= 24 else "range_80_day_2", 10.0) / 100


def operator_gap(region: str) -> float | None:
    """
    How far the operator's own forecast is from the demand in percent, if that is more than 5.

    A gap that large doesn't mean a bad forecast. It means that EIA's demand and the operator's forecast don't
    measure the same thing there, so comparing them would mislead. None means they can be compared.
    """
    apart = backtest().get("operators_apart", {}).get(region)
    return apart if apart is not None and apart > 5 else None


def usual_gap(region: str) -> float:
    """
    By how many percent the operator's forecast lies above EIA's demand in a usual hour. Below zero, it lies under it.
    0 means less than 1%, which says nothing.

    Such a steady gap is easy to take out, and it says little about a forecast. The Midwest's is about 2%, because its
    operator counts 2% more demand than EIA does. By that count the forecast is right on average, and off by 1.4%
    (eleven days between January and December 2026, from the operator's own reports). New York's is -2%, by its own
    count, too. It may leave out what gets lost in the lines.
    """
    gap = backtest().get("operators_usual_gap", {}).get(region, 0.0)
    return gap if abs(gap) >= 1 else 0.0


def gap_in_words(region: str) -> str:
    """For the page and the agent, or nothing if there is no such gap."""
    gap = usual_gap(region)
    if not gap or operator_gap(region):
        return ""
    return (
        f"In a usual hour the operator's forecast is {abs(gap)}% {'above' if gap > 0 else 'below'} this demand. That "
        "can be a matter of what each number counts. Only what goes beyond it is a surprise."
    )


def usual_error(region: str) -> float | None:
    """How far off the forecast was on average over the first 24 hours, in percent."""
    return backtest().get("regions", {}).get(region, {}).get("error_day_1")


def typical_error(region: str = "us48") -> str:
    """One sentence about how far off the forecast usually is."""
    result = backtest()
    row = result.get("regions", {}).get(region)
    if not row:
        return "The error of this forecast has not been measured."
    text = (
        f"In a backtest on {result['moments']} moments from {result['from']} to {result['to']}, the forecast was off "
        f"by {row['error_day_1']}% on average for the first 24 hours and {row['error_day_2']}% for hours 25 to 48. "
        f"Assuming the same as the day before would have been off by {row['yesterday_day_1']}% and "
        f"{row['yesterday_day_2']}%."
    )
    if operator_gap(region) is None:
        whose = "The operators' own forecasts were" if region == "us48" else "The operator's own forecast was"
        theirs, ours = row["operators_day_1"], row["error_day_1_beside_operators"]
        better = "better" if theirs < ours else "worse" if theirs > ours else "just as good"
        text += f" {whose} {better} on the first day, off by {theirs}% against {ours}% over the same hours."
    if region == "us48" and (special := result.get("special_days")):
        text += (
            f" On ten special days a year, such as Thanksgiving and Christmas, this forecast was off by "
            f"{special['with']}% in years it hadn't seen, and would have been off by {special['without']}% without "
            "what it has learned about them."
        )
    return text
