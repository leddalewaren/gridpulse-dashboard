"""GridPulse's forecast of hourly electricity demand, up to 48 hours ahead.

It is a regression, refitted every time from the newest data:

1. Take the last 56 days of demand, and the weather over the same days: the average of three to eight places in the
   area.
2. Explain demand by three things: the hour of the day, the kind of day (workday, Saturday, or Sunday and
   holiday), and the weather. Weather means how cold or hot it is now, was in the last 12 hours and in the
   last two days, because buildings cool down and heat up slowly. Each quarter of the day has an effect of its own
   for the cold and the heat of the hour. It also means sunlight. Recent days count more than old ones. Ten days a
   year, such as Thanksgiving, also follow a curve learned from past years (see holidays.py).
   Solar panels on roofs hide demand from the grid, and by megawatts, not by a percentage. So what they may have made
   is added to the demand first. How much that is in full sun is what fits the 56 days best.
3. Put the weather forecast into that formula to get the coming hours, and take off what the panels will make.
4. Correct it by how far the formula has just been off. The miss of the last hour counts fully at first and
   fades out over the next hours. What stays is part of yesterday's miss, half of it at the same hour and half on
   average.
5. Until midnight, EIA has the grid operator's own forecast. It is put right by its usual gap to the demand and by its
   newest miss, and then counts twice as much as GridPulse's. In most regions, the two together are better than either.

The Lower 48 states are the sum of such forecasts: for the eight main regions, for the utilities of the Southeast, of
Florida and of the West, and for the rest, an eighth of the total. Each part sees only its own weather. One regression
for the total, with the weather of ten areas in it, was off by 1.7% on the first day, and the sum by 1.3%. That is what
the split is for: with a stronger penalty on the weather alone, one regression comes close to the sum.

How good it is has been measured with `scripts/backtest.py`, and the result is in backtest.json.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import holidays
from .regions import CITIES, EVERYWHERE, GROUPS, LOWER_48, MAIN

DAYS = 56  # how much history the regression sees
HALF_LIFE = 28  # days after which an hour counts half as much
MOST_HOURS = 48

# Below the first temperature people heat, above the second they cool. The outer pair lets the effect of
# real cold and real heat be stronger. In °F.
COMFORT = ((60, 65), (45, 78))
AVERAGES = (1, 12, 48)  # temperature now, and its average over the last 12 and 48 hours
SHRINK = 0.1  # keeps the regression from reading too much into a few odd hours
# What the panels on roofs may deliver in full sun, as a share of the average demand
ROOFS = (0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8)
FADE = 8  # hours in which the newest miss fades to a third
OPERATOR = 2 / 3  # how much the operator's forecast counts beside GridPulse's own, while there is one
# About a week later, EIA's copies of Southern Company's forecasts are replaced by numbers that nearly equal the demand.
# They were 1% off then, and 4% in the newest week of December 2026. What they were worth can't be measured, so they
# aren't used. None of the other 17 does this.
REWRITTEN = ("soco",)
HOUR = pd.Timedelta(hours=1)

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
    mw, special = demand.to_numpy(float), holidays.effect(_local(demand.index, tz), curves)
    age_days = np.asarray((last - demand.index) / pd.Timedelta(days=1))
    weight = np.sqrt(0.5 ** (age_days / HALF_LIFE))
    weighted = past * weight[:, None]
    solve = np.linalg.solve(weighted.T @ weighted + SHRINK * np.eye(past.shape[1]), weighted.T)

    # Panels on roofs take megawatts off the demand, and not a percentage. What they may have made is added before the
    # regression and taken off after it. Which amount fits best is tried out on the same weeks
    shine, coming = (sun.reindex(times).mean(axis=1).to_numpy() / 1000 for times in (demand.index, ahead))
    best = np.inf
    for share in ROOFS:
        panels = share * mw.mean()
        target = np.log(mw + panels * shine) - special
        level = target.mean()
        effects = solve @ ((target - level) * weight)
        without = np.exp(level + past @ effects + special) - panels * shine
        if without.min() > 0 and (miss := ((np.log(mw / without) * weight) ** 2).sum()) < best:
            best, roofs, middle, effect, formula = miss, panels, level, effects, without

    # Step 4: what the formula has just missed
    missed = pd.Series(np.log(mw / formula), index=demand.index)
    recent = missed.reindex(pd.date_range(last - pd.Timedelta(hours=23), last, freq="h"))
    recent = recent.fillna(missed.iloc[-24:].mean()).to_numpy()
    # The miss at each hour of the day, averaged with the two hours on either side. The day is treated as a
    # circle, so there is no jump where the newest hour meets the one from a day earlier
    by_hour = np.mean([np.roll(recent, shift) for shift in range(-2, 3)], axis=0)
    steps = np.arange(len(ahead))
    lasting = 0.4 * by_hour[steps % 24] + 0.4 * recent.mean()
    correction = lasting + (missed.iloc[-1] - lasting[0]) * np.exp(-steps / FADE)
    expected = np.exp(middle + future @ effect + holidays.effect(_local(ahead, tz), curves)) - roofs * coming
    return pd.Series(np.maximum(expected, mw.min() / 2) * np.exp(correction), index=ahead, name="mw")


def without_usual_gap(
    operator: pd.Series, demand: pd.Series, hours: pd.DatetimeIndex, tz: str, newest_miss: bool = False
) -> pd.Series | None:
    """
    The operator's forecast for `hours`, without how far it usually lies above or below the demand: the middle between
    its gap at this hour of the day and its gap at all hours, over the last four weeks. With `newest_miss`, also with
    how far it has just been off, which counts fully at first and fades out, as in GridPulse's own forecast.

    None if there is no forecast for these hours, or not enough to know the gap.
    """
    now, operator = demand.last_valid_index(), operator.where(operator > 0)
    share = (demand / operator)[now - pd.Timedelta(days=28) : now]
    share = np.log(share[share > 0])
    if len(share) < 24 * 12 or operator.reindex(hours).notna().sum() == 0:
        return None
    hour_of_day = lambda times: _local(times, tz).hour
    by_hour = share.groupby(hour_of_day(share.index)).median().reindex(range(24)).fillna(share.median()).to_numpy()
    usual = lambda times: (by_hour[hour_of_day(times)] + share.median()) / 2
    right = usual(hours)
    if newest_miss:
        right = right + (share.iloc[-1] - usual(share.index[-1:])[0]) * np.exp(-np.arange(len(hours)) / FADE)
    return operator.reindex(hours) * np.exp(right)


def meet_operator(ours: pd.Series, demand: pd.Series, operator: pd.Series, tz: str) -> pd.Series:
    """
    GridPulse's forecast and the operator's together, for as long as there is one. After that, what the two differed by
    in the last six hours fades out.
    """
    theirs = without_usual_gap(operator, demand, ours.index, tz, newest_miss=True)
    if theirs is None:
        return ours
    apart = np.log(theirs / ours).interpolate(limit_area="inside")
    end = apart.last_valid_index()
    hours_after = np.clip(np.asarray((ours.index - end) / HOUR), 0, None)
    afterwards = apart[:end].iloc[-6:].mean() * np.exp(-hours_after / 12)
    return ours * np.exp(OPERATOR * apart.where(hours_after == 0, afterwards).fillna(0))


def everywhere(
    demand: pd.DataFrame, operators: pd.DataFrame, temps: pd.DataFrame, sun: pd.DataFrame, until: pd.Timestamp
) -> dict[str, pd.Series]:
    """
    The forecast of every main region, and of "us48", the sum of all parts of the country. What can't be forecast,
    because it has too little recent data or no weather, is left out.

    demand    : MW by hour, with one column per region and "us48".
    operators : the operators' own forecasts, in the same shape.
    temps, sun: as in `forecast`, with one column per main region and one per group in `regions.GROUPS`.
    """
    found = {}
    for key in demand.columns.intersection(MAIN).intersection(temps.columns):
        try:
            found[key] = forecast(demand[key], temps[[key]], sun[[key]], EVERYWHERE[key].tz, until)
        except ValueError:
            continue
        if key in operators and operator_gap(key) is None:
            found[key] = meet_operator(found[key], demand[key], operators[key], EVERYWHERE[key].tz)
    if "us48" in demand:
        try:
            found["us48"] = _nation(demand, operators, found, temps, sun, until)
        except ValueError:
            pass
    return found


def _nation(demand, operators, found: dict[str, pd.Series], temps, sun, until: pd.Timestamp) -> pd.Series:
    """
    The Lower 48 as the sum of its parts: the main regions, the groups of utilities, and what is left of the total. A
    region without recent data stays in what is left.
    """
    operators = operators.reindex(columns=demand.columns)
    usable = operators.copy()
    usable[usable.columns.intersection(REWRITTEN)] = np.nan
    recent = demand.iloc[-14 * 24 :].notna().mean() > 0.5
    total = lambda table, keys: table[keys].sum(axis=1, min_count=len(keys))

    def add(mw: pd.Series, theirs: pd.Series, places: list[str], tz: str) -> None:
        parts.append((mw, meet_operator(forecast(mw, temps[places], sun[places], tz, until), mw, theirs, tz)))

    counted = [key for key in found if recent[key]]
    parts = [(demand[key], found[key]) for key in counted]
    groups = [name for name in GROUPS if name in temps]
    for name in groups:
        if utilities := [key for key in GROUPS[name] if recent.get(key)]:
            add(total(demand, utilities), total(usable, utilities), [name], CITIES[name][0].tz)
            counted += utilities
    left = lambda table: table["us48"] - total(table, counted)
    add(left(demand), left(operators), groups, LOWER_48.tz)
    # Some parts are an hour or two ahead of the total. Where they have a reading, it counts, and not the forecast
    hours = pd.date_range(demand["us48"].last_valid_index() + HOUR, until, freq="h")
    lines = (mw.combine_first(line).reindex(hours).interpolate(limit_direction="both") for mw, line in parts)
    return sum(lines).rename("mw")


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
        f"In a backtest on {row['moments']} moments from {result['from']} to {result['to']}, the forecast was off "
        f"by {row['error_day_1']}% on average for the first 24 hours and {row['error_day_2']}% for hours 25 to 48. "
        f"Assuming the same as the day before would have been off by {row['yesterday_day_1']}% and "
        f"{row['yesterday_day_2']}%."
    )
    if operator_gap(region) is None:
        whose = (
            "Without their usual gap to the demand, the operators' own forecasts were"
            if region == "us48"
            else "Without its usual gap to the demand, the operator's own forecast was"
        )
        theirs, ours = row["operators_day_1"], row["error_day_1_beside_operators"]
        better = "just as good" if theirs == ours else "better" if theirs < ours else "worse"
        better = f"a little {better}" if 0 < abs(theirs - ours) < 0.25 else better
        text += f" {whose} {better} on the first day, off by {theirs}% against {ours}% over the same hours."
        text += " From the morning to midnight, when EIA has "
        text += (
            "them, they count for two thirds of GridPulse's in most parts of the country."
            if region == "us48"
            else "it, it counts for two thirds of GridPulse's."
        )
    if region == "us48" and (special := result.get("special_days")):
        text += (
            f" On ten special days a year, such as Thanksgiving and Christmas, the forecasts of seven regions were off "
            f"by {special['with']}% on average in years they hadn't seen, with the weather as it turned out. Without "
            f"what they have learned about these days it would have been {special['without']}%."
        )
    return text
