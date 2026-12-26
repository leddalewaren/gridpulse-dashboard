"""How good is GridPulse's demand forecast? Replays the past year and writes gridpulse/backtest.json.

    python scripts/backtest.py

It picks moments spread over a year, at every second hour of the day. For each one it makes a 48-hour forecast
from what was known then: demand up to two hours before, and the weather forecasts that were out by then (Open-Meteo
keeps those). A run of the weather model counts from seven hours after its start. The one of 6 PM UTC on December 25,
2026, was there after 5.6. Then it compares with what really happened. Hours in which EIA had no reading and shows an
estimate don't count, and moments for which the archive has no weather are left out.

Three things aren't quite as in real life:

- The demand includes corrections that EIA made later, because it doesn't keep its first versions. That is a little too
  kind, above all in the Midwest. See `FIRST_COUNT` in eia.py.
- Settings such as the 56 days were chosen on days of the same year, and the curves of the special days were learned
  from it, too. So there is a test on a summer that nobody had looked at (`--begin 2025-05-01 --end 2025-10-12
  --dry-run`). The country's error was 1.0% on the first day and 1.4% on the second there.
- The weather forecasts are older. The archive has what was forecast one, two and three days before each hour, and not
  every run. So the run used here is on average 12 hours older than the newest one. That hardly matters: with runs that
  come out at once, or a day after their start, the country's error is the same to 0.02 points.

For scale it does the same for three rivals: the same hour yesterday, the same hour last week, and the grid
operators' own day-ahead forecast from EIA.

The comparison with the operators has four traps. Some forecasts lie above or below EIA's demand all year, often
because the two don't count the same things. The Midwest's is 2% higher, but by the operator's own count of demand it is
right on average. Anyone can take out such a gap, so it is taken out, in the same way as inside GridPulse's forecast.
Both sides count only the hours for which there is an operator's forecast. And the national sum leaves out Southern
Company, see `REWRITTEN` in demand_model.py, and the weeks in which EIA's sum is far too low, see `LEAST_FOR_THE_REST`
in eia.py.

Needs EIA_API_KEY. Takes about five minutes, most of it for reading the weather of 54 places.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gridpulse import demand_model
from gridpulse._http import RetryClient
from gridpulse.caiso import CAISOClient
from gridpulse.eia import EIAClient
from gridpulse.market import AI_MODEL, FOR_THE_MODEL, MODEL_VALUES, ROOF
from gridpulse.regions import EVERYWHERE, MAIN, REGIONS

SERIES = [*MAIN, "us48"]
HOUR, DAY = pd.Timedelta(hours=1), pd.Timedelta(days=1)
# Open-Meteo's names for the newest value of an hour, and for what was forecast one, two and three days before it
LEADS = {"known": "", "day1": "_previous_day1", "day2": "_previous_day2", "day3": "_previous_day3"}
LATE = 7 * HOUR  # after its start, a run of the weather model is out


def read_demand(start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Demand and the operators' forecasts of all regions, one column per region."""
    client = EIAClient(os.environ["EIA_API_KEY"], CAISOClient().demand)
    # For the Lower 48 the client reads all regions, see `EIAClient._corrected`. That is a lot for a whole quarter
    parts = [(key, m) for key in EVERYWHERE for m in pd.period_range(start, end, freq="M" if key == "us48" else "Q")]
    ask = lambda job: client.load(
        job[0], start=f"{job[1].start_time:%Y-%m-%dT%H}", end=f"{job[1].end_time:%Y-%m-%dT%H}"
    )
    with ThreadPoolExecutor(4) as pool:
        rows = pd.concat(pool.map(ask, parts))
    wide = rows.pivot_table(index="datetime", columns=["type", "iso"], values="mw")
    return wide["Demand"], wide["Day-ahead demand forecast"]


def read_weather(start: pd.Timestamp, end: pd.Timestamp) -> dict[tuple[str, str], pd.DataFrame]:
    """Temperature and sunlight as they were, and as they were forecast one, two and three days before."""
    client = RetryClient(120, source="Open-Meteo")

    def ask(job) -> pd.DataFrame:  # in small pieces, because this archive is slow with large ones
        (key, place), first = job
        question = {
            "latitude": place.lat,
            "longitude": place.lon,
            "hourly": ",".join(value + lead for value in MODEL_VALUES.values() for lead in LEADS.values()),
            "models": AI_MODEL,
            "temperature_unit": "fahrenheit",
            "timezone": "GMT",
            "start_date": f"{first:%Y-%m-%d}",
            "end_date": f"{min(first + 109 * DAY, end):%Y-%m-%d}",
            **ROOF,
        }
        answer = client.get("https://previous-runs-api.open-meteo.com/v1/forecast", params=question).json()
        return pd.DataFrame(answer["hourly"]).assign(iso=key)

    with ThreadPoolExecutor(2) as pool:
        rows = pd.concat(pool.map(ask, product(FOR_THE_MODEL, pd.date_range(start, end, freq="110D"))))
    rows["time"] = pd.to_datetime(rows["time"])
    return {  # pivot_table averages the places of a region
        (name, lead): rows.pivot_table(index="time", columns="iso", values=value + suffix)
        for name, value in MODEL_VALUES.items()
        for lead, suffix in LEADS.items()
    }


def as_seen(weather: dict, name: str, now: pd.Timestamp) -> pd.DataFrame:
    """What someone knew at `now`: for every hour the newest value in the archive that was out by then."""
    parts, start = [], None
    for days, lead in enumerate(LEADS):
        end = now + days * DAY - LATE
        parts.append(weather[name, lead][start:end])
        start = end + HOUR
    return pd.concat(parts)


def published(operators: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """
    The operators' forecasts that EIA had at `now`: for every hour of a day on the operator's own clock, "typically
    available by 11:00 a.m. eastern time" of the same day (eia.gov/electricity/930-content/about.html).
    """
    seen = {}
    for key, mw in operators.items():
        # The Midwest's operator keeps Eastern Standard Time all year
        today = now.tz_localize("UTC").tz_convert("Etc/GMT+5" if key == "miso" else EVERYWHERE[key].tz).normalize()
        out = pd.Timestamp(f"{today:%Y-%m-%d} 11:00", tz="America/New_York") <= now.tz_localize("UTC")
        midnight = today + pd.DateOffset(days=int(out))
        seen[key] = mw[: midnight.tz_convert("UTC").tz_localize(None)]
    return pd.DataFrame(seen)


def replay(job) -> list[dict]:
    """The errors in percent of the 48-hour forecasts of one moment, and those of their rivals."""
    now, demand, operators, weather = job
    known = demand[now - (demand_model.DAYS + 2) * DAY : now - 2 * HOUR]
    temps, sun = (as_seen(weather, name, now) for name in MODEL_VALUES)
    ours = demand_model.everywhere(known, published(operators, now), temps, sun, now + 48 * HOUR)
    if not ours.keys() >= set(SERIES):  # Open-Meteo's archive has gaps, such as two weeks in April 2026
        return []
    # The truth is readings only. Where a region has none, the total holds an estimate, often the operator's forecast
    real = demand.assign(us48=demand["us48"].where(demand[list(REGIONS)].notna().all(axis=1)))
    return [
        row
        for key in SERIES
        for row in _errors(key, now, ours[key], demand[key], real[key], _theirs(key, now, demand, operators))
    ]


def _theirs(key: str, now: pd.Timestamp, demand: pd.DataFrame, operators: pd.DataFrame) -> pd.DataFrame:
    """The operator's forecast of the next 48 hours as a share of the demand: as listed, and without its usual gap."""
    mw, planned = demand[key], operators[key]
    if key == "us48":  # without the forecasts that were replaced later, which would flatter the sum
        for other in demand_model.REWRITTEN:
            mw, planned = mw - demand[other], planned - operators[other]
    hours = pd.date_range(now + HOUR, now + 48 * HOUR, freq="h")
    fair = demand_model.without_usual_gap(planned, mw[: now - 2 * HOUR], hours, EVERYWHERE[key].tz)
    fair = pd.Series(np.nan, index=hours) if fair is None else fair
    return pd.DataFrame(
        {"operators": fair / mw.reindex(hours), "as_listed": planned.reindex(hours) / mw.reindex(hours)}
    )


def _errors(key: str, now: pd.Timestamp, ours, demand: pd.Series, real: pd.Series, theirs: pd.DataFrame) -> list[dict]:
    """`demand` is what a rival may copy, estimates included. Only `real` readings are the truth."""
    hours = pd.date_range(now + HOUR, now + 48 * HOUR, freq="h")
    last = demand[: now - 2 * HOUR].last_valid_index()
    back = lambda hour, days: demand.get(hour - days * DAY)
    yesterday = [back(t, int(np.ceil((t - last) / DAY))) for t in hours]
    truth = real.reindex(hours).to_numpy()
    rivals = {
        "ours": ours.reindex(hours).to_numpy(),
        "yesterday": np.array(yesterday, float),
        "last_week": demand.reindex(hours - 7 * DAY).to_numpy(),
        "operators": theirs["operators"].to_numpy() * truth,
        "as_listed": theirs["as_listed"].to_numpy() * truth,
    }
    return [
        {
            "iso": key,
            "now": now,
            "ahead": i + 1,
            **{name: (values[i] / truth[i] - 1) * 100 for name, values in rivals.items()},
        }
        for i in range(48)
        if truth[i] > 0
    ]


def main():
    options = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    options.add_argument("--moments", type=int, default=1472)
    options.add_argument("--begin", help="instead of a year and nine days before the end")
    options.add_argument("--end", default=f"{dt.date.today() - dt.timedelta(days=4):%Y-%m-%d}")
    options.add_argument("--dry-run", action="store_true", help="print the result and don't write it")
    options.add_argument("--tuning-half", action="store_true", help="score the half used for choosing the settings")
    args = options.parse_args()
    load_dotenv()

    end = pd.Timestamp(args.end)
    begin = pd.Timestamp(args.begin) if args.begin else end - 374 * DAY
    with ThreadPoolExecutor(2) as pool:
        read = pool.submit(read_demand, begin - (demand_model.DAYS + 2) * DAY, end + 3 * DAY)
        weather = pool.submit(read_weather, begin - (demand_model.DAYS + 4) * DAY, end + 3 * DAY).result()
        demand, operators = read.result()
    # 7 hours further around the clock each time, so that every hour of the day gets its turn
    moments = [
        (begin + i * (end - begin) / args.moments).normalize() + (i * 7 % 24) * HOUR for i in range(args.moments)
    ]
    moments = moments[0 if args.tuning_half else 1 :: 2]
    jobs = [(now, demand, operators, weather) for now in moments]
    with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        errors = pd.DataFrame([row for rows in pool.map(replay, jobs, chunksize=2) for row in rows])

    moments = sorted(errors["now"].unique())
    ways = ["ours", "yesterday", "last_week", "operators", "as_listed"]
    size = errors[ways].abs().assign(iso=errors["iso"], ahead=errors["ahead"])
    first, second = size[size["ahead"] <= 24], size[size["ahead"] > 24]
    regions = {}
    for key in SERIES:
        a, b = (df[df["iso"] == key] for df in (first, second))
        beside = a.dropna(subset=["operators"])
        regions[key] = {
            "moments": int(errors.loc[errors["iso"] == key, "now"].nunique()),  # those with a real reading
            "error_day_1": round(a["ours"].mean(), 1),
            "error_day_2": round(b["ours"].mean(), 1),
            "range_80_day_1": round(a["ours"].quantile(0.8), 1),
            "range_80_day_2": round(b["ours"].quantile(0.8), 1),
            "bias": round(errors.loc[errors["iso"] == key, "ours"].mean(), 1),
            "yesterday_day_1": round(a["yesterday"].mean(), 1),
            "yesterday_day_2": round(b["yesterday"].mean(), 1),
            "last_week_day_1": round(a["last_week"].mean(), 1),
            "last_week_day_2": round(b["last_week"].mean(), 1),
            # Both over the hours for which there is an operator's forecast, or the comparison would not be fair
            "operators_day_1": round(beside["operators"].mean(), 1),
            "error_day_1_beside_operators": round(beside["ours"].mean(), 1),
            "operators_as_listed_day_1": round(beside["as_listed"].mean(), 1),
        }
    # How far each operator's forecast at EIA is from EIA's demand, hour by hour over the whole year
    gap = ((operators / demand - 1) * 100)[begin:end]
    apart, usual = gap.abs().mean().round(1), gap.median().round(1)
    say = lambda day: f"{day:%b} {day.day}, {day.year}"
    result = {
        "moments": len(moments),
        "from": say(moments[0]),
        "to": say(moments[-1]),
        "regions": regions,
        "operators_apart": {key: float(apart[key]) for key in EVERYWHERE if key in apart},
        "operators_usual_gap": {key: float(usual[key]) for key in EVERYWHERE if key in usual},
        "special_days": demand_model.backtest().get("special_days"),  # from scripts/holidays.py
    }
    print(pd.DataFrame(regions).T.to_string())
    print("Operators' forecasts against demand, all regions:", result["operators_apart"])
    print("Usually above or below it by:", result["operators_usual_gap"])
    if not args.dry_run and not args.tuning_half:
        demand_model.STORED.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
