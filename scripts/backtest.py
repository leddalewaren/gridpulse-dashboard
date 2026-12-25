"""How good is GridPulse's demand forecast? Replays the past year and writes gridpulse/backtest.json.

    python scripts/backtest.py

It picks moments spread over a year, at all hours of the day. For each one it makes a 48-hour forecast
from what was known then: demand up to two hours before, and the weather forecast as it was published one
and two days ahead (Open-Meteo keeps those). One thing is a little too kind: the demand includes corrections
that EIA made later, because it doesn't keep its first versions. Then it compares with what really happened.
For scale it does the same for three rivals: the same hour yesterday, the same hour last week, and the grid
operators' own day-ahead forecast from EIA.

The comparison with the operators has two traps. Some forecasts lie above or below EIA's demand all year, often because
the two don't count the same things. The Midwest's is 2% higher, but by the operator's own count of demand it is right
on average. Anyone can take out such a gap, so the usual one of the four weeks before each moment is taken out. And
both sides count only the hours for which there is an operator's forecast. The sum of all of them has gaps, where one of
them is missing.

The model's settings were chosen on half of the moments. The numbers it writes come from the other half.
Needs EIA_API_KEY. Takes about five minutes, most of it for reading the weather of 42 cities.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gridpulse import demand_model
from gridpulse._http import RetryClient
from gridpulse.caiso import CAISOClient
from gridpulse.eia import EIAClient
from gridpulse.regions import CITIES, EVERYWHERE, MAIN

SERIES = [*MAIN, "us48"]
HOUR, DAY = pd.Timedelta(hours=1), pd.Timedelta(days=1)
LEADS = {"known": "", "day1": "_previous_day1", "day2": "_previous_day2"}
VALUES = {"temps": "temperature_2m", "sun": "shortwave_radiation"}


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
    """Temperature and sunlight as they were, and as they were forecast one and two days before."""
    client = RetryClient(120, source="Open-Meteo")
    places = [(key, city) for key, cities in CITIES.items() for city in cities]
    parts = []
    for first in pd.date_range(start, end, freq="90D"):
        time.sleep(30 if parts else 0)  # one of these counts as 270 requests, and 600 a minute are free
        answer = client.get(
            "https://previous-runs-api.open-meteo.com/v1/forecast",
            params={
                "latitude": ",".join(str(city.lat) for _, city in places),
                "longitude": ",".join(str(city.lon) for _, city in places),
                "hourly": ",".join(value + lead for value in VALUES.values() for lead in LEADS.values()),
                "temperature_unit": "fahrenheit",
                "timezone": "GMT",
                "start_date": f"{first:%Y-%m-%d}",
                "end_date": f"{min(first + 89 * DAY, end):%Y-%m-%d}",
            },
        ).json()
        parts += [pd.DataFrame(city["hourly"]).assign(iso=key) for (key, _), city in zip(places, answer, strict=True)]
    rows = pd.concat(parts)
    rows["time"] = pd.to_datetime(rows["time"])
    return {  # pivot_table averages the cities of a region
        (name, lead): rows.pivot_table(index="time", columns="iso", values=value + suffix)
        for name, value in VALUES.items()
        for lead, suffix in LEADS.items()
    }


def as_seen(weather: dict, name: str, now: pd.Timestamp) -> pd.DataFrame:
    """What someone knew at `now`: the past, then the forecast from one day before, then from two days before."""
    day1, day2 = weather[name, "day1"], weather[name, "day2"]
    return pd.concat(
        [weather[name, "known"][:now], day1[now + HOUR : now + DAY], day2[now + DAY + HOUR : now + 3 * DAY]]
    )


def replay(job) -> list[dict]:
    """The errors in percent of one 48-hour forecast and its rivals."""
    key, now, demand, operators, weather = job
    hours = pd.date_range(now + HOUR, now + 48 * HOUR, freq="h")
    known = demand[: now - 2 * HOUR].dropna()
    known = known[known.index > known.index[-1] - demand_model.DAYS * DAY]
    cities = list(CITIES) if key == "us48" else [key]
    temps, sun = (as_seen(weather, name, now)[cities] for name in VALUES)
    ours = demand_model.forecast(known, temps, sun, EVERYWHERE[key].tz, hours[-1])
    back = lambda hour, days: demand.get(hour - days * DAY)
    yesterday = [back(t, int(np.ceil((t - known.index[-1]) / DAY))) for t in hours]
    usual_gap = (demand / operators)[now - 28 * DAY : now - 2 * HOUR].median()
    rivals = {
        "ours": ours.reindex(hours).to_numpy(),
        "yesterday": np.array(yesterday, float),
        "last_week": demand.reindex(hours - 7 * DAY).to_numpy(),
        "operators": operators.reindex(hours).to_numpy() * usual_gap,
        "as_listed": operators.reindex(hours).to_numpy(),
    }
    truth = demand.reindex(hours).to_numpy()
    return [
        {"iso": key, "ahead": i + 1, **{name: (values[i] / truth[i] - 1) * 100 for name, values in rivals.items()}}
        for i in range(48)
        if truth[i] > 0
    ]


def main():
    options = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    options.add_argument("--moments", type=int, default=120)
    options.add_argument("--end", default=f"{dt.date.today() - dt.timedelta(days=4):%Y-%m-%d}")
    options.add_argument("--dry-run", action="store_true", help="print the result and don't write it")
    options.add_argument("--tuning-half", action="store_true", help="score the half used for choosing the settings")
    args = options.parse_args()
    load_dotenv()

    end = pd.Timestamp(args.end)
    begin = end - 374 * DAY
    with ThreadPoolExecutor(2) as pool:
        read = pool.submit(read_demand, begin - (demand_model.DAYS + 2) * DAY, end + 3 * DAY)
        weather = pool.submit(read_weather, begin - (demand_model.DAYS + 4) * DAY, end + 3 * DAY).result()
        demand, operators = read.result()
    # 7 hours further around the clock each time, so that every hour of the day gets its turn
    moments = [
        (begin + i * (end - begin) / args.moments).normalize() + (i * 7 % 24) * HOUR for i in range(args.moments)
    ]
    moments = moments[0 if args.tuning_half else 1 :: 2]
    jobs = [(key, now, demand[key], operators[key], weather) for key in SERIES for now in moments]
    with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        errors = pd.DataFrame([row for rows in pool.map(replay, jobs, chunksize=10) for row in rows])

    ways = ["ours", "yesterday", "last_week", "operators", "as_listed"]
    size = errors[ways].abs().assign(iso=errors["iso"], ahead=errors["ahead"])
    first, second = size[size["ahead"] <= 24], size[size["ahead"] > 24]
    regions = {}
    for key in SERIES:
        a, b = (df[df["iso"] == key] for df in (first, second))
        beside = a.dropna(subset=["operators"])
        regions[key] = {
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
