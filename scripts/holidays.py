"""What do Thanksgiving, Christmas and seven other days do to demand? Learns it and writes gridpulse/holidays.json.

    python scripts/holidays.py

For each special day since the fall of 2018, in seven main regions, it makes the forecast that would have been
made two hours before that day began. The weather is the real one, so what is still wrong comes from the calendar.
The average miss at each hour, over all years and regions, becomes that day's curve. It goes through this three
times, because Christmas can only be judged once the curve of Christmas Eve is known. California is left out,
because EIA counts the charging of its batteries as demand, and eight years of the state's own files would be 3,000
downloads.

Then it tests the idea: every year is forecast with curves learned from the other years only.
Needs EIA_API_KEY. Takes about two minutes, most of it for reading eight years of demand.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gridpulse import demand_model, holidays
from gridpulse._http import RetryClient
from gridpulse.eia import EIAClient
from gridpulse.regions import CITIES, EVERYWHERE, MAIN

FIRST = pd.Timestamp("2018-07-01")  # EIA's hourly numbers have few gaps from here on
HOUR, DAY = pd.Timedelta(hours=1), pd.Timedelta(days=1)
EVENING = slice(17, 22)
LEARN_FROM = [key for key in MAIN if key != "caiso"]
data = {}  # demand, temps and sun, in every worker


def read_demand(last: pd.Timestamp) -> pd.DataFrame:
    """Demand by hour, one column for each main region and one for the Lower 48."""
    client = EIAClient(os.environ["EIA_API_KEY"])
    halves = [(key, start) for key in (*LEARN_FROM, "us48") for start in pd.date_range(FIRST, last, freq="6MS")]
    ask = lambda half: client.load(
        half[0], start=f"{half[1]:%Y-%m-%dT%H}", end=f"{half[1] + pd.DateOffset(months=6) - HOUR:%Y-%m-%dT%H}"
    )
    with ThreadPoolExecutor(5) as pool:
        rows = pd.concat(pool.map(ask, halves))
    return rows[rows["type"] == "Demand"].pivot_table(index="datetime", columns="iso", values="mw")


def read_weather(last: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Temperature and sunlight as they really were, in the first city of each region.

    All 42 cities over eight years would be more than Open-Meteo gives away in an hour.
    """
    client = RetryClient(120, source="Open-Meteo")

    def ask(key: str) -> pd.DataFrame:
        question = {
            "latitude": CITIES[key][0].lat,
            "longitude": CITIES[key][0].lon,
            "start_date": f"{FIRST:%Y-%m-%d}",
            "end_date": f"{last:%Y-%m-%d}",
            "hourly": "temperature_2m,shortwave_radiation",
            "temperature_unit": "fahrenheit",
            "timezone": "GMT",
        }
        answer = client.get("https://archive-api.open-meteo.com/v1/archive", params=question).json()["hourly"]
        return pd.DataFrame(answer).assign(time=lambda df: pd.to_datetime(df["time"])).set_index("time")

    with ThreadPoolExecutor(3) as pool:
        cities = dict(zip(CITIES, pool.map(ask, CITIES), strict=True))
    values = ("temperature_2m", "shortwave_radiation")
    return tuple(pd.DataFrame({key: table[value] for key, table in cities.items()}) for value in values)


def share(*tables) -> None:
    data.update(zip(("demand", "temps", "sun"), tables, strict=True))


def miss(job) -> np.ndarray | None:
    """How far real demand was from the forecast at each hour of one day, as a logarithm."""
    key, day, curves = job
    tz, cities = EVERYWHERE[key].tz, list(CITIES) if key == "us48" else [key]
    begin = day.tz_localize(tz).tz_convert("UTC").tz_localize(None)
    known = data["demand"][key][begin - 60 * DAY : begin - 2 * HOUR]
    weather = [data[name].loc[begin - 64 * DAY : begin + 2 * DAY, cities] for name in ("temps", "sun")]
    try:
        found = demand_model.forecast(known, *weather, tz, begin + DAY, curves)
    except ValueError:  # too many gaps in that year
        return None
    hours = pd.date_range(begin + HOUR, periods=24, freq="h")
    return np.log(data["demand"][key].reindex(hours) / found.reindex(hours)).to_numpy()


def smooth(day: np.ndarray) -> np.ndarray:
    return np.convolve(np.pad(day, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")


def learn(pool: ProcessPoolExecutor, days: list[tuple[str, pd.Timestamp]]) -> dict[str, list[float]]:
    """One curve for each kind of special day, from the days given."""
    curves = {}
    for _ in range(3):
        others = lambda name, curves=curves: {other: curve for other, curve in curves.items() if other != name}
        jobs = [(key, day, others(name)) for name, day in days for key in LEARN_FROM]
        misses = {name: [] for name, _ in days}
        for (name, _), found in zip(
            [day for day in days for _ in LEARN_FROM], pool.map(miss, jobs, chunksize=8), strict=True
        ):
            if found is not None:
                misses[name].append(found)
        curves = {name: smooth(np.nanmean(rows, axis=0)).round(4).tolist() for name, rows in misses.items()}
    return curves


def main() -> None:
    load_dotenv()
    last = pd.Timestamp.now().normalize() - 4 * DAY  # the weather archive is a few days behind
    with ThreadPoolExecutor(2) as pool:
        demand, weather = pool.submit(read_demand, last), pool.submit(read_weather, last)
        tables = (demand.result(), *weather.result())
    years = range(FIRST.year, last.year + 1)
    days = [(name, day) for year in years for name, day in holidays.special_days(year).items()]
    days = [(name, day) for name, day in days if FIRST + 70 * DAY < day < last - 2 * DAY]

    with ProcessPoolExecutor(min(6, os.cpu_count() or 1), initializer=share, initargs=tables) as pool:
        rows = []
        for year in years:
            unseen = [(name, day) for name, day in days if day.year == year]
            curves = learn(pool, [(name, day) for name, day in days if day.year != year])
            for way, using in (("without", {}), ("with", curves)):
                jobs = [(key, day, using) for _, day in unseen for key in (*LEARN_FROM, "us48")]
                for (key, day, _), found in zip(jobs, pool.map(miss, jobs, chunksize=8), strict=True):
                    if found is not None:
                        name = next(name for name, special in unseen if special == day)
                        evening = np.nanmean(found[EVENING])
                        rows.append((name, key, way, np.nanmean(np.abs(found)) * 100, evening * 100))
        curves = learn(pool, days)
    result = pd.DataFrame(rows, columns=["day", "iso", "way", "error", "evening"])
    print("Error in percent on years the curves had not seen, and the evening's miss with its sign:")
    print(result.groupby(["day", "way"], sort=False)[["error", "evening"]].mean().unstack().round(1).to_string())
    total = result[result["iso"] == "us48"].groupby("way")["error"].mean().round(1)
    print(f"Lower 48, all nine days: {total['with']}% with the curves, {total['without']}% without")
    text = ",\n".join(f' "{name}": {json.dumps(curve)}' for name, curve in curves.items())
    holidays.STORED.write_text("{\n" + text + "\n}\n")
    measured = {**demand_model.backtest(), "special_days": {way: float(total[way]) for way in ("with", "without")}}
    demand_model.STORED.write_text(json.dumps(measured, indent=1) + "\n")


if __name__ == "__main__":
    main()
