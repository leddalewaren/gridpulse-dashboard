"""Finds each region's record demand, and compares it with the numbers in gridpulse/regions.py.

    python scripts/record_demand.py

EIA has hourly demand from July 2015 on, and some of it is impossible: single hours that are far too high, or
several in a row. So a reading only counts as a record if demand was within 12% one hour before and after it,
and within 20% three hours before and after it. Every true record passes with room to spare. Two longer
stretches of wrong readings pass as well, and are listed below by hand.

EIA counts the charging of California's batteries as demand. For California and for the total of the Lower 48, the
40 days with EIA's highest numbers are therefore read again with California's own demand (see `EIAClient`).

Needs EIA_API_KEY. Run it once a year, or after a very hot or cold week.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gridpulse._time import to_local
from gridpulse.caiso import CAISOClient
from gridpulse.eia import PAGE, EIAClient
from gridpulse.regions import EVERYWHERE, Region

HOUR = pd.Timedelta(hours=1)
MOST_ABOVE = {1: 1.12, 3: 1.20}  # hours away: how far above that hour a peak can be
WRONG = {
    "nwmt": "2021-05",  # days at twice the usual level, which end with a drop from 2,871 to 1,099 MW in an hour
    "azps": "2026-09-09",  # a peak at 10 in the morning, and that night a drop from 7,047 to 2,142 MW in an hour
}
WITH_CALIFORNIA = ("caiso", "us48")


def highest(client: EIAClient, region: Region) -> pd.Series:
    """The region's 5,000 highest readings at EIA, highest first."""
    answer = client._get(
        "/electricity/rto/region-data/data/",
        {
            "frequency": "hourly",
            "data[0]": "value",
            "facets[respondent][0]": region.eia,
            "facets[type][0]": "D",
            "sort[0][column]": "value",
            "sort[0][direction]": "desc",
            "length": PAGE,
        },
    )
    rows = pd.DataFrame(answer["response"]["data"])
    mw = pd.Series(pd.to_numeric(rows["value"]).to_numpy(), index=pd.to_datetime(rows["period"])).dropna()
    return mw[~mw.index.duplicated()].sort_values(ascending=False)


def corrected(client: EIAClient, region: Region, at_eia: pd.Series) -> pd.Series:
    """The hours of the 40 highest days, with California's own demand. Highest first."""
    days = list(dict.fromkeys(at_eia.index.normalize()))[:40]
    ask = lambda day: client.load(
        region.key, start=f"{day - 6 * HOUR:%Y-%m-%dT%H}", end=f"{day + 36 * HOUR:%Y-%m-%dT%H}"
    )
    with ThreadPoolExecutor(4) as pool:
        rows = pd.concat(pool.map(ask, days))
    mw = rows[rows["type"] == "Demand"].drop_duplicates("datetime").set_index("datetime")["mw"]
    return mw.sort_values(ascending=False)


def record(client: EIAClient, region: Region) -> tuple[float, str]:
    """The highest believable demand in MW and its local date."""
    mw = highest(client, region)
    if region.key in WITH_CALIFORNIA:
        mw = corrected(client, region, mw)
    for when, value in mw.items():
        beside = [
            mw.get(when + side * hours * HOUR, 0) * most for hours, most in MOST_ABOVE.items() for side in (-1, 1)
        ]
        # The time is the end of the hour, so half an hour earlier is surely on the right day
        day = f"{to_local(when - HOUR / 2, region.tz):%Y-%m-%d}"
        if value <= min(beside) and not day.startswith(WRONG.get(region.key, "never")):
            return round(float(value)), day
    raise SystemExit(f"{region.label}: no believable record among its {len(mw):,} highest readings")


def main() -> None:
    load_dotenv()
    client = EIAClient(os.environ["EIA_API_KEY"], CAISOClient().demand)
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda region: record(client, region), EVERYWHERE.values()))
    for region, (mw, day) in zip(EVERYWHERE.values(), found, strict=True):
        same = mw == region.record_mw and day == region.record_day
        note = "" if same else f"   regions.py says {region.record_mw:,.0f} on {region.record_day}"
        print(f"{region.key:7} {mw:10,.0f} MW on {day}{note}")


if __name__ == "__main__":
    main()
