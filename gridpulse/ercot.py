"""ERCOT (Texas): 15-minute and day-ahead prices at hubs and load zones and 5-minute generation. No key needed.

These are the files behind the dashboards at https://www.ercot.com/gridmktinfo/dashboards. Only the day-ahead prices
are from web pages, one for each day, because the dashboards don't have tomorrow's.
"""

from __future__ import annotations

import datetime as dt
import re

import pandas as pd

from . import day_ahead, fuels, prices
from ._cache import Cache
from ._http import Source, SourceError, readable
from ._together import optional

BASE = "https://www.ercot.com/api/1/services/read/dashboards"
DAY_AHEAD_URL = "https://www.ercot.com/content/cdr/html/{day}_dam_spp.html"

# Two more fields, hbBusAvg and hbHubAvg, are averages of these and would count them twice
POINTS = {
    "hbHouston": "Houston Hub",
    "hbNorth": "North Hub (Dallas)",
    "hbSouth": "South Hub",
    "hbWest": "West Hub (Permian Basin)",
    "hbPan": "Panhandle Hub",
    "lzHouston": "Houston Load Zone",
    "lzNorth": "North Load Zone",
    "lzSouth": "South Load Zone",
    "lzWest": "West Load Zone",
    "lzAen": "Austin Energy",
    "lzCps": "CPS Energy (San Antonio)",
    "lzLcra": "LCRA (Central Texas)",
    "lzRaybn": "Rayburn (Northeast Texas)",
}

# "Power Storage" is the sum of two more entries, "... Charging" and "... Discharging", which are skipped
FUELS = {
    "Coal and Lignite": "COL",
    "Natural Gas": "NG",
    "Nuclear": "NUC",
    "Wind": "WND",
    "Solar": "SUN",
    "Hydro": "WAT",
    "Power Storage": "BAT",
    "Other": "OTH",
}

_prices_cache = Cache(ttl=120)
_generation_cache = Cache(ttl=120)


def _utc(text: str) -> pd.Timestamp:
    """ "2026-12-24 19:45:00-0600" as UTC."""
    return pd.to_datetime(text, utc=True).tz_localize(None)


class ERCOTClient(Source):
    name = "ERCOT"

    def prices(self) -> pd.DataFrame:
        return _prices_cache.get("rt", readable(self.name, self._prices))

    def _prices(self) -> pd.DataFrame:
        rows = self._http.get(f"{BASE}/system-wide-prices.json").json().get("rtSppData")
        if not rows:
            raise SourceError("ERCOT", "sent no prices")
        last = max(rows, key=lambda row: row["interval"])
        when = _utc(last["timestamp"])
        out = [{"datetime": when, "zone": name, "lmp": last.get(field)} for field, name in POINTS.items()]
        return prices.table(out, "ercot", "real-time, 15-min")

    def day_ahead(self, day: dt.date) -> pd.DataFrame:
        return day_ahead.one_day("ercot", day, self._day_ahead)

    def _day_ahead(self, day: dt.date) -> pd.DataFrame | None:
        page = self._http.get(DAY_AHEAD_URL.format(day=f"{day:%Y%m%d}")).text
        if "has not completed" in page:  # the page is there before the prices are
            return None
        cells = lambda row: re.findall(r"<t[hd][^>]*>\s*(.*?)\s*</t[hd]>", row)
        titles, *rows = [cells(row) for row in re.findall(r"<tr>(.*?)</tr>", page, re.S)]
        names = {field.lower(): name for field, name in POINTS.items()}  # hbPan is HB_PAN on this page
        df = pd.DataFrame(rows, columns=[names.get(title.replace("_", "").lower(), title) for title in titles])
        number = df["Hour Ending"]  # in autumn 2 is followed by 2*
        df["datetime"] = day_ahead.ends("ercot", day, number.str.strip("*"), number.str.endswith("*"))
        df = df.melt("datetime", [name for name in POINTS.values() if name in df], "zone", "lmp")
        return df.assign(lmp=df["lmp"].str.replace(",", ""))

    def generation(self) -> pd.DataFrame:
        return _generation_cache.get("now", readable(self.name, self._generation))

    def _generation(self) -> pd.DataFrame:
        days = self._http.get(f"{BASE}/fuel-mix.json").json().get("data") or {}
        times = {_utc(time): mix for day in days.values() for time, mix in day.items()}
        if not times:
            raise SourceError("ERCOT", "sent no generation data")
        when = max(times)
        parts = ("Power Storage Charging", "Power Storage Discharging")
        megawatts = [(FUELS.get(fuel, "OTH"), now.get("gen")) for fuel, now in times[when].items() if fuel not in parts]
        demand = optional(readable(self.name, lambda: self._demand_at(when)))
        return fuels.reading("ercot", when, megawatts, "ERCOT, 5-min", demand=demand)

    def _demand_at(self, when: pd.Timestamp) -> float | None:
        rows = self._http.get(f"{BASE}/supply-demand.json").json()["data"]  # today, with a forecast for the rest of it
        return next((row["demand"] for row in rows if _utc(row["timestamp"]) == when and not row["forecast"]), None)
