"""What the next two days look like: expected demand in every main region and in the Lower 48 states.

EIA has the grid operators' own forecasts only until midnight local time. Some operators publish days ahead on their own
sites, each in its own form. GridPulse makes one for 48 hours in every region (see demand_model.py) and compares it with
the region's record, so the page can show where and when the grid will be busiest.
"""

from __future__ import annotations

import pandas as pd

from . import demand_model
from ._cache import Cache
from ._http import SourceError
from ._time import utc_now
from .eia import EIAClient
from .market import MarketClient
from .regions import EVERYWHERE, MAIN, demand_level

_cache = Cache(ttl=1200)


class ForecastEngine:
    def __init__(self, eia: EIAClient, market: MarketClient):
        self._eia, self._market = eia, market

    def _all(self) -> pd.DataFrame:
        """The forecast of all nine series, from each one's last published hour to 48 hours from when it was made."""
        df = _cache.get("all", self._compute)
        # Counted from now, because a stored forecast gets older, above all while the computer sleeps
        return df.assign(hours_ahead=(df["datetime"] - utc_now()) / pd.Timedelta(hours=1))

    def _compute(self) -> pd.DataFrame:
        now = utc_now()
        demand = self._eia.demand_history(demand_model.DAYS + 2)
        temps, sun = self._market.model_weather(demand_model.DAYS + 4)
        until = pd.Timestamp(now).floor("h") + pd.Timedelta(hours=demand_model.MOST_HOURS)
        tables = []
        for key in demand.columns:
            region = EVERYWHERE[key]
            cities = list(temps) if key == "us48" else [key] if key in temps else []
            try:
                mw = demand_model.forecast(demand[key], temps[cities], sun[cities], region.tz, until)
            except ValueError:  # a region with too little data is left out
                continue
            df = pd.DataFrame({"datetime": mw.index, "iso": key, "mw": mw.to_numpy()})
            ahead = (df["datetime"] - now) / pd.Timedelta(hours=1)
            share = ahead.map(lambda hours, key=key: demand_model.likely_range(key, hours))
            df["low_mw"], df["high_mw"] = df["mw"] * (1 - share), df["mw"] * (1 + share)
            df["percent_of_record"] = (df["mw"] / region.record_mw * 100).round(1)
            tables.append(df)
        if not tables:
            raise SourceError("The demand forecast", "has too little recent data to work with")
        return pd.concat(tables, ignore_index=True)

    def demand_forecast(self, hours: int = 36, iso: str = "us48") -> pd.DataFrame:
        """
        Expected demand in the Lower 48 states, or in one main region, hour by hour.

        Columns: datetime (UTC, end of the hour), gw, low_gw, high_gw, hours_ahead, percent_of_record.
        The table starts right after the newest published hour, so its first rows can be hours that are
        over but not published yet. Those have hours_ahead below 0.
        """
        df = self._all()
        df = df[(df["iso"] == iso) & (df["hours_ahead"] <= hours)].reset_index(drop=True)
        for name in ("mw", "low_mw", "high_mw"):
            df[name.replace("mw", "gw")] = (df[name] / 1000).round(1)
        return df[["datetime", "gw", "low_gw", "high_gw", "hours_ahead", "percent_of_record"]]

    def outlook(self, hours: int = 48) -> pd.DataFrame:
        """
        The coming hours in the eight main regions, as a share of each region's record.

        Columns: iso, datetime (UTC, end of the hour), mw, low_mw, high_mw, percent_of_record, level, temp_f
        """
        df = self._all()
        df = df[df["iso"].isin(MAIN) & (df["hours_ahead"] > 0) & (df["hours_ahead"] <= hours)].copy()
        df["level"] = df["percent_of_record"].map(demand_level)
        temps, _ = self._market.model_weather(demand_model.DAYS + 4)
        warm = temps.stack().rename("temp_f").rename_axis(["datetime", "iso"]).reset_index()
        df = df.merge(warm, on=["datetime", "iso"], how="left")
        columns = ["iso", "datetime", "mw", "low_mw", "high_mw", "percent_of_record", "level", "temp_f"]
        return df[columns].sort_values(["iso", "datetime"]).reset_index(drop=True)
