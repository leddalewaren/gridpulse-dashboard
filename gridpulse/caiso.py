"""California ISO: 5-minute prices at the three trading hubs, 5-minute generation and demand. No key needed.

Prices:                https://oasis.caiso.com (report PRC_INTVL_LMP, market RTM)
Generation and demand: the files behind https://www.caiso.com/todays-outlook, for now and for each day since 2018
"""

from __future__ import annotations

import datetime as dt
import io
import zipfile

import pandas as pd

from . import fuels, prices
from ._cache import Cache
from ._http import Source, SourceError, readable
from ._readings import averages, by_code, of_days
from ._time import to_local, to_utc, utc_now
from ._together import optional
from .regions import REGIONS

PRICES_URL = "https://oasis.caiso.com/oasisapi/SingleZip"
OUTLOOK_URL = "https://www.caiso.com/outlook/{}/{}.csv"  # "current" or "history/20261224". Today is in both

HUBS = {
    "TH_NP15_GEN-APND": "NP15 (Northern California)",
    "TH_ZP26_GEN-APND": "ZP26 (Central California)",
    "TH_SP15_GEN-APND": "SP15 (Southern California)",
}
PARTS = {"LMP": "lmp", "MCE": "energy", "MCC": "congestion", "MCL": "loss"}

FUELS = {
    "Solar": "SUN",
    "Wind": "WND",
    "Geothermal": "GEO",
    "Biomass": "BIO",
    "Biogas": "BIO",
    "Small hydro": "SHY",
    "Large hydro": "LHY",
    "Coal": "COL",
    "Nuclear": "NUC",
    "Natural gas": "NG",
    "Batteries": "BAT",
    "Other": "OTH",
}
DEMAND, NET = "Current demand", "Net demand"  # both without what batteries take in

_prices_cache = Cache(ttl=120)  # OASIS turns away callers who come back within seconds
_generation_cache = Cache(ttl=120)


class CAISOClient(Source):
    name = "CAISO"

    def prices(self) -> pd.DataFrame:
        return _prices_cache.get("rt", readable(self.name, self._prices))

    def _prices(self) -> pd.DataFrame:
        clock = "%Y%m%dT%H:%M-0000"
        answer = self._http.get(
            PRICES_URL,
            params={
                "queryname": "PRC_INTVL_LMP",
                "market_run_id": "RTM",
                "node": ",".join(HUBS),
                "startdatetime": (utc_now() - dt.timedelta(hours=1)).strftime(clock),
                "enddatetime": (utc_now() + dt.timedelta(minutes=10)).strftime(clock),
                "version": 3,
                "resultformat": 6,  # CSV in a zip
            },
        )
        try:
            with zipfile.ZipFile(io.BytesIO(answer.content)) as files:
                name = next(n for n in files.namelist() if n.endswith(".csv"))
                raw = pd.read_csv(files.open(name))
        except (zipfile.BadZipFile, StopIteration):
            raise SourceError("CAISO", "sent no prices") from None  # a busy or empty OASIS sends a note in XML
        wide = raw.pivot_table(index=["INTERVALENDTIME_GMT", "NODE"], columns="LMP_TYPE", values="VALUE").reset_index()
        wide["datetime"] = pd.to_datetime(wide["INTERVALENDTIME_GMT"], utc=True).dt.tz_localize(None)
        # Prices come out a few minutes ahead. Take the newest interval that is over, like in the other markets
        over = wide[wide["datetime"] <= utc_now()]
        if over.empty:
            raise SourceError("CAISO", "sent no prices")
        wide = over[over["datetime"] == over["datetime"].max()].rename(columns=PARTS)
        wide["zone"] = wide["NODE"].map(HUBS)
        return prices.table(wide, "caiso", "real-time, 5-min")

    def generation(self) -> pd.DataFrame:
        return _generation_cache.get("now", readable(self.name, self._generation))

    def _generation(self) -> pd.DataFrame:
        df = self._outlook("current", "fuelsource")
        if df.empty:
            raise SourceError("CAISO", "sent no generation data")
        tz, clock = REGIONS["caiso"].tz, df.index.max()
        # The file gives the time but not the day. Around midnight it can still be yesterday's file.
        today = to_local(utc_now(), tz)
        for day in (today, today - dt.timedelta(days=1)):
            when = to_utc([f"{day:%Y-%m-%d} {clock}"], tz)[0]
            if when <= utc_now() + dt.timedelta(minutes=15):
                break
        now = by_code(df.loc[[clock]].set_axis([when]), FUELS)
        used = optional(readable(self.name, lambda: self._used_at(clock))) or {}
        now = now.assign(demand_mw=used.get(DEMAND), net_load_mw=used.get(NET))
        return fuels.tabulate(now, "caiso", self.name, "5-min")

    def _used_at(self, clock: str) -> dict | None:
        """Demand at this time, if it is among the newest. An older line with this time would be from the day before."""
        return self._outlook("current", "netdemand").sort_index().tail(3).to_dict("index").get(clock)

    def generation_history(self, first: dt.datetime, last: dt.datetime) -> pd.DataFrame:
        """
        The same for every hour between two UTC times, as averages. Each time is the end of its hour.

        EIA has these hours too, but a day late and with less in them. For the one to 2 PM on December 23, 2026, it had
        16.5 GW of solar and 2.0 of wind, and the operator 18.6 and 2.8. EIA's batteries match the operator's
        stand-alone ones, so what is missing seems to be the hybrid plants.
        """
        hours = averages(by_code(self._days("fuelsource", first, last), FUELS))[first:last]
        used = optional(readable(self.name, lambda: averages(self._days("netdemand", first, last))[[DEMAND, NET]]), 10)
        if used is not None:
            hours = hours.assign(demand_mw=used[DEMAND], net_load_mw=used[NET])
        return fuels.tabulate(hours, "caiso", self.name, "hourly averages")

    def demand(self, first: dt.datetime, last: dt.datetime) -> pd.Series:
        """
        Average demand in MW for every hour between two UTC times. Each time is the end of its hour.

        This is the demand of the operator's daily page, which leaves out what batteries take in. EIA's demand and the
        operator's records count that too, and at noon it is a third of the whole: they had 29.6 GW on December 23,
        2026, when the state used 18.9.
        """
        return averages(self._days("netdemand", first, last))[first:last][DEMAND]

    def _days(self, name: str, first: dt.datetime, last: dt.datetime) -> pd.DataFrame:
        """A five-minute file for all days from one UTC time to another, by UTC time."""
        tz = REGIONS["caiso"].tz

        def read(day: dt.date) -> pd.DataFrame:
            df = self._outlook(f"history/{day:%Y%m%d}", name)
            # When the clocks go back, the file has the hour from 1 to 2 AM only once, and it is the first of the two
            local = pd.to_datetime(f"{day:%Y-%m-%d} " + df.index)
            utc = local.tz_localize(tz, ambiguous=[True] * len(df), nonexistent="shift_forward").tz_convert("UTC")
            return df.set_axis(utc.tz_localize(None))

        return of_days(self.name, name, tz, first, last, read)

    def _outlook(self, folder: str, name: str) -> pd.DataFrame:
        """One of the 5-minute files by clock time, without the lines that are empty or half filled."""
        df = pd.read_csv(io.BytesIO(self._http.get(OUTLOOK_URL.format(folder, name)).content))
        df = df.drop_duplicates("Time").set_index("Time").apply(pd.to_numeric, errors="coerce")
        df = df.rename(columns=str.capitalize)  # "Natural Gas" was "Natural gas" in the first years
        readings = df[df.columns.intersection([*FUELS, DEMAND])]
        df = df[readings.notna().all(axis=1) & (readings.sum(axis=1) > 0)]
        return df.rename(columns={"Imports": "net_imports_mw"})  # power made elsewhere
