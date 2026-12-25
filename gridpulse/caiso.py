"""California ISO: 5-minute and day-ahead prices at the three trading hubs, 5-minute generation and demand. No key
needed.

Prices:                https://oasis.caiso.com (reports PRC_INTVL_LMP for market RTM and PRC_LMP for market DAM)
Generation and demand: the files behind https://www.caiso.com/todays-outlook, for now and for each day since 2018
"""

from __future__ import annotations

import datetime as dt
import io
import logging
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import day_ahead, fuels, prices
from ._cache import Cache
from ._http import Source, SourceError, readable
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

# "Imports" is power made elsewhere, so it is not in this list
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
_settled_cache = Cache(ttl=60)  # so that two days are one request
_generation_cache = Cache(ttl=120)
_day_cache = Cache(ttl=300, patience=3)  # today and yesterday. All other regions wait for this demand
_past_cache = Cache(ttl=7 * 86400, keep=30 * 86400)  # the days before, which don't change any more
log = logging.getLogger("gridpulse")


class CAISOClient(Source):
    name = "CAISO"

    def __init__(self):
        super().__init__()
        self._turn, self._free_at = threading.Lock(), 0.0  # for `_oasis`

    def prices(self) -> pd.DataFrame:
        return _prices_cache.get("rt", readable(self.name, self._prices))

    def _prices(self) -> pd.DataFrame:
        now = utc_now()
        df = self._oasis("PRC_INTVL_LMP", "RTM", 3, now - dt.timedelta(hours=1), now + dt.timedelta(minutes=10))
        # Prices come out a few minutes ahead. Take the newest interval that is over, like in the other markets
        over = None if df is None else df[df["datetime"] <= now]
        if over is None or over.empty:
            raise SourceError("CAISO", "sent no prices")
        return prices.table(over[over["datetime"] == over["datetime"].max()], "caiso", "real-time, 5-min")

    def day_ahead(self, day: dt.date) -> pd.DataFrame:
        return day_ahead.one_day("caiso", day, self._day_ahead)

    def _day_ahead(self, day: dt.date) -> pd.DataFrame | None:
        first = min(day, day_ahead.days("caiso")[0])
        begin = day_ahead.hours("caiso", first)[0] - day_ahead.HOUR
        end = day_ahead.hours("caiso", first + dt.timedelta(days=1))[-1]
        df = _settled_cache.get(first, lambda: self._oasis("PRC_LMP", "DAM", 12, begin, end))
        return None if df is None else df[df["datetime"].isin(day_ahead.hours("caiso", day))]

    def _oasis(
        self, report: str, market: str, version: int, first: dt.datetime, last: dt.datetime
    ) -> pd.DataFrame | None:
        """The hubs' prices between two UTC times, from the operator's price server. None if it has none for then."""
        with self._turn:  # it turns away whoever comes back within five seconds
            time.sleep(max(0, self._free_at - time.monotonic()))
            self._free_at = time.monotonic() + 5
        clock = "%Y%m%dT%H:%M-0000"
        answer = self._http.get(
            PRICES_URL,
            params={
                "queryname": report,
                "market_run_id": market,
                "node": ",".join(HUBS),
                "startdatetime": first.strftime(clock),
                "enddatetime": last.strftime(clock),
                "version": version,
                "resultformat": 6,  # CSV in a zip
            },
        )
        try:
            with zipfile.ZipFile(io.BytesIO(answer.content)) as files:
                name = files.namelist()[0]
                content = files.read(name)
        except zipfile.BadZipFile:
            raise SourceError("CAISO", "sent no prices") from None
        if not name.endswith(".csv"):  # a note in XML
            if b"No data returned" in content:
                return None
            raise SourceError("CAISO", "sent no prices")
        raw = pd.read_csv(io.BytesIO(content)).rename(columns={"MW": "VALUE"})  # so the day-ahead report calls dollars
        wide = raw.pivot_table(index=["INTERVALENDTIME_GMT", "NODE"], columns="LMP_TYPE", values="VALUE").reset_index()
        when = pd.to_datetime(wide["INTERVALENDTIME_GMT"], utc=True).dt.tz_localize(None)
        return wide.rename(columns=PARTS).assign(datetime=when, zone=wide["NODE"].map(HUBS))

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
        megawatts = [(FUELS.get(name, "OTH"), mw) for name, mw in df.loc[clock].items() if name != "Imports"]
        used = optional(readable(self.name, lambda: self._used_at(clock))) or {}
        beside = {"demand": used.get(DEMAND), "net_load": used.get(NET), "net_imports": df.loc[clock].get("Imports")}
        return fuels.reading("caiso", when, megawatts, "CAISO, 5-min", **beside)

    def _used_at(self, clock: str) -> dict | None:
        """Demand at this time, if it is among the newest. An older line with this time would be from the day before."""
        return self._outlook("current", "netdemand").sort_index().tail(3).to_dict("index").get(clock)

    def generation_history(self, first: dt.datetime, last: dt.datetime) -> pd.DataFrame:
        """
        The same for every hour between two UTC times, as averages. Each time is the end of its hour.

        EIA has these hours too, but a day late and with less in them. For the one to 2 PM on December 23, 2026, it had
        16.5 GW of solar and 2.0 of wind, and the operator 18.6 and 2.7. EIA's batteries match the operator's
        stand-alone ones, so what is missing seems to be the hybrid plants.
        """
        hours = self._hours("fuelsource", first, last)
        if hours.empty:
            raise SourceError("CAISO", "sent no generation data")
        made = hours.drop(columns="Imports", errors="ignore").rename(columns=lambda name: FUELS.get(name, "OTH"))
        rows = made.T.groupby(level=0).sum().T.melt(ignore_index=False, var_name="fuel_code", value_name="mwh")
        used, unknown = self._hours("netdemand", first, last), float("nan")
        rows["demand_mw"], rows["net_load_mw"] = used.get(DEMAND, unknown), used.get(NET, unknown)
        rows["net_imports_mw"] = hours.get("Imports", unknown)
        return fuels.table(rows.rename_axis("datetime").reset_index().assign(iso="caiso"), "CAISO, hourly averages")

    def demand(self, first: dt.datetime, last: dt.datetime) -> pd.Series:
        """
        Average demand in MW for every hour between two UTC times. Each time is the end of its hour.

        This is the demand of the operator's daily page, which leaves out what batteries take in. EIA's demand and the
        operator's records count that too, and at noon it is a third of the whole: they had 29.6 GW on December 23,
        2026, when the state used 18.9.
        """
        hours = self._hours("netdemand", first, last)
        if hours.empty:
            raise SourceError("CAISO", "sent no demand")
        return hours[DEMAND]

    def _hours(self, name: str, first: dt.datetime, last: dt.datetime) -> pd.DataFrame:
        """Hourly averages of a 5-minute file between two UTC times, by the end of the hour."""
        tz = REGIONS["caiso"].tz
        begin, end = to_local(first, tz).date(), min(to_local(last, tz).date(), to_local(utc_now(), tz).date())
        days = [begin + dt.timedelta(days=n) for n in range((end - begin).days + 1)]
        with ThreadPoolExecutor(max_workers=6) as pool:
            found = [hours for hours in pool.map(lambda day: self._hours_of_day(name, day), days) if len(hours)]
        if not found:
            return pd.DataFrame()
        hours = pd.concat(found)
        return hours[~hours.index.duplicated()].sort_index()[pd.Timestamp(first) : pd.Timestamp(last)]

    def _hours_of_day(self, name: str, day: dt.date) -> pd.DataFrame:
        """The same for one local day. Empty if the file is missing, so that one bad day doesn't cost the rest."""

        def fetch() -> pd.DataFrame:
            df = self._outlook(f"history/{day:%Y%m%d}", name)
            # When the clocks go back, the file has the hour from 1 to 2 AM only once, and it is the first of the two
            local = pd.to_datetime(f"{day:%Y-%m-%d} " + df.index)
            utc = local.tz_localize(REGIONS["caiso"].tz, ambiguous=[True] * len(df), nonexistent="shift_forward")
            hours = df.groupby(utc.tz_convert("UTC").tz_localize(None).floor("h") + pd.Timedelta(hours=1))
            return hours.mean()[hours.size() >= 10]  # an hour has 12 readings, and one that isn't over has fewer

        recent = (to_local(utc_now(), REGIONS["caiso"].tz).date() - day).days < 2
        try:
            return (_day_cache if recent else _past_cache).get((name, day), readable(self.name, fetch))
        except SourceError as error:
            log.warning("%s of %s: %s", name, day, error)
            return pd.DataFrame()

    def _outlook(self, folder: str, name: str) -> pd.DataFrame:
        """One of the 5-minute files by clock time, without the lines that are empty or half filled."""
        df = pd.read_csv(io.BytesIO(self._http.get(OUTLOOK_URL.format(folder, name)).content))
        df = df.drop_duplicates("Time").set_index("Time").apply(pd.to_numeric, errors="coerce")
        df = df.rename(columns=str.capitalize)  # "Natural Gas" was "Natural gas" in the first years
        readings = df[df.columns.intersection([*FUELS, DEMAND])]
        return df[readings.notna().all(axis=1) & (readings.sum(axis=1) > 0)]
