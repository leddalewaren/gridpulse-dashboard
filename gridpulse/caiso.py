"""California ISO: 5-minute prices at the three trading hubs, 5-minute generation and demand. No key needed.

Prices:     https://oasis.caiso.com (report PRC_INTVL_LMP, market RTM)
Generation: the file behind https://www.caiso.com/todays-outlook/supply
Demand:     the files behind https://www.caiso.com/todays-outlook, one for each day since 2018
"""

from __future__ import annotations

import datetime as dt
import io
import logging
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import fuels, prices
from ._cache import Cache
from ._http import Source, SourceError, readable
from ._time import to_local, to_utc, utc_now
from .regions import REGIONS

PRICES_URL = "https://oasis.caiso.com/oasisapi/SingleZip"
FUEL_URL = "https://www.caiso.com/outlook/current/fuelsource.csv"
DEMAND_URL = "https://www.caiso.com/outlook/history/{:%Y%m%d}/demand.csv"  # today's is there too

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
    "Small hydro": "WAT",
    "Large Hydro": "WAT",
    "Coal": "COL",
    "Nuclear": "NUC",
    "Natural Gas": "NG",
    "Batteries": "BAT",
    "Other": "OTH",
}

_prices_cache = Cache(ttl=120)  # OASIS turns away callers who come back within seconds
_generation_cache = Cache(ttl=120)
_day_cache = Cache(ttl=300, patience=3)  # demand of today and yesterday, which all other regions wait for
_past_cache = Cache(ttl=7 * 86400, keep=30 * 86400)  # demand of the days before, which doesn't change any more
log = logging.getLogger("gridpulse")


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
        df = pd.read_csv(io.BytesIO(self._http.get(FUEL_URL).content))
        df = df.dropna(subset=[c for c in FUELS if c in df])  # the last lines can be half filled
        if df.empty:
            raise SourceError("CAISO", "sent no generation data")
        tz = REGIONS["caiso"].tz
        row = df.loc[pd.to_datetime(df["Time"], format="%H:%M").idxmax()]
        # The file gives the time but not the day. Around midnight it can still be yesterday's file.
        today = to_local(utc_now(), tz)
        for day in (today, today - dt.timedelta(days=1)):
            when = to_utc([f"{day:%Y-%m-%d} {row['Time']}"], tz)[0]
            if when <= utc_now() + dt.timedelta(minutes=15):
                break
        megawatts = [(FUELS.get(c, "OTH"), row[c]) for c in df.columns if c not in ("Time", "Imports")]
        return fuels.reading("caiso", when, megawatts, "CAISO, 5-min")

    def demand(self, first: dt.datetime, last: dt.datetime) -> pd.Series:
        """
        Average demand in MW for every hour between two UTC times. Each time is the end of its hour.

        This is the demand of the operator's daily page, which leaves out what batteries take in. EIA's demand and the
        operator's records count that too, and at noon it is a third of the whole: they had 29.6 GW on December 23,
        2026, when the state used 18.9.
        """
        tz = REGIONS["caiso"].tz
        begin, end = to_local(first, tz).date(), min(to_local(last, tz).date(), to_local(utc_now(), tz).date())
        days = [begin + dt.timedelta(days=n) for n in range((end - begin).days + 1)]
        with ThreadPoolExecutor(max_workers=6) as pool:
            found = list(pool.map(self._demand_of_day, days))
        if not any(len(day) for day in found):
            raise SourceError("CAISO", "sent no demand")
        hours = pd.concat(found).set_index("datetime")["mw"]
        return hours[~hours.index.duplicated()].sort_index()[pd.Timestamp(first) : pd.Timestamp(last)]

    def _demand_of_day(self, day: dt.date) -> pd.DataFrame:
        """Hourly averages of one local day. Empty if the file is missing, so that one bad day doesn't cost the rest."""
        nothing = pd.DataFrame({"datetime": pd.Series(dtype="datetime64[ns]"), "mw": pd.Series(dtype=float)})

        def fetch() -> pd.DataFrame:
            df = pd.read_csv(io.BytesIO(self._http.get(DEMAND_URL.format(day)).content))
            df["mw"] = pd.to_numeric(df["Current demand"], errors="coerce")
            df = df[df["mw"] > 0].drop_duplicates("Time")  # the hours to come are empty
            # When the clocks go back, the file has the hour from 1 to 2 AM only once, and it is the first of the two
            local = pd.to_datetime(f"{day:%Y-%m-%d} " + df["Time"])
            utc = local.dt.tz_localize(REGIONS["caiso"].tz, ambiguous=[True] * len(df), nonexistent="shift_forward")
            df["datetime"] = utc.dt.tz_convert("UTC").dt.tz_localize(None)
            hours = df.dropna(subset=["datetime"]).groupby(df["datetime"].dt.floor("h"))["mw"].agg(["mean", "size"])
            hours = hours[hours["size"] >= 10]["mean"]  # an hour has 12 readings, and one that isn't over has fewer
            return pd.DataFrame({"datetime": hours.index + pd.Timedelta(hours=1), "mw": hours.to_numpy()})

        recent = (to_local(utc_now(), REGIONS["caiso"].tz).date() - day).days < 2
        try:
            return (_day_cache if recent else _past_cache).get(day, readable(self.name, fetch))
        except SourceError as error:
            log.warning("Demand of %s: %s", day, error)
            return nothing
