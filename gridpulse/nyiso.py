"""New York ISO: 5-minute prices for the 11 load zones and 5-minute generation. No key needed.

Files: https://mis.nyiso.com/public/
"""

from __future__ import annotations

import datetime as dt
import io

import pandas as pd

from . import fuels, prices
from ._cache import Cache
from ._http import Source, SourceError, readable
from ._time import to_local, to_utc, utc_now
from .regions import REGIONS

PRICES_URL = "https://mis.nyiso.com/public/realtime/realtime_zone_lbmp.csv"
FUEL_URL = "https://mis.nyiso.com/public/csv/rtfuelmix/{day}rtfuelmix.csv"

# The file also has four outside areas (Hydro-Quebec, New England, Ontario, PJM), which are not New York
ZONES = {
    "WEST": "West (Buffalo)",
    "GENESE": "Genesee (Rochester)",
    "CENTRL": "Central (Syracuse)",
    "NORTH": "North (Plattsburgh)",
    "MHK VL": "Mohawk Valley (Utica)",
    "CAPITL": "Capital (Albany)",
    "HUD VL": "Hudson Valley",
    "MILLWD": "Millwood",
    "DUNWOD": "Dunwoodie (Yonkers)",
    "N.Y.C.": "New York City",
    "LONGIL": "Long Island",
}

FUELS = {
    "Dual Fuel": "NG",  # plants that can burn gas or oil. They run on gas unless it is scarce
    "Natural Gas": "NG",
    "Nuclear": "NUC",
    "Other Fossil Fuels": "OIL",  # New York's last coal plant closed in 2020
    "Other Renewables": "REN",
    "Wind": "WND",
    "Hydro": "WAT",
}

_prices_cache = Cache(ttl=60)
_generation_cache = Cache(ttl=120)


class NYISOClient(Source):
    name = "NYISO"

    def prices(self) -> pd.DataFrame:
        return _prices_cache.get("rt", readable(self.name, self._prices))

    def _prices(self) -> pd.DataFrame:
        df = pd.read_csv(io.BytesIO(self._http.get(PRICES_URL).content))
        df.columns = ["time", "name", "id", "lmp", "loss", "congestion"]
        df = df[df["name"].isin(list(ZONES))]
        out = pd.DataFrame(
            {
                "datetime": to_utc(df["time"], REGIONS["nyiso"].tz),
                "zone": df["name"].map(ZONES),
                "lmp": df["lmp"],
                "loss": df["loss"],
                # New York writes congestion with the opposite sign: minus means it makes power dearer
                "congestion": 0 - df["congestion"],  # and not just a minus, which turns 0 into -0
                "energy": df["lmp"] - df["loss"] + df["congestion"],
            }
        )
        return prices.table(out, "nyiso", "real-time, 5-min")

    def generation(self) -> pd.DataFrame:
        return _generation_cache.get("now", readable(self.name, self._generation))

    def _generation(self) -> pd.DataFrame:
        today = to_local(utc_now(), REGIONS["nyiso"].tz)
        for day in (today, today - dt.timedelta(days=1)):  # just after midnight, today's file isn't there yet
            try:
                df = pd.read_csv(io.BytesIO(self._http.get(FUEL_URL.format(day=f"{day:%Y%m%d}")).content))
            except SourceError as error:
                if error.status != 404:
                    raise
                continue
            if not df.empty:
                break
        else:
            raise SourceError("NYISO", "has no generation file for today")
        # The zone column says EST or EDT, which settles the hour that happens twice in autumn
        ahead = df["Time Zone"].map({"EST": 5, "EDT": 4})
        df["when"] = pd.to_datetime(df["Time Stamp"]) + pd.to_timedelta(ahead, unit="h")
        fuels_at = df.dropna(subset=["Gen MW"]).groupby("when")["Fuel Category"].nunique()
        last = df[df["when"] == fuels_at[fuels_at == fuels_at.max()].index.max()]  # the last time that is complete
        megawatts = [
            (FUELS.get(fuel, "OTH"), mw) for fuel, mw in zip(last["Fuel Category"], last["Gen MW"], strict=True)
        ]
        return fuels.reading("nyiso", last["when"].iloc[0], megawatts, "NYISO, 5-min")
