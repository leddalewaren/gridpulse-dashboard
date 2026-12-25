"""Southwest Power Pool (Great Plains): 5-minute and day-ahead prices and 5-minute generation. No key needed.

Public files: https://portal.spp.org/
"""

from __future__ import annotations

import datetime as dt
import io

import pandas as pd

from . import day_ahead, fuels, prices
from ._cache import Cache
from ._http import Source, SourceError, readable

PRICES_URL = "https://portal.spp.org/file-browser-api/download/{folder}"
NEWEST_FILE = "/RTBM-LMP-SL-latestInterval.csv"
# 4 MB. The operator's price map has the hubs alone, but three hours later
DAY_AHEAD_FILE = "/{day:%Y/%m}/By_Day/DA-LMP-SL-{day:%Y%m%d}0100.csv"
FUEL_URL = "https://portal.spp.org/chart-api/gen-mix/asFile"

# The file has about a thousand places. These are the market's own hubs. The West hub is new: in April
# 2026 SPP's market took in parts of the Rocky Mountain states.
HUBS = {
    "SPPNORTH_HUB": "North Hub",
    "SPPSOUTH_HUB": "South Hub",
    "SWPW_HUB": prices.SPP_WEST,
}

FUELS = {
    "Coal": "COL",
    "Diesel Fuel Oil": "OIL",
    "Hydro": "WAT",
    "Natural Gas": "NG",
    "Nuclear": "NUC",
    "Solar": "SUN",
    "Waste Disposal Services": "BIO",
    "Wind": "WND",
    "Waste Heat": "OTH",
    "Energy Storage": "BAT",
    "Other": "OTH",
}

_prices_cache = Cache(ttl=120)
_generation_cache = Cache(ttl=120)


class SPPClient(Source):
    name = "SPP"

    def prices(self) -> pd.DataFrame:
        return _prices_cache.get("rt", readable(self.name, self._prices))

    def _prices(self) -> pd.DataFrame:
        return prices.table(self._hubs("rtbm-lmp-by-location", NEWEST_FILE), "spp", "real-time, 5-min")

    def day_ahead(self, day: dt.date) -> pd.DataFrame:
        return day_ahead.one_day("spp", day, self._day_ahead)

    def _day_ahead(self, day: dt.date) -> pd.DataFrame:
        return self._hubs("da-lmp-by-settlement-location", DAY_AHEAD_FILE.format(day=day))

    def _hubs(self, folder: str, path: str) -> pd.DataFrame:
        df = pd.read_csv(io.BytesIO(self._http.get(PRICES_URL.format(folder=folder), params={"path": path}).content))
        if "Settlement Location" not in df:
            raise SourceError("SPP", "sent no prices")
        df = df[df["Settlement Location"].isin(list(HUBS))]
        return pd.DataFrame(
            {
                # No fixed format: "11/01/2026 06:00:00" was "11/1/2026 6:00" in the day-ahead file of that day
                "datetime": pd.to_datetime(df["GMTIntervalEnd"]),
                "zone": df["Settlement Location"].map(HUBS),
                "lmp": df["LMP"],
                "energy": df["MEC"],
                "congestion": df["MCC"],
                "loss": df["MLC"],
            }
        )

    def generation(self) -> pd.DataFrame:
        return _generation_cache.get("now", readable(self.name, self._generation))

    def _generation(self) -> pd.DataFrame:
        df = pd.read_csv(io.BytesIO(self._http.get(FUEL_URL).content))
        # "SPP" is the original region, the one EIA's demand figures are for. The new West is "SWPW".
        df = df[df["BAA"] == "SPP"] if "BAA" in df else df
        if df.empty or "GMT MKT Interval" not in df:
            raise SourceError("SPP", "sent no generation data")
        df = df.dropna(subset=[c for c in FUELS if c in df])  # the last line can be half filled
        row = df.loc[pd.to_datetime(df["GMT MKT Interval"], utc=True).idxmax()]
        when = pd.to_datetime(row["GMT MKT Interval"], utc=True).tz_localize(None)
        return fuels.reading(
            "spp",
            when,
            [(FUELS.get(c, "OTH"), row[c]) for c in df.columns if c not in ("GMT MKT Interval", "BAA", "Load")],
            "SPP, 5-min",
            demand=row.get("Load"),
        )
