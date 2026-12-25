"""Bonneville Power Administration (Pacific Northwest): 5-minute demand and generation. No key needed.

File: https://transmission.bpa.gov/business/operations/Wind/baltwg3.txt (Pacific time, last 7 days).
Bonneville is a federal power seller without a market of its own. It takes part in California's Western Energy
Imbalance Market, whose prices are not in GridPulse.
"""

from __future__ import annotations

import datetime as dt
import io

import pandas as pd

from . import fuels
from ._cache import Cache
from ._http import Source, readable
from ._readings import averages, by_code
from ._time import to_utc
from .regions import REGIONS

URL = "https://transmission.bpa.gov/business/operations/Wind/baltwg3.txt"

# VER means variable energy resources, which is wind and solar together
FUELS = {"VER": "VER", "Hydro": "WAT", "Fossil/Biomass": "FOS", "Nuclear": "NUC"}

_cache = Cache(ttl=120)


class BPAClient(Source):
    name = "BPA"

    def generation(self) -> pd.DataFrame:
        return fuels.tabulate(self._readings().tail(1), "bpa", self.name, "5-min")

    def generation_history(self, first: dt.datetime, last: dt.datetime) -> pd.DataFrame:
        """The same as hourly averages between two UTC times. The file has a week."""
        return fuels.tabulate(averages(self._readings())[first:last], "bpa", self.name, "hourly averages")

    def _readings(self) -> pd.DataFrame:
        def read() -> pd.DataFrame:
            text = self._http.get(URL).text
            df = pd.read_csv(io.StringIO(text[text.index("Date/Time") :]), sep="\t").rename(columns=str.strip)
            df.index = to_utc(df["Date/Time"], REGIONS["bpa"].tz)
            # Interchange is what flows out. The rest of today is in the file as well, as rows without numbers
            beside = {"demand_mw": df["Load"], "net_imports_mw": -df["Interchange"]}
            return by_code(df[[*FUELS]].assign(**beside), FUELS)

        return _cache.get("week", readable(self.name, read))
