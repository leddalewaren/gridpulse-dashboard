"""Bonneville Power Administration (Pacific Northwest): 5-minute demand and generation. No key needed.

File: https://transmission.bpa.gov/business/operations/Wind/baltwg3.txt (Pacific time, last 7 days).
Bonneville is a federal power seller and has no market, so there are no prices.
"""

from __future__ import annotations

import io

import pandas as pd

from . import fuels
from ._cache import Cache
from ._http import Source, SourceError, readable
from ._time import to_utc
from .regions import REGIONS

URL = "https://transmission.bpa.gov/business/operations/Wind/baltwg3.txt"

# VER means variable energy resources, which is wind and solar together
FUELS = {"VER": "VER", "Hydro": "WAT", "Fossil/Biomass": "FOS", "Nuclear": "NUC"}

_cache = Cache(ttl=120)


class BPAClient(Source):
    name = "BPA"

    def latest(self) -> dict:
        """The newest reading in MW: datetime, Load, VER, Hydro, Fossil/Biomass, Nuclear, Interchange.

        Interchange is what flows out to the neighbours. Negative means power flows in.
        """
        return _cache.get("now", readable(self.name, self._latest))

    def _latest(self) -> dict:
        text = self._http.get(URL).text
        start = text.find("Date/Time")
        df = pd.read_csv(io.StringIO(text[start:]), sep="\t") if start >= 0 else pd.DataFrame()
        df.columns = [column.strip() for column in df.columns]
        # The rest of today is already in the file, as rows without numbers
        if "Hydro" not in df or (df := df.dropna(subset=["Load", *FUELS])).empty:
            raise SourceError("BPA", "sent no data")
        df["datetime"] = to_utc(df["Date/Time"], REGIONS["bpa"].tz)
        return df.loc[df["datetime"].idxmax()].drop("Date/Time").to_dict()

    def generation(self) -> pd.DataFrame:
        now = self.latest()
        megawatts = readable(self.name, lambda: [(code, now[c]) for c, code in FUELS.items()])()
        imports = -now.get("Interchange", float("nan"))
        return fuels.reading("bpa", now["datetime"], megawatts, "BPA, 5-min", demand=now["Load"], net_imports=imports)
