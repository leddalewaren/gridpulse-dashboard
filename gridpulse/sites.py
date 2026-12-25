"""What matters when someone looks for a place to put a data center: heat, neighbours and the price of power.

- Heat decides how much power goes into cooling. NOAA's Climate Prediction Center publishes daily cooling and
  heating degree days for each state, weighted by where people live.
- Where data centers are today comes from a list stored with the code (see scripts/data_centers.py).
- What industry pays for power is in `GridPulse.retail_prices`, from EIA.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from ._cache import Cache
from ._http import Source, SourceError, readable
from ._time import utc_now
from .states import STATE_NAMES

NOAA = "https://ftp.cpc.ncep.noaa.gov/htdocs/degree_days/weighted/daily_data/{year}/StatesCONUS.{kind}.txt"
DATA_CENTERS = Path(__file__).with_name("data") / "data_centers.csv"

_degree_days_cache = Cache(ttl=24 * 3600, keep=30 * 86400, retry=300)


class SitesClient(Source):
    name = "NOAA"

    def degree_days(self) -> pd.DataFrame:
        """
        Cooling and heating degree days of the last 365 days, for the 48 states of the mainland.

        A day with an average of 75°F counts as 10 cooling degree days, because the base is 65°F. More of
        them means more air conditioning. Columns: state, state_name, cooling, heating, until (last day)
        """
        return _degree_days_cache.get("year", readable(self.name, self._degree_days))

    def _daily(self, kind: str, year: int) -> pd.DataFrame:
        """One row per day, one column per state."""
        lines = self._http.get(NOAA.format(year=year, kind=kind)).text.splitlines()
        table = [line.split("|") for line in lines if "|" in line]
        if not table or table[0][0] != "Region":
            raise SourceError("NOAA", "sent a degree day file in a new layout")
        days = pd.to_datetime(table[0][1:], format="%Y%m%d")
        columns = {row[0]: pd.to_numeric(pd.Series(row[1:], index=days), errors="coerce") for row in table[1:]}
        return pd.DataFrame(columns)

    def _degree_days(self) -> pd.DataFrame:
        year = utc_now().year
        kinds = {"cooling": "Cooling", "heating": "Heating"}
        questions = [(kind, y) for kind in kinds.values() for y in (year - 1, year)]

        def read(question):
            try:
                return self._daily(*question)
            except SourceError as error:
                if error.status == 404 and question[1] == year:  # the first days of January
                    return pd.DataFrame()
                raise

        with ThreadPoolExecutor(max_workers=4) as pool:
            answers = dict(zip(questions, pool.map(read, questions), strict=True))
        out = {}
        for name, kind in kinds.items():
            days = pd.concat([answers[kind, year - 1], answers[kind, year]]).dropna(how="all").sort_index()
            out[name] = days.iloc[-365:].sum().round().astype(int)
        df = pd.DataFrame(out).rename_axis("state").reset_index()
        df.insert(1, "state_name", df["state"].map(STATE_NAMES))
        return df.assign(until=days.index[-1])

    @staticmethod
    def data_centers() -> pd.DataFrame:
        """Data centers by county: state, county, lat, lon, data_centers, floor_million_sqft. Most first."""
        return pd.read_csv(DATA_CENTERS, comment="#")
