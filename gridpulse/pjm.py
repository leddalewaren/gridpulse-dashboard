"""PJM (Mid-Atlantic and Ohio Valley): hourly prices by zone. Needs a free key.

Make an account at https://dataminer2.pjm.com/, copy the subscription key and set PJM_API_KEY in .env.

PJM checks each day's prices and publishes them on the next business day. So the newest price here is from
yesterday at best, and from Thursday or Friday on a Monday morning.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from . import prices
from ._cache import Cache
from ._http import Source, SourceError, readable
from ._time import to_local, to_utc, utc_now
from .regions import REGIONS

URL = "https://api.pjm.com/api/v1/rt_hrl_lmps"
DAYS_BACK = 6  # far enough for Thanksgiving weekend, and within PJM's limit of 6 requests a minute

# PJM names its zones after the utilities
ZONES = {
    "AECO": "Atlantic City Electric (NJ)",
    "AEP": "AEP (OH, WV, IN, VA)",
    "APS": "Allegheny Power (WV, PA, MD)",
    "ATSI": "FirstEnergy Ohio",
    "BGE": "Baltimore (MD)",
    "COMED": "Chicago (IL)",
    "DAY": "Dayton (OH)",
    "DEOK": "Cincinnati (OH, KY)",
    "DOM": "Dominion (VA)",
    "DPL": "Delmarva (DE, MD)",
    "DUQ": "Pittsburgh (PA)",
    "EKPC": "East Kentucky",
    "JCPL": "Central New Jersey",
    "METED": "Reading and York (PA)",
    "OVEC": "Ohio Valley Electric",
    "PECO": "Philadelphia (PA)",
    "PENELEC": "Northern Pennsylvania",
    "PEPCO": "Washington DC (DC, MD)",
    "PPL": "Allentown and Scranton (PA)",
    "PSEG": "Newark (NJ)",
    "RECO": "Rockland Electric (NJ)",
}

_prices_cache = Cache(ttl=1800, keep=24 * 3600)


class PJMClient(Source):
    name = "PJM"

    def __init__(self, api_key: str):
        headers = {"Ocp-Apim-Subscription-Key": api_key, "Accept": "application/json"}
        super().__init__(headers=headers, follow_redirects=False)

    def prices(self) -> pd.DataFrame:
        return _prices_cache.get("rt", readable(self.name, self._prices))

    def _day(self, day: dt.date) -> pd.DataFrame:
        params = {"startRow": 1, "rowCount": 5000, "datetime_beginning_ept": day.isoformat(), "type": "ZONE"}
        try:
            return pd.DataFrame(self._http.get(URL, params=params).json().get("items") or [])
        except SourceError as error:
            if error.status in (401, 403):
                raise SourceError("PJM", "refused PJM_API_KEY", error.status) from None
            raise

    def _prices(self) -> pd.DataFrame:
        today = to_local(utc_now(), REGIONS["pjm"].tz).date()
        for back in range(1, DAYS_BACK + 1):
            df = self._day(today - dt.timedelta(days=back))
            if not df.empty:
                break
        else:
            raise SourceError("PJM", f"has published no prices for the last {DAYS_BACK} days")
        df["begin"] = pd.to_datetime(df["datetime_beginning_ept"])
        df = df[(df["begin"] == df["begin"].max()) & df["pnode_name"].isin(list(ZONES))]
        if "version_nbr" in df:  # PJM corrects a price by publishing a second version of it
            df = df.sort_values("version_nbr", ascending=False)
        df = df.drop_duplicates("pnode_name")
        out = pd.DataFrame(
            {
                "datetime": to_utc(df["begin"], REGIONS["pjm"].tz) + pd.Timedelta(hours=1),
                "zone": df["pnode_name"].map(ZONES),
                "lmp": df["total_lmp_rt"],
                "energy": df["system_energy_price_rt"],
                "congestion": df["congestion_price_rt"],
                "loss": df["marginal_loss_price_rt"],
            }
        )
        return prices.table(out, "pjm", "real-time, hourly, verified")
