"""ISO New England: 5-minute prices for the eight load zones. Needs a free account.

Register at https://webservices.iso-ne.com/ and set ISONE_USERNAME and ISONE_PASSWORD in .env.
"""

from __future__ import annotations

import pandas as pd

from . import prices
from ._cache import Cache
from ._http import Source, SourceError, readable

URL = "https://webservices.iso-ne.com/api/v1.1/fiveminutelmp/current"

ZONES = {
    ".Z.MAINE": "Maine",
    ".Z.NEWHAMPSHIRE": "New Hampshire",
    ".Z.VERMONT": "Vermont",
    ".Z.CONNECTICUT": "Connecticut",
    ".Z.RHODEISLAND": "Rhode Island",
    ".Z.SEMASS": "Southeast Massachusetts",
    ".Z.WCMASS": "West and Central Massachusetts",
    ".Z.NEMASSBOST": "Northeast Massachusetts and Boston",
}

_prices_cache = Cache(ttl=60)


class ISONEClient(Source):
    name = "ISO-NE"

    def __init__(self, username: str, password: str):
        super().__init__(auth=(username, password), headers={"Accept": "application/json"})

    def prices(self) -> pd.DataFrame:
        return _prices_cache.get("rt", readable(self.name, self._prices))

    def _prices(self) -> pd.DataFrame:
        try:
            rows = self._http.get(URL).json().get("FiveMinLmps", {}).get("FiveMinLmp", [])
        except SourceError as error:
            if error.status in (401, 403):
                raise SourceError("ISO-NE", "refused the username or password in .env", error.status) from None
            raise
        out = [
            {
                "datetime": pd.to_datetime(row["BeginDate"], utc=True).tz_localize(None) + pd.Timedelta(minutes=5),
                "zone": ZONES[row["Location"]["$"]],
                "lmp": row.get("LmpTotal"),
                "energy": row.get("EnergyComponent"),
                "congestion": row.get("CongestionComponent"),
                "loss": row.get("LossComponent"),
            }
            for row in ([rows] if isinstance(rows, dict) else rows)
            if (row.get("Location") or {}).get("$") in ZONES  # the answer also has a hub and single plants
        ]
        if not out:
            raise SourceError("ISO-NE", "sent no prices")
        return prices.table(out, "isone", "real-time, 5-min")
