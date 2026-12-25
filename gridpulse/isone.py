"""ISO New England: 5-minute and day-ahead prices for the eight load zones.

The 5-minute ones need a free account. Register at https://webservices.iso-ne.com/ and set ISONE_USERNAME and
ISONE_PASSWORD in .env. The day-ahead ones are public: https://www.iso-ne.com/isoexpress/web/reports/pricing
"""

from __future__ import annotations

import datetime as dt
import io

import pandas as pd

from . import day_ahead, prices
from ._cache import Cache
from ._http import Source, SourceError, readable

URL = "https://webservices.iso-ne.com/api/v1.1/fiveminutelmp/current"
DAY_AHEAD_URL = "https://www.iso-ne.com/static-transform/csv/histRpts/da-lmp/WW_DALMP_ISO_{day}.csv"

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

    def __init__(self, username: str | None = None, password: str | None = None):
        account = (username, password) if username and password else None
        super().__init__(auth=account, headers={"Accept": "application/json"})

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

    def day_ahead(self, day: dt.date) -> pd.DataFrame:
        return day_ahead.one_day("isone", day, self._day_ahead)

    def _day_ahead(self, day: dt.date) -> pd.DataFrame | None:
        # The account is for the other server only
        answer = self._http.get(DAY_AHEAD_URL.format(day=f"{day:%Y%m%d}"), auth=None, headers={"Accept": "*/*"})
        if answer.text.startswith("No data exists"):
            return None
        df = pd.read_csv(io.BytesIO(answer.content), skiprows=4, dtype=str)
        df = df[df["Location Name"].isin(list(ZONES))]
        number = df["Hour Ending"]  # in autumn 02 is followed by 02X
        return pd.DataFrame(
            {
                "datetime": day_ahead.ends("isone", day, number.str.strip("X"), number.str.endswith("X")),
                "zone": df["Location Name"].map(ZONES),
                "lmp": df["Locational Marginal Price"],
                "energy": df["Energy Component"],
                "congestion": df["Congestion Component"],
                "loss": df["Marginal Loss Component"],
            }
        )
