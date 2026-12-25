"""ISO New England: generation from the last minutes, and 5-minute and day-ahead prices for the eight load zones.

Generation and demand need no key. They are from the service behind the charts at https://www.iso-ne.com/isoexpress/.
Neither do the day-ahead prices: https://www.iso-ne.com/isoexpress/web/reports/pricing
The 5-minute prices need a free account. Register at https://webservices.iso-ne.com/ and set ISONE_USERNAME and
ISONE_PASSWORD in .env.
"""

from __future__ import annotations

import datetime as dt
import io

import pandas as pd

from . import day_ahead, fuels, prices
from ._cache import Cache
from ._http import Source, SourceError, readable
from ._readings import averages, by_code, of_days
from ._time import utc_now
from ._together import optional
from .regions import REGIONS

PRICES_URL = "https://webservices.iso-ne.com/api/v1.1/fiveminutelmp/current"
DAY_AHEAD_URL = "https://www.iso-ne.com/static-transform/csv/histRpts/da-lmp/WW_DALMP_ISO_{day}.csv"
CHARTS_URL = "https://www.iso-ne.com/ws/wsclient"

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

FUELS = {
    "NaturalGas": "NG",
    "Nuclear": "NUC",
    "Hydro": "WAT",  # with what pumped storage gives back
    "Wind": "WND",
    "Solar": "SUN",
    "Wood": "BIO",
    "Refuse": "BIO",
    "LandfillGas": "BIO",
    "Oil": "OIL",
    "Coal": "COL",
    "Batteries": "BAT",  # only what they give back
    "Other": "OTH",
}
HOLDS = pd.Timedelta(minutes=15)  # a reading comes with every new dispatch, 1 to 12 minutes after the one before

_prices_cache = Cache(ttl=60)


class ISONEClient(Source):
    name = "ISO-NE"

    def generation(self) -> pd.DataFrame:
        first, last = utc_now() - dt.timedelta(hours=2), utc_now()  # just after midnight, today has no reading yet
        # The imports of a reading come with the next one. Until then, these are from the one before
        now = self._mix(first, last).ffill(limit=1).tail(1)
        used = optional(lambda: self._demand(first, last).reindex(now.index, method="ffill", tolerance=HOLDS))
        return fuels.tabulate(now.join(used) if used is not None else now, "isone", self.name, "5-min")

    def generation_history(self, first: dt.datetime, last: dt.datetime) -> pd.DataFrame:
        """
        The same as hourly averages between two UTC times.

        EIA has 3 to 12% more of every fuel. It seems to count 1.1 GW of imports as made here: on December 23, 2026, it
        had that much less of them, and 3.65 GW of nuclear power, when the three reactors made 3.36.
        """
        mix = self._mix(first, last)
        marks = pd.date_range(mix.index[0].ceil("5min"), mix.index[-1], freq="5min")
        hours = averages(mix.reindex(marks, method="ffill", tolerance=HOLDS).dropna(how="all"))[first:last]
        used = optional(lambda: averages(self._demand(first, last).shift(freq="5min")))  # it has the beginnings
        return fuels.tabulate(hours.join(used) if used is not None else hours, "isone", self.name, "hourly averages")

    def _mix(self, first: dt.datetime, last: dt.datetime) -> pd.DataFrame:
        raw, beside = self._chart("genfuelmix", first, last), ["NetImports", "Renewables"]
        raw = raw.reindex(columns=raw.columns.union([*FUELS, *beside]))
        # "Renewables" is the sum of five others. A fuel that isn't named at a time doesn't run
        made = raw.drop(columns=beside).fillna(0)
        return by_code(made.assign(net_imports_mw=raw["NetImports"]), FUELS)

    def _demand(self, first: dt.datetime, last: dt.datetime) -> pd.DataFrame:
        """Demand with what batteries and pumps take in, as EIA counts it. Generation and imports add up to this."""
        return self._chart("systemload", first, last)[["LoadMw"]].set_axis(["demand_mw"], axis=1)

    def _chart(self, name: str, first: dt.datetime, last: dt.datetime) -> pd.DataFrame:
        """The numbers behind a chart by UTC time, for all days from one time to another."""

        def read(day: dt.date) -> pd.DataFrame:
            date = f"{day:%m/%d/%Y}"
            params = {"_nstmp_requestType": name, "_nstmp_startDate": date, "_nstmp_endDate": date}
            data = self._http.get(CHARTS_URL, params=params).json()[0]["data"]
            df = pd.DataFrame(data["actual"] if name == "systemload" else data)
            if df.empty:
                return df
            when = pd.to_datetime(df["BeginDate"], utc=True).dt.tz_localize(None)
            return df.set_index(when).drop(columns=["BeginDate", "BeginDateMs"], errors="ignore")

        return of_days(self.name, name, REGIONS["isone"].tz, first, last, read)

    def day_ahead(self, day: dt.date) -> pd.DataFrame:
        return day_ahead.one_day("isone", day, self._day_ahead)

    def _day_ahead(self, day: dt.date) -> pd.DataFrame | None:
        answer = self._http.get(DAY_AHEAD_URL.format(day=f"{day:%Y%m%d}"))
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


class ISONEPrices(ISONEClient):
    """The same and the prices, for which ISO-NE wants an account."""

    def __init__(self, username: str, password: str):
        super().__init__()
        self._account = {"auth": (username, password), "headers": {"Accept": "application/json"}}

    def prices(self) -> pd.DataFrame:
        return _prices_cache.get("rt", readable(self.name, self._prices))

    def _prices(self) -> pd.DataFrame:
        try:
            rows = self._http.get(PRICES_URL, **self._account).json().get("FiveMinLmps", {}).get("FiveMinLmp", [])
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
