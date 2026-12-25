"""MISO (Midwest and South): 5-minute and day-ahead prices at eight hubs and 5-minute generation. No key needed.

Public API:       https://public-api.misoenergy.org/
Day-ahead prices: https://www.misoenergy.org/markets-and-operations/real-time--market-data/market-reports/
"""

from __future__ import annotations

import datetime as dt
import io

import pandas as pd

from . import day_ahead, fuels, prices
from ._cache import Cache
from ._http import Source, SourceError, readable
from ._together import optional

BASE = "https://public-api.misoenergy.org/api"
# "Ex post" are the prices the market settles with. There is a file of the "ex ante" ones too
DAY_AHEAD_URL = "https://docs.misoenergy.org/marketreports/{day}_da_expost_lmp.csv"

HUBS = {
    "MINN.HUB": "Minnesota Hub",
    "MICHIGAN.HUB": "Michigan Hub",
    "ILLINOIS.HUB": "Illinois Hub",
    "INDIANA.HUB": "Indiana Hub",
    "ARKANSAS.HUB": "Arkansas Hub",
    "LOUISIANA.HUB": "Louisiana Hub",
    "MS.HUB": "Mississippi Hub",
    "TEXAS.HUB": "Texas Hub",
}

FUELS = {
    "Coal": "COL",
    "Natural Gas": "NG",
    "Nuclear": "NUC",
    "Wind": "WND",
    "Solar": "SUN",
    "Hydro": "WAT",
    "Battery Storage": "BAT",
    "Other": "OTH",
}

_prices_cache = Cache(ttl=60)
_generation_cache = Cache(ttl=120)


def _utc(reference: str) -> pd.Timestamp:
    """ "24-Dec-2026 - Interval 20:45 EST" as UTC. MISO stays on Eastern Standard Time all year."""
    day, time = reference.split(" - Interval ")
    return pd.to_datetime(f"{day} {time.split()[0]}", format="%d-%b-%Y %H:%M") + pd.Timedelta(hours=5)


class MISOClient(Source):
    name = "MISO"

    def prices(self) -> pd.DataFrame:
        return _prices_cache.get("rt", readable(self.name, self._prices))

    def _prices(self) -> pd.DataFrame:
        data = self._http.get(f"{BASE}/MarketPricing/GetLmpConsolidatedTable").json().get("LMPData") or {}
        nodes = (data.get("FiveMinLMP") or {}).get("PricingNode") or []
        hubs = pd.DataFrame([node for node in nodes if node.get("name") in HUBS])
        if hubs.empty:
            raise SourceError("MISO", "sent no prices")
        return prices.table(self._parts(hubs.assign(datetime=_utc(data["RefId"]))), "miso", "real-time, 5-min")

    def day_ahead(self, day: dt.date) -> pd.DataFrame:
        return day_ahead.one_day("miso", day, self._day_ahead)

    def _day_ahead(self, day: dt.date) -> pd.DataFrame:
        df = pd.read_csv(io.BytesIO(self._http.get(DAY_AHEAD_URL.format(day=f"{day:%Y%m%d}")).content), skiprows=4)
        # A line has one part of a price at one place, and a column for each hour. "HE 1" ends at 1 AM, in Eastern
        # Standard Time all year
        df = df[df["Node"].isin(list(HUBS))].melt(["Node", "Type", "Value"], var_name="hour")
        df = df.pivot(index=["Node", "hour"], columns="Value", values="value").reset_index()
        end = pd.to_timedelta(df["hour"].str.removeprefix("HE ").astype(int) + 5, unit="h")
        return self._parts(df.assign(name=df["Node"], datetime=pd.Timestamp(day) + end))

    def _parts(self, hubs: pd.DataFrame) -> pd.DataFrame:
        """The price and its parts. MISO leaves out energy, which is the rest."""
        lmp, loss, congestion = (pd.to_numeric(hubs[c], errors="coerce") for c in ("LMP", "MLC", "MCC"))
        out = pd.DataFrame({"zone": hubs["name"].map(HUBS), "lmp": lmp, "loss": loss, "congestion": congestion})
        return out.assign(energy=lmp - loss - congestion, datetime=hubs["datetime"])

    def generation(self) -> pd.DataFrame:
        return _generation_cache.get("now", readable(self.name, self._generation))

    def _generation(self) -> pd.DataFrame:
        data = self._http.get(f"{BASE}/FuelMix").json()
        rows = (data.get("Fuel") or {}).get("Type") or []
        # "Imports" is power made elsewhere
        megawatts = [(FUELS.get(r["CATEGORY"], "OTH"), r["ACT"]) for r in rows if r["CATEGORY"] != "Imports"]
        if not megawatts:
            raise SourceError("MISO", "sent no generation data")
        when, imports = _utc(data["RefId"]), next((r["ACT"] for r in rows if r["CATEGORY"] == "Imports"), None)
        demand = optional(readable(self.name, lambda: self._demand_at(when)))
        return fuels.reading("miso", when, megawatts, "MISO, 5-min", demand=demand, net_imports=imports)

    def _demand_at(self, when: pd.Timestamp) -> str | None:
        """Demand in the same five minutes. It can come out a little later than the generation."""
        today = self._http.get(f"{BASE}/RealTimeTotalLoad").json()["LoadInfo"]
        day, loads = today["RefId"].split(" - ")[0], [row["Load"] for row in today["FiveMinTotalLoad"]]
        return next((load["Value"] for load in loads if _utc(f"{day} - Interval {load['Time']} EST") == when), None)
