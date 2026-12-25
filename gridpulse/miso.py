"""MISO (Midwest and South): 5-minute prices at eight hubs and 5-minute generation. No key needed.

Public API: https://public-api.misoenergy.org/
"""

from __future__ import annotations

import pandas as pd

from . import fuels, prices
from ._cache import Cache
from ._http import Source, SourceError, readable
from ._together import optional

BASE = "https://public-api.misoenergy.org/api"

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
        lmp, loss, congestion = (pd.to_numeric(hubs[c], errors="coerce") for c in ("LMP", "MLC", "MCC"))
        out = pd.DataFrame({"zone": hubs["name"].map(HUBS), "lmp": lmp, "loss": loss, "congestion": congestion})
        out["energy"] = lmp - loss - congestion
        out["datetime"] = _utc(data["RefId"])
        return prices.table(out, "miso", "real-time, 5-min")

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
