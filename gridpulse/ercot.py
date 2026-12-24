"""
ERCOT Real-Time Data Client — Texas grid.

Uses the ERCOT public dashboard API (no auth required):
    https://www.ercot.com/api/1/services/read/dashboards/

The old api.ercot.com endpoints now require OAuth2 in addition to the
subscription key.  The dashboard API is the canonical public data source
used by ercot.com itself and requires no registration.

Key data:
  - Settlement Point Prices (hub LMP equivalent) — 15-min real-time
  - System load + capacity — 5-min intervals
  - Generation by fuel type — ~5-min intervals

ERCOT hub zones:
  HB_NORTH    = Dallas / Fort Worth area
  HB_SOUTH    = San Antonio / Central Texas
  HB_WEST     = Permian Basin / West Texas
  HB_HOUSTON  = Houston Ship Channel (heaviest industrial load)
  HB_BUSAVG   = System-wide bus average
  HB_PAN      = Panhandle (wind-heavy)

Load zones (utility-level aggregates):
  LZ_NORTH, LZ_SOUTH, LZ_HOUSTON, LZ_WEST,
  LZ_AEN, LZ_CPS, LZ_LCRA, LZ_RAYBN
"""

from datetime import datetime
import time
from typing import Optional

import pandas as pd

from ._http import RetryClient

# Public dashboard base — no auth required
_DASH = "https://www.ercot.com/api/1/services/read/dashboards"

# Module-level cache for system_load (5-min TTL — data updates every 5 min)
_system_load_cache: dict = {"data": None, "ts": 0.0}
_SYSTEM_LOAD_TTL = 300  # 5 minutes

# JSON field → display name for hub prices
HUB_FIELDS = {
    "hbNorth":   "HB_NORTH",
    "hbSouth":   "HB_SOUTH",
    "hbWest":    "HB_WEST",
    "hbHouston": "HB_HOUSTON",
    "hbBusAvg":  "HB_BUSAVG",
    "hbPan":     "HB_PAN",
    "hbHubAvg":  "HB_HUBAVG",
}

# Load zone fields
LZ_FIELDS = {
    "lzNorth":   "LZ_NORTH",
    "lzSouth":   "LZ_SOUTH",
    "lzHouston": "LZ_HOUSTON",
    "lzWest":    "LZ_WEST",
    "lzAen":     "LZ_AEN",
    "lzCps":     "LZ_CPS",
    "lzLcra":    "LZ_LCRA",
    "lzRaybn":   "LZ_RAYBN",
}

# Approximate lat/lon for hub overlay on maps
HUB_COORDS: dict[str, tuple] = {
    "HB_BUSAVG":  (31.97, -99.90),
    "HB_NORTH":   (33.20, -97.10),
    "HB_SOUTH":   (29.70, -98.10),
    "HB_WEST":    (31.85, -102.35),
    "HB_HOUSTON": (29.76, -95.37),
    "HB_PAN":     (35.22, -101.83),
}


class ERCOTClient:
    """ERCOT public dashboard client — Texas grid real-time market data."""

    def __init__(self, api_key: str):
        # api_key retained for interface compatibility but not used in API calls
        self._key = api_key
        self._http = RetryClient(
            timeout=15,
            headers={"User-Agent": "GridPulse/0.1", "Accept": "application/json"},
        )

    # ── Internal helper ───────────────────────────────────────────────────
    def _get_json(self, path: str) -> dict:
        resp = self._http.get(f"{_DASH}/{path}")
        resp.raise_for_status()
        return resp.json()

    # ── Hub / Zone Prices (LMP equivalent) ───────────────────────────────
    def hub_prices(self) -> dict[str, float]:
        """
        Latest 15-minute real-time settlement point prices for all ERCOT hubs.

        Returns: {hub_name: price_mwh, ...}
        """
        data = self._get_json("system-wide-prices.json")
        spp = data.get("rtSppData", [])
        if not spp:
            return {}
        latest = spp[-1]
        return {
            display: round(float(latest[field]), 2)
            for field, display in HUB_FIELDS.items()
            if field in latest and latest[field] is not None
        }

    def lmp(self) -> pd.DataFrame:
        """
        Current hub and load-zone prices as a DataFrame.

        Returns columns: settlement_point, price_mwh, zone_type, iso
        """
        data = self._get_json("system-wide-prices.json")
        spp = data.get("rtSppData", [])
        if not spp:
            return pd.DataFrame()
        latest = spp[-1]
        rows = []
        for field, name in {**HUB_FIELDS, **LZ_FIELDS}.items():
            if field in latest and latest[field] is not None:
                rows.append({
                    "settlement_point": name,
                    "price_mwh": round(float(latest[field]), 2),
                    "zone_type": "hub" if field.startswith("hb") else "load_zone",
                    "iso": "ercot",
                })
        return pd.DataFrame(rows)

    def congestion_spread(self) -> dict:
        """
        Hub price spread — proxy for transmission congestion.

        Uses NORTH / SOUTH / WEST / PAN hubs (geographic zones).
        HB_HOUSTON is excluded — it carries a structural industrial load premium
        that isn't a congestion signal.  HB_WEST / HB_PAN vs HB_NORTH is the
        real congestion/wind-curtailment signal.
        """
        prices = self.hub_prices()
        hub_prices = {k: v for k, v in prices.items()
                      if k in ("HB_NORTH", "HB_SOUTH", "HB_WEST", "HB_PAN")}
        if len(hub_prices) < 2:
            return {}
        vals = list(hub_prices.values())
        max_hub = max(hub_prices, key=hub_prices.get)
        min_hub = min(hub_prices, key=hub_prices.get)
        avg = sum(vals) / len(vals)
        spread = hub_prices[max_hub] - hub_prices[min_hub]
        pct = round(spread / avg * 100, 1) if avg > 0 else 0
        level = ("severe" if pct > 40 else
                 "high"   if pct > 20 else
                 "moderate" if pct > 10 else "low")
        return {
            "iso":            "ercot",
            "spread_mwh":     round(spread, 2),
            "avg_price_mwh":  round(avg, 2),
            "spread_pct":     pct,
            "level":          level,
            "max_hub":        max_hub,
            "max_price":      hub_prices[max_hub],
            "min_hub":        min_hub,
            "min_price":      hub_prices[min_hub],
            "all_hubs":       prices,
        }

    # ── System Load ───────────────────────────────────────────────────────
    def system_load(self) -> dict:
        """
        Current ERCOT system load and available capacity (5-min intervals).
        Cached 5 minutes — returns stale data on ERCOT API failure.

        Returns: {load_mw, capacity_mw, stress_pct, timestamp, iso}
        """
        global _system_load_cache
        if (_system_load_cache["data"] is not None
                and (time.time() - _system_load_cache["ts"]) < _SYSTEM_LOAD_TTL):
            return _system_load_cache["data"]
        try:
            data = self._get_json("supply-demand.json")
            entries = data.get("data", [])
            if not entries:
                return _system_load_cache["data"] or {}
            latest = entries[-1]
            load     = float(latest.get("demand", 0) or 0)
            capacity = float(latest.get("capacity", 0) or 0)
            stress   = round(load / capacity * 100, 1) if capacity > 0 else 0
            result = {
                "load_mw":     round(load, 0),
                "capacity_mw": round(capacity, 0),
                "stress_pct":  stress,
                "timestamp":   latest.get("timestamp", ""),
                "iso":         "ercot",
            }
            _system_load_cache["data"] = result
            _system_load_cache["ts"] = time.time()
            return result
        except Exception:
            return _system_load_cache["data"] or {}

    # ── Fuel Mix ──────────────────────────────────────────────────────────
    def fuel_mix(self) -> pd.DataFrame:
        """
        Current ERCOT generation by fuel type.

        Returns columns: fuel, mwh, iso
        """
        data = self._get_json("fuel-mix.json")
        nested = data.get("data", {})
        if not nested:
            return pd.DataFrame()
        # Flatten all timestamps, pick the latest
        all_ts: dict[str, dict] = {}
        for _date, ts_map in nested.items():
            all_ts.update(ts_map)
        if not all_ts:
            return pd.DataFrame()
        latest_ts = sorted(all_ts.keys())[-1]
        snapshot = all_ts[latest_ts]
        rows = []
        for fuel, vals in snapshot.items():
            mwh = float(vals.get("gen", 0) or 0)
            rows.append({"fuel": fuel, "mwh": round(mwh, 1), "iso": "ercot"})
        return pd.DataFrame(rows)

    def close(self):
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __repr__(self):
        return "ERCOTClient(source='ercot.com/api/1/services/read/dashboards')"
