"""
Market fundamentals for energy trading.

Sources (all free, no extra API keys beyond EIA):
  1. EIA v2 API  — Henry Hub natural gas spot price (primary cost driver)
  2. Open-Meteo  — Temperature + wind by ISO hub city (load driver, no key needed)

Key derived signals:
  - Spark spread (LMP − gas cost @ CC heat rate) → is gas dispatch profitable?
  - Clean dark spread (power − coal cost)
  - Heat rate proxy (implied heat rate from LMP/gas ratio)
"""

import time
import pandas as pd
from typing import Optional

from ._http import RetryClient

# ── Module-level caches ───────────────────────────────────────────────────────
_GAS_CACHE_TTL  = 3600   # 1 hour — EIA gas data is daily, rarely changes intraday
_LIVE_CACHE_TTL = 900    # 15 min — NYMEX quote
_WX_CACHE_TTL   = 1800   # 30 min — Open-Meteo current conditions

_gas_cache:  dict = {}   # key: days → {"df": df, "ts": float}
_live_cache: dict = {"price": None, "ts": 0.0}
_wx_cache:   dict = {"df": None, "ts": 0.0}

EIA_BASE = "https://api.eia.gov/v2"
OPENMETEO_BASE = "https://api.open-meteo.com/v1"

# Combined-cycle gas turbine heat rate (MMBtu/MWh) — NERC standard reference
CC_HEAT_RATE = 6.8  # MMBtu/MWh

# Major hub city for each ISO — used for weather-driven load analysis
ISO_CITIES: dict[str, dict] = {
    "caiso": {"city": "Los Angeles",   "lat":  34.05, "lon": -118.24, "tz": "America/Los_Angeles"},
    "ercot": {"city": "Dallas",        "lat":  32.78, "lon":  -96.80, "tz": "America/Chicago"},
    "pjm":   {"city": "Philadelphia",  "lat":  39.95, "lon":  -75.17, "tz": "America/New_York"},
    "miso":  {"city": "Chicago",       "lat":  41.85, "lon":  -87.65, "tz": "America/Chicago"},
    "nyiso": {"city": "New York City", "lat":  40.71, "lon":  -74.01, "tz": "America/New_York"},
    "isone": {"city": "Boston",        "lat":  42.36, "lon":  -71.06, "tz": "America/New_York"},
    "spp":   {"city": "Kansas City",   "lat":  39.10, "lon":  -94.58, "tz": "America/Chicago"},
    "bpa":   {"city": "Portland OR",   "lat":  45.52, "lon": -122.68, "tz": "America/Los_Angeles"},
}


class MarketClient:
    """Market fundamentals data for energy trading intelligence."""

    def __init__(self, eia_api_key: Optional[str] = None):
        self._api_key = eia_api_key
        # 60s timeout — EIA gas series endpoint takes 10-40s under load
        self._http = RetryClient(
            timeout=60,
            headers={"User-Agent": "Mozilla/5.0 GridPulse/0.1"},
        )

    # ── Live Natural Gas Price (NYMEX NG=F via Yahoo Finance) ────────────
    def henry_hub_live(self) -> Optional[float]:
        """
        Live NYMEX natural gas front-month futures price ($/MMBtu).
        Cached 15 minutes. Returns stale value on failure.
        """
        global _live_cache
        if _live_cache["price"] is not None and (time.time() - _live_cache["ts"]) < _LIVE_CACHE_TTL:
            return _live_cache["price"]
        try:
            resp = self._http.get(
                "https://query1.finance.yahoo.com/v8/finance/chart/NG=F",
                params={"interval": "1d", "range": "3d"},
                headers={"User-Agent": "Mozilla/5.0 (compatible; GridPulse/0.1)"},
            )
            if resp.status_code != 200:
                return _live_cache["price"]  # stale
            meta = resp.json().get("chart", {}).get("result", [{}])[0].get("meta", {})
            price = meta.get("regularMarketPrice")
            if price:
                val = round(float(price), 3)
                _live_cache["price"] = val
                _live_cache["ts"] = time.time()
                return val
            return _live_cache["price"]
        except Exception:
            return _live_cache["price"]  # stale on error

    # ── Henry Hub Natural Gas ──────────────────────────────────────────────
    def henry_hub(self, days: int = 45) -> pd.DataFrame:
        """
        Henry Hub Natural Gas Spot Price ($/MMBtu) — daily from EIA.
        Cached 1 hour (data is daily; EIA has a ~1-week publish lag anyway).
        Returns stale cache on API failure.

        This is the single most important input to power price forecasting:
          - Sets marginal cost for ~40% of US generation
          - 1 $/MMBtu change → ~$6-7/MWh change in LMP (at 6.8 MMBtu/MWh heat rate)

        Returns: date, price_mmbtu
        """
        global _gas_cache
        _cached = _gas_cache.get(days)
        if _cached is not None and (time.time() - _cached["ts"]) < _GAS_CACHE_TTL:
            return _cached["df"].copy()

        if not self._api_key:
            return _cached["df"].copy() if _cached else pd.DataFrame()

        result = pd.DataFrame()

        # Primary: Henry Hub via EIA v2 series ID (most reliable — direct series lookup)
        # Series NG.RNGWHHD.D = Henry Hub Natural Gas Spot Price, Daily
        try:
            resp = self._http.get(
                f"{EIA_BASE}/seriesid/NG.RNGWHHD.D",
                params={"api_key": self._api_key, "length": days},
            )
            rows = resp.json().get("response", {}).get("data", [])
            if rows:
                df = pd.DataFrame(rows)
                df = df.rename(columns={"period": "date", "value": "price_mmbtu"})
                df["date"] = pd.to_datetime(df["date"])
                df["price_mmbtu"] = pd.to_numeric(df["price_mmbtu"], errors="coerce")
                result = df[["date", "price_mmbtu"]].dropna().sort_values("date").reset_index(drop=True)
        except Exception:
            pass

        # Fallback: EIA natural gas prices summary endpoint
        if result.empty:
            try:
                params = {
                    "frequency": "daily", "data[0]": "value",
                    "facets[series][0]": "RNGWHHD",
                    "sort[0][column]": "period", "sort[0][direction]": "desc",
                    "length": days, "api_key": self._api_key,
                }
                resp = self._http.get(f"{EIA_BASE}/natural-gas/pri/sum/data/", params=params)
                rows = resp.json().get("response", {}).get("data", [])
                if rows:
                    df = pd.DataFrame(rows)
                    df = df.rename(columns={"period": "date", "value": "price_mmbtu"})
                    df["date"] = pd.to_datetime(df["date"])
                    df["price_mmbtu"] = pd.to_numeric(df["price_mmbtu"], errors="coerce")
                    result = df[["date", "price_mmbtu"]].dropna().sort_values("date").reset_index(drop=True)
            except Exception:
                pass

        if not result.empty:
            _gas_cache[days] = {"df": result.copy(), "ts": time.time()}
            return result

        # All fetches failed — return stale cache if available
        return _cached["df"].copy() if _cached else pd.DataFrame()

    # ── Weather by ISO Hub City ────────────────────────────────────────────
    def weather(self) -> pd.DataFrame:
        """
        Current temperature, feels-like, wind, and humidity for each ISO hub.
        Cached 30 minutes. Returns stale data on failure.
        """
        global _wx_cache
        if _wx_cache["df"] is not None and (time.time() - _wx_cache["ts"]) < _WX_CACHE_TTL:
            return _wx_cache["df"].copy()
        rows = []
        for iso, loc in ISO_CITIES.items():
            try:
                resp = self._http.get(
                    f"{OPENMETEO_BASE}/forecast",
                    params={
                        "latitude": loc["lat"],
                        "longitude": loc["lon"],
                        "current": "temperature_2m,apparent_temperature,wind_speed_10m,relative_humidity_2m,weather_code",
                        "temperature_unit": "fahrenheit",
                        "wind_speed_unit": "mph",
                        "timezone": loc["tz"],
                    }
                )
                if resp.status_code != 200:
                    continue
                cur = resp.json().get("current", {})
                wcode = int(cur.get("weather_code", 0))
                # WMO weather code to simple condition
                cond = ("☀️" if wcode == 0 else
                        "🌤" if wcode <= 3 else
                        "🌫" if wcode <= 49 else
                        "🌧" if wcode <= 67 else
                        "❄️" if wcode <= 77 else
                        "⛈" if wcode <= 99 else "🌡")
                rows.append({
                    "iso": iso,
                    "city": loc["city"],
                    "temp_f": round(float(cur.get("temperature_2m") or 0), 1),
                    "feels_like_f": round(float(cur.get("apparent_temperature") or 0), 1),
                    "wind_mph": round(float(cur.get("wind_speed_10m") or 0), 1),
                    "humidity_pct": round(float(cur.get("relative_humidity_2m") or 0), 0),
                    "condition": cond,
                })
            except Exception:
                pass
        result = pd.DataFrame(rows)
        if not result.empty:
            _wx_cache["df"] = result.copy()
            _wx_cache["ts"] = time.time()
            return result
        return _wx_cache["df"].copy() if _wx_cache["df"] is not None else result

    # ── Spark Spread Signal ────────────────────────────────────────────────
    @staticmethod
    def spark_spread(power_lmp_mwh: float, gas_mmbtu: float,
                     heat_rate: float = CC_HEAT_RATE) -> dict:
        """
        Spark spread = Power LMP ($/MWh) − Gas cost ($/MWh).
        Gas cost = heat_rate × gas price = 6.8 × Henry Hub.

        Signal:
          > $20/MWh  → Strong margin, gas fleet running hard
          $5–20/MWh  → Moderate margin, partial dispatch
          $0–5/MWh   → Thin margin, only efficient plants running
          < $0/MWh   → Negative spread, gas plants economically off
        """
        gas_cost = heat_rate * gas_mmbtu
        spread = power_lmp_mwh - gas_cost
        level = ("strong" if spread > 20 else "moderate" if spread > 5
                 else "thin" if spread > 0 else "negative")
        return {
            "power_price_mwh": round(power_lmp_mwh, 2),
            "gas_price_mmbtu": round(gas_mmbtu, 2),
            "heat_rate_mmbtu_mwh": heat_rate,
            "gas_cost_mwh": round(gas_cost, 2),
            "spark_spread_mwh": round(spread, 2),
            "level": level,
            "profitable": spread > 0,
            "signal": (f"Gas plants running at strong margin (+${spread:.1f})" if spread > 20 else
                       f"Moderate gas dispatch margin (+${spread:.1f})" if spread > 5 else
                       f"Gas on thin margin (+${spread:.1f})" if spread > 0 else
                       f"Gas plants economically off (${spread:.1f}/MWh, shutting down)"),
        }

    def close(self):
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
