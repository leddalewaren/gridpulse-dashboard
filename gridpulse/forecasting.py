"""
GridPulse Predictive Intelligence — congestion risk forecasting v2.

Risk score 0–100 per ISO per hour:
  Load Pressure   (0–40)  ISO-published 7-day load forecast where available;
                           heat-index-corrected apparent temperature model as fallback
  Time of Day     (0–20)  ISO-specific hourly risk profiles (CAISO duck curve, etc.)
  Renewable Gap   (0–20)  capacity-weighted wind+solar vs installed MW baseline
  Gas Signal      (0–10)  regional EIA storage deficit vs 5-year same-week average
  DA Spread       (0–10)  day-ahead LMP (market's forward congestion consensus)

Data sources:
  - Open-Meteo (free)            — 72h weather + humidity → heat index / wind chill
  - EIA v2 API (existing key)    — regional natural gas storage (5 NERC regions)
  - NYISO public CSV             — day-ahead load forecast + DA LMP
  - ISO-NE REST (credentials)    — 168h hourly load forecast
  - PJM Dataminer2 (key)         — 7-day RTO load forecast + DA LMP
  - ERCOT dashboard (public)     — 7-day supply/demand
"""

import time
import datetime as _dt
from typing import Optional
import pandas as pd

from ._http import RetryClient
from .load_forecast import LoadForecastClient, ISO_PEAK_MW
from .nws import NWSClient

_WEATHER_API = "https://api.open-meteo.com/v1/forecast"
_EIA_BASE    = "https://api.eia.gov/v2"

# Representative weather hub per ISO
ISO_HUBS: dict[str, dict] = {
    "nyiso": {"lat": 40.71, "lon": -74.01,  "tz": "America/New_York",    "label": "NYC"},
    "caiso": {"lat": 34.05, "lon": -118.24, "tz": "America/Los_Angeles", "label": "LA"},
    "ercot": {"lat": 32.78, "lon": -96.80,  "tz": "America/Chicago",     "label": "Dallas"},
    "pjm":   {"lat": 39.95, "lon": -75.16,  "tz": "America/New_York",    "label": "Philadelphia"},
    "miso":  {"lat": 41.88, "lon": -87.63,  "tz": "America/Chicago",     "label": "Chicago"},
    "isone": {"lat": 42.36, "lon": -71.06,  "tz": "America/New_York",    "label": "Boston"},
    "spp":   {"lat": 39.10, "lon": -94.58,  "tz": "America/Chicago",     "label": "Kansas City"},
    "bpa":   {"lat": 45.52, "lon": -122.68, "tz": "America/Los_Angeles", "label": "Portland"},
}

# ── ISO-specific time-of-day risk profiles ────────────────────────────────────
# Each table maps hour (0-23) → raw TOD score (0-20).
# CAISO: classic duck curve — risk peaks 18-20 as solar drops + demand peaks.
# ERCOT: long summer plateau 10-20 (A/C load).
# BPA:   export/import pattern — evening demand peak, low midday (hydro surplus).
_TOD_CAISO = {
     0: 4,  1: 3,  2: 3,  3: 3,  4: 3,  5: 4,
     6: 6,  7: 8,  8: 9,  9: 7, 10: 6, 11: 5,
    12: 5, 13: 5, 14: 5, 15: 7, 16: 13, 17: 18,
    18: 20, 19: 18, 20: 15, 21: 11, 22: 7, 23: 5,
}
_TOD_NYISO = {
     0: 3,  1: 3,  2: 3,  3: 3,  4: 3,  5: 5,
     6: 10,  7: 16,  8: 20,  9: 18, 10: 14, 11: 12,
    12: 12, 13: 13, 14: 15, 15: 16, 16: 18, 17: 20,
    18: 18, 19: 15, 20: 11, 21: 8, 22: 5, 23: 3,
}
_TOD_ERCOT = {
     0: 3,  1: 3,  2: 3,  3: 3,  4: 3,  5: 4,
     6: 7,  7: 10,  8: 13,  9: 14, 10: 16, 11: 17,
    12: 18, 13: 19, 14: 20, 15: 20, 16: 19, 17: 18,
    18: 17, 19: 15, 20: 13, 21: 10, 22: 7, 23: 4,
}
_TOD_PJM = {
     0: 3,  1: 3,  2: 3,  3: 3,  4: 4,  5: 6,
     6: 10,  7: 14,  8: 20,  9: 18, 10: 15, 11: 14,
    12: 14, 13: 14, 14: 16, 15: 18, 16: 20, 17: 18,
    18: 15, 19: 11, 20: 8, 21: 6, 22: 4, 23: 3,
}
_TOD_MISO = {
     0: 3,  1: 3,  2: 3,  3: 3,  4: 4,  5: 6,
     6: 9,  7: 13,  8: 16,  9: 16, 10: 15, 11: 15,
    12: 17, 13: 18, 14: 20, 15: 19, 16: 18, 17: 16,
    18: 13, 19: 10, 20: 8, 21: 6, 22: 4, 23: 3,
}
_TOD_ISONE = {
     0: 3,  1: 3,  2: 3,  3: 3,  4: 3,  5: 5,
     6: 8,  7: 14,  8: 20,  9: 18, 10: 14, 11: 13,
    12: 13, 13: 13, 14: 14, 15: 16, 16: 18, 17: 20,
    18: 18, 19: 15, 20: 11, 21: 7, 22: 5, 23: 3,
}
_TOD_SPP = {
     0: 3,  1: 3,  2: 3,  3: 3,  4: 4,  5: 5,
     6: 8,  7: 11,  8: 14,  9: 14, 10: 14, 11: 14,
    12: 15, 13: 16, 14: 18, 15: 18, 16: 20, 17: 18,
    18: 15, 19: 12, 20: 9, 21: 7, 22: 5, 23: 3,
}
_TOD_BPA = {
     0: 4,  1: 4,  2: 4,  3: 4,  4: 4,  5: 5,
     6: 7,  7: 9,  8: 11,  9: 11, 10: 10, 11: 9,
    12: 8, 13: 8, 14: 8, 15: 9, 16: 11, 17: 14,
    18: 16, 19: 15, 20: 12, 21: 9, 22: 6, 23: 4,
}

ISO_TOD_TABLES: dict[str, dict[int, float]] = {
    "nyiso": _TOD_NYISO,
    "caiso": _TOD_CAISO,
    "ercot": _TOD_ERCOT,
    "pjm":   _TOD_PJM,
    "miso":  _TOD_MISO,
    "isone": _TOD_ISONE,
    "spp":   _TOD_SPP,
    "bpa":   _TOD_BPA,
}

# ── Installed renewable capacity weights (relative to NYISO baseline = 1.0) ──
# Higher factor = more installed capacity → wind/solar provide more system relief.
# Sources: NERC, ISO annual reports, EIA 860 (2024).
_WIND_CAP = {
    "nyiso": 1.0,   # ~2 GW
    "caiso": 2.5,   # ~16 GW
    "ercot": 6.0,   # ~40 GW — nation's largest wind fleet
    "pjm":   1.5,   # ~5 GW
    "miso":  4.5,   # ~30 GW
    "isone": 0.8,   # ~1.5 GW
    "spp":   5.0,   # ~27 GW, very high wind penetration
    "bpa":   2.0,   # ~5 GW wind + ~12 GW hydro base
}
_SOLAR_CAP = {
    "nyiso": 1.0,   # ~5 GW
    "caiso": 5.0,   # ~26 GW — highest solar penetration
    "ercot": 2.5,   # ~20 GW, rapidly growing
    "pjm":   1.5,   # ~10 GW
    "miso":  0.8,   # ~5 GW
    "isone": 0.7,   # ~3 GW
    "spp":   0.5,   # ~2 GW
    "bpa":   0.4,   # ~500 MW, hydro dominates
}

# ── ISO → EIA regional gas storage region ────────────────────────────────────
# EIA storage regions: east, midwest, south_central, pacific.
# Using region-specific storage gives a more accurate price pressure signal.
ISO_GAS_REGION: dict[str, str] = {
    "nyiso": "east",
    "isone": "east",
    "pjm":   "east",
    "miso":  "midwest",
    "ercot": "south_central",
    "spp":   "south_central",
    "caiso": "pacific",
    "bpa":   "pacific",
}

# EIA v2 duoarea codes for regional weekly gas storage.
# R48 = national fallback (always works).
# Regional codes are the EIA "consuming/producing" region aggregates.
_GAS_REGION_CODES = {
    "east":          "EPCO",
    "midwest":       "EPPM",
    "south_central": "EPSO",
    "pacific":       "EPPC",
    "national":      "R48",
}

_WEATHER_TTL  = 1800   # 30 min
_GAS_TTL      = 21600  # 6 hours (weekly EIA data)
_ERCOT_TTL    = 300    # 5 min

_weather_cache: dict = {"df": None, "ts": 0.0}
_gas_cache:     dict = {"signals": None, "ts": 0.0}   # now stores {region: signal_dict}
_ercot_cache:   dict = {"df": None, "ts": 0.0}


def _heat_index(temp_f: float, rh: float) -> float:
    """NWS heat index (°F). Valid for T >= 80°F and RH >= 40%."""
    T, R = temp_f, rh
    hi = (-42.379
          + 2.04901523 * T
          + 10.14333127 * R
          - 0.22475541 * T * R
          - 0.00683783 * T * T
          - 0.05391560 * R * R
          + 0.00122874 * T * T * R
          + 0.00085282 * T * R * R
          - 0.00000199 * T * T * R * R)
    return round(hi, 1)


def _wind_chill(temp_f: float, wind_mph: float) -> float:
    """NWS wind chill (°F). Valid for T <= 50°F and wind >= 3 mph."""
    wc = (35.74 + 0.6215 * temp_f
          - 35.75 * wind_mph ** 0.16
          + 0.4275 * temp_f * wind_mph ** 0.16)
    return round(wc, 1)


def apparent_temp(temp_f: Optional[float],
                  rh: Optional[float],
                  wind_mph: Optional[float]) -> Optional[float]:
    """
    Apparent (feels-like) temperature incorporating heat index and wind chill.
    Returns actual temp_f when neither correction applies.
    """
    if temp_f is None:
        return None
    rh_val   = rh or 0.0
    wind_val = wind_mph or 0.0
    if temp_f >= 80 and rh_val >= 40:
        return _heat_index(temp_f, rh_val)
    if temp_f <= 50 and wind_val >= 3:
        return _wind_chill(temp_f, wind_val)
    return round(temp_f, 1)


def _lmp_to_signal(lmp: float) -> float:
    """Convert day-ahead LMP ($/MWh) to 0–10 congestion risk signal."""
    if lmp < 0:    return 1.0   # negative prices = oversupply, very low risk
    if lmp < 20:   return 2.0
    if lmp < 35:   return 3.5
    if lmp < 50:   return 5.0
    if lmp < 70:   return 6.5
    if lmp < 100:  return 7.5
    if lmp < 150:  return 8.5
    return 10.0


class ForecastEngine:
    """Multi-signal predictive congestion risk engine — v2."""

    def __init__(
        self,
        eia_api_key: str,
        isone_user: Optional[str] = None,
        isone_pass: Optional[str] = None,
        pjm_api_key: Optional[str] = None,
    ):
        self._key = eia_api_key
        self._http = RetryClient(
            timeout=20,
            headers={"User-Agent": "GridPulse/0.1", "Accept": "application/json"},
        )
        self._load_fc = LoadForecastClient(
            isone_user=isone_user,
            isone_pass=isone_pass,
            pjm_api_key=pjm_api_key,
        )
        self._nws = NWSClient()

    # ── Weather (with humidity for heat index) ────────────────────────────

    def weather_forecast(self, hours: int = 72) -> pd.DataFrame:
        """
        72h hourly weather for all ISO hubs. Includes humidity for heat index.

        Returns columns: iso, label, time, temp_f, wind_mph, solar_wm2,
                         precip_prob, humidity_pct
        """
        global _weather_cache
        now = time.monotonic()
        cached = _weather_cache["df"]
        if cached is not None and (now - _weather_cache["ts"]) < _WEATHER_TTL:
            if hours >= 72:
                return cached
            return cached.groupby("iso", group_keys=False).head(hours).reset_index(drop=True)

        _FETCH_HOURS = 72
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _fetch_city(iso_name: str, cfg: dict) -> list:
            params = {
                "latitude":  cfg["lat"],
                "longitude": cfg["lon"],
                "hourly": (
                    "temperature_2m,relative_humidity_2m,wind_speed_10m,"
                    "shortwave_radiation,precipitation_probability"
                ),
                "temperature_unit": "fahrenheit",
                "wind_speed_unit":  "mph",
                "timezone":         cfg["tz"],
                "forecast_days":    3,
            }
            try:
                r = self._http.get(_WEATHER_API, params=params)
                r.raise_for_status()
                h = r.json().get("hourly", {})
                times  = h.get("time", [])
                temps  = h.get("temperature_2m", [])
                rh     = h.get("relative_humidity_2m", [])
                winds  = h.get("wind_speed_10m", [])
                solar  = h.get("shortwave_radiation", [])
                precip = h.get("precipitation_probability", [])
                return [
                    {
                        "iso":         iso_name,
                        "label":       cfg["label"],
                        "time":        t,
                        "temp_f":      temps[i]  if i < len(temps)  else None,
                        "humidity_pct": rh[i]    if i < len(rh)     else None,
                        "wind_mph":    winds[i]  if i < len(winds)  else None,
                        "solar_wm2":   solar[i]  if i < len(solar)  else None,
                        "precip_prob": precip[i] if i < len(precip) else None,
                    }
                    for i, t in enumerate(times[:_FETCH_HOURS])
                ]
            except Exception:
                return []

        rows = []
        with ThreadPoolExecutor(max_workers=4) as pool:   # 4 concurrent avoids OMeteo rate limits
            futs = {pool.submit(_fetch_city, iso_name, cfg): iso_name
                    for iso_name, cfg in ISO_HUBS.items()}
            for fut in as_completed(futs):
                rows.extend(fut.result())

        # Retry any ISOs that failed (transient rate-limit or timeout)
        fetched = {r["iso"] for r in rows}
        missing = set(ISO_HUBS.keys()) - fetched
        if missing:
            for iso_name in list(missing):
                time.sleep(0.4)   # back-off before individual retry
                extra = _fetch_city(iso_name, ISO_HUBS[iso_name])
                rows.extend(extra)

        df = pd.DataFrame(rows) if rows else pd.DataFrame()

        # Supplement still-missing ISOs from stale cache rather than losing them
        if not df.empty and cached is not None:
            still_missing = set(ISO_HUBS.keys()) - set(df["iso"].unique())
            if still_missing:
                stale = cached[cached["iso"].isin(still_missing)]
                df = pd.concat([df, stale], ignore_index=True)

        if not df.empty:
            _weather_cache["df"] = df
            _weather_cache["ts"] = now
        elif cached is not None:
            return (cached if hours >= 72 else
                    cached.groupby("iso", group_keys=False)
                          .head(hours).reset_index(drop=True))

        if hours >= 72:
            return df
        return (df.groupby("iso", group_keys=False)
                  .head(hours)
                  .reset_index(drop=True))

    # ── Regional gas storage ──────────────────────────────────────────────

    def regional_gas_signals(self) -> dict[str, dict]:
        """
        EIA weekly gas storage deficit signal per region.
        Returns {region: signal_dict} where signal_dict has 'signal_0_10' key.
        Falls back gracefully to national R48 for any region that fails.
        """
        global _gas_cache
        now = time.monotonic()
        if _gas_cache["signals"] is not None and (now - _gas_cache["ts"]) < _GAS_TTL:
            return _gas_cache["signals"]

        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _fetch_region(region: str) -> tuple[str, dict]:
            code = _GAS_REGION_CODES.get(region, "R48")
            try:
                result = self._fetch_gas_signal(code)
                if result.get("storage_bcf") is not None:
                    return region, result
            except Exception:
                pass
            # Fall back to national
            try:
                return region, self._fetch_gas_signal("R48")
            except Exception:
                return region, self._gas_fallback("fetch failed")

        regions = list(set(ISO_GAS_REGION.values())) + ["national"]
        signals: dict[str, dict] = {}
        with ThreadPoolExecutor(max_workers=len(regions)) as pool:
            futs = {pool.submit(_fetch_region, r): r for r in regions}
            for fut in as_completed(futs):
                region, sig = fut.result()
                signals[region] = sig

        if signals:
            _gas_cache["signals"] = signals
            _gas_cache["ts"] = now
        return signals

    def _fetch_gas_signal(self, duoarea: str) -> dict:
        """Fetch EIA weekly gas storage signal for a specific duoarea code."""
        params = {
            "api_key":            self._key,
            "frequency":          "weekly",
            "data[0]":            "value",
            "facets[duoarea][0]": duoarea,
            "facets[process][0]": "SWO",
            "sort[0][column]":    "period",
            "sort[0][direction]": "desc",
            "length":             "260",
        }
        r = self._http.get(f"{_EIA_BASE}/natural-gas/stor/wkly/data/", params=params)
        r.raise_for_status()
        raw = r.json().get("response", {}).get("data", [])
        if not raw:
            return self._gas_fallback(f"no data for {duoarea}")

        df = pd.DataFrame(raw)
        df["period"] = pd.to_datetime(df["period"])
        df["value"]  = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna(subset=["value"]).sort_values("period", ascending=False).reset_index(drop=True)

        current     = df.iloc[0]
        storage_bcf = float(current["value"])
        period_str  = str(current["period"].date())
        current_wk  = current["period"].isocalendar().week

        hist     = df.iloc[1:].copy()
        hist["week"] = hist["period"].apply(lambda x: x.isocalendar().week)
        same_wk  = hist[hist["week"] == current_wk]
        avg_bcf  = float(same_wk["value"].mean()) if not same_wk.empty else storage_bcf

        yoy_row    = df[df["period"] <= current["period"] - pd.Timedelta(weeks=51)]
        yoy_change = round(storage_bcf - float(yoy_row.iloc[0]["value"]), 0) if not yoy_row.empty else None

        deficit_pct = (avg_bcf - storage_bcf) / avg_bcf if avg_bcf > 0 else 0.0
        signal = min(10.0, max(0.0, 5.0 + deficit_pct * 25.0))

        return {
            "storage_bcf":    round(storage_bcf, 0),
            "avg_bcf":        round(avg_bcf, 0),
            "deficit_pct":    round(deficit_pct * 100, 1),
            "signal_0_10":    round(signal, 1),
            "period":         period_str,
            "yoy_change_bcf": yoy_change,
            "duoarea":        duoarea,
        }

    def gas_storage_signal(self) -> dict:
        """National gas storage signal — backward-compatible single-signal method."""
        signals = self.regional_gas_signals()
        return signals.get("national", self._gas_fallback("no national signal"))

    @staticmethod
    def _gas_fallback(reason: str) -> dict:
        return {
            "storage_bcf": None, "avg_bcf": None,
            "deficit_pct": 0.0,  "signal_0_10": 5.0,
            "period": None, "yoy_change_bcf": None,
            "note": reason,
        }

    # ── ERCOT load forecast ───────────────────────────────────────────────

    def ercot_load_forecast(self) -> pd.DataFrame:
        """
        ERCOT 7-day hourly load forecast from public dashboard API (no auth).
        Returns columns: datetime_cst, forecasted_mw, avail_capacity_mw, load_pct
        """
        global _ercot_cache
        now = time.monotonic()
        if _ercot_cache["df"] is not None and (now - _ercot_cache["ts"]) < _ERCOT_TTL:
            return _ercot_cache["df"]

        _ERCOT_SD_URL = "https://www.ercot.com/api/1/services/read/dashboards/supply-demand.json"
        try:
            r = self._http.get(_ERCOT_SD_URL)
            r.raise_for_status()
            data     = r.json()
            forecast = data.get("forecast", [])
            if not forecast:
                return pd.DataFrame()

            rows = []
            for entry in forecast:
                try:
                    dt    = entry.get("deliveryDateHrEnd", "")
                    fcast = float(entry.get("forecastedDemand", 0) or 0)
                    cap   = float(entry.get("availCapGen", 0) or 0)
                    pct   = round(fcast / cap * 100, 1) if cap > 0 else None
                    rows.append({
                        "datetime_cst":      dt,
                        "forecasted_mw":     fcast,
                        "avail_capacity_mw": cap,
                        "load_pct":          pct,
                    })
                except (ValueError, TypeError):
                    continue

            df = pd.DataFrame(rows)
            _ercot_cache["df"] = df
            _ercot_cache["ts"] = now
            return df
        except Exception:
            return pd.DataFrame()

    # ── Scoring helpers ───────────────────────────────────────────────────

    @staticmethod
    def _tod_score(hour: int, iso: str) -> float:
        """ISO-specific time-of-day risk score (0–20)."""
        table = ISO_TOD_TABLES.get(iso, _TOD_PJM)
        return float(table.get(hour, 8))

    @staticmethod
    def _load_pressure(apparent_t: Optional[float]) -> float:
        """
        Temperature-based load pressure (0–40) using apparent (feels-like) temp.
        Uses heat index in humid heat and wind chill in cold wind.
        Deviation from 72°F comfort zone drives A/C / heating load.
        """
        if apparent_t is None:
            return 20.0
        deviation = max(0, apparent_t - 72) + max(0, 60 - apparent_t)
        return round(min(40.0, deviation * 0.9), 1)

    @staticmethod
    def _iso_load_pressure(load_mw: float, iso: str) -> float:
        """
        ISO-forecast load pressure (0–40) from official published load forecast.
        100% of peak → 40 pts; 60% of peak → 0 pts (linear interpolation).
        """
        peak = ISO_PEAK_MW.get(iso, 50_000)
        pct  = load_mw / peak * 100
        return round(max(0.0, min(40.0, (pct - 60.0) * 1.0)), 1)

    @staticmethod
    def _renewable_gap_score(
        solar_wm2:  Optional[float],
        wind_mph:   Optional[float],
        hour:       int,
        iso:        str,
    ) -> float:
        """
        Capacity-weighted renewable gap (0–20).
        High-wind/solar ISOs (ERCOT, CAISO, SPP) see greater relief from
        the same meteorological conditions than low-capacity ISOs (NYISO, ISO-NE).
        """
        solar_wm2 = solar_wm2 or 0.0
        wind_mph  = wind_mph  or 0.0
        wind_fac  = _WIND_CAP.get(iso,  1.0)
        solar_fac = _SOLAR_CAP.get(iso, 1.0)
        # Points earned toward renewable supply
        solar_pts = min(10.0, (solar_wm2 / 100.0) * solar_fac) if 6 <= hour <= 20 else 0.0
        wind_pts  = min(10.0, (wind_mph  / 3.0)   * wind_fac)
        return round(max(0.0, 20.0 - (solar_pts + wind_pts)), 1)

    # ── Main forecast ─────────────────────────────────────────────────────

    def congestion_risk_forecast(
        self,
        hours: int = 24,
        lmp_spreads: Optional[dict] = None,
    ) -> pd.DataFrame:
        """
        Per-ISO hourly congestion risk scores for the next `hours` hours.

        Parameters
        ----------
        hours       : forecast horizon (max 72, default 24)
        lmp_spreads : optional {iso: rt_spread_signal_0_10} from live RT LMP;
                      overridden per-hour by DA LMP when available

        Returns
        -------
        DataFrame with columns:
            iso, label, time, hour, risk_score, risk_level,
            load_pressure, tod_score, renewable_gap, gas_signal, spread_signal,
            temp_f, apparent_temp_f, humidity_pct, wind_mph, solar_wm2,
            load_source, da_lmp, gas_region
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed as _ac

        # ── 1. Fetch all inputs in parallel ──────────────────────────────
        # Always request 72h weather so we can offset each ISO to current local hour.
        with ThreadPoolExecutor(max_workers=5) as pool:
            f_wx    = pool.submit(self.weather_forecast, 72)
            f_gas   = pool.submit(self.regional_gas_signals)
            f_load  = pool.submit(self._load_fc.all_load_forecasts)
            f_da    = pool.submit(self._load_fc.all_da_lmps)
            f_ercot = pool.submit(self.ercot_load_forecast)
            f_nws   = pool.submit(self._nws.iso_scores)

        weather = f_wx.result()
        if weather.empty or "iso" not in weather.columns:
            return pd.DataFrame()

        gas_signals    = f_gas.result()
        load_forecasts = f_load.result()
        da_lmps        = f_da.result()
        ercot_df       = f_ercot.result()
        try:
            nws_scores = f_nws.result(timeout=10)
        except Exception:
            nws_scores = {}

        # Build ERCOT per-hour load% lookup (CST hour → load pressure 0-40)
        ercot_by_hour: dict[int, float] = {}
        if not ercot_df.empty and "datetime_cst" in ercot_df.columns:
            for _, row in ercot_df.iterrows():
                try:
                    h   = int(str(row["datetime_cst"])[11:13])
                    pct = row.get("load_pct")
                    if h not in ercot_by_hour and pct is not None:
                        ercot_by_hour[h] = max(0.0, min(40.0, (float(pct) - 60.0) * 1.0))
                except (ValueError, TypeError):
                    pass

        lmp_spreads = lmp_spreads or {}

        def _weather_slice(iso_wx: pd.DataFrame, iso_name: str) -> pd.DataFrame:
            """Return `hours` rows starting from the current local hour (not midnight)."""
            try:
                from zoneinfo import ZoneInfo
                tz = ZoneInfo(ISO_HUBS[iso_name]["tz"])
                offset = _dt.datetime.now(tz).hour
                sliced = iso_wx.iloc[offset: offset + hours].reset_index(drop=True)
                if not sliced.empty:
                    return sliced
            except Exception:
                pass
            return iso_wx.head(hours)

        # ── 2. Score each ISO × hour ──────────────────────────────────────
        rows = []
        for iso_name in ISO_HUBS:
            iso_wx     = weather[weather["iso"] == iso_name].reset_index(drop=True)
            iso_wx     = _weather_slice(iso_wx, iso_name)
            # Regional gas signal for this ISO
            region     = ISO_GAS_REGION.get(iso_name, "national")
            gas_sig    = gas_signals.get(region, gas_signals.get("national",
                          self._gas_fallback(""))).get("signal_0_10", 5.0)

            for _, wx_row in iso_wx.iterrows():
                t    = wx_row["time"]
                try:
                    hour = int(str(t)[11:13])
                except (ValueError, IndexError):
                    hour = 12

                temp_f    = wx_row.get("temp_f")
                rh        = wx_row.get("humidity_pct")
                wind_mph  = wx_row.get("wind_mph")
                solar_wm2 = wx_row.get("solar_wm2")

                # Apparent temperature (heat index / wind chill)
                app_t = apparent_temp(
                    float(temp_f)   if temp_f   is not None else None,
                    float(rh)       if rh       is not None else None,
                    float(wind_mph) if wind_mph is not None else None,
                )

                # Load pressure — use official ISO forecast when available
                load_source = "heat_index_model"
                if iso_name == "ercot" and hour in ercot_by_hour:
                    load_p      = ercot_by_hour[hour]
                    load_source = "iso_forecast"
                elif iso_name in load_forecasts and hour in load_forecasts[iso_name]:
                    load_p      = self._iso_load_pressure(load_forecasts[iso_name][hour], iso_name)
                    load_source = "iso_forecast"
                else:
                    load_p = self._load_pressure(app_t)

                tod_s   = self._tod_score(hour, iso_name)
                ren_gap = self._renewable_gap_score(
                    float(solar_wm2) if solar_wm2 is not None else None,
                    float(wind_mph)  if wind_mph  is not None else None,
                    hour, iso_name,
                )

                # DA LMP spread signal — use hourly DA price when available
                da_lmp_val: Optional[float] = None
                if iso_name in da_lmps and hour in da_lmps[iso_name]:
                    da_lmp_val  = round(da_lmps[iso_name][hour], 2)
                    spread_sig  = _lmp_to_signal(da_lmp_val)
                else:
                    spread_sig  = lmp_spreads.get(iso_name, 5.0)

                # NWS severe weather bonus (0–10) — active alerts in ISO territory
                nws_info  = nws_scores.get(iso_name, {})
                nws_bonus = float(nws_info.get("score", 0.0))
                nws_events = nws_info.get("events", [])

                total = round(min(100.0, max(0.0,
                    load_p + tod_s + ren_gap + gas_sig + spread_sig + nws_bonus)), 1)
                level = "HIGH" if total >= 70 else "MODERATE" if total >= 45 else "LOW"

                rows.append({
                    "iso":            iso_name,
                    "label":          wx_row.get("label", iso_name),
                    "time":           t,
                    "hour":           hour,
                    "risk_score":     total,
                    "risk_level":     level,
                    "load_pressure":  load_p,
                    "tod_score":      tod_s,
                    "renewable_gap":  ren_gap,
                    "gas_signal":     round(gas_sig, 1),
                    "spread_signal":  round(spread_sig, 1),
                    "nws_bonus":      round(nws_bonus, 1),
                    "nws_events":     nws_events if nws_events else None,
                    "temp_f":         round(float(temp_f),    1) if temp_f    is not None else None,
                    "apparent_temp_f": app_t,
                    "humidity_pct":   round(float(rh),        1) if rh        is not None else None,
                    "wind_mph":       round(float(wind_mph),  1) if wind_mph  is not None else None,
                    "solar_wm2":      round(float(solar_wm2), 1) if solar_wm2 is not None else None,
                    "load_source":    load_source,
                    "da_lmp":         da_lmp_val,
                    "gas_region":     region,
                })

        return pd.DataFrame(rows)

    # ── Curtailment proxy ─────────────────────────────────────────────────

    def curtailment_risk(self, hours: int = 24) -> pd.DataFrame:
        """
        Renewable curtailment risk proxy: capacity-weighted generation surplus
        during low-demand windows (overnight / midday spring/fall).
        """
        weather = self.weather_forecast(hours=min(hours, 72))
        rows = []
        for iso_name in ISO_HUBS:
            iso_wx = weather[weather["iso"] == iso_name].reset_index(drop=True)
            for _, row in iso_wx.iterrows():
                t = row["time"]
                try:
                    hour = int(str(t)[11:13])
                except (ValueError, IndexError):
                    hour = 12
                solar     = float(row.get("solar_wm2") or 0)
                wind      = float(row.get("wind_mph")  or 0)
                wind_fac  = _WIND_CAP.get(iso_name,  1.0)
                solar_fac = _SOLAR_CAP.get(iso_name, 1.0)
                solar_pts = min(10, (solar / 100) * solar_fac) if 6 <= hour <= 20 else 0
                wind_pts  = min(10, (wind  / 3)   * wind_fac)
                gen_pressure = solar_pts + wind_pts
                low_demand = (hour <= 6 or hour >= 22) or (10 <= hour <= 14)
                risk = round(min(100, gen_pressure * (7 if low_demand else 3)), 1)
                rows.append({
                    "iso":              iso_name,
                    "time":             t,
                    "hour":             hour,
                    "curtailment_risk": risk,
                    "solar_wm2":        round(solar, 1),
                    "wind_mph":         round(wind,  1),
                })
        return pd.DataFrame(rows)

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def close(self):
        self._http.close()
        self._load_fc.close()
        self._nws.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __repr__(self):
        return (
            "ForecastEngine(v3, signals=['open-meteo+humidity', 'eia-gas-regional',"
            "'nyiso-load', 'isone-load', 'pjm-load', 'ercot-load',"
            "'nyiso-da-lmp', 'pjm-da-lmp', 'caiso-da-lmp', 'nws-alerts'])"
        )
