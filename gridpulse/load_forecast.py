"""
ISO-published hourly load forecasts and day-ahead LMP — next 24-48h.

Sources (all public or existing credentials):
  NYISO   — mis.nyiso.com public CSV (no auth)
  ISO-NE  — webservices.iso-ne.com REST, basic auth (ISONE_USERNAME/PASSWORD)
  PJM     — api.pjm.com Dataminer2, PJM_API_KEY
  ERCOT   — handled directly in ForecastEngine (supply-demand dashboard)

CAISO, MISO, SPP, BPA use the heat-index temperature model as fallback in
ForecastEngine — their public load forecast APIs are either unavailable or
require complex parsing that adds fragility without proportional accuracy gain.
"""

import time
import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional
import pandas as pd

from ._http import RetryClient

# Reference summer peak capacities (MW) — NERC/EIA 2024 actuals
# Used to convert absolute MW forecasts → % of peak → load pressure score
ISO_PEAK_MW: dict[str, float] = {
    "nyiso":  34_000,
    "caiso":  52_000,
    "ercot":  85_000,
    "pjm":   165_000,
    "miso":  127_000,
    "isone":  28_000,
    "spp":    60_000,
    "bpa":    12_000,
}

_NYISO_ISOLF   = "http://mis.nyiso.com/public/csv/isolf/{date}isolf.csv"
_NYISO_DAMLBMP = "http://mis.nyiso.com/public/csv/damlbmp/{date}damlbmp_zone.csv"
_ISONE_BASE    = "https://webservices.iso-ne.com/api/v1.1"
_PJM_BASE      = "https://api.pjm.com/api/v1"

_LOAD_TTL = 1800   # 30-min cache — load forecasts update infrequently
_DA_TTL   = 3600   # 1-hr cache — DA prices are settled once per day

_load_cache: dict[str, dict] = {}


def _cached(key: str, ttl: float = _LOAD_TTL) -> Optional[dict]:
    c = _load_cache.get(key)
    if c and (time.monotonic() - c["ts"]) < ttl:
        return c["data"]
    return None


def _store(key: str, data: dict) -> dict:
    _load_cache[key] = {"data": data, "ts": time.monotonic()}
    return data


class LoadForecastClient:
    """Fetches official ISO hourly load forecasts and day-ahead LMP prices."""

    def __init__(
        self,
        isone_user: Optional[str] = None,
        isone_pass: Optional[str] = None,
        pjm_api_key: Optional[str] = None,
    ):
        self._http = RetryClient(
            timeout=20,
            headers={"User-Agent": "GridPulse/0.1", "Accept": "application/json"},
        )
        self._isone_http = (
            RetryClient(
                timeout=20,
                auth=(isone_user, isone_pass),
                headers={"User-Agent": "GridPulse/0.1", "Accept": "application/json"},
            )
            if isone_user and isone_pass
            else None
        )
        self._pjm_http = (
            RetryClient(
                timeout=30,
                headers={
                    "Ocp-Apim-Subscription-Key": pjm_api_key,
                    "User-Agent": "GridPulse/0.1",
                    "Accept": "application/json",
                },
            )
            if pjm_api_key
            else None
        )

    # ── Load Forecasts ────────────────────────────────────────────────────

    def nyiso(self) -> dict[int, float]:
        """
        NYISO day-ahead load forecast → {local_hour: total_mw}.
        Sums across all 11 NYISO zones. Public CSV, no auth.
        Tries tomorrow's, today's, yesterday's file in order.
        """
        cached = _cached("nyiso_load")
        if cached is not None:
            return cached

        import io
        today = datetime.datetime.utcnow()
        for delta in (1, 0, -1):
            dt = today + datetime.timedelta(days=delta)
            url = _NYISO_ISOLF.format(date=dt.strftime("%Y%m%d"))
            try:
                r = self._http.get(url)
                r.raise_for_status()
                df = pd.read_csv(io.StringIO(r.text))
                if df.empty:
                    continue
                df.columns = [c.strip() for c in df.columns]
                # NYISO publishes wide-format CSV: one column per zone + "NYISO" system total
                ts_col = next((c for c in df.columns if "Time" in c or "Stamp" in c), None)
                if not ts_col:
                    continue
                df["_dt"] = pd.to_datetime(df[ts_col], errors="coerce")
                if "NYISO" in df.columns:
                    df["_mw"] = pd.to_numeric(df["NYISO"], errors="coerce").fillna(0)
                else:
                    # fallback: sum all non-timestamp zone columns
                    zone_cols = [c for c in df.columns if c != ts_col]
                    df["_mw"] = df[zone_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
                df = df.dropna(subset=["_dt"])
                result = {int(row["_dt"].hour): float(row["_mw"]) for _, row in df.iterrows()}
                if result:
                    return _store("nyiso_load", result)
            except Exception:
                continue
        return {}

    def isone(self) -> dict[int, float]:
        """
        ISO-NE 168h hourly load forecast → {local_hour: load_mw}.
        First occurrence of each hour is kept (nearest day's forecast).
        Requires ISONE_USERNAME / ISONE_PASSWORD credentials.
        """
        if not self._isone_http:
            return {}
        cached = _cached("isone_load")
        if cached is not None:
            return cached

        today = datetime.datetime.utcnow()
        for delta in (1, 0):
            dt = today + datetime.timedelta(days=delta)
            date_str = dt.strftime("%Y%m%d")
            try:
                r = self._isone_http.get(
                    f"{_ISONE_BASE}/hourlyloadforecast/day/{date_str}.json"
                )
                r.raise_for_status()
                raw = r.json()
                forecasts = raw.get("HourlyLoadForecasts", {}).get("HourlyLoadForecast", [])
                if isinstance(forecasts, dict):
                    forecasts = [forecasts]
                result: dict[int, float] = {}
                for entry in forecasts:
                    begin = str(entry.get("BeginDate", ""))
                    mw = float(entry.get("LoadMw", 0) or 0)
                    try:
                        hour = int(begin[11:13])
                        if hour not in result:
                            result[hour] = mw
                    except (ValueError, IndexError):
                        continue
                if result:
                    return _store("isone_load", result)
            except Exception:
                continue
        return {}

    def pjm(self) -> dict[int, float]:
        """
        PJM 7-day RTO load forecast → {local_hour: load_mw}.
        Uses PJM Dataminer2 /load_frcstd_7day. Requires PJM_API_KEY.
        """
        if not self._pjm_http:
            return {}
        cached = _cached("pjm_load")
        if cached is not None:
            return cached

        try:
            today = datetime.datetime.utcnow().strftime("%Y-%m-%d 00:00")
            r = self._pjm_http.get(
                f"{_PJM_BASE}/load_frcstd_7_day",
                params={
                    "startRow": 1,
                    "rowCount": 200,
                    "forecast_datetime_beginning_ept": today,
                    "forecast_area": "RTO_COMBINED",
                },
            )
            r.raise_for_status()
            items = r.json().get("items", [])
            result: dict[int, float] = {}
            for item in items:
                dt_str = str(item.get("forecast_datetime_beginning_ept", ""))
                mw = float(item.get("forecast_load_mw", 0) or 0)
                try:
                    hour = int(dt_str[11:13])
                    if hour not in result:
                        result[hour] = mw
                except (ValueError, IndexError):
                    continue
            if result:
                return _store("pjm_load", result)
        except Exception:
            pass
        return {}

    # ── Day-Ahead LMP ────────────────────────────────────────────────────

    def nyiso_da_lmp(self) -> dict[int, float]:
        """
        NYISO day-ahead hourly LMP (average across all zones) → {local_hour: $/MWh}.
        Public CSV, no auth. Used as the market's forward congestion signal.
        """
        cached = _cached("nyiso_da", ttl=_DA_TTL)
        if cached is not None:
            return cached

        import io
        today = datetime.datetime.utcnow()
        for delta in (1, 0, -1):
            dt = today + datetime.timedelta(days=delta)
            url = _NYISO_DAMLBMP.format(date=dt.strftime("%Y%m%d"))
            try:
                r = self._http.get(url)
                r.raise_for_status()
                df = pd.read_csv(io.StringIO(r.text))
                if df.empty:
                    continue
                df.columns = [c.strip() for c in df.columns]
                ts_col  = next((c for c in df.columns if "Time" in c or "Stamp" in c), None)
                lmp_col = next((c for c in df.columns if "LBMP" in c or "LMP" in c), None)
                if not ts_col or not lmp_col:
                    continue
                df["_dt"]  = pd.to_datetime(df[ts_col], errors="coerce")
                df["_lmp"] = pd.to_numeric(df[lmp_col], errors="coerce").fillna(0)
                df = df.dropna(subset=["_dt"])
                agg = df.groupby("_dt")["_lmp"].mean().reset_index()
                result = {int(row["_dt"].hour): float(row["_lmp"]) for _, row in agg.iterrows()}
                if result:
                    return _store("nyiso_da", result)
            except Exception:
                continue
        return {}

    def pjm_da_lmp(self) -> dict[int, float]:
        """
        PJM day-ahead hourly LMP (zone average) → {local_hour: $/MWh}.
        Uses PJM Dataminer2 /da_hrl_lmps. Requires PJM_API_KEY.
        """
        if not self._pjm_http:
            return {}
        cached = _cached("pjm_da", ttl=_DA_TTL)
        if cached is not None:
            return cached

        try:
            today = datetime.datetime.utcnow().strftime("%Y-%m-%d 00:00")
            r = self._pjm_http.get(
                f"{_PJM_BASE}/da_hrl_lmps",
                params={
                    "startRow": 1,
                    "rowCount": 600,
                    "datetime_beginning_ept": today,
                    "type": "ZONE",
                    "fields": "datetime_beginning_ept,total_lmp_da",
                },
            )
            r.raise_for_status()
            items = r.json().get("items", [])
            by_hour: dict[int, list] = {}
            for item in items:
                dt_str = str(item.get("datetime_beginning_ept", ""))
                lmp = float(item.get("total_lmp_da", 0) or 0)
                try:
                    hour = int(dt_str[11:13])
                    by_hour.setdefault(hour, []).append(lmp)
                except (ValueError, IndexError):
                    continue
            result = {h: sum(v) / len(v) for h, v in by_hour.items() if v}
            if result:
                return _store("pjm_da", result)
        except Exception:
            pass
        return {}

    # ── Parallel fetch helpers ────────────────────────────────────────────

    def all_load_forecasts(self) -> dict[str, dict[int, float]]:
        """Fetch NYISO, ISO-NE, and PJM load forecasts in parallel."""
        jobs = {"nyiso": self.nyiso, "isone": self.isone, "pjm": self.pjm}
        result: dict[str, dict[int, float]] = {}
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futs = {pool.submit(fn): iso for iso, fn in jobs.items()}
            for fut in as_completed(futs):
                iso = futs[fut]
                try:
                    result[iso] = fut.result()
                except Exception:
                    result[iso] = {}
        return result

    def caiso_da_lmp(self) -> dict[int, float]:
        """CAISO day-ahead hourly LMP averaged across NP15/SP15/ZP26 → {local_hour: $/MWh}."""
        try:
            from .caiso import CAISOClient
            return CAISOClient().lmp_da()
        except Exception:
            return {}

    def all_da_lmps(self) -> dict[str, dict[int, float]]:
        """Fetch NYISO, PJM, and CAISO day-ahead LMPs in parallel."""
        jobs = {"nyiso": self.nyiso_da_lmp, "pjm": self.pjm_da_lmp, "caiso": self.caiso_da_lmp}
        result: dict[str, dict[int, float]] = {}
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futs = {pool.submit(fn): iso for iso, fn in jobs.items()}
            for fut in as_completed(futs):
                iso = futs[fut]
                try:
                    result[iso] = fut.result()
                except Exception:
                    result[iso] = {}
        return result

    def close(self):
        self._http.close()
        if self._isone_http:
            self._isone_http.close()
        if self._pjm_http:
            self._pjm_http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
