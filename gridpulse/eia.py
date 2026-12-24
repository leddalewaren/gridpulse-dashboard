"""EIA Open Data API v2 client — primary data source for all US ISOs."""

import time
import pandas as pd
from typing import Optional
from ._http import RetryClient

# ── Module-level response caches ────────────────────────────────────────────
# EIA API round-trip: fuel_mix ~11s, load ~8s, _load_all_bas (grid_stress) ~37s.
# Cache results for 5 minutes — data updates hourly so this is safe.
_CACHE_TTL = 300  # 5 minutes

_fuel_mix_cache: dict = {}          # key (iso, hours, start, end) → {df, ts}
_load_cache: dict = {}              # key (iso, hours, start, end) → {df, ts}
_load_all_bas_cache: dict = {"df": None, "ts": 0.0}  # no-key, always all BAs

EIA_BASE = "https://api.eia.gov/v2"

ISO_CODES: dict[str, str] = {
    # Major ISOs
    "caiso": "CISO",
    "ercot": "ERCO",
    "miso": "MISO",
    "pjm": "PJM",
    "nyiso": "NYIS",
    "isone": "ISNE",
    "spp": "SWPP",
    "bpa": "BPAT",
    # Southeast — real-time EIA balancing authorities
    "soco": "SOCO",   # Southern Company (AL, GA, MS)
    "tva": "TVA",     # Tennessee Valley Authority
    "duk": "DUK",     # Duke Energy Carolinas (NC, SC)
    "fpl": "FPL",     # Florida Power & Light (largest FL BA)
    "fpc": "FPC",     # Duke Energy Florida
    # WECC non-CAISO/BPA — individual balancing authorities
    "azps": "AZPS",   # Arizona Public Service (largest AZ BA)
    "nevp": "NEVP",   # NV Energy (Nevada)
    "pace": "PACE",   # PacifiCorp East (UT, WY, ID)
    "psco": "PSCO",   # Xcel Energy Colorado
    "nwmt": "NWMT",   # NorthWestern Energy (Montana)
}

ISO_NAMES: dict[str, str] = {
    "caiso": "California ISO",
    "ercot": "ERCOT (Texas)",
    "miso": "MISO (Midwest)",
    "pjm": "PJM (Mid-Atlantic)",
    "nyiso": "New York ISO",
    "isone": "ISO New England",
    "spp": "Southwest Power Pool",
    "bpa": "Bonneville Power Admin",
    "soco": "Southern Company (SE)",
    "tva": "Tennessee Valley Auth.",
    "duk": "Duke Energy Carolinas",
    "fpl": "FPL (Florida)",
    "fpc": "Duke Energy Florida",
    "azps": "APS (Arizona)",
    "nevp": "NV Energy (Nevada)",
    "pace": "PacifiCorp East (UT/WY)",
    "psco": "Xcel Energy (Colorado)",
    "nwmt": "NorthWestern (Montana)",
}

FUEL_LABELS: dict[str, str] = {
    "COL": "Coal",
    "NG": "Natural Gas",
    "NUC": "Nuclear",
    "OIL": "Oil",
    "OTH": "Other",
    "SUN": "Solar",
    "WAT": "Hydro",
    "WND": "Wind",
    "GEO": "Geothermal",
    "BIO": "Biomass",
    "PS": "Pumped Storage",
    "UNK": "Unknown",
}

RENEWABLE_FUELS = {"SUN", "WND", "WAT", "GEO", "BIO"}

# Reference summer peak capacity (MW) — NERC 2024 Summer Reliability Assessment
ISO_PEAK_MW: dict[str, float] = {
    # Major ISOs
    "caiso":  52_000,
    "ercot":  85_000,
    "pjm":   165_000,
    "miso":  125_000,
    "nyiso":  33_000,
    "isone":  28_000,
    "spp":    55_000,
    "bpa":    20_000,
    # Southeast BAs
    "soco":   42_000,
    "tva":    37_000,
    "duk":    20_000,
    "fpl":    28_000,
    "fpc":    12_000,
    # WECC BAs
    "azps":    8_000,
    "nevp":    7_000,
    "pace":    9_000,
    "psco":   10_000,
    "nwmt":    3_000,
}

_INV_CODES = {v: k for k, v in ISO_CODES.items()}


class EIAClient:
    """Wraps the EIA v2 electricity/rto endpoints."""

    def __init__(self, api_key: str):
        self.api_key = api_key
        # EIA API responses take 10-40s for large queries.
        # timeout=30 caused every call to time out → 3 retries → 96s total.
        # 60s lets normal responses land without retrying.
        self._http = RetryClient(timeout=60)

    def _get(self, endpoint: str, params: dict) -> dict:
        params = {**params, "api_key": self.api_key}
        return self._http.get(f"{EIA_BASE}{endpoint}", params=params).json()

    def _iso_params(self, iso: str) -> dict:
        if iso == "all":
            return {f"facets[respondent][{i}]": code for i, code in enumerate(ISO_CODES.values())}
        code = ISO_CODES.get(iso.lower())
        if not code:
            raise ValueError(f"Unknown ISO '{iso}'. Valid: {list(ISO_CODES)}")
        return {"facets[respondent][0]": code}

    def fuel_mix(
        self,
        iso: str = "all",
        start: Optional[str] = None,
        end: Optional[str] = None,
        hours: int = 48,
    ) -> pd.DataFrame:
        """
        Hourly generation fuel mix by ISO.

        Returns a DataFrame with columns:
            datetime, iso, fuel, fuel_code, mwh, is_renewable
        """
        global _fuel_mix_cache
        _ck = (iso, hours, start, end)
        _cached = _fuel_mix_cache.get(_ck)
        if _cached is not None and (time.time() - _cached["ts"]) < _CACHE_TTL:
            return _cached["df"].copy()

        params = {
            "frequency": "hourly",
            "data[0]": "value",
            "sort[0][column]": "period",
            "sort[0][direction]": "desc",
            "length": min(5000, hours * len(ISO_CODES) * 8),  # EIA caps at 5000 rows
            **self._iso_params(iso),
        }
        if start:
            params["start"] = start
        if end:
            params["end"] = end

        try:
            raw = self._get("/electricity/rto/fuel-type-data/data/", params)
            df = pd.DataFrame(raw["response"]["data"])
            if df.empty:
                return _cached["df"].copy() if _cached else df

            df = df.rename(columns={
                "period": "datetime",
                "respondent": "iso_code",
                "fueltype": "fuel_code",
                "value": "mwh",
            })
            df["datetime"] = pd.to_datetime(df["datetime"])
            df["mwh"] = pd.to_numeric(df["mwh"], errors="coerce").fillna(0)
            df["fuel"] = df["fuel_code"].map(FUEL_LABELS).fillna(df["fuel_code"])
            df["is_renewable"] = df["fuel_code"].isin(RENEWABLE_FUELS)
            df["iso"] = df["iso_code"].map(_INV_CODES).fillna(df["iso_code"].str.lower())

            result = (
                df[["datetime", "iso", "fuel", "fuel_code", "mwh", "is_renewable"]]
                .sort_values(["datetime", "iso", "fuel"], ascending=[False, True, True])
                .reset_index(drop=True)
            )
            _fuel_mix_cache[_ck] = {"df": result.copy(), "ts": time.time()}
            return result
        except Exception:
            # EIA API failed (504/timeout) — return stale cache rather than nothing
            if _cached is not None:
                return _cached["df"].copy()
            raise

    def load(
        self,
        iso: str = "all",
        start: Optional[str] = None,
        end: Optional[str] = None,
        hours: int = 48,
    ) -> pd.DataFrame:
        """
        Hourly demand and demand forecast by ISO.

        Returns a DataFrame with columns:
            datetime, iso, type, mw
        where type is 'Demand' or 'Demand Forecast'.
        """
        global _load_cache
        _ck = (iso, hours, start, end)
        _cached = _load_cache.get(_ck)
        if _cached is not None and (time.time() - _cached["ts"]) < _CACHE_TTL:
            return _cached["df"].copy()

        params = {
            "frequency": "hourly",
            "data[0]": "value",
            "sort[0][column]": "period",
            "sort[0][direction]": "desc",
            "length": hours * len(ISO_CODES) * 2,
            "facets[type][0]": "D",
            "facets[type][1]": "DF",
            **self._iso_params(iso),
        }
        if start:
            params["start"] = start
        if end:
            params["end"] = end

        try:
            raw = self._get("/electricity/rto/region-data/data/", params)
            df = pd.DataFrame(raw["response"]["data"])
            if df.empty:
                return _cached["df"].copy() if _cached else df

            # EIA returns both 'type' (code) and 'type-name' (label) — drop the code col first
            df = df.drop(columns=["type"], errors="ignore")
            df = df.rename(columns={
                "period": "datetime",
                "respondent": "iso_code",
                "type-name": "type",
                "value": "mw",
            })
            df["datetime"] = pd.to_datetime(df["datetime"])
            df["mw"] = pd.to_numeric(df["mw"], errors="coerce").fillna(0)
            df["iso"] = df["iso_code"].map(_INV_CODES).fillna(df["iso_code"].str.lower())

            result = (
                df[["datetime", "iso", "type", "mw"]]
                .sort_values(["datetime", "iso"], ascending=[False, True])
                .reset_index(drop=True)
            )
            _load_cache[_ck] = {"df": result.copy(), "ts": time.time()}
            return result
        except Exception:
            if _cached is not None:
                return _cached["df"].copy()
            raise

    def interchange(self, iso: str = "all", hours: int = 24) -> pd.DataFrame:
        """Hourly net interchange flows between balancing authorities."""
        params = {
            "frequency": "hourly",
            "data[0]": "value",
            "sort[0][column]": "period",
            "sort[0][direction]": "desc",
            "length": hours * 50,
        }
        if iso != "all":
            code = ISO_CODES.get(iso.lower())
            if code:
                params["facets[fromba][0]"] = code

        raw = self._get("/electricity/rto/interchange-data/data/", params)
        df = pd.DataFrame(raw["response"]["data"])
        if df.empty:
            return df

        df = df.rename(columns={
            "period": "datetime",
            "fromba": "from_iso_code",
            "fromba-name": "from_name",
            "toba": "to_iso_code",
            "toba-name": "to_name",
            "value": "mw",
        })
        df["datetime"] = pd.to_datetime(df["datetime"])
        df["mw"] = pd.to_numeric(df["mw"], errors="coerce").fillna(0)
        df["from_iso"] = df["from_iso_code"].map(_INV_CODES).fillna(df["from_iso_code"].str.lower())
        df["to_iso"] = df["to_iso_code"].map(_INV_CODES).fillna(df["to_iso_code"].str.lower())

        return df[["datetime", "from_iso", "to_iso", "mw"]].sort_values("datetime", ascending=False).reset_index(drop=True)

    def renewable_summary(self, iso: str = "all") -> pd.DataFrame:
        """
        Latest-hour renewable generation percentage for each ISO.

        Returns columns: iso, total_mwh, renewable_mwh, renewable_pct, carbon_free_mwh, carbon_free_pct
        """
        df = self.fuel_mix(iso=iso, hours=4)
        if df.empty:
            return df

        # Only use the most recent hour per ISO
        latest = df.groupby("iso")["datetime"].max().reset_index(name="latest_dt")
        df = df.merge(latest, on="iso").query("datetime == latest_dt")

        total = df.groupby("iso")["mwh"].sum().reset_index(name="total_mwh")
        renew = df[df["is_renewable"]].groupby("iso")["mwh"].sum().reset_index(name="renewable_mwh")
        nuclear = df[df["fuel_code"] == "NUC"].groupby("iso")["mwh"].sum().reset_index(name="nuclear_mwh")

        out = total.merge(renew, on="iso", how="left").merge(nuclear, on="iso", how="left").fillna(0)
        out["renewable_pct"] = (out["renewable_mwh"] / out["total_mwh"] * 100).round(1)
        out["carbon_free_mwh"] = out["renewable_mwh"] + out["nuclear_mwh"]
        out["carbon_free_pct"] = (out["carbon_free_mwh"] / out["total_mwh"] * 100).round(1)

        return out.sort_values("renewable_pct", ascending=False).reset_index(drop=True)

    def _load_all_bas(self) -> pd.DataFrame:
        """
        Load demand for all balancing authorities, handling BAs with reporting lags.

        Uses two API calls:
          1. All BAs with a short 8-hour window (fast, real-time)
          2. SOCO alone with a 10-day window (handles ~6 day reporting lag)
        Then takes the most recent reading per BA.
        Cached for 5 minutes — the two EIA calls together take ~35s.
        """
        global _load_all_bas_cache
        if (_load_all_bas_cache["df"] is not None
                and (time.time() - _load_all_bas_cache["ts"]) < _CACHE_TTL):
            return _load_all_bas_cache["df"].copy()

        # BAs with known multi-day EIA reporting lags.
        # miso and isone currently have a 5+ day lag; they need the
        # 240-hour window to appear in any grid-stress/live-ops output.
        LAGGING_BAS = {"soco", "miso", "isone"}

        # Call 1: All non-lagging BAs, short window
        fast_isos = [iso for iso in ISO_CODES if iso not in LAGGING_BAS]
        # Build a temporary subset ISO_CODES for the fast call
        _orig = dict(ISO_CODES)
        _fast_map = {k: v for k, v in _orig.items() if k in fast_isos}

        dfs = []
        # Temporarily override ISO_CODES for the call
        try:
            fast_params = {f"facets[respondent][{i}]": code
                           for i, code in enumerate(_fast_map.values())}
            fast_params.update({
                "frequency": "hourly", "data[0]": "value",
                "facets[type][0]": "D", "facets[type][1]": "DF",
                "sort[0][column]": "period", "sort[0][direction]": "desc",
                "length": len(_fast_map) * 8 * 2 + 50,
            })
            raw = self._get("/electricity/rto/region-data/data/", fast_params)
            df = pd.DataFrame(raw.get("response", {}).get("data", []))
            if not df.empty:
                df = df.drop(columns=["type"], errors="ignore")
                df = df.rename(columns={
                    "period": "datetime", "respondent": "iso_code",
                    "type-name": "type", "value": "mw",
                })
                df["datetime"] = pd.to_datetime(df["datetime"])
                df["mw"] = pd.to_numeric(df["mw"], errors="coerce").fillna(0)
                df["iso"] = df["iso_code"].map(_INV_CODES).fillna(df["iso_code"].str.lower())
                dfs.append(df[["datetime", "iso", "type", "mw"]])
        except Exception:
            pass

        # Call 2: SOCO separately with 10-day window for its reporting lag
        for iso in LAGGING_BAS:
            try:
                df = self.load(iso=iso, hours=240)
                if not df.empty:
                    dfs.append(df)
            except Exception:
                pass

        result = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
        if not result.empty:
            _load_all_bas_cache["df"] = result.copy()
            _load_all_bas_cache["ts"] = time.time()
            return result
        # All EIA calls failed — return stale cache rather than empty DataFrame
        if _load_all_bas_cache["df"] is not None:
            return _load_all_bas_cache["df"].copy()
        return result

    def grid_stress(self) -> pd.DataFrame:
        """
        Current load as % of reference summer peak for each ISO.

        Returns: iso, current_mw, peak_mw, stress_pct, stress_level
        where stress_level is 'normal' | 'moderate' | 'high' | 'critical'
        """
        df = self._load_all_bas()
        if df.empty:
            return pd.DataFrame()

        demand = df[
            df["type"].str.lower().str.contains("demand", na=False) &
            ~df["type"].str.lower().str.contains("forecast", na=False) &
            (df["mw"] > 0)
        ]
        if demand.empty:
            return pd.DataFrame()

        latest_per_iso = (demand.sort_values("datetime")
                          .groupby("iso")
                          .tail(1)
                          .groupby("iso")["mw"]
                          .sum()
                          .reset_index(name="current_mw"))

        latest_per_iso["peak_mw"] = latest_per_iso["iso"].map(ISO_PEAK_MW).fillna(50_000)
        latest_per_iso["stress_pct"] = (
            latest_per_iso["current_mw"] / latest_per_iso["peak_mw"] * 100
        ).round(1)
        latest_per_iso["stress_level"] = pd.cut(
            latest_per_iso["stress_pct"],
            bins=[0, 50, 70, 85, 200],
            labels=["normal", "moderate", "high", "critical"],
        ).astype(str)

        return latest_per_iso.sort_values("stress_pct", ascending=False).reset_index(drop=True)

    def reserve_margins(self) -> pd.DataFrame:
        """
        Operating reserve margin per ISO = (capacity − demand) / demand × 100.

        Computed from real-time demand vs. NERC summer peak reference capacity.
        NERC adequacy thresholds:
            > 25 %  : Comfortable (well-supplied)
            15–25 % : Adequate   (industry target 15-20 %)
            10–15 % : Tight      (approaching capacity)
            < 10 %  : At-risk    (emergency protocols possible)

        Returns: iso, current_mw, capacity_mw, reserve_mw, reserve_margin_pct, status
        """
        stress_df = self.grid_stress()
        if stress_df.empty:
            return pd.DataFrame()

        rows = []
        for _, row in stress_df.iterrows():
            demand = float(row["current_mw"])
            capacity = float(row["peak_mw"])
            if demand <= 0:
                continue
            margin_pct = round((capacity - demand) / demand * 100, 1)
            status = (
                "comfortable" if margin_pct >= 25 else
                "adequate"    if margin_pct >= 15 else
                "tight"       if margin_pct >= 10 else
                "at_risk"
            )
            rows.append({
                "iso":               row["iso"],
                "current_mw":        round(demand, 0),
                "capacity_mw":       round(capacity, 0),
                "reserve_mw":        round(capacity - demand, 0),
                "reserve_margin_pct": margin_pct,
                "status":            status,
            })
        return (pd.DataFrame(rows)
                .sort_values("reserve_margin_pct")
                .reset_index(drop=True))

    def state_retail_prices(self, sector: str = "industrial") -> pd.DataFrame:
        """
        EIA state-level retail electricity prices with 12-month rolling average.

        Parameters
        ----------
        sector : 'industrial' | 'commercial' | 'residential' | 'all sectors'

        Returns
        -------
        DataFrame: state, state_name, price_cents_kwh, period, avg_12m_cents_kwh, delta_pct
        where delta_pct = (latest / 12m_avg - 1) * 100  (positive = more expensive than avg)
        """
        try:
            SECTOR_MAP = {"industrial": "IND", "commercial": "COM",
                          "residential": "RES", "all sectors": "ALL"}
            sector_id = SECTOR_MAP.get(sector.lower(), "IND")
            params = {
                "frequency": "monthly",
                "data[0]": "price",
                "facets[sectorid][0]": sector_id,
                "sort[0][column]": "period",
                "sort[0][direction]": "desc",
                "length": 800,   # ~13 months × 60 states = 780 rows
                "api_key": self.api_key,
            }
            resp = self._http.get(f"{EIA_BASE}/electricity/retail-sales/data/", params=params)
            rows = resp.json().get("response", {}).get("data", [])
            if not rows:
                return pd.DataFrame()
            df = pd.DataFrame(rows)
            df = df.rename(columns={
                "stateid": "state",
                "stateDescription": "state_name",
                "price": "price_cents_kwh",
            })
            df["price_cents_kwh"] = pd.to_numeric(df["price_cents_kwh"], errors="coerce")
            df = df.dropna(subset=["price_cents_kwh"])
            df = df.sort_values("period", ascending=False)

            # Compute 12-month rolling average per state
            results = []
            for state, grp in df.groupby("state"):
                grp = grp.sort_values("period", ascending=False).reset_index(drop=True)
                latest_row = grp.iloc[0]
                # 12-month average: periods 1-12 (skip latest for unbiased comparison)
                hist = grp.iloc[1:13]["price_cents_kwh"]
                avg_12m = round(float(hist.mean()), 3) if len(hist) >= 6 else None
                delta_pct = round((float(latest_row["price_cents_kwh"]) / avg_12m - 1) * 100, 1) if avg_12m else None
                results.append({
                    "state": state,
                    "state_name": latest_row.get("state_name", state),
                    "price_cents_kwh": round(float(latest_row["price_cents_kwh"]), 2),
                    "period": latest_row["period"],
                    "avg_12m_cents_kwh": avg_12m,
                    "delta_pct": delta_pct,
                })
            return pd.DataFrame(results).reset_index(drop=True)
        except Exception:
            return pd.DataFrame()

    def close(self):
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
