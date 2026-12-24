"""
Interconnection queue data — key differentiator vs. gridstatus.io.

Sources (in order of reliability):
  1. EIA Form 860 planned generators  — always works (uses our API key)
  2. MISO GI queue CSV                — public, no auth
  3. ERCOT GIS report                 — public, no auth
  4. PJM / FERC Excel                 — best-effort, URLs shift over time
"""

import io
import re
import time
from typing import Optional

import pandas as pd

from ._http import RetryClient

# ── URL registry — updated as ISOs change their portals ──────────────────────
QUEUE_URLS = {
    "pjm":  "https://www.pjm.com/-/media/planning/interconnection-projects/active-projects/ia-queues.ashx",
    "ferc": "https://www.ferc.gov/media/download-equeueactivity",
    "miso": "https://www.misoenergy.org/api/giqueue/getprojectDetailedReport",
    "ercot": "https://mis.ercot.com/misapp/GetReports.do?reportTypeId=15779&reportTitle=GIS+Report&showHTMLView=&mimicKey",
}

TECH_KEYWORDS: dict[str, list[str]] = {
    "solar":      ["solar", "pv", "photovoltaic"],
    "wind":       ["wind", "offshore wind", "onshore wind"],
    "bess":       ["battery", "bess", "storage", "energy storage", "li-ion"],
    "nuclear":    ["nuclear", "nuc", "smr", "small modular"],
    "gas":        ["gas", "natural gas", "combined cycle", "combustion turbine", "ct", "cc", "peaker"],
    "hydro":      ["hydro", "hydroelectric", "pumped storage", "psh"],
    "geothermal": ["geothermal", "geo"],
}

# EIA fuel code → technology label
EIA_FUEL_TO_TECH = {
    "SUN": "Solar", "WND": "Wind", "MWH": "Bess", "WAT": "Hydro",
    "NUC": "Nuclear", "NG": "Gas", "DFO": "Gas", "GEO": "Geothermal",
    "BIO": "Biomass", "COL": "Coal", "OTH": "Other",
}

# EIA Balancing Authority code → ISO name
# 860M uses different codes than the fuel-type API
EIA_BA_TO_ISO = {
    # 860M BA codes (from generator data)
    "CISO": "caiso", "ERCO": "ercot", "MISO": "miso",
    "PJM":  "pjm",   "NYIS": "nyiso", "ISNE": "isone",
    "SWPP": "spp",   "BPAT": "bpa",   "SOCO": "soco",
    "AECI": "aeci",  "WAUW": "western", "WACM": "western",
    # Fuel-mix API RTO codes (kept for compatibility)
    "CALI": "caiso", "NYIS": "nyiso", "ISNE": "isone",
}

STATUS_ACTIVE = {"active", "pending", "under study", "in service", "ia executed"}


def _normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [re.sub(r"\s+", "_", str(c).strip().lower()) for c in df.columns]
    return df


def _infer_tech(df: pd.DataFrame) -> pd.Series:
    text_cols = [c for c in df.columns if any(k in c for k in
                 ["type", "tech", "fuel", "resource", "gen", "unit", "energy"])]
    combined = df[text_cols].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
    result = pd.Series(["Other"] * len(df), index=df.index)
    for tech, keywords in TECH_KEYWORDS.items():
        mask = combined.str.contains("|".join(keywords), regex=True, na=False)
        result[mask] = tech.title()
    return result


class QueueClient:
    """Downloads and normalizes interconnection queue data from ISOs and EIA."""

    def __init__(self, eia_api_key: Optional[str] = None):
        self._api_key = eia_api_key
        self._http = RetryClient(
            timeout=90,
            headers={"User-Agent": "Mozilla/5.0 GridPulse/0.1 (grid intelligence research)"},
        )
        self._eia_cache: Optional[tuple] = None   # (timestamp, DataFrame)
        self._eia_ttl: float = 3600               # 1 hour cache TTL

    # ── EIA Form 860M (primary source — always works) ─────────────────────────
    def eia_pipeline(self) -> pd.DataFrame:
        """
        EIA Form 860M Monthly — planned/proposed generators from the latest
        published Excel file. Parses the 'Proposed Additions' sheet.

        Returns: iso, technology, capacity_mw, state, status, planned_year, lat, lon, source=eia
        """
        # Return cached result if still fresh
        if self._eia_cache is not None:
            ts, cached_df = self._eia_cache
            if time.time() - ts < self._eia_ttl:
                return cached_df.copy()

        import re as _re

        eia_page = "https://www.eia.gov/electricity/data/eia860m/"
        try:
            page = self._http.get(eia_page)
            links = _re.findall(
                r"/electricity/data/eia860m/xls/[^\"']+\.xlsx", page.text, _re.I
            )
            if not links:
                return pd.DataFrame()
            # december/october entries sometimes return HTML stubs — iterate to find real xlsx
            xf = None
            for link in links:
                url = "https://www.eia.gov" + link
                resp = self._http.get(url)
                if resp.content[:2] == b"PK":  # valid xlsx magic bytes
                    xf = pd.ExcelFile(io.BytesIO(resp.content), engine="openpyxl")
                    break
            if xf is None:
                return pd.DataFrame()
        except Exception:
            return pd.DataFrame()

        # Find the planned generators sheet (EIA 860M calls it "Planned")
        sheet = next(
            (s for s in xf.sheet_names if "planned" in s.lower() and "pr" not in s.lower()),
            xf.sheet_names[0],
        )
        try:
            # EIA 860M has 2 title rows before the real header (row index 2)
            # Detect the actual header row by scanning for the "State" column
            raw = xf.parse(sheet, header=None, nrows=8)
            header_row = 2  # default for EIA 860M format
            for i, row in raw.iterrows():
                vals = row.dropna().astype(str).str.strip().str.lower().tolist()
                if "state" in vals and any("capacity" in v or "nameplate" in v for v in vals):
                    header_row = i
                    break
            df = xf.parse(sheet, header=header_row)
            df = _normalize_cols(df)
        except Exception:
            return pd.DataFrame()

        if df.empty:
            return pd.DataFrame()

        # Column detection — EIA 860M normalized names (after _normalize_cols):
        # "nameplate_capacity_(mw)", "technology", "plant_state",
        # "balancing_authority_code", "planned_operation_year", "status"
        mw_col = next((c for c in df.columns if "nameplate" in c and "mw" in c), None) or \
                 next((c for c in df.columns if "capacity" in c and "mw" in c), None) or \
                 next((c for c in df.columns if "mw" in c and "net" not in c and "winter" not in c), None)
        tech_col = next((c for c in df.columns if c == "technology"), None)
        fuel_col = next((c for c in df.columns if "energy_source" in c), None)
        state_col = next((c for c in df.columns if c in ("plant_state", "state", "stateid")), None)
        status_col = next((c for c in df.columns if c == "status"), None)
        ba_col = next((c for c in df.columns if "balancing_authority" in c), None)
        year_col = next((c for c in df.columns if "planned_operation_year" in c), None) or \
                   next((c for c in df.columns if "planned" in c and "year" in c), None)

        out = pd.DataFrame()
        out["capacity_mw"] = pd.to_numeric(df[mw_col], errors="coerce") if mw_col else pd.NA

        # Technology: prefer full text from "Technology" col; map fuel code as fallback
        if tech_col:
            # Simplify verbose EIA labels → our standard tech buckets
            tech_map = {
                "Solar Photovoltaic": "Solar", "Onshore Wind Turbine": "Wind",
                "Offshore Wind Turbine": "Wind", "Batteries": "Bess",
                "Natural Gas Fired Combined Cycle": "Gas",
                "Natural Gas Fired Combustion Turbine": "Gas",
                "Natural Gas Steam Turbine": "Gas",
                "Nuclear": "Nuclear", "Conventional Hydroelectric": "Hydro",
                "Pumped Storage": "Hydro", "Geothermal": "Geothermal",
                "Wood/Wood Waste Biomass": "Biomass",
                "Landfill Gas": "Biomass", "Municipal Solid Waste": "Biomass",
                "Petroleum Liquids": "Gas", "Coal": "Coal",
                "All Other": "Other", "nan": "Other",
            }
            out["technology"] = df[tech_col].astype(str).map(
                lambda t: tech_map.get(t, t if len(t) < 20 else "Other")
            )
        elif fuel_col:
            out["technology"] = df[fuel_col].map(EIA_FUEL_TO_TECH).fillna("Other")
        else:
            out["technology"] = "Other"

        out["state"] = df[state_col].astype(str).str.upper().str.strip() if state_col else ""
        out["iso"] = df[ba_col].map(EIA_BA_TO_ISO).fillna("other") if ba_col else "other"
        out["status"] = df[status_col].astype(str).str.strip() if status_col else "Planned"
        out["planned_year"] = pd.to_numeric(df[year_col], errors="coerce").astype("Int64") if year_col else pd.NA

        # Latitude / longitude — EIA 860M includes these as the last two columns
        lat_col = next((c for c in df.columns if "latitude" in c), None)
        lon_col = next((c for c in df.columns if "longitude" in c), None)
        out["lat"] = pd.to_numeric(df[lat_col], errors="coerce") if lat_col else pd.NA
        out["lon"] = pd.to_numeric(df[lon_col], errors="coerce") if lon_col else pd.NA

        out["source"] = "eia"

        result = out.dropna(subset=["capacity_mw"]).reset_index(drop=True)
        self._eia_cache = (time.time(), result)
        return result.copy()

    # ── MISO public queue CSV ──────────────────────────────────────────────────
    def miso(self) -> pd.DataFrame:
        try:
            resp = self._http.get(QUEUE_URLS["miso"])
            if resp.status_code != 200:
                return pd.DataFrame()
            df = _normalize_cols(pd.read_csv(io.BytesIO(resp.content), low_memory=False))
        except Exception:
            return pd.DataFrame()

        mw_col = next((c for c in df.columns if "mw" in c and "net" in c), None) or \
                 next((c for c in df.columns if "mw" in c), None)
        date_col = next((c for c in df.columns if "queue" in c and "date" in c), None)
        status_col = next((c for c in df.columns if "status" in c), None)
        state_col = next((c for c in df.columns if c in ("state", "st")), None)

        out = pd.DataFrame()
        out["iso"] = "miso"
        out["technology"] = _infer_tech(df)
        out["capacity_mw"] = pd.to_numeric(df[mw_col], errors="coerce") if mw_col else pd.NA
        out["state"] = df[state_col].astype(str) if state_col else ""
        out["status"] = df[status_col].astype(str) if status_col else ""
        out["queue_date"] = pd.to_datetime(df[date_col], errors="coerce") if date_col else pd.NaT
        out["source"] = "miso"

        return out.dropna(subset=["capacity_mw"]).reset_index(drop=True)

    # ── PJM (best-effort) ─────────────────────────────────────────────────────
    def pjm(self) -> pd.DataFrame:
        xf = self._fetch_excel(QUEUE_URLS["pjm"])
        if xf is None:
            return pd.DataFrame()

        df = None
        for sheet in xf.sheet_names:
            try:
                candidate = _normalize_cols(xf.parse(sheet, header=0))
                if len(candidate) > 20:
                    df = candidate
                    break
            except Exception:
                continue

        if df is None or df.empty:
            return pd.DataFrame()

        mw_col = next((c for c in df.columns if "mw" in c and "ac" in c), None) or \
                 next((c for c in df.columns if "mw" in c), None)
        date_col = next((c for c in df.columns if "queue" in c and "date" in c), None)
        status_col = next((c for c in df.columns if "status" in c), None)
        state_col = next((c for c in df.columns if c in ("state", "state_code")), None)

        out = pd.DataFrame()
        out["iso"] = "pjm"
        out["technology"] = _infer_tech(df)
        out["capacity_mw"] = pd.to_numeric(df[mw_col], errors="coerce") if mw_col else pd.NA
        out["state"] = df[state_col].astype(str) if state_col else ""
        out["status"] = df[status_col].astype(str).str.strip() if status_col else ""
        out["queue_date"] = pd.to_datetime(df[date_col], errors="coerce") if date_col else pd.NaT
        out["source"] = "pjm"

        return out.dropna(subset=["capacity_mw"]).reset_index(drop=True)

    def _fetch_excel(self, url: str) -> Optional[pd.ExcelFile]:
        try:
            resp = self._http.get(url)
            if resp.status_code != 200:
                return None
            return pd.ExcelFile(io.BytesIO(resp.content))
        except Exception:
            return None

    # ── Aggregation ───────────────────────────────────────────────────────────
    def summary(
        self,
        iso: str = "all",
        tech: Optional[str] = None,
        min_mw: float = 0,
        status: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Aggregate queue across all sources (EIA primary, ISO-specific secondary).

        Parameters
        ----------
        iso    : Filter by ISO or 'all'
        tech   : 'solar', 'wind', 'bess', 'gas', 'nuclear', 'hydro'
        min_mw : Minimum project capacity (MW)
        status : Filter by project status keyword
        """
        non_empty = [f for f in [self.eia_pipeline(), self.miso(), self.pjm()] if not f.empty]
        if not non_empty:
            return pd.DataFrame()
        df = pd.concat(non_empty, ignore_index=True)

        if df.empty:
            return df

        if iso != "all":
            df = df[df["iso"].str.contains(iso.lower(), case=False, na=False)]
        if tech:
            df = df[df["technology"].str.strip().str.title() == tech.strip().title()]
        if min_mw > 0:
            df = df[df["capacity_mw"] >= min_mw]
        if status:
            df = df[df["status"].str.lower().str.contains(status.lower(), na=False)]

        return df.sort_values("capacity_mw", ascending=False).reset_index(drop=True)

    def stats(self, df: Optional[pd.DataFrame] = None) -> dict:
        """Summary statistics for a queue DataFrame."""
        if df is None:
            df = self.summary()
        if df.empty:
            return {}

        total_mw = df["capacity_mw"].sum()
        by_tech = (df.groupby("technology")["capacity_mw"]
                   .agg(["sum", "count"]).reset_index())
        by_tech.columns = ["technology", "total_mw", "projects"]
        by_iso = (df.groupby("iso")["capacity_mw"]
                  .agg(["sum", "count"]).reset_index())
        by_iso.columns = ["iso", "total_mw", "projects"]

        # State breakdown (for geographic intelligence)
        by_state = pd.DataFrame()
        if "state" in df.columns:
            by_state = (df[df["state"].str.len() == 2]
                        .groupby("state")["capacity_mw"]
                        .sum().reset_index()
                        .rename(columns={"capacity_mw": "total_mw"})
                        .sort_values("total_mw", ascending=False)
                        .head(10))

        # Explicit Python-type conversion to prevent numpy serialization issues
        def _to_records(frame: pd.DataFrame) -> list:
            out = []
            for _, row in frame.iterrows():
                out.append({k: (float(v) if hasattr(v, "item") and isinstance(float(v), float) else
                                int(v) if hasattr(v, "item") else v)
                            for k, v in row.items()})
            return out

        return {
            "total_mw": round(float(total_mw), 0),
            "total_projects": int(len(df)),
            "by_technology": _to_records(by_tech.sort_values("total_mw", ascending=False)),
            "by_iso": _to_records(by_iso.sort_values("total_mw", ascending=False)),
            "by_state": _to_records(by_state) if not by_state.empty else [],
            "sources": df["source"].unique().tolist() if "source" in df.columns else [],
        }

    def close(self):
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
