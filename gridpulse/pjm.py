"""
PJM Interconnection LMP client.

Free API key: https://dataminer2.pjm.com/
    1. Create a free account
    2. Go to Profile → API Subscriptions → Subscribe to "Default" (free)
    3. Copy your Subscription Key
Store in .env: PJM_API_KEY=your_subscription_key

PJM covers 13 states + DC:
    PA, NJ, DE, MD, DC, VA, WV, OH, KY, NC (partial),
    MI (partial), IN (partial), IL (COMED)

Zone breakdown by state:
    PA: METED, PECO, PENELEC, PPL, DUQ
    NJ: JCPL, PSEG, RECO, AECO
    MD/DC: PEPCO, BGE
    VA: DOM (Dominion)
    WV: APS (Appalachian Power)
    OH: AEP, ATSI, DEOK, DAY
    KY: EKPC
    MI: AEP (partial)
    IL: COMED
    IN: AEP (partial)
"""

import time
import pandas as pd
from typing import Optional
from ._http import RetryClient

BASE = "https://api.pjm.com/api/v1"

# Module-level response cache — PJM rate limit is 6 req/min for non-members.
# Cache lmp_zones() for at least 15 seconds between live API calls.
_CACHE_TTL = 15  # seconds
_zone_cache: dict = {"df": None, "ts": 0.0, "data_date": None}

# PJM pricing zone → state(s) mapping
# Each zone is a utility aggregate pricing area
ZONE_STATES: dict[str, list[str]] = {
    # Pennsylvania
    "METED":   ["PA"],  # Metropolitan Edison
    "PECO":    ["PA"],  # PECO Energy (Philadelphia area)
    "PENELEC": ["PA"],  # Pennsylvania Electric (NW PA)
    "PPL":     ["PA"],  # PP&L (Central/Eastern PA)
    "DUQ":     ["PA"],  # Duquesne Light (Pittsburgh)
    # New Jersey
    "JCPL":    ["NJ"],  # Jersey Central Power & Light
    "PSEG":    ["NJ"],  # Public Service Enterprise Group
    "RECO":    ["NJ"],  # Rockland Electric (NJ/NY border)
    "AECO":    ["NJ"],  # Atlantic City Electric
    # Delaware — Delmarva Power & Light (part of Exelon/PEPCO Holdings)
    "DPL":     ["DE"],  # Delmarva Power & Light (DE, eastern MD shore)
    # Maryland / DC
    "PEPCO":   ["MD", "DC"],  # Potomac Electric Power (MD + DC)
    "BGE":     ["MD"],        # Baltimore Gas & Electric
    # Virginia
    "DOM":     ["VA"],  # Dominion Virginia Power
    # West Virginia
    "APS":     ["WV"],  # Appalachian Power (WV, VA)
    # Ohio
    "AEP":     ["OH", "WV", "IN"],  # American Electric Power
    "ATSI":    ["OH", "PA"],         # American Transmission Systems
    "DEOK":    ["OH", "KY"],         # Duke Energy Ohio/Kentucky
    "DAY":     ["OH"],               # Dayton Power & Light
    # Kentucky
    "EKPC":    ["KY"],  # East Kentucky Power Cooperative
    # Illinois
    "COMED":   ["IL"],  # Commonwealth Edison
    # Michigan (partial)
    "DLCO":    ["PA"],  # Duquesne Light (alternative name)
    # Ohio Valley Electric Corp (joint power agency: OH, KY, IN)
    "OVEC":    ["OH", "KY", "IN"],
    # PJM system-wide aggregate (no state)
    "MID-ATL/APS": ["WV", "VA"],  # Mid-Atlantic / Appalachian Power aggregate
}

# Reverse: state → list of relevant zone names
STATE_ZONES: dict[str, list[str]] = {}
for zone, states in ZONE_STATES.items():
    for s in states:
        STATE_ZONES.setdefault(s, []).append(zone)

# System-wide PJM hub for reference
PJM_SYSTEM_NODES = {"PJM-RTO", "AEP-DAYTON", "DOM-HUB", "NI-HUB", "WEST-HUB"}


class PJMClient:
    """PJM Interconnection real-time LMP client."""

    def __init__(self, api_key: str):
        self._key = api_key
        self._http = RetryClient(
            timeout=30,
            headers={
                "Ocp-Apim-Subscription-Key": api_key,
                "User-Agent": "GridPulse/0.1",
                "Accept": "application/json",
            },
        )

    def lmp_zones(self) -> pd.DataFrame:
        """
        Latest real-time LMP for all PJM zone/aggregate pricing areas.

        Returns columns: zone, lmp, energy, congestion, loss, iso

        Cached for 15 seconds — PJM non-member rate limit is 6 req/min.
        """
        global _zone_cache
        if _zone_cache["df"] is not None and time.time() - _zone_cache["ts"] < _CACHE_TTL:
            return _zone_cache["df"].copy()

        from datetime import date, timedelta
        # PJM posts verified hourly prices the next business morning, so a weekend arrives on Monday.
        # Walk back up to 4 days to find the most recent day with published data.
        # 24 h × 23 zones = 552 rows/day — well within rowCount=600 per call.
        items = []
        data_date = None
        for days_back in range(1, 5):
            d = (date.today() - timedelta(days=days_back)).isoformat()
            try:
                url = (
                    f"{BASE}/rt_hrl_lmps"
                    f"?startRow=1&rowCount=600"
                    f"&datetime_beginning_ept={d}"
                    f"&type=ZONE"
                )
                resp = self._http.get(url)
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                items = resp.json().get("items", [])
                if items:
                    data_date = d  # remember which day had data
                    break          # stop walking back
            except Exception:
                continue   # try next day_back before giving up

        if not items:
            return pd.DataFrame()

        df = pd.DataFrame(items)

        # Take only the latest hour (API returns ZONE rows sorted desc by datetime)
        latest_hour_str = None
        if "datetime_beginning_ept" in df.columns:
            df["datetime_beginning_ept"] = pd.to_datetime(df["datetime_beginning_ept"], errors="coerce")
            latest_dt = df["datetime_beginning_ept"].max()
            df = df[df["datetime_beginning_ept"] == latest_dt].copy()
            latest_hour_str = str(latest_dt)[:16] if pd.notna(latest_dt) else None

        rows = []
        for _, row in df.iterrows():
            name = str(row.get("pnode_name", "")).strip()
            if not name:
                continue
            zone_label = name.replace("-ZONE", "").strip()
            try:
                lmp  = round(float(row.get("total_lmp_rt") or 0), 2)
                eng  = round(float(row.get("system_energy_price_rt") or 0), 2)
                cong = round(float(row.get("congestion_price_rt") or 0), 2)
                loss = round(float(row.get("marginal_loss_price_rt") or 0), 2)
            except (ValueError, TypeError):
                continue
            rows.append({"zone": zone_label, "lmp": lmp, "energy": eng,
                         "congestion": cong, "loss": loss, "iso": "pjm",
                         "data_date": data_date, "hour_ept": latest_hour_str})

        result = pd.DataFrame(rows)
        _zone_cache["df"] = result.copy()
        _zone_cache["data_date"] = data_date
        _zone_cache["ts"] = time.time()
        return result

    def lmp_for_state(self, state: str) -> pd.DataFrame:
        """
        Return LMP data filtered to zones relevant for a given 2-letter state code.
        Falls back to all zones if state not mapped.
        """
        df = self.lmp_zones()
        if df.empty:
            return df
        relevant = STATE_ZONES.get(state.upper(), [])
        if not relevant:
            return df
        # Filter by zone name prefix match (PJM zone names often match utility acronyms)
        mask = df["zone"].apply(
            lambda z: any(str(z).upper().startswith(r) for r in relevant)
        )
        filtered = df[mask].reset_index(drop=True)
        return filtered if not filtered.empty else df  # fall back to all if no match

    def hub_prices(self) -> dict[str, float]:
        """System-wide PJM hub prices — used as LMP reference."""
        df = self.lmp_zones()
        if df.empty:
            return {}
        hubs = df[df["zone"].str.contains("Hub|RTO", case=False, na=False)]
        return {str(r["zone"]): float(r["lmp"]) for _, r in hubs.iterrows()}

    def close(self):
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
