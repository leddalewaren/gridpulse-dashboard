"""
ISO New England LMP client.

Free account: https://webservices.iso-ne.com/ → Register
Store credentials in .env:
    ISONE_USERNAME=your_email@example.com
    ISONE_PASSWORD=your_password

Covers 8 load zones across 6 states:
    .Z.MAINE          → Maine
    .Z.NEWHAMPSHIRE   → New Hampshire
    .Z.VERMONT        → Vermont
    .Z.CONNECTICUT    → Connecticut
    .Z.RHODEISLAND    → Rhode Island
    .Z.SEMASS         → Southeast Massachusetts
    .Z.WCMASS         → West/Central Massachusetts
    .Z.NEMASSBOST     → Northeast Mass + Boston
"""

import pandas as pd
from typing import Optional
from ._http import RetryClient

BASE = "https://webservices.iso-ne.com/api/v1.1"

# Pretty names for the 8 ISO-NE load zones
ZONE_NAMES = {
    ".Z.MAINE":        "Maine",
    ".Z.NEWHAMPSHIRE": "New Hampshire",
    ".Z.VERMONT":      "Vermont",
    ".Z.CONNECTICUT":  "Connecticut",
    ".Z.RHODEISLAND":  "Rhode Island",
    ".Z.SEMASS":       "SE Massachusetts",
    ".Z.WCMASS":       "W/C Massachusetts",
    ".Z.NEMASSBOST":   "NE Mass + Boston",
}

# States that map to ISO-NE and which zones are most relevant to them
STATE_ZONES = {
    "ME": [".Z.MAINE"],
    "NH": [".Z.NEWHAMPSHIRE"],
    "VT": [".Z.VERMONT"],
    "CT": [".Z.CONNECTICUT"],
    "RI": [".Z.RHODEISLAND"],
    "MA": [".Z.SEMASS", ".Z.WCMASS", ".Z.NEMASSBOST"],
}


class ISONEClient:
    """ISO New England LMP and grid data client."""

    def __init__(self, username: str, password: str):
        self._auth = (username, password)
        self._http = RetryClient(
            timeout=30,
            auth=(username, password),
            headers={"User-Agent": "GridPulse/0.1", "Accept": "application/json"},
        )

    def lmp(self) -> pd.DataFrame:
        """
        Current 5-minute LMP for all 8 ISO-NE load zones.

        Returns columns: zone, zone_name, lmp, energy, congestion, loss, iso
        """
        try:
            resp = self._http.get(f"{BASE}/fiveminutelmp/current")
            data = resp.json()
        except Exception as e:
            raise RuntimeError(f"ISO-NE API error: {e}") from e

        # Response structure: {"FiveMinLmps": {"FiveMinLmp": [...]}}
        raw = data.get("FiveMinLmps", {}).get("FiveMinLmp", [])
        if isinstance(raw, dict):
            raw = [raw]

        rows = []
        for item in raw:
            loc = item.get("Location", {})
            zone_id = loc.get("$", "")          # zone name is in the "$" key
            loc_type = loc.get("@LocType", "")
            if loc_type != "LOAD ZONE":
                continue  # skip HUB and individual nodes, keep only load zones
            rows.append({
                "zone":       zone_id,
                "zone_name":  ZONE_NAMES.get(zone_id, zone_id),
                "lmp":        round(float(item.get("LmpTotal", 0) or 0), 2),
                "energy":     round(float(item.get("EnergyComponent", 0) or 0), 2),
                "congestion": round(float(item.get("CongestionComponent", 0) or 0), 2),
                "loss":       round(float(item.get("LossComponent", 0) or 0), 2),
                "iso":        "isone",
            })

        return pd.DataFrame(rows)

    def lmp_for_state(self, state: str) -> pd.DataFrame:
        """Filter LMP data to zones relevant for a given state (2-letter code)."""
        df = self.lmp()
        if df.empty:
            return df
        relevant = STATE_ZONES.get(state.upper(), [])
        if not relevant:
            return df  # return all zones if state not mapped
        return df[df["zone"].isin(relevant)].reset_index(drop=True)

    def close(self):
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
