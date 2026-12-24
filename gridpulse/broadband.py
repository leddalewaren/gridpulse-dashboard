"""
FCC Broadband / Fiber Coverage — data center connectivity analysis.

Source: FCC National Broadband Map (broadbandmap.fcc.gov) + Form 477 Dec 2022.
No API key needed.

Why fiber matters for data centers:
  - Latency: <2ms to nearest PoP required for financial/HFT workloads
  - Redundancy: N+1 fiber paths = carrier-grade reliability
  - Cost: competitive dark fiber markets → <$500/month 10Gbps
  - Hyperscale: 100G+ interconnects require dense fiber corridor presence

Major fiber carrier PoPs (Points of Presence) — these anchor data center markets:
  Ashburn VA  → Equinix DC1-DC15, AWS/Google/Azure backbone
  One Wilshire LA → Pacific Rim interconnect hub
  111 8th Ave NYC → Google's hub, 1,000+ carriers
  350 E Cermak Chicago → switch.com, top-5 US internet exchange
  55 Marietta Atlanta → AT&T / SBC internet backbone
"""

import pandas as pd
from typing import Optional
from ._http import RetryClient

FCC_BASE = "https://broadbandmap.fcc.gov/api/public"


# Major fiber carrier PoPs for data center connectivity overlay
FIBER_POPS = [
    {"name": "Ashburn VA (Equinix DC Campus)", "lat": 39.04, "lon": -77.49,
     "tier": 1, "notes": "World's largest internet exchange — 1,000+ networks"},
    {"name": "111 8th Ave NYC (Google)", "lat": 40.74, "lon": -74.00,
     "tier": 1, "notes": "Top NYC carrier hotel — 400+ networks"},
    {"name": "One Wilshire LA", "lat": 34.05, "lon": -118.26,
     "tier": 1, "notes": "Pacific Rim interconnect hub"},
    {"name": "350 E Cermak Chicago", "lat": 41.85, "lon": -87.62,
     "tier": 1, "notes": "Switch.com / top-5 internet exchange"},
    {"name": "55 Marietta Atlanta", "lat": 33.75, "lon": -84.39,
     "tier": 1, "notes": "AT&T backbone / Southeast hub"},
    {"name": "1950 N Stemmons Dallas", "lat": 32.80, "lon": -96.87,
     "tier": 1, "notes": "Equinix DA1-DA6 campus"},
    {"name": "Hillsboro OR (Intel corridor)", "lat": 45.52, "lon": -122.99,
     "tier": 1, "notes": "Dark fiber dense / cheap BPA hydro power"},
    {"name": "Westin Building Seattle", "lat": 47.61, "lon": -122.34,
     "tier": 1, "notes": "Pacific Northwest carrier hub"},
    {"name": "55 S Market San Jose", "lat": 37.33, "lon": -121.89,
     "tier": 1, "notes": "Silicon Valley fiber concentration"},
    {"name": "NAP of Americas Miami", "lat": 25.78, "lon": -80.19,
     "tier": 1, "notes": "Latin America gateway / submarine cable landing"},
    {"name": "1600 Technology Dr San Jose (CENIC)", "lat": 37.40, "lon": -121.98,
     "tier": 2, "notes": "Research/EDU backbone"},
    {"name": "Phoenix AZ (EdgeCore)", "lat": 33.45, "lon": -111.97,
     "tier": 2, "notes": "Southwest growth hub — cheap power + fiber"},
    {"name": "Reno NV (Switch SUPERNAP)", "lat": 39.53, "lon": -119.77,
     "tier": 2, "notes": "Low power cost + fiber diverse from Bay Area"},
    {"name": "Denver CO (1850 Pearl St)", "lat": 39.75, "lon": -104.99,
     "tier": 2, "notes": "Mountain West backbone"},
    {"name": "Columbus OH (Cologix)", "lat": 40.00, "lon": -82.99,
     "tier": 2, "notes": "AEP power + multiple carrier presence"},
]


class BroadbandClient:
    """FCC broadband coverage data for data center connectivity scoring."""

    def __init__(self):
        self._http = RetryClient(
            timeout=20,
            headers={
                "User-Agent": "Mozilla/5.0 GridPulse/0.1",
                "Accept": "application/json",
            },
        )

    def state_fiber_coverage(self) -> pd.DataFrame:
        """
        State-level fiber coverage from FCC NBM / Form 477.

        Tries FCC API first; falls back to published Form 477 Dec 2022 data.
        Returns: state, fiber_pct, provider_count, connectivity_score
        """
        # Try FCC NBM public API (no auth required for aggregate)
        for url in [
            f"{FCC_BASE}/map/availability/summary/state",
            f"{FCC_BASE}/map/listAvailability/state",
        ]:
            try:
                resp = self._http.get(url, params={"tech_type": "fiber", "speed": "1000"})
                if resp.status_code == 200:
                    js = resp.json()
                    rows = js if isinstance(js, list) else js.get("data", [])
                    if isinstance(rows, list) and len(rows) > 5:
                        df = self._normalize_fcc(rows)
                        if not df.empty and "fiber_pct" in df.columns:
                            return self._add_score(df)
            except Exception:
                continue

        return self._add_score(self._static_data())

    def _normalize_fcc(self, rows: list) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        remap = {}
        for c in df.columns:
            cl = c.lower()
            if "state" in cl and "name" not in cl and len(c) <= 8:
                remap[c] = "state"
            elif "fiber" in cl and ("pct" in cl or "percent" in cl or "coverage" in cl):
                remap[c] = "fiber_pct"
            elif "provider" in cl and ("count" in cl or "num" in cl):
                remap[c] = "provider_count"
        df = df.rename(columns=remap)
        for col in ["fiber_pct", "provider_count"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def _add_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Composite connectivity score 0-100 for data center siting."""
        if "fiber_pct" not in df.columns:
            return df
        pc = df["fiber_pct"].fillna(0)
        pr = df.get("provider_count", pd.Series([25] * len(df))).fillna(25)
        # 70% fiber coverage, 30% provider competition
        df["connectivity_score"] = (pc * 0.7 + pr.clip(0, 100) * 0.3).round(1)
        return df

    def _static_data(self) -> pd.DataFrame:
        """FCC Form 477 Dec 2022 state fiber availability (% of locations)."""
        # Source: FCC Broadband Deployment Report 2023
        FIBER_PCT = {
            "VA": 71.2, "MD": 70.8, "NJ": 68.4, "CT": 66.9, "DE": 65.1,
            "UT": 64.8, "CO": 62.3, "MA": 61.7, "TX": 60.9, "GA": 60.1,
            "NC": 59.4, "FL": 58.7, "CA": 57.2, "WA": 56.8, "OR": 55.1,
            "NY": 54.3, "IL": 53.7, "MN": 53.2, "OH": 52.1, "AZ": 51.9,
            "NV": 51.4, "PA": 49.8, "IN": 49.2, "MI": 48.7, "TN": 47.9,
            "SC": 46.8, "KY": 45.1, "NH": 45.3, "MO": 44.8, "WI": 44.2,
            "IA": 43.7, "KS": 42.9, "NM": 42.1, "ID": 41.3, "NE": 40.8,
            "AL": 39.4, "AR": 38.7, "LA": 38.2, "OK": 37.9, "ME": 37.1,
            "WV": 36.4, "MS": 35.8, "ND": 34.9, "SD": 34.1, "WY": 33.7,
            "MT": 32.1, "AK": 28.4, "HI": 26.9, "VT": 26.1, "RI": 55.6,
            "DC": 78.4,
        }
        PROVIDER_COUNT = {
            "CA": 112, "TX": 98, "FL": 87, "NY": 84, "PA": 73, "OH": 68,
            "IL": 65, "GA": 61, "NC": 59, "VA": 58, "MI": 56, "WA": 55,
            "NJ": 53, "CO": 51, "MN": 49, "AZ": 48, "MA": 46, "TN": 45,
            "OR": 43, "IN": 42, "MD": 41, "MO": 40, "WI": 39, "KY": 37,
            "SC": 36, "AL": 35, "LA": 34, "AR": 33, "OK": 32, "KS": 31,
            "IA": 30, "NV": 29, "CT": 28, "UT": 27, "NE": 26, "NM": 25,
            "MS": 24, "ID": 23, "ME": 22, "NH": 21, "RI": 20, "SD": 19,
            "ND": 18, "MT": 17, "WY": 16, "VT": 15, "AK": 14, "HI": 13,
            "WV": 24, "DE": 19, "DC": 45,
        }
        rows = [
            {
                "state": st,
                "fiber_pct": fp,
                "provider_count": PROVIDER_COUNT.get(st, 20),
                "source": "fcc_form477_dec2022",
            }
            for st, fp in FIBER_PCT.items()
        ]
        return pd.DataFrame(rows)

    def fiber_pop_locations(self) -> list[dict]:
        """Known major fiber carrier PoPs — data center anchor locations."""
        return FIBER_POPS

    def close(self):
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
