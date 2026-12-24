"""
MISO (Midcontinent Independent System Operator) public data client.

No authentication required — uses the public MISO dashboard API:
    https://public-api.misoenergy.org/

MISO covers 15 states:
    MN, ND, SD, IA, WI, MI, IN, IL, MO, AR, LA, MS
    (+ small portions of KY, MT, and North TX)

Hub zones (aggregate pricing areas):
    MINN.HUB     → Minnesota / North region (MN, ND, SD, IA, WI)
    MICHIGAN.HUB → Michigan (MI)
    ILLINOIS.HUB → Illinois (IL)
    INDIANA.HUB  → Indiana (IN)
    ARKANSAS.HUB → Arkansas (AR)
    LOUISIANA.HUB→ Louisiana (LA)
    MS.HUB       → Mississippi (MS)
    TEXAS.HUB    → North TX (MISO footprint, very small)
"""

import pandas as pd
from ._http import RetryClient

_BASE = "https://public-api.misoenergy.org/api"

# Hub node names as returned by the MISO API
HUB_NODES = {
    "MINN.HUB":     "Minnesota Hub",
    "MICHIGAN.HUB": "Michigan Hub",
    "ILLINOIS.HUB": "Illinois Hub",
    "INDIANA.HUB":  "Indiana Hub",
    "ARKANSAS.HUB": "Arkansas Hub",
    "LOUISIANA.HUB":"Louisiana Hub",
    "MS.HUB":       "Mississippi Hub",
    "TEXAS.HUB":    "Texas Hub",
}

# Hub → primary state(s)
HUB_STATES: dict[str, list[str]] = {
    "MINN.HUB":     ["MN", "ND", "SD", "IA", "WI"],
    "MICHIGAN.HUB": ["MI"],
    "ILLINOIS.HUB": ["IL", "MO"],
    "INDIANA.HUB":  ["IN"],
    "ARKANSAS.HUB": ["AR"],
    "LOUISIANA.HUB":["LA"],
    "MS.HUB":       ["MS"],
    "TEXAS.HUB":    ["TX"],
}

# Reverse: state → hub(s)
STATE_HUBS: dict[str, list[str]] = {}
for hub, states in HUB_STATES.items():
    for s in states:
        STATE_HUBS.setdefault(s, []).append(hub)


class MISOClient:
    """MISO public dashboard client — no auth required."""

    def __init__(self):
        self._http = RetryClient(
            timeout=15,
            headers={"User-Agent": "GridPulse/0.1", "Accept": "application/json"},
        )

    def _get(self, path: str) -> dict:
        resp = self._http.get(f"{_BASE}/{path}")
        resp.raise_for_status()
        return resp.json()

    # ── Hub LMPs ──────────────────────────────────────────────────────────

    def lmp_hubs(self) -> pd.DataFrame:
        """
        Current 5-minute real-time LMPs for all MISO hub pricing nodes.

        Returns columns: zone, lmp, congestion, loss, iso

        Data from GetLmpConsolidatedTable — refreshed every 5 minutes.
        """
        data = self._get("MarketPricing/GetLmpConsolidatedTable")
        nodes = data.get("LMPData", {}).get("FiveMinLMP", {}).get("PricingNode", [])
        if not nodes:
            return pd.DataFrame()

        rows = []
        for n in nodes:
            name = str(n.get("name", "")).strip()
            if name not in HUB_NODES:
                continue
            try:
                lmp  = round(float(n.get("LMP",  0) or 0), 2)
                mlc  = round(float(n.get("MLC",  0) or 0), 2)  # marginal loss component
                mcc  = round(float(n.get("MCC",  0) or 0), 2)  # marginal congestion component
                # energy component = LMP - MLC - MCC
                energy = round(lmp - mlc - mcc, 2)
            except (ValueError, TypeError):
                continue
            rows.append({
                "zone":       name,
                "zone_name":  HUB_NODES[name],
                "lmp":        lmp,
                "energy":     energy,
                "congestion": mcc,
                "loss":       mlc,
                "iso":        "miso",
            })

        return pd.DataFrame(rows)

    def lmp_for_state(self, state: str) -> pd.DataFrame:
        """Return hub LMPs for a given 2-letter state code."""
        df = self.lmp_hubs()
        if df.empty:
            return df
        relevant = STATE_HUBS.get(state.upper(), [])
        if not relevant:
            return df
        filtered = df[df["zone"].isin(relevant)].reset_index(drop=True)
        return filtered if not filtered.empty else df

    # ── System Snapshot ───────────────────────────────────────────────────

    def snapshot(self) -> dict:
        """
        MISO system-level snapshot: current demand, marginal energy cost.

        Returns: {load_mw, lmp_mwh, timestamp, iso}
        """
        data = self._get("Snapshot")
        result = {"iso": "miso", "load_mw": None, "lmp_mwh": None, "timestamp": ""}
        for item in data:
            t = item.get("t", "")
            v = str(item.get("v", "")).replace(",", "").replace("$", "").strip()
            ts = item.get("d", "")
            if "Current Demand" in t:
                try:
                    result["load_mw"] = round(float(v), 0)
                    result["timestamp"] = ts
                except (ValueError, TypeError):
                    pass
            elif "Marginal Energy Cost" in t:
                try:
                    result["lmp_mwh"] = round(float(v), 2)
                except (ValueError, TypeError):
                    pass
        return result

    # ── Fuel Mix ──────────────────────────────────────────────────────────

    def fuel_mix(self) -> pd.DataFrame:
        """
        Current MISO generation by fuel type (latest 5-min interval today).

        Returns columns: fuel, mwh, iso
        """
        data = self._get("FuelMix/Today")
        entries = data.get("Fuel", {}).get("Type", [])
        if not entries:
            return pd.DataFrame()

        # Pick latest interval: entries are ordered chronologically
        # Group by INTERVALEST and take the last timestamp
        by_ts: dict[str, dict] = {}
        for entry in entries:
            ts = entry.get("INTERVALEST", "")
            if ts not in by_ts:
                by_ts[ts] = {}
            fuel = str(entry.get("CATEGORY", "")).strip()
            mwh  = float(entry.get("ACT", 0) or 0)
            by_ts[ts][fuel] = mwh

        if not by_ts:
            return pd.DataFrame()

        latest_ts = sorted(by_ts.keys())[-1]
        snapshot  = by_ts[latest_ts]

        rows = []
        for fuel, mwh in snapshot.items():
            rows.append({"fuel": fuel, "mwh": round(mwh, 1), "iso": "miso"})
        return pd.DataFrame(rows)

    def close(self):
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __repr__(self):
        return "MISOClient(source='public-api.misoenergy.org')"
