"""
SPP (Southwest Power Pool) public market data client.

No authentication required — uses the SPP Portal file browser API:
    https://portal.spp.org/

Real-Time Balancing Market (RTBM) LMP data is posted every 5 minutes.
File tree: /YYYY/MM/By_Interval/DD/RTBM-LMP-SL-YYYYMMDDHHMM.csv

SPP footprint covers all or parts of:
    AR, IA, KS, LA, MN, MO, MT, NE, NM, ND, OK, SD, TX (N), WY
    + western RTO expansion (April 2026): AZ, CO, UT
"""
import io
import time
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd

from ._http import RetryClient

try:
    from zoneinfo import ZoneInfo
    _CENTRAL = ZoneInfo("America/Chicago")
except ImportError:
    import pytz
    _CENTRAL = pytz.timezone("America/Chicago")

_PORTAL = "https://portal.spp.org"
_FS_NAME = "rtbm-lmp-by-location"
_BROWSE_URL = f"{_PORTAL}/file-browser-api/"
_DOWNLOAD_URL = f"{_PORTAL}/file-browser-api/download/{_FS_NAME}"

# 5-minute LMP cache
_cache: dict = {"df": None, "ts": 0.0}
_path_cache: dict = {"path": None, "ts": 0.0}
_CACHE_TTL = 270  # seconds — slightly under 5 min so stale data refreshes

# SPP aggregate hub settlement locations → display name
_HUB_NAMES: dict[str, str] = {
    "SPPNORTH_HUB": "SPP North Hub",
    "SPPSOUTH_HUB": "SPP South Hub",
}

# Known representative settlement points (utility hubs / aggregates)
# Names must match Settlement Location values exactly as they appear in the RTBM CSV
_KNOWN_NODES: dict[str, str] = {
    # Kansas / Missouri
    "KCPLHUB":       "Kansas City P&L Hub",
    "KCPL_GMOC_HUB": "KCPL/GMOC Hub",
    # Oklahoma
    "GRDA_HUB":      "Grand River Dam Auth Hub",
    "CSWS_HUB":      "CSWS Hub (OK/AR)",
    "GSEC_HUB":      "Grady/SW Elec Hub (OK)",
    # Nebraska
    "LES_HUB":       "Lincoln Electric Hub (NE)",
    "NPPD.HUB.PY2018": "NE Public Power Hub",
    # New Mexico
    "PNM":           "Public Svc NM",
    # Colorado
    "PSCO":          "Public Svc Colorado",   # joined SPP April 2026
    # Utah / Wyoming
    "PACE":          "PacifiCorp East (UT/WY)", # joined SPP April 2026
    # Montana
    "NWMT":          "NorthWestern Energy (MT)",
    # Arizona
    "AZPS":          "AZ Public Svc",          # joined SPP April 2026
    # North/South Dakota
    "MDU":           "Montana-Dakota Utilities",
    # Basin Electric (WY/ND/SD)
    "BEPM_ER01":     "Basin Electric (WY/ND)",
    # SPS nodes (NM/TX panhandle)
    "SPS_WFEC_HUB25": "SPS/WFEC Hub (NM/TX)",
}

# State → preferred settlement location codes, in priority order.
# Names MUST match Settlement Location values in the SPP RTBM CSV exactly.
# lmp_for_state() returns first matching preferred node + both aggregate hubs.
STATE_NODES: dict[str, list[str]] = {
    "KS": ["KCPLHUB", "KCPL_GMOC_HUB", "SPPNORTH_HUB"],
    "OK": ["GRDA_HUB", "CSWS_HUB", "SPPSOUTH_HUB"],
    "NE": ["LES_HUB", "NPPD.HUB.PY2018", "SPPNORTH_HUB"],
    "WY": ["PACE", "BEPM_ER01", "SPPNORTH_HUB"],
    "MT": ["NWMT", "SPPNORTH_HUB"],
    "NM": ["PNM", "SPS_WFEC_HUB25", "SPPSOUTH_HUB"],
    "CO": ["PSCO", "SPPNORTH_HUB"],
    "AZ": ["AZPS", "SPPSOUTH_HUB"],
    "UT": ["PACE", "SPPNORTH_HUB"],
    "AR": ["CSWS_HUB", "SPPSOUTH_HUB"],
    "ND": ["MDU", "BEPM_ER01", "SPPNORTH_HUB"],
    "SD": ["MDU", "SPPNORTH_HUB"],
    "MO": ["KCPLHUB", "SPPNORTH_HUB"],
    "IA": ["SPPNORTH_HUB"],
    "MN": ["SPPNORTH_HUB"],
    "TX": ["SPS_WFEC_HUB25", "SPPSOUTH_HUB"],
    "LA": ["SPPSOUTH_HUB"],
}


class SPPClient:
    """
    SPP Integrated Marketplace public data client.
    No auth required — reads public RTBM-LMP CSV files from portal.spp.org.
    """

    def __init__(self):
        self._http = RetryClient(
            timeout=20,
            headers={
                "User-Agent": "GridPulse/0.1",
                "Accept": "*/*",
                "Referer": "https://portal.spp.org/",
            },
        )

    # ── Internal helpers ──────────────────────────────────────────────────

    def _browse(self, path: str) -> list:
        """List files/folders at a given path in the SPP portal file browser."""
        try:
            resp = self._http.get(
                _BROWSE_URL,
                params={"fsName": _FS_NAME, "path": path, "type": "folder"},
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _latest_file_path(self) -> Optional[str]:
        """
        Walk the SPP portal file tree to find the latest 5-min RTBM-LMP CSV.
        Tree layout: /YYYY/MM/By_Interval/DD/RTBM-LMP-SL-YYYYMMDDHHMM.csv
        """
        now = datetime.now(tz=_CENTRAL)

        # Try today, then yesterday (files lag ~5–10 min; rarely roll over midnight)
        for delta in (0, -1):
            day = now + timedelta(days=delta)
            year  = str(day.year)
            month = f"{day.month:02d}"
            dd    = f"{day.day:02d}"

            path = f"/{year}/{month}/By_Interval/{dd}"
            items = self._browse(path)
            # items are sorted by name ascending; latest file is last
            files = [x for x in items if x.get("type") == "file"
                     and x.get("name", "").upper().endswith(".CSV")]
            if files:
                return files[-1]["path"]

        return None

    def _download_csv(self, file_path: str) -> Optional[pd.DataFrame]:
        """Download a CSV file from the SPP portal and return as DataFrame."""
        try:
            resp = self._http.get(
                _DOWNLOAD_URL,
                params={"path": file_path},
            )
            if resp.status_code != 200:
                return None
            text = resp.text.strip()
            if len(text) < 50 or text.lower().startswith("<!") or text == "[]":
                return None
            return pd.read_csv(io.StringIO(text))
        except Exception:
            return None

    def _parse_raw(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        """Parse raw SPP CSV into standardized zone/lmp DataFrame."""
        # Normalize column names
        df_raw.columns = [str(c).strip() for c in df_raw.columns]
        col_lower = {c.lower(): c for c in df_raw.columns}

        # Actual portal CSV columns: Settlement Location, Pnode, LMP, MLC, MCC, MEC, BAA
        sl_col  = (col_lower.get("settlement location")
                   or col_lower.get("settlement_location")
                   or col_lower.get("pnode")
                   or col_lower.get("node"))
        lmp_col = col_lower.get("lmp") or col_lower.get("price")
        mcc_col = col_lower.get("mcc")
        mlc_col = col_lower.get("mlc")
        mec_col = col_lower.get("mec")

        if sl_col is None or lmp_col is None:
            return pd.DataFrame()

        # Filter for hub nodes: match against known lists + "HUB" in name
        all_known = set(_HUB_NAMES) | set(_KNOWN_NODES)
        name_series = df_raw[sl_col].astype(str).str.strip().str.upper()

        hub_mask = (name_series.isin(all_known)
                    | name_series.str.contains("HUB", na=False))

        subset = df_raw[hub_mask].copy()
        if subset.empty:
            subset = df_raw.copy()  # fallback: use all rows

        rows = []
        for _, row in subset.iterrows():
            node = str(row[sl_col]).strip().upper()
            try:
                lmp = round(float(row[lmp_col]), 2)
            except (ValueError, TypeError):
                continue

            def _safe(col):
                if col and col in df_raw.columns:
                    try:
                        return round(float(row[col]), 2)
                    except (ValueError, TypeError):
                        pass
                return None

            rows.append({
                "zone":       node,
                "zone_name":  _HUB_NAMES.get(node, _KNOWN_NODES.get(node, node.replace("_", " ").title())),
                "lmp":        lmp,
                "energy":     _safe(mec_col),
                "congestion": _safe(mcc_col),
                "loss":       _safe(mlc_col),
                "iso":        "spp",
            })

        return pd.DataFrame(rows).drop_duplicates(subset=["zone"]).reset_index(drop=True)

    # ── Public API ────────────────────────────────────────────────────────

    def lmp_hubs(self) -> pd.DataFrame:
        """
        Current RTBM 5-minute LMPs for SPP hub / aggregate pricing nodes.

        Returns columns: zone, zone_name, lmp, energy, congestion, loss, iso
        Cached for ~5 minutes to avoid hammering the portal.
        """
        global _cache, _path_cache
        now = time.monotonic()
        if _cache["df"] is not None and (now - _cache["ts"]) < _CACHE_TTL:
            return _cache["df"]

        # Cache the file path separately (directory browse is ~300ms)
        if _path_cache["path"] is not None and (now - _path_cache["ts"]) < _CACHE_TTL:
            file_path = _path_cache["path"]
        else:
            file_path = self._latest_file_path()
            if file_path:
                _path_cache["path"] = file_path
                _path_cache["ts"] = now

        if not file_path:
            return pd.DataFrame()

        df_raw = self._download_csv(file_path)
        if df_raw is None or df_raw.empty:
            return pd.DataFrame()

        result = self._parse_raw(df_raw)
        if not result.empty:
            _cache["df"] = result
            _cache["ts"] = now
        return result

    def lmp_for_state(self, state: str) -> pd.DataFrame:
        """
        Return hub LMPs most relevant to the given 2-letter US state code.

        Priority order from STATE_NODES mapping; always includes both
        SPP aggregate hubs for context.
        """
        df = self.lmp_hubs()
        if df.empty:
            return df

        preferred = STATE_NODES.get(state.upper(), [])
        state_rows = []

        # Add preferred nodes in priority order (first match only)
        for node in preferred:
            match = df[df["zone"] == node.upper()]
            if not match.empty:
                state_rows.append(match)
                break

        # Always append both aggregate hubs (for context / spread)
        hubs = df[df["zone"].isin({"SPPNORTH_HUB", "SPPSOUTH_HUB"})]
        if not hubs.empty:
            state_rows.append(hubs)

        if state_rows:
            return pd.concat(state_rows).drop_duplicates(subset=["zone"]).reset_index(drop=True)

        return df  # fallback: return all hubs

    def close(self):
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __repr__(self):
        return "SPPClient(source='portal.spp.org/file-browser-api — no auth')"
