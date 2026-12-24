"""CAISO OASIS API client — granular California grid data."""

import io
import time
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd

from ._http import RetryClient

# Module-level LMP cache — CAISO OASIS rate-limits (HTTP 429) on rapid re-requests.
# 60-second TTL prevents the 429 that silently returns empty and drops CAISO from spot prices.
_lmp_cache:    dict = {"df": None, "ts": 0.0}
_lmp_da_cache: dict = {"df": None, "ts": 0.0}
_LMP_TTL    = 60    # seconds — RT prices update every 5 min; 60s safe
_LMP_DA_TTL = 3600  # 1 hour — day-ahead prices are settled once per day

OASIS_BASE = "http://oasis.caiso.com/oasisapi/SingleZip"

# CAISO aggregated pricing hubs (trading zones, not individual nodes)
CAISO_HUB_NODES = "TH_NP15_GEN-APND,TH_SP15_GEN-APND,TH_ZP26_GEN-APND"
CAISO_ZONE_LABELS = {
    "TH_NP15_GEN-APND": "NP15 (North CA)",
    "TH_SP15_GEN-APND": "SP15 (South CA)",
    "TH_ZP26_GEN-APND": "ZP26 (Central CA)",
}


class CAISOClient:
    """Wraps the CAISO OASIS public API (no auth required)."""

    def __init__(self):
        self._http = RetryClient(
            timeout=60,
            headers={"User-Agent": "GridPulse/0.1 (grid intelligence research)"},
        )

    def _oasis_request(self, queryname: str, extra: dict, start: datetime, end: datetime) -> pd.DataFrame:
        """
        Fetch from CAISO OASIS and return a flat DataFrame.

        OASIS returns a ZIP containing either CSV or XML depending on the query.
        XML structure: OASISReport > MessagePayload > RTO > REPORT_ITEM > REPORT_DATA
        Each REPORT_DATA element's child tags become DataFrame columns.
        """
        fmt = "%Y%m%dT%H:%M-0000"
        params = {
            "queryname": queryname,
            "startdatetime": start.strftime(fmt),
            "enddatetime": end.strftime(fmt),
            "version": "1",
            **extra,
        }
        resp = self._http.get(OASIS_BASE, params=params)
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            # Try CSV first (legacy format)
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            if csv_names:
                with zf.open(csv_names[0]) as f:
                    return pd.read_csv(f, low_memory=False)

            # Parse XML (current OASIS format)
            xml_names = [n for n in zf.namelist() if n.endswith(".xml")]
            if not xml_names:
                return pd.DataFrame()

            content = zf.open(xml_names[0]).read()
            root = ET.fromstring(content)
            rows = []
            for elem in root.iter():
                if elem.tag.split("}")[-1] == "REPORT_DATA":
                    row = {child.tag.split("}")[-1]: child.text for child in elem}
                    rows.append(row)
            return pd.DataFrame(rows) if rows else pd.DataFrame()

    def _window(self, hours_back: int = 4) -> tuple[datetime, datetime]:
        now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        return now - timedelta(hours=hours_back), now

    def fuel_mix(self, hours_back: int = 4) -> pd.DataFrame:
        """
        Real-time renewable fuel mix from CAISO OASIS (ENE_SLRS query).

        Returns columns: datetime, fuel, mw, is_renewable, iso
        """
        start, end = self._window(hours_back)
        try:
            df = self._oasis_request(
                "ENE_SLRS",
                {"tac_zone_name": "ALL", "schedule": "ALL"},
                start,
                end,
            )
        except Exception:
            return pd.DataFrame()

        if df.empty:
            return df

        df.columns = [c.strip() for c in df.columns]

        # Support both CSV column names and XML column names
        time_col = next(
            (c for c in df.columns if "STARTTIME" in c.upper() or "INTERVAL_START" in c.upper()),
            None,
        )
        mw_col = next(
            (c for c in df.columns if c.upper() in ("MW", "VALUE", "GEN_MW")),
            None,
        )
        fuel_col = next(
            (c for c in df.columns if any(k in c.upper() for k in ("RENEW", "FUEL", "DATA_ITEM", "TAC_AREA"))),
            None,
        )

        if not all([time_col, mw_col]):
            return pd.DataFrame()

        out = pd.DataFrame()
        out["datetime"] = pd.to_datetime(df[time_col], utc=True, errors="coerce")
        out["mw"] = pd.to_numeric(df[mw_col], errors="coerce").fillna(0)
        out["fuel"] = df[fuel_col].str.strip() if fuel_col else "Unknown"
        out["is_renewable"] = True  # ENE_SLRS is the renewables dispatch schedule
        out["iso"] = "caiso"

        return (
            out.dropna(subset=["datetime"])
            .sort_values("datetime", ascending=False)
            .reset_index(drop=True)
        )

    def lmp(self, hours_back: int = 1) -> pd.DataFrame:
        """
        Real-time 5-minute interval LMPs for CAISO's three major pricing hubs.

        Requests only NP15 / SP15 / ZP26 aggregated trading hub nodes (not all 30k+ nodal prices).
        Returns columns: datetime, node, lmp, iso
        """
        global _lmp_cache
        now = time.monotonic()
        if _lmp_cache["df"] is not None and (now - _lmp_cache["ts"]) < _LMP_TTL:
            return _lmp_cache["df"].copy()

        start, end = self._window(hours_back)
        try:
            df = self._oasis_request(
                "PRC_INTVL_LMP",
                {"node": CAISO_HUB_NODES, "market_run_id": "RTM"},
                start,
                end,
            )
        except Exception:
            return pd.DataFrame()

        if df.empty:
            return pd.DataFrame()

        # XML columns: DATA_ITEM, RESOURCE_NAME, OPR_DATE, INTERVAL_NUM,
        #              INTERVAL_START_GMT, INTERVAL_END_GMT, VALUE
        # CSV columns (legacy): STARTTIME_GMT, NODE, LMP_TYPE, VALUE
        df.columns = [c.strip() for c in df.columns]

        # Detect format
        if "DATA_ITEM" in df.columns:
            # XML format
            lmp_rows = df[df["DATA_ITEM"] == "LMP_PRC"].copy()
            if lmp_rows.empty:
                return pd.DataFrame()
            lmp_rows["_dt"] = pd.to_datetime(lmp_rows["INTERVAL_START_GMT"], utc=True, errors="coerce")
            lmp_rows["_lmp"] = pd.to_numeric(lmp_rows["VALUE"], errors="coerce")
            lmp_rows = lmp_rows.dropna(subset=["_dt", "_lmp"])

            # Most recent interval only
            latest_dt = lmp_rows["_dt"].max()
            lmp_rows = lmp_rows[lmp_rows["_dt"] == latest_dt]

            out = pd.DataFrame()
            out["datetime"] = lmp_rows["_dt"].values
            out["node"] = lmp_rows["RESOURCE_NAME"].values
            out["lmp"] = lmp_rows["_lmp"].round(2).values
            out["iso"] = "caiso"
        else:
            # Legacy CSV format
            time_col = next((c for c in df.columns if "STARTTIME" in c.upper()), None)
            node_col = next((c for c in df.columns if "NODE" in c.upper() or "RESOURCE" in c.upper()), None)
            lmp_col = next((c for c in df.columns if c.upper() in ("LMP", "VALUE")), None)
            if not all([time_col, node_col, lmp_col]):
                return pd.DataFrame()
            out = pd.DataFrame()
            out["datetime"] = pd.to_datetime(df[time_col], utc=True, errors="coerce")
            out["node"] = df[node_col].str.strip()
            out["lmp"] = pd.to_numeric(df[lmp_col], errors="coerce")
            out["iso"] = "caiso"
            out = out.dropna(subset=["datetime", "lmp"])
            latest_dt = out["datetime"].max()
            out = out[out["datetime"] == latest_dt]

        result = out.sort_values("lmp", ascending=False).reset_index(drop=True)
        if not result.empty:
            _lmp_cache["df"] = result.copy()
            _lmp_cache["ts"] = time.monotonic()
        return result

    def lmp_da(self) -> dict[int, float]:
        """
        CAISO day-ahead hourly LMP averaged across NP15/SP15/ZP26 hubs → {hour: $/MWh}.
        Uses OASIS PRC_LMP query with market_run_id=DAM.
        Returns an empty dict on failure (non-fatal, used as optional signal).
        """
        global _lmp_da_cache
        now = time.monotonic()
        if _lmp_da_cache["df"] is not None and (now - _lmp_da_cache["ts"]) < _LMP_DA_TTL:
            return _lmp_da_cache["df"]

        try:
            start, end = self._window(hours_back=4)  # current window
            df = self._oasis_request(
                "PRC_LMP",
                {"node": CAISO_HUB_NODES, "market_run_id": "DAM"},
                start,
                end,
            )
            if df.empty or "DATA_ITEM" not in df.columns:
                return {}

            lmp_rows = df[df["DATA_ITEM"] == "LMP_PRC"].copy()
            if lmp_rows.empty:
                return {}

            lmp_rows["_dt"]  = pd.to_datetime(lmp_rows.get("INTERVAL_START_GMT", ""), utc=True, errors="coerce")
            lmp_rows["_lmp"] = pd.to_numeric(lmp_rows.get("VALUE", 0), errors="coerce")
            lmp_rows = lmp_rows.dropna(subset=["_dt", "_lmp"])
            if lmp_rows.empty:
                return {}

            by_hour: dict[int, list] = {}
            for _, row in lmp_rows.iterrows():
                h = int(row["_dt"].hour)
                by_hour.setdefault(h, []).append(float(row["_lmp"]))
            result = {h: round(sum(v) / len(v), 2) for h, v in by_hour.items() if v}
            if result:
                _lmp_da_cache["df"] = result
                _lmp_da_cache["ts"] = now
            return result
        except Exception:
            return {}

    def close(self):
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
