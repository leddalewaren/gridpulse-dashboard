"""NYISO public CSV client — free, no auth required."""

import io
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd

from ._http import RetryClient

MIS_BASE = "http://mis.nyiso.com/public/csv"


class NYISOClient:
    """Downloads NYISO public market data files."""

    def __init__(self):
        self._http = RetryClient(
            timeout=30,
            headers={"User-Agent": "GridPulse/0.1 (grid intelligence research)"},
        )

    def _today_str(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y%m%d")

    def fuel_mix(self, date: Optional[str] = None) -> pd.DataFrame:
        """
        Real-time fuel mix from NYISO.
        date: YYYYMMDD string (defaults to today)

        Returns columns: datetime, fuel, mw, is_renewable, iso
        """
        d = date or self._today_str()
        url = f"{MIS_BASE}/rtfuelmix/{d}rtfuelmix.csv"
        try:
            resp = self._http.get(url)
            df = pd.read_csv(io.BytesIO(resp.content))
        except Exception:
            # Try yesterday if today's file isn't posted yet
            yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y%m%d")
            url = f"{MIS_BASE}/rtfuelmix/{yesterday}rtfuelmix.csv"
            try:
                resp = self._http.get(url)
                df = pd.read_csv(io.BytesIO(resp.content))
            except Exception:
                return pd.DataFrame()

        df.columns = [c.strip() for c in df.columns]
        time_col = next((c for c in df.columns if "TIME" in c.upper() or "STAMP" in c.upper()), None)
        fuel_col = next((c for c in df.columns if "FUEL" in c.upper() or "CATEGORY" in c.upper()), None)
        mw_col = next((c for c in df.columns if c.upper() in ("GEN MW", "GENMW", "MW", "VALUE")), None)

        if not all([time_col, fuel_col, mw_col]):
            return df

        RENEWABLE_NYISO = {"Wind", "Hydro", "Other Renewables", "Solar"}

        out = pd.DataFrame()
        out["datetime"] = pd.to_datetime(df[time_col], errors="coerce")
        out["fuel"] = df[fuel_col].str.strip()
        out["mw"] = pd.to_numeric(df[mw_col], errors="coerce").fillna(0)
        out["is_renewable"] = out["fuel"].isin(RENEWABLE_NYISO)
        out["iso"] = "nyiso"

        return out.dropna(subset=["datetime"]).sort_values("datetime", ascending=False).reset_index(drop=True)

    def lmp(self, date: Optional[str] = None, market: str = "dam") -> pd.DataFrame:
        """
        Day-ahead or real-time zonal LBMPs.
        market: 'dam' (day-ahead) or 'rt' (real-time)

        Returns columns: datetime, zone, lmp, iso
        """
        d = date or self._today_str()
        prefix = "damlbmp" if market == "dam" else "rtlbmp"
        url = f"{MIS_BASE}/{prefix}/{d}{prefix}_zone.csv"
        try:
            resp = self._http.get(url)
            df = pd.read_csv(io.BytesIO(resp.content))
        except Exception:
            yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y%m%d")
            url = f"{MIS_BASE}/{prefix}/{yesterday}{prefix}_zone.csv"
            try:
                resp = self._http.get(url)
                df = pd.read_csv(io.BytesIO(resp.content))
            except Exception:
                return pd.DataFrame()

        df.columns = [c.strip() for c in df.columns]
        time_col = next((c for c in df.columns if "TIME" in c.upper() or "STAMP" in c.upper()), None)
        zone_col = next((c for c in df.columns if "ZONE" in c.upper() or "NAME" in c.upper() or "PTI" in c.upper()), None)
        lmp_col = next((c for c in df.columns if "LBMP" in c.upper() or "LMP" in c.upper()), None)

        if not all([time_col, zone_col, lmp_col]):
            return df

        out = pd.DataFrame()
        out["datetime"] = pd.to_datetime(df[time_col], errors="coerce")
        out["zone"] = df[zone_col].str.strip()
        out["lmp"] = pd.to_numeric(df[lmp_col], errors="coerce")
        out["iso"] = "nyiso"

        return out.dropna(subset=["datetime", "lmp"]).sort_values("datetime", ascending=False).reset_index(drop=True)

    def close(self):
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
