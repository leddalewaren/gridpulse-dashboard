"""BPA (Bonneville Power Administration) real-time fuel mix.

Public text file, no auth required, updated every 5 minutes.
7-day lookback. Data lags ~5-6 hours due to SCADA processing.

Columns: Load, VER (Variable Energy Resources = wind+solar), Hydro,
         Fossil/Biomass, Interchange (net export), Nuclear
"""

import time
from typing import Optional

import pandas as pd

from ._http import RetryClient

_BPA_URL = "https://transmission.bpa.gov/business/operations/Wind/baltwg3.txt"
_BPA_TTL = 300  # 5 min
_bpa_cache: dict = {"df": None, "ts": 0.0}


class BPAClient:
    """BPA public 5-minute fuel mix. No auth needed."""

    def __init__(self):
        self._http = RetryClient(
            timeout=20,
            headers={"User-Agent": "GridPulse/0.1", "Accept": "text/plain"},
        )

    def fuel_mix(self, hours: int = 24) -> pd.DataFrame:
        """
        BPA 5-minute fuel mix, last `hours` hours of available data.

        Returns columns:
            datetime (UTC), load_mw, ver_mw, hydro_mw, fossil_mw,
            nuclear_mw, interchange_mw, iso
        Only rows with at least one non-null generation value are returned
        (empty rows = data not yet available due to SCADA lag).
        """
        global _bpa_cache
        now = time.monotonic()
        if _bpa_cache["df"] is not None and (now - _bpa_cache["ts"]) < _BPA_TTL:
            df = _bpa_cache["df"]
        else:
            r = self._http.get(_BPA_URL)
            r.raise_for_status()
            df = _parse_bpa(r.text)
            _bpa_cache["df"] = df
            _bpa_cache["ts"] = now

        if df.empty:
            return df
        cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours)
        return df[df["datetime"] >= cutoff].reset_index(drop=True)

    def current(self) -> Optional[dict]:
        """Latest available BPA snapshot (most recent non-empty row)."""
        df = self.fuel_mix(hours=48)
        if df.empty:
            return None
        row = df.iloc[0]
        total_gen = sum(
            float(row[c]) for c in ("hydro_mw", "ver_mw", "fossil_mw", "nuclear_mw")
            if row[c] is not None and pd.notna(row[c])
        )
        hydro = float(row["hydro_mw"] or 0)
        ver   = float(row["ver_mw"]   or 0)
        return {
            "datetime":      str(row["datetime"]),
            "load_mw":       row["load_mw"],
            "hydro_mw":      row["hydro_mw"],
            "ver_mw":        row["ver_mw"],
            "fossil_mw":     row["fossil_mw"],
            "nuclear_mw":    row["nuclear_mw"],
            "interchange_mw": row["interchange_mw"],
            "total_gen_mw":  round(total_gen, 0),
            "hydro_pct":     round(hydro / total_gen * 100, 1) if total_gen > 0 else None,
            "renewable_pct": round((hydro + ver) / total_gen * 100, 1) if total_gen > 0 else None,
        }

    def close(self):
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _parse_bpa(text: str) -> pd.DataFrame:
    """Parse BPA baltwg3.txt tab-separated format."""
    lines = text.splitlines()
    data_start = 0
    for i, line in enumerate(lines):
        if "Date/Time" in line:
            data_start = i + 1
            break

    rows = []
    for line in lines[data_start:]:
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        dt_str = parts[0].strip()
        if not dt_str or not dt_str[0].isdigit():
            continue

        def _n(s: str) -> Optional[float]:
            s = s.strip()
            return float(s) if s else None

        try:
            dt = pd.to_datetime(dt_str, format="%m/%d/%Y %H:%M")
            dt = dt.tz_localize("America/Los_Angeles").tz_convert("UTC")
        except (ValueError, TypeError):
            continue

        load  = _n(parts[1]) if len(parts) > 1 else None
        ver   = _n(parts[2]) if len(parts) > 2 else None
        hydro = _n(parts[3]) if len(parts) > 3 else None
        foss  = _n(parts[4]) if len(parts) > 4 else None
        inter = _n(parts[5]) if len(parts) > 5 else None
        nuke  = _n(parts[6]) if len(parts) > 6 else None

        # Skip rows where all generation values are null (future/lag rows)
        if all(v is None for v in (load, ver, hydro, foss, inter, nuke)):
            continue

        rows.append({
            "datetime":       dt,
            "load_mw":        load,
            "ver_mw":         ver,
            "hydro_mw":       hydro,
            "fossil_mw":      foss,
            "interchange_mw": inter,
            "nuclear_mw":     nuke,
            "iso":            "bpa",
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("datetime", ascending=False).reset_index(drop=True)
    return df
