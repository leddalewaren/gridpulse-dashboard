"""Unified GridPulse client — single entry point for all grid data."""

import os
from typing import Optional

import pandas as pd
from dotenv import load_dotenv

from .eia import EIAClient
from .caiso import CAISOClient
from .nyiso import NYISOClient
from .queue import QueueClient
from .market import MarketClient
from .broadband import BroadbandClient
from .climate import climate_stats
from .isone import ISONEClient
from .pjm import PJMClient
from .miso import MISOClient
from .forecasting import ForecastEngine
from .bpa import BPAClient
from .spp import SPPClient

load_dotenv()


class GridPulse:
    """
    The main GridPulse interface.

    Usage
    -----
        gp = GridPulse()                         # reads EIA_API_KEY from .env
        gp = GridPulse(eia_api_key="your_key")   # explicit key

        df = gp.fuel_mix(iso="all")              # all ISOs, last 48h
        df = gp.fuel_mix(iso="caiso")            # just CAISO
        df = gp.load(iso="ercot")
        df = gp.lmp(iso="nyiso")
        df = gp.queue(tech="solar", min_mw=100)
        summary = gp.renewable_summary()

        gp.serve(port=8000)                      # launch web dashboard
    """

    def __init__(self, eia_api_key: Optional[str] = None, ercot_api_key: Optional[str] = None,
                 isone_username: Optional[str] = None, isone_password: Optional[str] = None,
                 pjm_api_key: Optional[str] = None):
        key = eia_api_key or os.getenv("EIA_API_KEY")
        if not key:
            raise ValueError(
                "EIA API key required. Pass eia_api_key= or set EIA_API_KEY in .env. "
                "Get a free key at https://www.eia.gov/opendata/"
            )
        self._eia = EIAClient(key)
        self._caiso = CAISOClient()
        self._nyiso = NYISOClient()
        self._queue = QueueClient(eia_api_key=key)
        self._market = MarketClient(eia_api_key=key)
        self._broadband = BroadbandClient()

        # ERCOT — optional, requires separate API key
        ercot_key = ercot_api_key or os.getenv("ERCOT_API_KEY")
        if ercot_key:
            from .ercot import ERCOTClient
            self._ercot: Optional[object] = ERCOTClient(ercot_key)
        else:
            self._ercot = None

        # ISO-NE — free account: https://webservices.iso-ne.com/ → Register
        # Store ISONE_USERNAME + ISONE_PASSWORD in .env
        isone_user = isone_username or os.getenv("ISONE_USERNAME")
        isone_pass = isone_password or os.getenv("ISONE_PASSWORD")
        if isone_user and isone_pass:
            self._isone: Optional[ISONEClient] = ISONEClient(isone_user, isone_pass)
        else:
            self._isone = None

        # PJM — free API key: https://dataminer2.pjm.com/ → Register → API Subscriptions
        # Store PJM_API_KEY in .env
        pjm_key = pjm_api_key or os.getenv("PJM_API_KEY")
        if pjm_key:
            self._pjm: Optional[PJMClient] = PJMClient(pjm_key)
        else:
            self._pjm = None

        # MISO — no auth required, uses public dashboard API
        self._miso = MISOClient()

        # BPA — Bonneville Power Administration, public 5-min file, no auth
        self._bpa = BPAClient()

        # SPP — Southwest Power Pool, public marketplace file server, no auth
        self._spp = SPPClient()

        # Predictive intelligence engine — pass ISO credentials for load forecasts
        self._forecast = ForecastEngine(
            eia_api_key=key,
            isone_user=isone_user,
            isone_pass=isone_pass,
            pjm_api_key=pjm_key,
        )

    # ── Fuel Mix ──────────────────────────────────────────────────────────────

    def fuel_mix(
        self,
        iso: str = "all",
        start: Optional[str] = None,
        end: Optional[str] = None,
        hours: int = 48,
        source: str = "eia",
    ) -> pd.DataFrame:
        """
        Hourly generation fuel mix.

        Parameters
        ----------
        iso    : 'all', 'caiso', 'ercot', 'pjm', 'miso', 'nyiso', 'isone', 'spp'
        start  : ISO 8601 datetime string (e.g. '2024-01-01T00')
        end    : ISO 8601 datetime string
        hours  : Recent hours to fetch (used when start/end not given)
        source : 'eia' (default, all ISOs) | 'caiso' | 'nyiso'

        Returns
        -------
        DataFrame with columns: datetime, iso, fuel, fuel_code, mwh, is_renewable
        """
        if source == "caiso" or (iso == "caiso" and source != "eia"):
            return self._caiso.fuel_mix()
        if source == "nyiso" or (iso == "nyiso" and source != "eia"):
            return self._nyiso.fuel_mix()
        return self._eia.fuel_mix(iso=iso, start=start, end=end, hours=hours)

    # ── Load ──────────────────────────────────────────────────────────────────

    def load(
        self,
        iso: str = "all",
        start: Optional[str] = None,
        end: Optional[str] = None,
        hours: int = 48,
    ) -> pd.DataFrame:
        """
        Hourly demand and demand forecast.

        Returns columns: datetime, iso, type, mw
        """
        return self._eia.load(iso=iso, start=start, end=end, hours=hours)

    # ── LMP ───────────────────────────────────────────────────────────────────

    def lmp(self, iso: str = "nyiso", **kwargs) -> pd.DataFrame:
        """
        Locational marginal prices.

        Currently supported: 'nyiso' (zonal), 'caiso' (nodal, via OASIS)

        Returns columns: datetime, zone/node, lmp, iso
        """
        if iso == "nyiso":
            market = kwargs.get("market", "dam")
            return self._nyiso.lmp(market=market)
        if iso == "caiso":
            return self._caiso.lmp()
        if iso == "isone":
            if not self._isone:
                raise RuntimeError(
                    "ISO-NE credentials not configured. "
                    "Set ISONE_USERNAME + ISONE_PASSWORD in .env. "
                    "Free account: https://webservices.iso-ne.com/"
                )
            return self._isone.lmp()
        if iso == "pjm":
            if not self._pjm:
                raise RuntimeError(
                    "PJM API key not configured. "
                    "Set PJM_API_KEY in .env. "
                    "Free key: https://dataminer2.pjm.com/"
                )
            return self._pjm.lmp_zones()
        if iso == "miso":
            return self._miso.lmp_hubs()
        raise NotImplementedError(
            f"LMP not implemented for '{iso}'. "
            f"Supported: nyiso, caiso, isone, pjm, miso"
        )

    # ── Renewable Summary ─────────────────────────────────────────────────────

    def renewable_summary(self, iso: str = "all") -> pd.DataFrame:
        """
        Latest-hour renewable generation share per ISO.

        Returns columns: iso, total_mwh, renewable_mwh, renewable_pct, carbon_free_pct
        """
        return self._eia.renewable_summary(iso=iso)

    # ── Interchange ───────────────────────────────────────────────────────────

    def interchange(self, iso: str = "all", hours: int = 24) -> pd.DataFrame:
        """
        Net interchange flows between balancing authorities.

        Returns columns: datetime, from_iso, to_iso, mw
        """
        return self._eia.interchange(iso=iso, hours=hours)

    # ── Interconnection Queue ─────────────────────────────────────────────────

    def queue(
        self,
        iso: str = "all",
        tech: Optional[str] = None,
        min_mw: float = 0,
        status: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Interconnection queue across ISOs.

        Parameters
        ----------
        iso    : Filter by ISO or 'all'
        tech   : 'solar', 'wind', 'bess', 'gas', 'nuclear', 'hydro'
        min_mw : Minimum project capacity (MW)
        status : Filter by project status keyword

        Returns
        -------
        DataFrame with columns: iso, technology, capacity_mw, state, status, queue_date
        """
        return self._queue.summary(iso=iso, tech=tech, min_mw=min_mw, status=status)

    def queue_stats(self, **kwargs) -> dict:
        """Summary statistics for the interconnection queue."""
        df = self.queue(**kwargs)
        return self._queue.stats(df)

    # ── Web Dashboard ─────────────────────────────────────────────────────────

    def serve(self, host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
        """Launch the GridPulse web dashboard."""
        import uvicorn
        from web.app import create_app

        app = create_app(self)
        uvicorn.run(app, host=host, port=port, reload=reload)

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def close(self):
        self._eia.close()
        self._caiso.close()
        self._nyiso.close()
        self._queue.close()
        self._broadband.close()
        if self._ercot:
            self._ercot.close()
        if self._isone:
            self._isone.close()
        if self._pjm:
            self._pjm.close()
        self._miso.close()
        self._bpa.close()
        self._forecast.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __repr__(self):
        return "GridPulse(sources=['EIA', 'CAISO', 'NYISO', 'PJM Queue', 'FERC eQueue'])"
