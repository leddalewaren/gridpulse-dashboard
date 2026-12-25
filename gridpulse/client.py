"""The GridPulse object. The page, the command line and the agent all get their data through it."""

from __future__ import annotations

import logging
import os
from functools import partial

import pandas as pd
from dotenv import load_dotenv

from . import day_ahead, fuels, intelligence, prices
from ._cache import Cache
from ._http import SourceError
from ._time import utc_now
from ._together import INNER, together
from .bpa import BPAClient
from .caiso import CAISOClient
from .eia import MAX_HOURS, EIAClient
from .ercot import ERCOTClient
from .forecasting import ForecastEngine
from .isone import ISONEClient, ISONEPrices
from .market import MarketClient
from .miso import MISOClient
from .nws import NWSClient
from .nyiso import NYISOClient
from .pjm import PJMClient
from .queue import QueueClient
from .regions import EVERYWHERE, MARKETS, REGIONS, BadQuestion, region_key
from .sites import SitesClient
from .spp import SPPClient
from .states import STATE_PRICES

load_dotenv()  # reads .env in this folder or one above. Never replaces what the shell already set

_generation_cache = Cache(ttl=240)
log = logging.getLogger("gridpulse")


class NeedsKey(RuntimeError):
    """A market whose prices need a free account. `steps` says how to get one."""

    def __init__(self, market: str, steps: list[str]):
        super().__init__(f"{market} prices need a free key. {' '.join(steps)}")
        self.market, self.steps = market, steps


PJM_STEPS = [
    "Make a free account at https://dataminer2.pjm.com/.",
    "Under Profile, subscribe to Data Miner 2 and copy the key.",
    "Put it in .env as PJM_API_KEY and start GridPulse again.",
]
ISONE_STEPS = [
    "Make a free account at https://webservices.iso-ne.com/.",
    "Put ISONE_USERNAME and ISONE_PASSWORD in .env and start GridPulse again.",
]


def _filled(value: str | None) -> str | None:
    """A setting that was really filled in, not the placeholder from .env.example."""
    value = (value or "").strip()
    return None if value.lower() in ("", "your_key_here") else value


class GridPulse:
    """
    Usage
    -----
        gp = GridPulse()                        # reads EIA_API_KEY from .env or the shell
        gp.load(iso="ercot", hours=24)          # hourly demand and the operator's forecast
        gp.generation_now(iso="caiso")          # what is running right now, by fuel
        gp.lmp(iso="nyiso")                     # prices by zone
        gp.day_ahead(iso="nyiso")               # what the market settled for every hour of today and tomorrow
        gp.queue(tech="solar", min_mw=100)      # projects waiting to connect
        gp.serve()                              # the page, at http://127.0.0.1:8000

    Every `datetime` is UTC.
    """

    def __init__(
        self,
        eia_api_key: str | None = None,
        isone_username: str | None = None,
        isone_password: str | None = None,
        pjm_api_key: str | None = None,
    ):
        key = _filled(eia_api_key) or _filled(os.getenv("EIA_API_KEY"))
        if not key:
            raise ValueError(
                "GridPulse needs a free key from the U.S. Energy Information Administration. "
                "Get one at https://www.eia.gov/opendata/ and put it in .env as EIA_API_KEY."
            )
        pjm_key = _filled(pjm_api_key) or _filled(os.getenv("PJM_API_KEY"))
        user = _filled(isone_username) or _filled(os.getenv("ISONE_USERNAME"))
        password = _filled(isone_password) or _filled(os.getenv("ISONE_PASSWORD"))

        california = CAISOClient()
        self._eia = EIAClient(key, california.demand)
        self.operators = {
            "caiso": california,
            "ercot": ERCOTClient(),
            "miso": MISOClient(),
            "nyiso": NYISOClient(),
            "spp": SPPClient(),
            "bpa": BPAClient(),
            "isone": ISONEPrices(user, password) if user and password else ISONEClient(),
        }
        if pjm_key:
            self.operators["pjm"] = PJMClient(pjm_key)
        self.market = MarketClient(key)
        self.weather_service = NWSClient()
        self.projects = QueueClient()
        self.sites = SitesClient()
        self.forecast = ForecastEngine(self._eia, self.market)

    # ── Demand and generation ─────────────────────────────────────────────

    def load(self, iso: str = "all", start: str | None = None, end: str | None = None, hours: int = 48) -> pd.DataFrame:
        """Hourly demand and each operator's day-ahead forecast. Columns: datetime, iso, type, mw"""
        return self._eia.load(iso=iso, start=start, end=end, hours=hours)

    def grid_stress(self) -> pd.DataFrame:
        """The newest demand of each region as a share of the highest it has ever had."""
        return self._eia.grid_stress()

    def demand_by_year(self, iso: str) -> pd.DataFrame:
        """How much power one region used in every year since 2019. See EIAClient.demand_by_year."""
        return self._eia.demand_by_year(iso)

    def total_demand(self) -> dict:
        """Demand of the Lower 48 states in the newest complete hour: datetime, mw, percent_of_record"""
        return self._eia.total_demand()

    def fuel_mix(
        self, iso: str = "all", start: str | None = None, end: str | None = None, hours: int = 48
    ) -> pd.DataFrame:
        """
        Hourly generation by fuel, newest first. Each time is the end of its hour. For right now, use `generation_now`.

        Six operators publish these hours themselves, up to the last full one. Texas has only yesterday and today, and
        Bonneville a week. The other regions are from EIA and end about a day ago. EIA also stands in for an operator
        that doesn't answer or has less than half of the hours. `source` says which it is, and a region never has both,
        because they don't count alike.
        """
        key = region_key(iso)
        own = self._from_operators(list(REGIONS) if key == "all" else [key], start, end, hours)
        if key in own:
            return own[key]
        df = self._eia.fuel_mix(iso=key, start=start, end=end, hours=hours)
        if not own:
            return df
        df = pd.concat([*own.values(), df[~df["iso"].isin(list(own))]])
        return df.sort_values(["datetime", "iso", "fuel"], ascending=[False, True, True]).reset_index(drop=True)

    def _from_operators(
        self, regions: list[str], start: str | None, end: str | None, hours: int
    ) -> dict[str, pd.DataFrame]:
        """The same table by region, from the operators that have at least half of these hours and answer in time."""
        last, hours = pd.Timestamp(end or utc_now()), max(1, min(int(hours), MAX_HOURS))
        first = pd.Timestamp(start) if start else last - pd.Timedelta(hours=hours + 2)
        if (days := (last - first).days) > MAX_HOURS / 24 + 1:
            return {}  # most have a file for every day, and that would be too many
        clients = {key: self.operators.get(key) for key in regions}
        clients = {key: client for key, client in clients.items() if hasattr(client, "generation_history")}
        jobs = {key: partial(client.generation_history, first, last) for key, client in clients.items()}
        found, failed = together(jobs, 5 + days / 2)
        for key, error in failed.items():
            log.warning("The hours of %s are from EIA: %s", key, error)
        own, asked = {}, (last - first) / pd.Timedelta(hours=1) - 2
        for key, df in found.items():
            if not start:
                df = df[df["datetime"] > df["datetime"].max() - pd.Timedelta(hours=hours)]
            if df["datetime"].nunique() >= asked / 2:
                own[key] = df.sort_values(["datetime", "fuel"], ascending=[False, True]).reset_index(drop=True)
        return own

    def generation_now(self, iso: str = "all") -> pd.DataFrame:
        """
        The newest generation by fuel. Seven operators publish a feed of their own every five minutes. If one
        of those fails, and for all other regions, this is EIA's newest hour. `source` says which it is.
        """
        key = region_key(iso)
        everywhere = _generation_cache.fresh("all")  # so that one region and all of them never disagree
        if key in REGIONS and everywhere is not None and (everywhere["iso"] == key).any():
            return everywhere[everywhere["iso"] == key].reset_index(drop=True)
        return _generation_cache.get(key, lambda: self._newest_generation(list(REGIONS) if key == "all" else [key]))

    def _newest_generation(self, regions: list[str]) -> pd.DataFrame:
        feeds = {key: self.operators[key] for key in regions if hasattr(self.operators.get(key), "generation")}
        others = [key for key in regions if key not in feeds]
        at_eia = lambda keys: self._eia.fuel_mix(keys[0] if len(keys) == 1 else "all", hours=1)
        jobs = {key: client.generation for key, client in feeds.items()}
        found, errors = together({**jobs, "eia": lambda: at_eia(others)} if others else jobs, INNER)
        silent = [key for key in feeds if key not in found or found[key].empty]
        if silent and not others:
            found["eia"] = at_eia(silent)
        tables = [fuels.newest(found[key]) for key in feeds if key not in silent]
        if "eia" in found:
            hourly = found["eia"][found["eia"]["iso"].isin([*others, *silent])]
            if len(hourly) or not tables:
                tables.append(fuels.newest(hourly))
        if not tables:
            raise errors["eia"]
        return pd.concat(tables, ignore_index=True)

    def renewable_summary(self, iso: str = "all") -> pd.DataFrame:
        """
        Renewable and carbon-free share of what is running now, highest renewable share first.
        Columns: iso, datetime, total_mwh, renewable_mwh, renewable_pct, nuclear_mwh, carbon_free_mwh,
        carbon_free_pct, co2_lbs_mwh, top_fuel, source, demand_mw, net_load_mw, net_imports_mw
        """
        return fuels.shares(self.generation_now(iso))

    def interchange(self, iso: str = "all", hours: int = 24) -> pd.DataFrame:
        """Hourly flows between balancing authorities. Columns: datetime, from_iso, to_iso, mw"""
        return self._eia.interchange(iso=iso, hours=hours)

    def retail_prices(self, sector: str = "industrial", nation: bool = False) -> pd.DataFrame:
        """What customers pay in each state, or in the whole country. See EIAClient.state_retail_prices."""
        df = self._eia.state_retail_prices(sector)
        return df if df.empty else df[(df["state"] == "US") == nation].reset_index(drop=True)

    def state_generation(self) -> pd.DataFrame:
        """What each state's power plants ran on over the last 12 months. See EIAClient.state_generation."""
        return self._eia.state_generation()

    def generation_by_year(self, state: str) -> pd.DataFrame:
        """What a state's power plants ran on in every year since 2001. "US" is the whole country."""
        return self._eia.generation_by_year(state)

    # ── Prices ────────────────────────────────────────────────────────────

    def lmp(self, iso: str = "all") -> pd.DataFrame:
        """
        The newest wholesale prices by zone or hub, highest first.
        Columns: datetime, iso, zone, lmp, energy, congestion, loss, market

        "all" returns every market that answered. PJM and New England need a free account.
        """
        key = region_key(iso)
        if key == "all":
            found, _ = together({market: partial(self.lmp, market) for market in MARKETS}, INNER)
            tables = [found[market] for market in MARKETS if market in found and not found[market].empty]
            return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=prices.COLUMNS)
        if key not in MARKETS:
            raise BadQuestion(
                f"GridPulse has no price for {EVERYWHERE[key].name}, which is outside the seven markets: "
                f"{', '.join(MARKETS)}"
            )
        if steps := self.missing_key(key):
            raise NeedsKey(REGIONS[key].label, steps)
        return self.operators[key].prices()

    def silent_markets(self, found: pd.DataFrame) -> list[str]:
        """The markets that should be in the prices of "all" and aren't, because they didn't answer."""
        return [market for market in MARKETS if market not in set(found["iso"]) and not self.missing_key(market)]

    def day_ahead(self, iso: str = "all") -> pd.DataFrame:
        """
        What the markets settled in advance for every hour of today and, once it is out, of tomorrow, in order of time.
        Same columns as `lmp`, and `datetime` is the end of the hour. A day is the market's own, see day_ahead.py.

        "all" returns every market that answered. PJM is never in it, because its data service wants an account.
        """
        key = region_key(iso)
        if key != "all" and key not in day_ahead.COME_OUT:
            raise BadQuestion(
                f"There are no day-ahead prices for {EVERYWHERE[key].name}. Markets with them: "
                f"{', '.join(day_ahead.COME_OUT)}"
            )
        jobs = {
            (market, day): partial(self.operators[market].day_ahead, day)
            for market in (day_ahead.COME_OUT if key == "all" else [key])
            for day in day_ahead.days(market)
        }
        found, errors = together(jobs, day_ahead.PATIENCE)
        for (market, day), error in errors.items():
            log.warning("No day-ahead prices of %s for %s: %s", market, day, error)
        tables = [found[job] for job in jobs if job in found and not found[job].empty]
        if not tables:  # today's came out yesterday, so something is wrong, such as a file with a new address
            name = "The markets" if key == "all" else REGIONS[key].label
            raise next(iter(errors.values()), SourceError(name, "gave no day-ahead prices for today"))
        return pd.concat(tables, ignore_index=True)

    def missing_key(self, market: str) -> list[str] | None:
        """How to get the key for a market's prices, if it needs one and none is set."""
        steps = {"pjm": PJM_STEPS, "isone": ISONE_STEPS}
        return None if hasattr(self.operators.get(market), "prices") else steps.get(market)

    def state_prices(self, state: str) -> pd.DataFrame:
        """The newest prices that matter in one state, given as "PA". Same columns as `lmp`."""
        market, zones = STATE_PRICES.get(state.strip().upper(), (None, ()))
        if not market:
            raise BadQuestion(f"No wholesale market with public prices covers most of {state.strip().upper()}")
        df = self.lmp(market)
        return df[df["zone"].isin(zones)].reset_index(drop=True) if zones else df

    # ── Weather warnings and what stands out ──────────────────────────────

    def alerts(self) -> pd.DataFrame:
        """Active weather warnings that matter to a grid, for each main region. Columns: iso, event, states"""
        return self.weather_service.alerts()

    def alerts_in(self, state: str) -> pd.DataFrame:
        """Every weather alert in one state, given as "ME", with its own areas and times. See NWSClient.in_state."""
        return self.weather_service.in_state(state)

    def alerts_by_state(self) -> pd.DataFrame:
        """The same for every state. Columns: state, tz, event, why, areas, begins, until"""
        return self.weather_service.by_state()

    def signals(self) -> list[dict]:
        """
        What stands out right now, most serious first: level, category, iso, headline, detail.
        A source that doesn't answer only costs its own statements, and the last entry says which those are.
        """

        silent = []

        def prices() -> list[dict]:
            df = self.lmp("all")
            if df.empty:
                raise SourceError("The markets", "have published no price")
            silent.extend(f"prices in {REGIONS[market].place}" for market in self.silent_markets(df))
            return intelligence.from_prices(df)

        rules = {
            "demand": lambda: intelligence.from_demand(self.load(hours=6)),
            "the days ahead": lambda: intelligence.from_outlook(self.forecast.outlook(), self.load(hours=6)),
            "prices": prices,
            "generation": lambda: intelligence.from_generation(self.generation_now("all")),
            "natural gas": lambda: intelligence.from_gas(self.market.henry_hub(), self.market.gas_storage()),
            "weather warnings": lambda: intelligence.from_alerts(self.alerts_by_state()),
        }
        found, errors = together(rules, INNER + 1)
        signals = [signal for name in rules if name in found for signal in found[name]]
        return intelligence.rank(signals) + intelligence.not_checked([*errors, *silent])

    # ── Projects waiting to connect ───────────────────────────────────────

    def queue(
        self,
        iso: str | None = "all",
        tech: str | None = None,
        min_mw: float = 0,
        status: str | None = None,
        state: str | None = None,
        unclear: bool = False,
        county: str | None = None,
    ) -> pd.DataFrame:
        """Projects in the grid operators' interconnection queues, largest first. See `QueueClient.summary`."""
        return self.projects.summary(
            iso=iso, tech=tech, min_mw=min_mw, status=status, state=state, unclear=unclear, county=county
        )

    def queue_stats(self, **filters) -> dict:
        """Totals of the queue by technology, status, planned year, region and state."""
        return self.projects.stats(self.queue(**filters))

    # ── The page ──────────────────────────────────────────────────────────

    def serve(self, host: str = "127.0.0.1", port: int = 8000):
        """Start the page. It listens on this computer only, unless you give another host."""
        from web.app import run

        run(self, host, port)

    def close(self):
        clients = [self._eia, self.market, self.weather_service, self.projects, self.sites]
        for client in [*clients, *self.operators.values()]:
            client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __repr__(self):
        return (
            f"GridPulse({len(REGIONS)} regions, prices for {', '.join(k for k in MARKETS if not self.missing_key(k))})"
        )
