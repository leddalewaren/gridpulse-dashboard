"""The page and the addresses behind it.

    python web/app.py      # http://127.0.0.1:8000

Every address returns JSON. If a source fails, the answer is {"error": "..."} in words the page can show, and
only the part of the page that needs that source stays empty.
"""

from __future__ import annotations

import logging
import os
import socket
import sys
import threading
import time
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).parent
if str(ROOT.parent) not in sys.path:  # so that `python web/app.py` finds the package next door
    sys.path.insert(0, str(ROOT.parent))

from gridpulse import GridPulse, __version__, demand_model, fuels, query_engine
from gridpulse._cache import Cache
from gridpulse._http import RetryClient, SourceError
from gridpulse._json import clean
from gridpulse._time import age_hours
from gridpulse._together import together
from gridpulse.client import NeedsKey
from gridpulse.prices import SPP_WEST, comparable
from gridpulse.queue import no_list
from gridpulse.regions import EVERYWHERE, MAIN, MARKETS, REGIONS, BadQuestion, region_key
from gridpulse.states import STATE_PRICES, STATE_REGION

log = logging.getLogger("gridpulse.web")

NEWS = {
    "U.S. Energy Information Administration": "https://www.eia.gov/rss/todayinenergy.xml",
    "Utility Dive": "https://www.utilitydive.com/feeds/news/",
    "Power Magazine": "https://www.powermag.com/feed/",
}
_news_cache = Cache(ttl=3600, keep=2 * 86400, retry=300)

OLD_PRICE = 1.5  # hours after which a price no longer counts as "now"
LONGEST_QUESTION = 500
MOST_QUESTIONS = 3  # answered at the same time. Each one costs money and holds its place for up to 150 seconds
AGENT_OFF = (
    "The agent is off, because other computers can open this page and every question costs money. "
    "GRIDPULSE_PUBLIC_AGENT=yes in .env turns it on."
)
MOST_HISTORY = 8  # messages of the conversation that go back to the agent


def look_up(**jobs) -> tuple[dict, dict]:
    """Several look-ups at once. Returns the results by name, and by name what went wrong, in words for the page."""
    results, errors = together(jobs)
    problems = {}
    for name, error in errors.items():
        expected = isinstance(error, (SourceError, NeedsKey))
        problems[name] = str(error) if expected else "A fault in GridPulse kept this from loading"
    return results, problems


def in_time(job):
    """One look-up with the time limit of all others. A browser asks six things at once, and one must not block it."""
    results, errors = together({"it": job})
    if errors:
        raise errors["it"]
    return results["it"]


def by_region(df: pd.DataFrame | None) -> dict[str, dict]:
    """The rows of a table with one row per region, by region."""
    return {} if df is None or df.empty else {row["iso"]: row for row in df.to_dict("records")}


def average(zones: pd.DataFrame) -> float:
    """The average price of one market. Everything that shows it gets it from here, so it is rounded only once."""
    return round(float(comparable(zones)["lmp"].mean()), 2)


class FreshFiles(StaticFiles):
    """Makes browsers ask whether a file has changed, so that nobody sees an old page after an update."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(
    gp: GridPulse | None = None, hosts: list[str] | None = None, warm_up: bool = True, agent: bool = True
) -> FastAPI:
    """
    `hosts` are the names the page may be opened under. Other websites can't reach it through a trick name.
    `agent` says whether it answers questions.
    """
    app = FastAPI(title="GridPulse", version=__version__)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts or ["127.0.0.1", "localhost", "testserver"])
    app.mount("/static", FreshFiles(directory=str(ROOT / "static")), name="static")
    templates = Jinja2Templates(directory=str(ROOT / "templates"))
    gp = gp or GridPulse()

    def send(data) -> JSONResponse:
        return JSONResponse(clean(data))

    # ── When something goes wrong ─────────────────────────────────────────

    @app.exception_handler(NeedsKey)
    def needs_key(request: Request, error: NeedsKey):
        return JSONResponse({"error": str(error), "needs_key": error.market, "steps": error.steps}, status_code=503)

    @app.exception_handler(SourceError)
    def source_failed(request: Request, error: SourceError):
        return JSONResponse({"error": str(error)}, status_code=503)

    @app.exception_handler(BadQuestion)
    def bad_question(request: Request, error: BadQuestion):
        return JSONResponse({"error": str(error)}, status_code=400)

    @app.exception_handler(Exception)
    def fault(request: Request, error: Exception):
        log.error("%s failed", request.url.path, exc_info=error)
        return JSONResponse({"error": "A fault in GridPulse kept this from loading"}, status_code=500)

    # ── The page ──────────────────────────────────────────────────────────

    @app.get("/", include_in_schema=False)
    def page(request: Request):
        return templates.TemplateResponse(request, "index.html", {"version": __version__})

    @app.get("/api/regions")
    def regions():
        """Names, clocks and records, so the page doesn't keep a list of its own."""
        return send(
            {
                key: {
                    "label": r.label,
                    "name": r.name,
                    "tz": r.tz,
                    "record_mw": r.record_mw,
                    "record_day": r.record_day,
                    "main": key in MAIN,
                    "market": key in MARKETS,
                    "missing_key": gp.missing_key(key),
                    "states": r.states,
                    "city": r.city,
                    "place": r.place,
                }
                for key, r in EVERYWHERE.items()
            }
        )

    # ── Now ───────────────────────────────────────────────────────────────

    @app.get("/api/now")
    def now():
        """The numbers at the top and the eight region cards."""
        found, problems = look_up(
            total=gp.total_demand,
            demand=gp.grid_stress,
            prices=lambda: gp.lmp("all"),
            shares=lambda: gp.renewable_summary("all"),
            weather=gp.market.weather,
            alerts=gp.alerts,
            gas=lambda: gp.market.henry_hub(90),
            storage=gp.market.gas_storage,
        )
        demand, shares, weather = (by_region(found.get(name)) for name in ("demand", "shares", "weather"))
        if demand and (silent := [REGIONS[key].label for key in MAIN if key not in demand]):
            problems["demand"] = f"No demand from {', '.join(silent)}"
        prices, alerts = found.get("prices"), found.get("alerts")
        cards = []
        for key in MAIN:
            zones = comparable(prices[prices["iso"] == key]) if prices is not None else pd.DataFrame()
            warned = alerts[alerts["iso"] == key] if alerts is not None else pd.DataFrame()
            cards.append(
                {
                    "iso": key,
                    "demand": demand.get(key),
                    "generation": shares.get(key),
                    "price": {
                        "average": average(zones),
                        "lowest": zones.iloc[-1][["zone", "lmp"]].to_dict(),
                        "highest": zones.iloc[0][["zone", "lmp"]].to_dict(),
                        "datetime": zones["datetime"].max(),
                        "market": zones["market"].iloc[0],
                    }
                    if len(zones)
                    else None,
                    # Why a price is missing: no market, no key, or no answer
                    "price_note": None
                    if len(zones)
                    else "No own market"
                    if key not in MARKETS
                    else "Needs a free key"
                    if gp.missing_key(key)
                    else "No answer",
                    "weather": weather.get(key),
                    "alerts": warned.drop(columns="iso").to_dict("records") if len(warned) else [],
                }
            )
        live = [
            card["price"]["average"]
            for card in cards
            if card["price"] and age_hours(card["price"]["datetime"]) < OLD_PRICE
        ]
        mix = [card["generation"] for card in cards if card["generation"]]
        made = sum(row["total_mwh"] for row in mix)
        gas = found.get("gas")
        return send(
            {
                "time": pd.Timestamp.now(tz="UTC").tz_localize(None),
                "total": found.get("total"),
                "average_price": round(sum(live) / len(live), 2) if live else None,
                "price_markets": len(live),
                "renewable_percent": round(sum(row["renewable_mwh"] for row in mix) / made * 100, 1) if made else None,
                "renewable_regions": len(mix),
                "gas": gas.tail(30) if gas is not None else None,
                "storage": found.get("storage"),
                "regions": cards,
                "problems": problems,
            }
        )

    @app.get("/api/signals")
    def signals():
        return send(gp.signals())

    # ── One region ────────────────────────────────────────────────────────

    @app.get("/api/demand")
    def demand(iso: str = "us48", days: int = 3):
        """Demand of the last days, the operator's forecast of it, and GridPulse's forecast of the next two."""
        key = region_key(iso, "us48")
        if key == "all":
            key = "us48"
        region, days = EVERYWHERE[key], max(1, min(days, 10))
        found, problems = look_up(
            load=lambda: gp.load(key, hours=days * 24),
            forecast=lambda: gp.forecast.demand_forecast(48, key) if key in (*MAIN, "us48") else None,
        )
        if "load" in problems:
            raise SourceError("Demand data", f"is missing. {problems['load']}")
        load = found["load"].sort_values("datetime")
        actual = load[load["type"] == "Demand"]
        if actual.empty:
            raise SourceError(f"Demand data for {region.label}", "is missing, because its source sent nothing")
        operator = load[(load["type"] != "Demand") & (load["datetime"] >= actual["datetime"].min())]
        gap, note = demand_model.operator_gap(key), demand_model.gap_in_words(key) or None
        if gap:
            note = (
                "The operator's own forecast is left out. At EIA it doesn't measure the same thing as the demand here, "
                f"and the two are {gap:.0f}% apart on average."
            )
        elif key == "us48" and (operator.empty or operator["datetime"].max() < actual["datetime"].max()):
            note = "EIA doesn't have all operators' forecasts for the newest hours, so their sum is left out there."
        return send(
            {
                "iso": key,
                "record_mw": region.record_mw,
                "actual": actual[["datetime", "mw"]],
                "operator": [] if gap else operator[["datetime", "mw"]],
                "operator_note": note,
                "forecast": found.get("forecast") if found.get("forecast") is not None else [],
                "forecast_problem": problems.get("forecast"),
                "usual_error": demand_model.typical_error(key) if key in (*MAIN, "us48") else None,
            }
        )

    @app.get("/api/generation")
    def generation(iso: str, hours: int = 48):
        """What runs now, by fuel, and the hours before. If those are from EIA, they end about a day ago."""
        key = region_key(iso)
        if key in ("all", "us48"):
            raise BadQuestion(f"Choose one region: {', '.join(REGIONS)}")
        found, problems = look_up(
            newest=lambda: gp.generation_now(key), history=lambda: gp.fuel_mix(key, hours=max(2, min(hours, 168)))
        )
        if "newest" in problems:
            raise SourceError("Generation data", f"is missing. {problems['newest']}")
        newest = found["newest"]
        if newest.empty:
            raise SourceError(
                f"Generation data for {REGIONS[key].label}", "is missing, because its source sent nothing"
            )
        columns = ["datetime", "fuel", "fuel_code", "mwh"]
        shares, history = fuels.shares(newest), found.get("history")
        return send(
            {
                "iso": key,
                "now": newest[["fuel", "fuel_code", "mwh"]].sort_values("mwh", ascending=False),
                "summary": shares.iloc[0].to_dict() if len(shares) else None,
                "storage_codes": sorted(fuels.STORAGE),
                "history": history[columns].sort_values("datetime") if history is not None else [],
                "history_source": history["source"].iloc[0] if history is not None and len(history) else None,
                "history_problem": problems.get("history"),
            }
        )

    @app.get("/api/prices")
    def prices(iso: str | None = None, state: str | None = None):
        """The newest prices of one market, or of the zones that matter in one state."""
        df = gp.state_prices(state) if state else gp.lmp(iso or "all")
        if df.empty:
            raise SourceError("The market", "has published no price")
        if state:
            mean, note = round(float(df["lmp"].mean()), 2), None
        else:
            mean = average(df) if iso not in (None, "all") else None
            note = (
                f"{SPP_WEST} is a market of its own and is not in the average." if SPP_WEST in set(df["zone"]) else None
            )
        return send(
            {"iso": df["iso"].iloc[0] if mean is not None else "all", "average": mean, "note": note, "zones": df}
        )

    @app.get("/api/outlook")
    def outlook():
        """Expected demand in the eight main regions for the next 48 hours, as a share of each record."""
        hours = in_time(lambda: gp.forecast.outlook(48))
        return send({"hours": hours, "usual_error": demand_model.typical_error("us48")})

    # ── The map ───────────────────────────────────────────────────────────

    @app.get("/api/map/{layer}")
    def map_layer(layer: str):
        """One layer of the map: a value for each state, or points."""
        if layer == "demand":
            rows = by_region(in_time(gp.grid_stress))
            states = {s: {"region": key, **rows[key]} for s, key in STATE_REGION.items() if key in rows}
        elif layer == "prices":
            df = in_time(lambda: gp.lmp("all"))
            states, silent = {}, gp.silent_markets(df)
            for state, (market, zones) in STATE_PRICES.items():
                here = df[(df["iso"] == market) & (df["zone"].isin(zones) if zones else True)]
                if len(here):
                    states[state] = {
                        "region": market,
                        "price": round(float(here["lmp"].mean()), 2),
                        "zones": len(here),
                        "zone": here["zone"].iloc[0] if len(here) == 1 else None,
                        "datetime": here["datetime"].max(),
                        "market": here["market"].iloc[0],
                    }
                elif gp.missing_key(market):
                    states[state] = {"region": market, "price": None, "note": "Needs a free key"}
                elif market in silent:
                    states[state] = {"region": market, "price": None, "note": "No answer right now"}
        elif layer == "warnings":
            states = {
                state: group.drop(columns="state") for state, group in in_time(gp.alerts_by_state).groupby("state")
            }
        elif layer == "power-cost":
            states = {row["state"]: row for row in clean(in_time(lambda: gp.retail_prices("industrial")))}
        elif layer == "cooling":
            states = {row["state"]: row for row in clean(in_time(gp.sites.degree_days))}
        elif layer == "data-centers":
            df = gp.sites.data_centers()
            totals = df.groupby("state")[["data_centers", "floor_million_sqft"]].sum()
            return send({"states": totals.to_dict("index"), "points": df})
        elif layer == "plants":
            df = in_time(gp.projects.planned)
            # One point for all steps of a plant, with the stage of the largest one
            of_one, begun = [df["plant"], df["technology"]], df["status"].str.startswith(("Under", "Built"))
            years, partly = df["planned_year"].groupby(of_one), begun.groupby(of_one).transform("any") & ~begun
            df = df.assign(
                capacity_mw=df["plant_mw"],
                planned_year=years.transform("min"),
                last_year=years.transform("max"),
                status=df["status"].where(~partly, df["status"] + ". A part is being built"),
            )
            df = df[df["capacity_mw"] >= 50].drop_duplicates(["plant", "technology"])
            columns = ["plant", "project", "technology", "capacity_mw", "state", "status", "planned_year", "last_year"]
            return send({"points": df[[*columns, "lat", "lon"]], "source": df["source"].iloc[0] if len(df) else ""})
        else:
            raise BadQuestion(
                "Unknown map layer. Choose demand, prices, warnings, power-cost, cooling, data-centers or plants"
            )
        return send({"states": states})

    # ── Projects waiting to connect ───────────────────────────────────────

    @app.get("/api/queue")
    def queue(tech: str | None = None, iso: str | None = None):
        df = in_time(lambda: gp.queue(iso=iso, tech=tech))
        unclear = gp.queue(iso=iso, tech=tech, unclear=True)  # above all in the Midwest, whose list leaves out a lot
        return send(
            {
                **gp.projects.stats(df),
                "unclear": {"projects": len(unclear), "total_mw": round(float(unclear["capacity_mw"].sum()))},
                "largest": df.head(25),
                "lists": gp.projects.coverage(),
                "shown": min(25, len(df)),
            }
        )

    @app.get("/api/queue.csv")
    def queue_csv(tech: str | None = None, iso: str | None = None):
        df = gp.queue(iso=iso, tech=tech)
        for column in ("queue_date", "online_date"):
            df[column] = df[column].dt.strftime("%Y-%m-%d")
        # A cell that starts with one of these would run as a formula in a spreadsheet
        text = df.select_dtypes(exclude="number").columns
        df[text] = df[text].apply(lambda column: column.str.replace(r"^([=+\-@])", r"'\1", regex=True))
        silent = [row["iso"] for row in gp.projects.coverage() if row["problem"] and not no_list(row["iso"])]
        without = ["without", *silent] if silent and region_key(iso) == "all" else []
        name = "-".join(["gridpulse-queue", *(part for part in (iso, tech) if part), *without])
        headers = {
            "Content-Disposition": f'attachment; filename="{"".join(c for c in name if c.isalnum() or c == "-")}.csv"'
        }
        return Response(df.to_csv(index=False), media_type="text/csv", headers=headers)

    # ── Gas and news ──────────────────────────────────────────────────────

    @app.get("/api/gas")
    def gas(days: int = 90):
        found, problems = look_up(
            prices=lambda: gp.market.henry_hub(max(5, min(days, 365))), storage=gp.market.gas_storage
        )
        return send({"prices": found.get("prices"), "storage": found.get("storage"), "problems": problems})

    @app.get("/api/news")
    def news():
        """The two newest headlines of each source. Titles and links only."""

        def read(source: str) -> list[dict]:
            with RetryClient(15, source=source) as client:
                items = ET.fromstring(client.get(NEWS[source]).content).findall(".//item")
            out = []
            for item in items[:2]:
                title, link = ((item.findtext(tag) or "").strip() for tag in ("title", "link"))
                try:
                    day = parsedate_to_datetime(item.findtext("pubDate") or "").strftime("%Y-%m-%d")
                except (TypeError, ValueError):
                    day = None
                if title and link.startswith("https://"):  # never a link that runs a script
                    out.append({"title": title, "link": link, "source": source, "day": day})
            return out

        def fetch():
            found, _ = look_up(**{source: lambda source=source: read(source) for source in NEWS})
            rows = [row for source in NEWS for row in found.get(source, [])]
            return sorted(rows, key=lambda row: row["day"] or "", reverse=True)

        return send(_news_cache.get("news", fetch))

    # ── The agent ─────────────────────────────────────────────────────────

    seats = threading.BoundedSemaphore(MOST_QUESTIONS)

    @app.post("/api/query")
    def ask(request: Request, body: dict):
        """
        {"question": "...", "history": [{"role": "user" or "assistant", "content": "..."}]}

        Returns what `query_engine.answer` returns: answer, tool_calls, check, error.
        """
        # Another website that is open in the same browser can only send plain text without asking first, and some
        # versions of FastAPI read that as JSON, too. A question costs money
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            raise BadQuestion("Send the question as application/json")
        if not agent:
            return send({"answer": "", "tool_calls": [], "check": None, "error": AGENT_OFF})
        question = str(body.get("question") or "").strip()
        if not question:
            raise BadQuestion("Type a question first")
        if len(question) > LONGEST_QUESTION:
            raise BadQuestion(f"The question is too long. {LONGEST_QUESTION} characters at most")
        before = body.get("history")
        history = [
            {"role": turn["role"], "content": turn["content"][:4000]}
            for turn in (before if isinstance(before, list) else [])
            if isinstance(turn, dict)
            and turn.get("role") in ("user", "assistant")
            and turn.get("content")
            and isinstance(turn["content"], str)
        ][-MOST_HISTORY:]
        while history and history[0]["role"] != "user":  # a conversation has to begin with a question
            history.pop(0)
        if not seats.acquire(blocking=False):
            busy = f"{MOST_QUESTIONS} questions are being answered already. Try again in a minute."
            return JSONResponse({"error": busy}, status_code=429)
        try:
            return send(query_engine.answer(question, gp, history))
        finally:
            seats.release()

    # ── Ready before the first visitor ────────────────────────────────────

    def fill_memory():
        started = time.time()
        _, problems = look_up(
            signals=gp.signals,  # reads demand, prices, generation, gas, warnings and the outlook
            now=now,
            total=lambda: gp.forecast.demand_forecast(48),
            news=news,
            queue=gp.projects.coverage,
            plants=gp.projects.planned,
            cooling=gp.sites.degree_days,
            power_cost=gp.retail_prices,
        )
        for name, problem in problems.items():
            log.warning("%s: %s", name, problem)
        log.info("All data is loaded, in %.0f seconds", time.time() - started)

    if warm_up:
        threading.Thread(target=fill_memory, daemon=True, name="gridpulse-warm-up").start()
    return app


def run(gp: GridPulse, host: str = "127.0.0.1", port: int = 8000) -> None:
    """Serve the page until Ctrl+C. It is open to this computer only, unless `host` says otherwise."""
    import uvicorn

    only_here = host in ("127.0.0.1", "localhost")
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            sys.exit(
                f"Port {port} is taken. Maybe GridPulse is running already: open http://127.0.0.1:{port}\n"
                f"To use another port: gridpulse serve --port {port + 1}"
            )
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    agent = only_here or os.getenv("GRIDPULSE_PUBLIC_AGENT", "").strip().lower() in ("yes", "true", "on", "1")
    app = create_app(gp, hosts=None if only_here else ["*"], agent=agent)
    print(f"\n  GridPulse is at http://127.0.0.1:{port}   (stop it with Ctrl+C)", flush=True)
    if not only_here:
        print("  Other computers can open it too.", "" if agent else AGENT_OFF, flush=True)
    print(flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    try:
        run(GridPulse())
    except ValueError as error:  # the key for EIA is missing
        sys.exit(str(error))
