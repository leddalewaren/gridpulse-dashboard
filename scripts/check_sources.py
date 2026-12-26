"""Asks every data source once and says what came back and how old it is.

    python scripts/check_sources.py

Run this first when something on the page is empty. Operators move their files now and then. Exit code 1 means
that a source failed.
"""

from __future__ import annotations

import datetime as dt
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rich.console import Console
from rich.table import Table

from gridpulse import GridPulse
from gridpulse._time import age_text, utc_now
from gridpulse.day_ahead import COME_OUT
from gridpulse.regions import REGIONS


def main() -> int:
    gp = GridPulse()
    checks = {
        "EIA: demand": lambda: gp.load(hours=6).query("type == 'Demand'"),
        "EIA: generation": lambda: gp.fuel_mix(hours=2).query("source == 'EIA hourly'"),
        "EIA: gas price": gp.market.henry_hub,
        "EIA: gas storage": gp.market.gas_storage,
        "EIA: retail prices": gp.retail_prices,
        "EIA: planned plants": gp.projects.planned,
        "Open-Meteo: weather now": gp.market.weather,
        "Open-Meteo: forecast": gp.market.weather_forecast,
        # Without this one the demand forecast goes on with another weather model, so nobody would notice on the page
        "Open-Meteo: AI model": partial(gp.market.ai_weather, 60),
        "Weather Service: warnings": gp.alerts_by_state,
        "NOAA: degree days": gp.sites.degree_days,
    }
    since, california = utc_now() - dt.timedelta(hours=6), gp.operators["caiso"]
    checks["CAISO: demand"] = lambda: california.demand(since, utc_now()).rename_axis("datetime").reset_index()
    for key, client in gp.operators.items():
        for kind in ("prices", "generation"):
            if hasattr(client, kind):
                checks[f"{REGIONS[key].label}: {kind}"] = getattr(client, kind)
        if hasattr(client, "generation_history"):
            checks[f"{REGIONS[key].label}: generation by hour"] = partial(client.generation_history, since, utc_now())
    for key in COME_OUT:  # whole days, so there is no newest reading
        checks[f"{REGIONS[key].label}: day-ahead prices"] = lambda key=key: gp.day_ahead(key).drop(columns="datetime")

    def run(check):
        started = time.time()
        try:
            return check(), None, time.time() - started
        except Exception as error:
            return None, error, time.time() - started

    table = Table("Source", "Answer", "Newest reading", "Seconds", title="GridPulse data sources")
    failed = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for name, (data, error, seconds) in zip(checks, pool.map(run, checks.values()), strict=True):
            if error:
                failed += 1
                table.add_row(name, f"[red]{error}[/red]", "", f"{seconds:.1f}")
                continue
            newest = ""
            if isinstance(data, pd.DataFrame) and "datetime" in data and len(data):
                newest = age_text(data["datetime"].max())
            rows = f"{len(data)} rows" if isinstance(data, pd.DataFrame) else "ok"
            table.add_row(name, rows, newest, f"{seconds:.1f}")
    for item in gp.projects.coverage():
        answer = item["problem"] or f"{item['projects']} projects"
        table.add_row(f"{REGIONS[item['iso']].label}: queue", answer, item["as_of"] or "", "")
        failed += bool(item["problem"])
    Console().print(table)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
