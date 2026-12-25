"""The agent's seven look-up tools.

What a tool returns shapes what the agent says, so every result
- carries the time of the reading, on the region's own clock as well as in UTC, and says how old it is,
- names its source and its units,
- has totals, averages and extremes worked out already, because models slip decimals,
- says what is missing and why. Missing data must not read like "zero" or "no problem".
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

import pandas as pd

from . import demand_model, fuels
from ._json import clean
from ._time import age_hours, age_text, clock, iso_z, to_local, utc_now
from ._together import together
from .nws import EVENTS, OFF_THE_MAINLAND
from .prices import SPP_WEST, comparable
from .regions import CITIES, EVERYWHERE, LOWER_48, MAIN, MARKETS, REGIONS, BadQuestion, City, region_key
from .states import STATE_NAMES

if TYPE_CHECKING:
    from .client import GridPulse

log = logging.getLogger("gridpulse.tools")

LIVE = 2  # hours. An older reading doesn't belong in a ranking of now
_REGION = "caiso (California), ercot (Texas), miso, pjm, nyiso (New York), isone (New England), spp or bpa (Pacific NW)"
_LABEL = {key: REGIONS[key].label if key in REGIONS else key.title() for key in CITIES}  # also "Southeast"
_CITIES = "; ".join(f"{city.name}, {city.state}" for cities in CITIES.values() for city in cities)

DEFINITIONS = [
    {
        "name": "get_demand",
        "description": (
            "Hourly electricity demand in MW and the grid operator's own day-ahead forecast of it. For one region: the "
            "newest hour, the last N hours, the highest, lowest and average, the share of the region's record, and the "
            "operator's forecast for the coming hours. For 'all': the newest hour of 18 regions and the total for the "
            "Lower 48 states. Demand is usually 1 to 3 hours old. Goes back 10 days at most."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "iso": {
                    "type": "string",
                    "description": f"One region: {_REGION}. Or 'all' for every region and the national total.",
                },
                "hours": {
                    "type": "integer",
                    "description": "How many recent hours to return (default 12, at most 240)",
                },
            },
            "required": ["iso"],
        },
    },
    {
        "name": "get_ai_forecast",
        "description": (
            "GridPulse's own demand forecast for the next 36 hours, in GW, with the expected peak and low, a likely "
            "range and how far off the forecast usually is. Without a region: the total of the Lower 48 states hour by "
            "hour, and the peak of each of the eight main regions. With a region: that region hour by hour. It is made "
            "from recent demand, the calendar and the weather forecast."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "iso": {"type": "string", "description": f"One region: {_REGION}. Leave out for the Lower 48."},
            },
            "required": [],
        },
    },
    {
        "name": "get_lmp",
        "description": (
            "The newest wholesale electricity prices in $/MWh by zone or hub, with the average, the highest, the "
            "lowest and the congestion part where the market publishes it. Real-time prices for nyiso, caiso, ercot, "
            "miso and spp. PJM and New England need a key that may not be set. BPA has no market price. The newest "
            "reading only, no price history and no price forecast. Also has the newest daily price of natural gas at "
            "Henry Hub, a few days old, because gas plants often set the power price."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "iso": {
                    "type": "string",
                    "description": "A market: nyiso, caiso, ercot, miso, spp, pjm or isone. Or 'all' to compare them.",
                },
            },
            "required": ["iso"],
        },
    },
    {
        "name": "get_fuel_mix",
        "description": (
            "What is generating power right now, in MW by fuel, with each fuel's share, batteries listed apart, and "
            "the renewable and carbon-free share. Readings are minutes old for caiso, ercot, miso, nyiso, spp and "
            "bpa, and about a day old for pjm, isone and the other regions: the result says which. Ask for more than "
            "one hour to get hourly history as well. To compare regions, use get_renewable_summary."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "iso": {"type": "string", "description": f"One region: {_REGION}. Or 'all'."},
                "hours": {
                    "type": "integer",
                    "description": "Hours of history to add (default 0, at most 48). History ends about a day ago.",
                },
            },
            "required": ["iso"],
        },
    },
    {
        "name": "get_weather",
        "description": (
            f"Weather in {sum(map(len, CITIES.values()))} large cities ({_CITIES}): temperature, feels-like, wind, sky "
            "and sunlight in W/m² now, and the lowest and highest temperature and strongest gust of today, tonight and "
            "tomorrow. Also the National Weather Service's warnings for each state of the Lower 48: storms, tornadoes, "
            "hurricanes, wind, snow, ice, cold, freezes, heat and fire weather. No floods, and no Alaska or Hawaii."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_renewable_summary",
        "description": (
            "Ranks all regions by renewable share of generation in one call, with the carbon-free share (renewables "
            "plus nuclear), CO2 per MWh and the largest fuel. Regions with a reading from now come first, and those "
            "with only an old one (PJM, New England and the utilities) are listed apart."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"iso": {"type": "string", "description": "One region, or 'all' (default)"}},
            "required": [],
        },
    },
    {
        "name": "get_interconnection_queue",
        "description": (
            "Projects that have asked to connect to the grid and are waiting: name, technology, MW, state, status and "
            "dates, largest first, with totals. From the public lists of miso, caiso, spp, nyiso, ercot and isone. "
            "PJM and BPA publish none. Most queued projects are never built. It says nothing about plants that run "
            "today or about outages."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "tech": {
                    "type": "string",
                    "description": "solar, wind, battery, gas, nuclear, hydro or hybrid. Leave out for all.",
                },
                "iso": {"type": "string", "description": "One region, or leave out for all"},
                "min_mw": {"type": "number", "description": "Smallest project to include, in MW"},
            },
            "required": [],
        },
    },
]

# ── Helpers ──────────────────────────────────────────────────────────────────


def _when(moment, iso: str, tz: str = "") -> dict:
    clock_there = tz or EVERYWHERE.get(iso, LOWER_48).tz
    return {"time": clock(moment, clock_there), "time_utc": iso_z(moment), "age": age_text(moment)}


def _hours(value, default: int, most: int) -> int:
    try:
        return max(0, min(int(float(value)), most))
    except (TypeError, ValueError):
        return default


def _round(value, digits: int = 0):
    """A plain number, or None if the reading is missing."""
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits) if digits else round(float(value))


def _day(value) -> str | None:
    """A date as 2026-12-24, or None if it is missing."""
    return None if value is None or pd.isna(value) else f"{pd.Timestamp(value):%Y-%m-%d}"


# Where demand comes from. California's own operator has it without the charging of batteries
_SOURCE = {
    "caiso": "Source: California ISO, hourly averages of its 5-minute demand, without the charging of batteries.",
    "us48": "Source: EIA, hourly, without the charging of California's batteries, which EIA counts as demand.",
    "all": "Source: EIA, hourly, and California ISO for California.",
}


def _kind(key: str) -> str:
    """What a region is, so that nobody calls a utility or a federal agency an ISO."""
    return "ISO market" if key in MARKETS else "federal agency, no market" if key == "bpa" else "utility, no market"


# ── The tools ────────────────────────────────────────────────────────────────


def _demand(gp: GridPulse, iso="all", hours=None) -> dict:
    key = region_key(iso)
    if key == "all":
        return _demand_everywhere(gp)
    region, hours = EVERYWHERE[key], _hours(hours, 12, 240) or 12
    df = gp.load(iso=key, hours=max(hours, 3))
    gap = demand_model.operator_gap(key)
    expected = {} if gap else df[df["type"] != "Demand"].set_index("datetime")["mw"].to_dict()
    demand = df[df["type"] == "Demand"].sort_values("datetime").tail(hours)
    if demand.empty:
        return {"error": f"There is no recent demand for {region.name}"}
    newest = demand.iloc[-1]

    def point(row) -> dict:
        return {"mw": _round(row["mw"]), "time": clock(row["datetime"], region.tz)}

    def against_forecast(mw, when) -> dict:
        """Demand next to the operator's forecast, with the difference worked out."""
        if when not in expected:
            return {"operator_forecast_mw": None}
        gap = mw - expected[when]
        return {
            "operator_forecast_mw": _round(expected[when]),
            "above_forecast_mw": _round(gap),
            "above_forecast_percent": _round(gap / expected[when] * 100, 1),
        }

    gaps = [row.mw - expected[row.datetime] for row in demand.itertuples() if row.datetime in expected]
    compared = [expected[when] for when in demand["datetime"] if when in expected]
    result = {
        "region": region.name,
        "newest": {
            "demand_mw": _round(newest["mw"]),
            "demand_gw": _round(newest["mw"] / 1000, 1),
            **against_forecast(newest["mw"], newest["datetime"]),
            "percent_of_record": _round(newest["mw"] / region.record_mw * 100, 1),
            **_when(newest["datetime"], key),
        },
        "record": {"mw": _round(region.record_mw), "day": region.record_day},
        f"last_{len(demand)}_hours": {
            "average_mw": _round(demand["mw"].mean()),
            "highest": point(demand.loc[demand["mw"].idxmax()]),
            "lowest": point(demand.loc[demand["mw"].idxmin()]),
            "average_above_operator_forecast_mw": _round(sum(gaps) / len(gaps)) if gaps else None,
            "average_above_operator_forecast_percent": _round(sum(gaps) / sum(compared) * 100, 1) if gaps else None,
            "hours_above_operator_forecast": sum(gap > 0 for gap in gaps) if gaps else None,
        },
    }
    if len(demand) <= 48:
        result["hourly"] = [
            {
                "time": clock(row.datetime, region.tz),
                "demand_mw": _round(row.mw),
                **against_forecast(row.mw, row.datetime),
            }
            for row in demand.itertuples()
        ]
    else:  # ten days hour by hour would bury the answer
        middle = demand["datetime"] - pd.Timedelta(minutes=30)  # the hour that ends at midnight is still that day's
        days = demand.assign(day=[f"{to_local(t, region.tz):%a %b %d}" for t in middle])
        result["daily"] = [
            {"day": day, "highest_mw": _round(g["mw"].max()), "lowest_mw": _round(g["mw"].min()), "hours": len(g)}
            for day, g in days.groupby("day", sort=False)
        ]
    ahead = sorted((t, mw) for t, mw in expected.items() if t > newest["datetime"])
    result["operator_forecast_ahead"] = [{"time": clock(t, region.tz), "forecast_mw": _round(mw)} for t, mw in ahead]
    result["notes"] = (
        f"Demand is the average over the hour that ends at the time shown. {_SOURCE.get(key, 'Source: EIA, hourly.')}"
    )
    if gap:
        result["notes"] += (
            f" The operator's forecast is left out: at EIA it doesn't measure the same thing as the demand here, and "
            f"the two are {gap:.0f}% apart on average. For the coming hours use get_ai_forecast."
        )
    return result


def _demand_everywhere(gp: GridPulse) -> dict:
    df = gp.load(iso="all", hours=3)
    expected = df[df["type"] != "Demand"].set_index(["iso", "datetime"])["mw"].to_dict()
    now = df[df["type"] == "Demand"].sort_values("datetime").groupby("iso").tail(1).sort_values("mw", ascending=False)
    total = gp.total_demand()

    def closest(rows) -> dict:
        shares = rows["mw"] / rows["iso"].map(lambda key: REGIONS[key].record_mw) * 100
        return {"region": REGIONS[rows.loc[shares.idxmax(), "iso"]].label, "percent_of_record": _round(shares.max(), 1)}

    return {
        "closest_to_its_record": {
            "of_the_eight_main_regions": closest(now[now["iso"].isin(MAIN)]) if now["iso"].isin(MAIN).any() else None,
            "of_all_18": closest(now),
        }
        if len(now)
        else None,
        "largest_and_smallest_demand_of_all_18": [
            {"region": REGIONS[row["iso"]].label, "demand_mw": _round(row["mw"])}
            for row in now.iloc[[0, -1]].to_dict("records")
        ]
        if len(now)
        else None,
        "lower_48_total": {
            "demand_gw": _round(total["mw"] / 1000, 1),
            "percent_of_record": total["percent_of_record"],
            "record_gw": _round(LOWER_48.record_mw / 1000, 1),
            **_when(total["datetime"], "us48"),
        }
        if total
        else None,
        "regions": [
            {
                "region": REGIONS[row.iso].label,
                "kind": _kind(row.iso),
                "demand_mw": _round(row.mw),
                "operator_forecast_mw": None
                if demand_model.operator_gap(row.iso)
                else _round(expected.get((row.iso, row.datetime))),
                "percent_of_record": _round(row.mw / REGIONS[row.iso].record_mw * 100, 1),
                **_when(row.datetime, row.iso),
            }
            for row in now.itertuples()
        ],
        "notes": "For a national figure use lower_48_total. These 18 regions add up to only about 88% of it. "
        "Percent of record compares with the highest hour since 2015, in any season. An operator_forecast_mw of null "
        "means that the published forecast can't be compared with the demand there. This is demand now, with no "
        f"average for the season to compare it with. {_SOURCE['all']}",
    }


def _forecast(gp: GridPulse, iso=None) -> dict:
    key = region_key(iso, "us48")
    key = "us48" if key == "all" else key
    if key not in (*MAIN, "us48"):
        raise BadQuestion(
            f"GridPulse has no forecast for {REGIONS[key].name}, only for the Lower 48 and {', '.join(MAIN)}"
        )
    region = EVERYWHERE[key]
    df = gp.forecast.demand_forecast(hours=36, iso=key)
    df = df[df["hours_ahead"] > 0]  # the first rows can be hours that are over but not published yet
    if df.empty:
        return {"error": f"There isn't enough recent demand data to make a forecast for {region.name}"}

    def point(row) -> dict:
        return {
            "demand_gw": _round(row["gw"], 1),
            "low_gw": _round(row["low_gw"], 1),
            "high_gw": _round(row["high_gw"], 1),
            "percent_of_record": _round(row["percent_of_record"]),
            "hour_ending": clock(row["datetime"], region.tz),
        }

    rows = df.to_dict("records")
    result = {
        "covers": f"Demand in {region.name}, a forecast made now by GridPulse",
        "peak": point(max(rows, key=lambda row: row["gw"])),
        "low": point(min(rows, key=lambda row: row["gw"])),
        "hourly": [point(row) for row in rows],
        "forecast_ends": clock(rows[-1]["datetime"], region.tz),
        "usual_error": demand_model.typical_error(key),
        "notes": "low_gw to high_gw is the range that held the true value 8 times out of 10 in the backtest.",
    }
    if key == "us48":
        outlook = gp.forecast.outlook(36)
        tops = outlook.loc[outlook.groupby("iso")["mw"].idxmax()].sort_values("percent_of_record", ascending=False)
        result["peak_by_region"] = [
            {
                "region": REGIONS[row.iso].label,
                "demand_gw": _round(row.mw / 1000, 1),
                "percent_of_record": _round(row.percent_of_record),
                "hour_ending": clock(row.datetime, REGIONS[row.iso].tz),
            }
            for row in tops.itertuples()
        ]
    return result


def _prices(gp: GridPulse, iso="all") -> dict:
    key = region_key(iso)
    df = gp.lmp(key)
    if df.empty:
        return {
            "error": f"No price is available for {EVERYWHERE[key].name if key != 'all' else 'any market'} right now"
        }
    markets = []
    for market, zones in df.groupby("iso", sort=False):
        group = comparable(zones)
        if group.empty:
            continue
        top, bottom = group.loc[group["lmp"].idxmax()], group.loc[group["lmp"].idxmin()]
        entry = {
            "market": REGIONS[market].label,
            "kind": group["market"].iloc[0],
            "average_price": _round(group["lmp"].mean(), 2),
            "highest": {"zone": top["zone"], "price": _round(top["lmp"], 2)},
            "lowest": {"zone": bottom["zone"], "price": _round(bottom["lmp"], 2)},
            "spread": _round(top["lmp"] - bottom["lmp"], 2),
            **_when(group["datetime"].max(), market),
        }
        if key != "all":
            entry["zones"] = [
                {"zone": row.zone, "price": _round(row.lmp, 2), "congestion": _round(row.congestion, 2)}
                for row in zones.itertuples()
            ]
            if len(zones) > len(group):
                entry["zones_note"] = f"{SPP_WEST} is a market of its own and is not in the average or the spread."
        markets.append(entry)
    markets.sort(key=lambda entry: -entry["average_price"])
    result = {
        "what_this_is": "the newest prices only. Nothing here says what is typical, usual or high for the season",
        "units": "$/MWh",
        "markets": markets,
    }
    missing = [REGIONS[k].label for k in MARKETS if k not in set(df["iso"])]
    if key == "all" and missing:
        result["missing"] = f"No price from {', '.join(missing)}: no key is set or the market did not answer."
    result["notes"] = (
        "The average is over the zones or hubs listed and is not weighted by how much power each one uses."
    )
    try:
        gas = gp.market.henry_hub(10).iloc[-1]
        days = round(age_hours(gas["date"]) / 24)
        result["natural_gas"] = {
            "henry_hub_usd_per_mmbtu": _round(gas["price_mmbtu"], 2),
            "day": _day(gas["date"]),
            "age": f"a daily price, {days} days old",
        }
    except (RuntimeError, IndexError):
        result["natural_gas"] = None
    return result


def _generation(gp: GridPulse, iso="all", hours=None) -> dict:
    key, hours = region_key(iso), _hours(hours, 0, 48)
    df = gp.generation_now(key)
    if df.empty:
        return {"error": "No generation data is available right now"}
    totals = fuels.shares(df).set_index("iso")
    order = totals.sort_values("total_mwh", ascending=False).index
    regions = []
    for region in order:
        rows, total = df[df["iso"] == region], totals.loc[region]
        made = (
            rows[~rows["fuel_code"].isin(list(fuels.STORAGE))].groupby("fuel")["mwh"].sum().sort_values(ascending=False)
        )
        stored = rows[rows["fuel_code"].isin(list(fuels.STORAGE))]["mwh"].sum()
        regions.append(
            {
                "region": EVERYWHERE[region].label,
                "total_generation_mw": _round(total["total_mwh"]),
                "by_fuel": [
                    # Solar farms read a little below zero at night, which is what they use themselves
                    {
                        "fuel": fuel,
                        "mw": _round(max(mw, 0)),
                        "percent": _round(max(mw, 0) / total["total_mwh"] * 100, 1),
                    }
                    for fuel, mw in made.items()
                ],
                "batteries_and_pumped_storage_mw": _round(stored),
                "renewable_percent": total["renewable_pct"],
                "carbon_free_percent": total["carbon_free_pct"],
                **_when(total["datetime"], region),
                "source": total["source"],
            }
        )
    result = {
        "regions": regions,
        "notes": "Storage is not generation: a positive number is power it gives back, a negative one is charging. "
        "Generation differs from demand because regions import and export. This is one reading, not a typical, daily "
        "or yearly share. Hydro includes pumped storage in PJM and MISO, which don't report it apart.",
    }
    if hours > 1 and key != "all":
        past = gp.fuel_mix(iso=key, hours=hours)
        made = ~past["fuel_code"].isin(list(fuels.STORAGE))
        past = past.assign(mwh=past["mwh"].where(~made, past["mwh"].clip(lower=0)))
        wide = past.pivot_table(index="datetime", columns="fuel", values="mwh", aggfunc="sum").sort_index()
        share = (
            past[made & past["is_renewable"]].groupby("datetime")["mwh"].sum()
            / past[made].groupby("datetime")["mwh"].sum()
        )
        result["hourly_history_mw"] = [
            {
                "time": clock(t, EVERYWHERE[key].tz),
                "renewable_percent": _round(100 * share.get(t, 0), 1),
                **{fuel: _round(mw) for fuel, mw in row.items() if not pd.isna(mw)},
            }
            for t, row in wide.iterrows()
        ]
        result["history_notes"] = (
            f"From EIA. The history ends {age_text(wide.index.max())}, so it does not reach today."
        )
    return result


def _city_weather(key: str, city: City, now: dict | None, ahead: dict) -> dict:
    """One city. A city whose utility runs a grid area of its own must not pass for a part of the region's demand."""
    reading = now and {
        "time": clock(now["datetime"], city.tz),
        "temperature_f": _round(now["temp_f"], 1),
        "feels_like_f": _round(now["feels_like_f"], 1),
        "wind_mph": _round(now["wind_mph"], 1),
        "sky": now["sky"],
        "sunlight_w_m2": _round(now["sunlight_w_m2"]),
    }
    region = f"{_LABEL[key]} area, but not in its demand" if city.apart else _LABEL[key]
    return {"city": f"{city.name}, {city.state}", "region": region, **(reading or {}), **ahead}


def _warnings(table: pd.DataFrame) -> dict:
    """The warnings by kind, each state with its own times. What is covered is said, or "none" would mean too much."""

    def in_force(row) -> str:  # "3 areas, from 9:00 PM PST on Dec 25 until 12:00 PM PST on Dec 26"
        begins = f", from {clock(row.begins, row.tz)}" if row.begins > utc_now() else ""
        return f"{row.areas} area{'s' if row.areas > 1 else ''}{begins} until {clock(row.until, row.tz)}"

    kinds = ", ".join(dict.fromkeys(event.rsplit(" ", 1)[0].lower() for event in EVENTS))
    return {
        "weather_warnings": [
            {
                "warning": event,
                "why_it_matters": rows["why"].iloc[0],
                "only_in": {STATE_NAMES[row.state]: in_force(row) for row in rows.itertuples()},
            }
            for event, rows in table[~table["state"].isin(OFF_THE_MAINLAND)].groupby("event", sort=False)
        ],
        "warnings_cover": f"The Lower 48 states and these kinds: {kinds}. A state that isn't listed has none of them. "
        "A warning means expected or happening, a watch possible. An area is a county or a forecast zone, and the "
        "times are those of the first and the last one. Floods, advisories, Alaska and Hawaii are not in here.",
    }


def _weather(gp: GridPulse) -> dict:
    jobs = {
        "now": lambda: gp.market.weather(every_city=True),
        "ahead": gp.market.weather_forecast,
        "warnings": gp.alerts_by_state,
    }
    found, errors = together(jobs)
    why = {name: str(e) if isinstance(e, RuntimeError) else "a fault in GridPulse" for name, e in errors.items()}
    if not found:
        return {"error": ". ".join(dict.fromkeys(why.values()))}
    now = {row["city"]: row for row in found.get("now", pd.DataFrame()).to_dict("records")}
    ahead: dict[str, dict[str, str]] = {}
    for row in found.get("ahead", pd.DataFrame()).itertuples():
        text = f"{round(row.low_f)} to {round(row.high_f)}°F, gusts to {round(row.gust_mph)} mph"
        ahead.setdefault(row.city, {})[row.part] = text
    cities = [
        _city_weather(key, city, now.get(city.name), ahead.get(city.name, {}))
        for key, group in CITIES.items()
        for city in group
        if city.name in now or city.name in ahead
    ]
    if now:
        oldest = min(row["datetime"] for row in now.values())
        by_warmth = sorted((c for c in cities if "temperature_f" in c), key=lambda c: c["temperature_f"])
        result = {"age": age_text(oldest), "time_utc": iso_z(oldest)}
        for name, city in (("warmest", by_warmth[-1]), ("coldest", by_warmth[0])):
            result[name] = {k: city[k] for k in ("city", "temperature_f")}
    else:
        result = {"weather_now": f"Missing: {why.get('now', 'Open-Meteo sent no readings')}"}
    result["forecast"] = (
        "today is from now to 6 PM, tonight from 6 PM to 6 AM, tomorrow from 6 AM to 6 PM, on each city's own clock"
        if ahead
        else f"Missing: {why.get('ahead', 'Open-Meteo sent none')}"
    )
    known = "warnings" in found
    return {
        **result,
        "cities": cities,
        **(_warnings(found["warnings"]) if known else {"weather_warnings": f"Unknown: {why['warnings']}"}),
        "notes": "Sunlight is 0 at night. A city that isn't in its region's demand has a utility with a grid area of "
        "its own. Sources: Open-Meteo, and the National Weather Service for the warnings.",
    }


def _renewables(gp: GridPulse, iso="all") -> dict:
    df = gp.renewable_summary(region_key(iso))
    if df.empty:
        return {"error": "No generation data is available right now"}
    is_live = df["datetime"].map(age_hours) < LIVE
    now = df[is_live] if is_live.any() else df

    def highest(rows) -> dict | None:  # the table is sorted, highest share first
        rows = rows.to_dict("records")
        return (
            {"region": EVERYWHERE[rows[0]["iso"]].label, "renewable_percent": rows[0]["renewable_pct"]}
            if rows
            else None
        )

    def listed(rows) -> list[dict]:
        return [
            {
                "region": EVERYWHERE[row.iso].label,
                "kind": _kind(row.iso),
                "renewable_percent": row.renewable_pct,
                "carbon_free_percent": row.carbon_free_pct,
                "total_generation_mw": _round(row.total_mwh),
                "co2_lbs_per_mwh": row.co2_lbs_mwh,
                "largest_fuel": row.top_fuel,
                **_when(row.datetime, row.iso),
                "source": row.source,
            }
            for row in rows.itertuples()
        ]

    return {
        "highest": highest(now),
        "highest_of_the_seven_markets": highest(now[now["iso"].isin(MARKETS)]),
        "regions_now": listed(df[is_live]),
        "regions_with_old_readings_only": listed(df[~is_live]),
        "notes": "Shares of generation inside the region, without imports. Renewable means solar, wind, hydro, "
        "geothermal and biomass. Old readings don't belong in a ranking of now: solar is near zero at night. "
        "Each is one reading, not a typical, daily or yearly share. Hydro includes pumped storage in PJM and MISO.",
    }


def _queue(gp: GridPulse, tech=None, iso=None, min_mw=0) -> dict:
    df, asked = gp.queue(iso=iso, tech=tech, min_mw=float(min_mw or 0)), region_key(iso)
    coverage = [
        {"region": REGIONS[c["iso"]].label, **{k: c.get(k) for k in ("projects", "as_of", "problem") if c.get(k)}}
        for c in gp.projects.coverage()
        if asked in ("all", c["iso"])
    ]
    if df.empty:
        return {
            "projects_found": 0,
            "lists_searched": coverage,
            "notes": "Nothing in the lists above matches. Regions that are not listed were not searched.",
        }
    return {
        "projects_found": len(df),
        "total_gw": _round(df["capacity_mw"].sum() / 1000, 1),
        "by_technology": [
            {"technology": t, "projects": len(g), "gw": _round(g["capacity_mw"].sum() / 1000, 1)}
            for t, g in sorted(df.groupby("technology"), key=lambda item: -item[1]["capacity_mw"].sum())
        ],
        "largest": [
            {
                "project": row.get("project"),
                "region": REGIONS[row["iso"]].label,
                "technology": row["technology"],
                "capacity_mw": _round(row["capacity_mw"], 1),
                "state": row.get("state"),
                "status": row.get("status"),
                "queued": _day(row.get("queue_date")),
                "planned_online": _day(row.get("online_date")),
            }
            for row in df.head(20).to_dict("records")
        ],
        "lists_searched": coverage,
        "notes": "Requests to connect, not plants under construction. Most are never built: of the capacity that asked "
        "to connect from 2000 to 2020, 13% was running by the end of 2025 and 75% was withdrawn, says Berkeley Lab.",
    }


_HANDLERS = {
    "get_demand": _demand,
    "get_ai_forecast": _forecast,
    "get_lmp": _prices,
    "get_fuel_mix": _generation,
    "get_weather": _weather,
    "get_renewable_summary": _renewables,
    "get_interconnection_queue": _queue,
}


def run(name: str, inputs: dict, gp: GridPulse) -> str:
    """Run one tool. Returns JSON text. Trouble comes back as {"error": ...}, in words that are safe to show."""
    handler = _HANDLERS.get(name)
    if not handler:
        return json.dumps({"error": f"There is no tool called '{name}'"})
    known = set(next(tool for tool in DEFINITIONS if tool["name"] == name)["input_schema"]["properties"])
    try:
        result = handler(gp, **{key: value for key, value in (inputs or {}).items() if key in known})
    except (RuntimeError, BadQuestion) as error:  # sources that fail and questions that make no sense
        result = {"error": str(error)}
    except Exception:
        log.exception("%s failed", name)
        result = {"error": f"{name} failed because of a fault in GridPulse, so this data is missing"}
    return json.dumps(clean(result), ensure_ascii=False)
