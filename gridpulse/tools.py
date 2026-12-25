"""The agent's nine look-up tools.

What a tool returns shapes what the agent says, so every result
- carries the time of the reading, on the region's own clock as well as in UTC, and says how old it is,
- names its source and its units,
- has totals, averages and extremes worked out already, because models slip decimals,
- says what is missing and why. Missing data must not read like "zero" or "no problem".
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from typing import TYPE_CHECKING

import pandas as pd

from . import day_ahead, demand_model, fuels
from ._json import clean
from ._time import age_hours, age_text, clock, iso_z, to_local, to_utc, utc_now
from ._together import together
from .eia import LABELLED_BY_START
from .holidays import special_days
from .nws import EVENTS, OFF_THE_MAINLAND
from .prices import NOTES, comparable
from .queue import URLS, no_list, state_code
from .regions import CITIES, EVERYWHERE, LOWER_48, MAIN, MARKETS, REGIONS, BadQuestion, City, region_key
from .states import STATE_NAMES, STATE_REGION

if TYPE_CHECKING:
    from .client import GridPulse

log = logging.getLogger("gridpulse.tools")

LIVE = 2  # hours. An older reading doesn't belong in a ranking of now
_OWN_HOURS = ("caiso", "ercot", "isone", "nyiso", "spp", "bpa")  # their operators publish hourly generation themselves
HOUR = pd.Timedelta(hours=1)
FIRST_DAY = dt.date(2019, 1, 1)  # of EIA's hourly demand
PRICE_PARTS = ("energy", "congestion", "loss", "greenhouse_gas")
MAIN_FUELS = ("Coal", "Natural Gas", "Nuclear", "Hydro", "Wind", "Solar")
_REGION = (
    "caiso (California), ercot (Texas), miso (Midwest), pjm (Mid-Atlantic to Chicago), nyiso (New York), isone (New "
    "England), spp (Great Plains) or bpa (Bonneville, federal power in the Northwest, without Seattle and Portland)"
)
_UTILITIES = "; ".join(f"{key} ({REGIONS[key].name})" for key in REGIONS if key not in MAIN)
_LABEL = {key: REGIONS[key].label if key in REGIONS else key.title() for key in CITIES}  # also "Southeast"
_CITIES = "; ".join(f"{city.name}, {city.state}" for cities in CITIES.values() for city in cities)

DEFINITIONS = [
    {
        "name": "get_demand",
        "description": (
            "Hourly electricity demand in MW and the grid operator's own day-ahead forecast of it. For one region, or "
            "for the Lower 48 states together: the newest hour, the last N hours with the highest, lowest and average, "
            "every whole day in GWh, the share of the record, how far off the operator's forecast was, and that "
            "forecast for the coming hours. For 'all': the newest hour of 18 regions side by side. Demand is usually "
            "1 to 3 hours old, and get_fuel_mix has it from the last minutes for caiso, ercot, isone, miso, spp and "
            "bpa. With 'day', every hour of one past day since 2019 instead, to compare with last year for example. "
            "With 'by_year', the total of every year since 2019, to see whether demand grows."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "iso": {
                    "type": "string",
                    "description": (
                        f"One region: {_REGION}. Or a utility outside the markets: {_UTILITIES}. 'us48' for the Lower "
                        "48 states as a whole, over hours or days. Or 'all' to compare them now."
                    ),
                },
                "hours": {
                    "type": "integer",
                    "description": "How many recent hours to return (default 12, at most 240). Not used with 'all'.",
                },
                "day": {
                    "type": "string",
                    "description": "One past day such as 2025-12-25, for one region or us48. A fair match for an "
                    "ordinary day a year ago is the same weekday, 364 days earlier.",
                },
                "by_year": {
                    "type": "boolean",
                    "description": "true for the total of each year, for one region or us48",
                },
            },
            "required": ["iso"],
        },
    },
    {
        "name": "get_ai_forecast",
        "description": (
            "GridPulse's own demand forecast for the next 36 hours, in GW, with the expected peak and low, a likely "
            "range and its measured error, for judging how far to trust it. Without a region: the total of the Lower "
            "48 states hour by hour, and the peak of each of the eight main regions. With a region: that region hour "
            "by hour. It is made from recent demand, the calendar and the weather forecast."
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
            "The newest wholesale electricity prices in $/MWh by zone or hub, with the average, the highest and the "
            "lowest, and for a single market the parts for energy, congestion and losses where it publishes them. "
            "Real-time prices for nyiso, caiso, ercot, miso and spp. PJM and New England need a key that may not be "
            "set. BPA has no market price. The newest reading only, without a history. For the hours ahead use "
            "get_day_ahead_prices. Also has the newest daily price of natural gas at Henry Hub, a few days old, "
            "because gas plants often set the power price."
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
        "name": "get_day_ahead_prices",
        "description": (
            "What each market settled in advance for every hour of today and, once it is out, of tomorrow, in $/MWh. "
            "The right tool for 'will prices go up tonight?' and 'what does power cost tomorrow evening?'. For one "
            "market: the average of each day and of each zone, the most expensive and the cheapest hour, the coming "
            "hours one by one, and the newest real-time price beside the one that was settled for the same hour. For "
            "'all': the days of the markets side by side. It has caiso, ercot, miso, nyiso, isone and spp, but not "
            "pjm. PJM's own page dataviewer.pjm.com shows them to anyone, but only for its whole area, its Western "
            "Hub, Chicago and Dominion. Tomorrow's prices come out between about 9:30 AM Eastern (nyiso) and 1 PM "
            "Pacific time (caiso). It has nothing from before today or after tomorrow."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "iso": {
                    "type": "string",
                    "description": "A market: caiso, ercot, miso, nyiso, isone or spp. Or 'all' to compare them.",
                },
                "zone": {
                    "type": "string",
                    "description": "One zone or hub of that market, such as 'New York City' or 'Houston Hub', for its "
                    "own price in every coming hour. nyiso and ercot have so many of them that without this the hours "
                    "only have the average, the highest and the lowest.",
                },
            },
            "required": ["iso"],
        },
    },
    {
        "name": "get_state_profile",
        "description": (
            "One state, or the whole country with 'US', over the last 12 months on file, about two months old: what "
            "customers pay per kWh, the average monthly bill and use, how that compares with the other states and with "
            "a year before, and what the power plants ran on, in TWh and percent, also in earlier years since 2005. "
            "The right tool for questions about bills, moving to another state, 'is the grid getting greener' and "
            "'where does Ohio's power come from'. Without a state: the most expensive and the cheapest ones. This is "
            "the price on people's bills. The wholesale price in get_lmp is something else."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "state": {
                    "type": "string",
                    "description": "A state, such as 'OH', or 'US'. Leave out to compare all states",
                },
                "sector": {
                    "type": "string",
                    "description": "Whose price: residential (default), commercial, industrial or all sectors",
                },
            },
            "required": [],
        },
    },
    {
        "name": "get_fuel_mix",
        "description": (
            "What is generating power right now, in MW by fuel, with each fuel's share, storage listed apart, and "
            "the renewable and carbon-free share. For caiso, ercot, isone, miso, spp and bpa also demand and net load "
            "(demand minus wind and solar) at that same minute, and for caiso, isone, miso and bpa net imports. "
            "Readings are minutes old for these and nyiso, and about a day old for pjm and the utilities: the result "
            "says which. For yesterday or this morning, ask for the hours as well. To compare regions, use "
            "get_renewable_summary."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "iso": {
                    "type": "string",
                    "description": f"One region: {_REGION}. Or a utility outside the markets: {_UTILITIES}. Or 'all'.",
                },
                "hours": {
                    "type": "integer",
                    "description": "Hours of history to add (default 0, at most 48), with the energy of complete days. "
                    f"They end with the last full hour for {', '.join(_OWN_HOURS)}, and about a day ago for the "
                    "others. All of yesterday is in 48. ercot's begin with yesterday, and spp's can lack those since "
                    "5 AM.",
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
            "hurricanes, wind, snow, ice, cold, freezes, heat and fire weather. No floods, and no Alaska or Hawaii. "
            "With 'state', only that state, with the name of every area that has a warning. Use it for a town."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "state": {"type": "string", "description": "One state, such as Maine, or leave out for all"}
            },
            "required": [],
        },
    },
    {
        "name": "get_renewable_summary",
        "description": (
            "Ranks all regions by renewable share of generation in one call, with the carbon-free share (renewables "
            "plus nuclear), estimated CO2 per MWh and the largest fuel. Regions with a reading from now come first, "
            "and those with only an old one (PJM and the utilities) are listed apart."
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
            "New power plants, in two separate parts. 'asked_to_connect': projects in the public queues of miso, "
            "caiso, spp, nyiso, ercot and isone, with totals by status, technology, planned year and state, and the "
            "largest ones. Most of these are never built. 'planned_or_being_built': plants that companies have "
            "reported to EIA, for every state and region, also PJM, with totals by stage and the largest ones under "
            "construction. Use it for what is being built in a place, how much has a signed agreement or what is due "
            "in a year. A plant can be in both parts, so never add them up. It says nothing about plants that run "
            "today or about outages."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "tech": {
                    "type": "string",
                    "description": "solar, wind, offshore wind, battery, gas, nuclear, hydro or hybrid. Leave out for "
                    "all. A project with two technologies counts for both.",
                },
                "iso": {"type": "string", "description": "One region, or leave out for all"},
                "state": {"type": "string", "description": "One state, such as Nevada or NV"},
                "status": {
                    "type": "string",
                    "description": "Only for asked_to_connect: 'agreement signed' (also those on hold or under "
                    "construction), 'under construction', 'study done' or 'in study'",
                },
                "min_mw": {"type": "number", "description": "Smallest project to include, in MW"},
            },
            "required": [],
        },
    },
]

# ── Helpers ──────────────────────────────────────────────────────────────────


def _when(moment, iso: str) -> dict:
    there = EVERYWHERE.get(iso, LOWER_48).tz
    return {"time": clock(moment, there), "time_utc": iso_z(moment), "age": age_text(moment)}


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


def _table(rows: list[dict]) -> dict | list:
    """A long list with its titles only once, which takes half the room."""
    return rows and {"columns": list(rows[0]), "rows": [list(row.values()) for row in rows]}


def _hour(when, tz: str) -> str:
    """A clock time without the day: "5:00 PM PST"."""
    return clock(when, tz).split(" on ")[0]


def _day(value) -> str | None:
    """A date as 2026-12-24, or None if it is missing."""
    return None if value is None or pd.isna(value) else f"{pd.Timestamp(value):%Y-%m-%d}"


# Where demand comes from. California's own operator has it without the charging of batteries
_SOURCE = {
    "caiso": "Source: California ISO, hourly averages of its 5-minute demand, without the charging of batteries.",
    "us48": "Source: EIA, hourly, without the charging of California's batteries, which EIA counts as demand.",
    "all": "Source: EIA, hourly, and California ISO for California.",
}


# What each main region is, for readers who don't know its name, and which places people wrongly look for in it
# California's share and the Northwest's come from a year of EIA's demand by grid operator, and Texas's from ERCOT
_COVERS = {
    "caiso": "about 80% of California's demand. Los Angeles and Sacramento run their own grids and are not in it",
    "ercot": "about 90% of Texas's demand. El Paso and parts of the Panhandle and East Texas are on other grids",
    "miso": "the middle of the country, from Minnesota and Michigan down to Louisiana. Chicago is in PJM",
    "pjm": "the Mid-Atlantic and Ohio Valley, from New Jersey and Virginia to Chicago",
    "nyiso": "New York State",
    "isone": "the six New England states",
    "spp": "the Great Plains, from North Dakota to Oklahoma",
    "bpa": "a little more than a third of the Northwest's demand, on the federal power agency's own grid. The "
    "utilities of Seattle, Tacoma, Portland and Spokane report on their own and are not in it",
}
# How EIA's generation by fuel is unlike the operator's own
_EIA_HAS = {
    **dict.fromkeys(_OWN_HOURS, "sorts some fuels differently"),
    "caiso": "has less solar, wind and batteries there, so don't compare these hours with now",
    "isone": "counts imports as 3 to 12% more of every fuel there, so don't compare these hours with now",
    "miso": "lists hydro apart, which is in Other in MISO's reading of now",
}
_RECORD = "the highest hour at EIA since July 2015. The operator's own all-time peak can be higher or older"


def _kind(key: str) -> str:
    """What a region is, so that nobody calls a utility or a federal agency an ISO."""
    return "ISO market" if key in MARKETS else "federal agency, no market" if key == "bpa" else "utility, no market"


# ── The tools ────────────────────────────────────────────────────────────────


def _demand(gp: GridPulse, iso="all", hours=None, day=None, by_year=False) -> dict:
    key = region_key(iso)
    if day:
        return _past_day(gp, key, day)
    if by_year:
        return _demand_by_year(gp, key)
    if key == "all":
        return _demand_everywhere(gp)
    region, hours = EVERYWHERE[key], _hours(hours, 12, 240) or 12
    df = gp.load(iso=key, hours=max(hours, 72))  # enough for the two whole days before today
    gap = demand_model.operator_gap(key)
    expected = {} if gap else df[df["type"] != "Demand"].set_index("datetime")["mw"].to_dict()
    history = df[df["type"] == "Demand"].sort_values("datetime")
    demand = history.tail(hours)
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

    result = {
        "region": region.name,
        "covers": _COVERS.get(key),
        "newest": {
            "demand_mw": _round(newest["mw"]),
            "demand_gw": _round(newest["mw"] / 1000, 1),
            "change_from_the_hour_before_mw": _round(newest["mw"] - demand.iloc[-2]["mw"]) if len(demand) > 1 else None,
            **against_forecast(newest["mw"], newest["datetime"]),
            "percent_of_record": _round(newest["mw"] / region.record_mw * 100, 1),
            **_when(newest["datetime"], key),
        },
        "record": {"mw": _round(region.record_mw), "day": region.record_day, "meaning": _RECORD},
        f"last_{len(demand)}_hours": {
            "average_mw": _round(demand["mw"].mean()),
            "highest": point(demand.loc[demand["mw"].idxmax()]),
            "lowest": point(demand.loc[demand["mw"].idxmin()]),
            "operator_forecast_was_off": _forecast_error(demand, expected),
        },
        "days": _whole_days(history, region.tz),
    }
    if not result["covers"]:
        del result["covers"]
    if len(demand) <= 48:  # ten days hour by hour would bury the answer
        result["hourly"] = [
            {
                "time": clock(row.datetime, region.tz),
                "demand_mw": _round(row.mw),
                **against_forecast(row.mw, row.datetime),
            }
            for row in demand.itertuples()
        ]
    ahead = sorted((t, mw) for t, mw in expected.items() if t > newest["datetime"])
    result["operator_forecast_ahead"] = [{"time": clock(t, region.tz), "forecast_mw": _round(mw)} for t, mw in ahead]
    result["notes"] = (
        f"Demand is the average over the hour that ends at the time shown. {_SOURCE.get(key, 'Source: EIA, hourly.')} "
        "A day with fewer than 24 hours isn't over or has gaps, and its gwh are only those hours."
    )
    if key in LABELLED_BY_START:
        result["notes"] += " EIA lists PJM's forecast an hour early. GridPulse puts it at the hour it is for."
    if gap:
        result["notes"] += (
            f" The operator's forecast is left out: at EIA it doesn't measure the same thing as the demand here, and "
            f"the two are {gap:.0f}% apart on average."
        )
        if key in MAIN:
            result["notes"] += " For the coming hours use get_ai_forecast."
    elif newest["datetime"] not in expected:
        result["notes"] += " EIA doesn't have the operator's forecast for the newest hour yet."
    return result


def _forecast_error(demand: pd.DataFrame, expected: dict) -> dict | None:
    """How far the operator's forecast was from demand, over the hours that have both."""
    both = demand[demand["datetime"].isin(list(expected))]
    if both.empty:
        return None
    forecast = both["datetime"].map(expected)
    above = both["mw"] - forecast
    return {
        "hours_compared": len(both),
        "average_miss_mw": _round(above.abs().mean()),
        "average_miss_percent_of_demand": _round((above.abs() / both["mw"]).mean() * 100, 2),
        "demand_was_above_it_by_mw_on_average": _round(above.mean()),
        "demand_was_above_it_by_percent_on_average": _round(above.sum() / forecast.sum() * 100, 1),
        "hours_with_demand_above_it": int((above > 0).sum()),
    }


def _whole_days(history: pd.DataFrame, tz: str) -> list[dict]:
    """Demand by local day, newest first. The oldest day is left out if the hours asked for only have its end."""
    now = history["datetime"].iloc[-1]
    middle = history["datetime"] - pd.Timedelta(minutes=30)  # the hour that ends at midnight is still that day's
    local = pd.Series([to_local(moment, tz) for moment in middle], index=history.index)
    at_this_hour = ((now - history["datetime"]) / pd.Timedelta(hours=1)) % 24 == 0
    days = []
    for _, hours in history.groupby(local.dt.date):
        top = hours.loc[hours["mw"].idxmax()]
        same = hours[at_this_hour[hours.index]]["mw"]
        days.append(
            {
                "day": f"{local[hours.index[0]]:%a %b} {local[hours.index[0]].day}",
                "hours": len(hours),
                "gwh": _round(hours["mw"].sum() / 1000, 1),
                "average_mw": _round(hours["mw"].mean()),
                "highest_mw": _round(top["mw"]),
                "highest_in_hour_ending": clock(top["datetime"], tz).split(" on ")[0],
                "lowest_mw": _round(hours["mw"].min()),
                "at_the_newest_readings_hour_mw": _round(same.iloc[0]) if len(same) else None,
            }
        )
    if len(days) > 1 and days[0]["hours"] < 23:
        days = days[1:]
    return days[::-1]


def _past_day(gp: GridPulse, key: str, day) -> dict:
    """One day on the region's own clock, hour by hour, and what the same hour is today. For "more than last year?"."""
    if key == "all":
        raise BadQuestion("A past day is there for one region at a time, or for us48")
    region, date = EVERYWHERE[key], pd.to_datetime(str(day), errors="coerce")
    if pd.isna(date) or not FIRST_DAY <= date.date() <= to_local(utc_now(), region.tz).date():
        raise BadQuestion(f"Choose a day from {FIRST_DAY} until today, written like 2025-12-25")
    midnight, next_midnight = to_utc([date, date + pd.Timedelta(days=1)], region.tz)
    df = gp.load(iso=key, start=f"{midnight + HOUR:%Y-%m-%dT%H}", end=f"{next_midnight:%Y-%m-%dT%H}")
    demand = df[df["type"] == "Demand"].sort_values("datetime")
    if demand.empty:
        return {"error": f"There is no demand for {region.name} on {date:%Y-%m-%d}"}
    planned = df[df["type"] != "Demand"].set_index("datetime")["mw"].to_dict()
    if key == "us48" or demand_model.operator_gap(key):  # the sum of all forecasts lacks some of them on many days
        planned = {}
    whole = _whole_days(demand, region.tz)[0]
    del whole["day"], whole["at_the_newest_readings_hour_mw"]  # the second is about the hour the day ended with
    date_text = f"{date:%A, %B} {date.day}, {date.year}"
    special = next((name for name, when in special_days(date.year).items() if when == date), None)

    def against_forecast(row) -> dict:
        forecast = planned.get(row.datetime)
        return {"operator_forecast": _round(forecast), "above_forecast": forecast and _round(row.mw - forecast)}

    result = {
        "region": region.name,
        **({"covers": _COVERS[key]} if key in _COVERS else {}),
        "past_day": {"date": date_text, **({"holiday": special} if special else {}), **whole},
        "operator_forecast_was_off": _forecast_error(demand, planned),
        "hourly_mw": _table(
            [
                {
                    "hour_ending": clock(row.datetime, region.tz).split(" on ")[0],
                    "demand": _round(row.mw),
                    **(against_forecast(row) if planned else {}),
                }
                for row in demand.itertuples()
            ]
        ),
    }
    recent = gp.load(iso=key, hours=72)
    recent = recent[recent["type"] == "Demand"].sort_values("datetime")
    if len(recent):
        now, hour = recent.iloc[-1], lambda moment: to_local(moment, region.tz).hour
        then = demand[[hour(moment) == hour(now["datetime"]) for moment in demand["datetime"]]]
        if len(then):
            more = now["mw"] - then["mw"].iloc[0]
            result["newest_reading_beside_the_same_hour_that_day"] = {
                "newest_mw": _round(now["mw"]),
                **_when(now["datetime"], key),
                "that_day_mw": _round(then["mw"].iloc[0]),
                "newest_is_higher_by_mw": _round(more),
                "newest_is_higher_by_percent": _round(more / then["mw"].iloc[0] * 100, 1),
            }
    result["notes"] = (
        f"Demand is the average over the hour that ends at the time shown. {_SOURCE.get(key, 'Source: EIA, hourly.')} "
        "One day against another also shows the weather, the weekday and holidays, and not only growth. GridPulse has "
        "no weather of past days."
    )
    return result


def _demand_by_year(gp: GridPulse, key: str) -> dict:
    """Is demand growing? A single day can't show it, because the weather hides it."""
    if key == "all":
        raise BadQuestion("Demand by year is there for one region at a time, or for us48")
    df = gp.demand_by_year(key)
    if df.empty:
        return {"error": f"EIA has no demand by year for {EVERYWHERE[key].name}"}
    over = lambda day: (day.month, day.day) == (12, 31)
    return {
        "region": EVERYWHERE[key].name,
        **({"covers": _COVERS[key]} if key in _COVERS else {}),
        "demand_by_year": _table(
            [
                {
                    "year": f"{row.year}"
                    if over(row.last_day)
                    else f"{row.year} until {row.last_day:%B} {row.last_day.day}",
                    "twh": _round(row.twh, 1),
                    "change_percent": _round(row.change_pct, 1),
                }
                for row in df.itertuples()
            ]
        ),
        "notes": "change_percent is against the year before, and for a year that isn't over against the same days of "
        "the year before. Source: EIA's daily totals"
        + (", in which the charging of California's batteries counts as demand" if key in ("caiso", "us48") else "")
        + ". A hot summer or a cold winter moves a year by a few percent, and a region can gain or lose utilities. "
        "Panels on roofs lower what the grid has to deliver.",
    }


def _demand_everywhere(gp: GridPulse) -> dict:
    df = gp.load(iso="all", hours=24)
    demand = df[df["type"] == "Demand"].sort_values("datetime")
    now = demand.groupby("iso").tail(1).sort_values("mw", ascending=False)
    # Forecasts are published a day at a time. After midnight the last hour that has both is from the evening before
    both = demand.merge(df[df["type"] != "Demand"], on=["iso", "datetime"], suffixes=("", "_expected"))
    both = both.groupby("iso").tail(1).set_index("iso")
    total = gp.total_demand()

    def closest(rows) -> dict:
        shares = rows["mw"] / rows["iso"].map(lambda key: REGIONS[key].record_mw) * 100
        return {"region": REGIONS[rows.loc[shares.idxmax(), "iso"]].label, "percent_of_record": _round(shares.max(), 1)}

    def against_forecast(key: str) -> dict | str:
        if demand_model.operator_gap(key):
            return "can't be compared: the forecast at EIA doesn't measure the same thing as the demand"
        if key not in both.index:
            return "no forecast for the last 24 hours"
        row = both.loc[key]
        return {
            "above_forecast_mw": _round(row["mw"] - row["mw_expected"]),
            "above_forecast_percent": _round((row["mw"] / row["mw_expected"] - 1) * 100, 1),
            "in_the_hour_ending": clock(row["datetime"], REGIONS[key].tz),
        }

    regions = [
        {
            "region": REGIONS[row.iso].label,
            "place": REGIONS[row.iso].place or REGIONS[row.iso].name,
            "kind": _kind(row.iso),
            "demand_mw": _round(row.mw),
            "percent_of_record": _round(row.mw / REGIONS[row.iso].record_mw * 100, 1),
            **_when(row.datetime, row.iso),
            "against_operator_forecast": against_forecast(row.iso),
        }
        for row in now.itertuples()
    ]
    compared = [row for row in regions if isinstance(row["against_operator_forecast"], dict)]
    compared.sort(key=lambda row: row["against_operator_forecast"]["above_forecast_percent"])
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
        "furthest_above_and_below_the_operators_forecast": [
            {"region": row["region"], **row["against_operator_forecast"]} for row in (compared[-1], compared[0])
        ]
        if compared
        else None,
        "lower_48_total": {
            "demand_gw": _round(total["mw"] / 1000, 1),
            "percent_of_record": total["percent_of_record"],
            "record_gw": _round(LOWER_48.record_mw / 1000, 1),
            **_when(total["datetime"], "us48"),
        }
        if total
        else None,
        "sums_of_the_newest_hours_mw": {
            "the_seven_markets": _round(now[now["iso"].isin(MARKETS)]["mw"].sum()),
            "the_eight_main_regions": _round(now[now["iso"].isin(MAIN)]["mw"].sum()),
            "the_ten_utilities": _round(now[~now["iso"].isin(MAIN)]["mw"].sum()),
        },
        "percent_of_record_in_order": {
            row["region"]: row["percent_of_record"]
            for row in sorted(regions, key=lambda row: -row["percent_of_record"])
        },
        "regions": regions,
        "notes": "The regions are sorted by demand. For a national figure use lower_48_total, because these 18 add up "
        "to only about 88% of it. For the whole country over hours or days ask for 'us48'. The record is "
        f"{_RECORD}. BPA is not the whole Northwest: Seattle, Tacoma, Portland and Spokane are not in it. This is "
        "demand now, with no average for the season to "
        f"compare it with. {_SOURCE['all']}",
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
            "hours_from_now": int(row["hours_ahead"]),
        }

    rows = df.to_dict("records")
    result = {
        "covers": f"Demand in {region.name}, a forecast made now by GridPulse",
        "peak": point(max(rows, key=lambda row: row["gw"])),
        "low": point(min(rows, key=lambda row: row["gw"])),
        "hourly": [point(row) for row in rows],
        "forecast_ends": clock(rows[-1]["datetime"], region.tz),
        "usual_error": demand_model.typical_error(key),
        "notes": "low_gw to high_gw is the range that held the true value 8 times out of 10 in the backtest. The row "
        "with hours_from_now 5 is the hour in which it is five hours later than now.",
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
                "usual_error_percent": demand_model.usual_error(row.iso),
            }
            for row in tops.itertuples()
        ]
    return result


def _without_key(gp: GridPulse, markets) -> str:
    """Why there is no price, for someone who only asks a question and doesn't run GridPulse."""
    names = " and ".join(REGIONS[key].label for key in markets if gp.missing_key(key))
    return f"This copy of GridPulse has no prices from {names}: that needs a free account, and none is set up here."


def _prices(gp: GridPulse, iso="all") -> dict:
    key = region_key(iso)
    if key in MARKETS and gp.missing_key(key):
        return {"error": _without_key(gp, [key])}
    df = gp.lmp(key)
    if df.empty:
        return {
            "error": f"No price is available for {EVERYWHERE[key].name if key != 'all' else 'any market'} right now"
        }
    markets = []
    for market, zones in df.groupby("iso", sort=False):
        if market == "caiso":  # its price has a fourth part. The file has it too, and it is what the others leave
            zones = zones.assign(greenhouse_gas=zones["lmp"] - zones["energy"] - zones["congestion"] - zones["loss"])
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
        parts = [part for part in zones.columns if part in PRICE_PARTS and zones[part].notna().any()]
        gaps = {f"{part}_usd": _round(top[part] - bottom[part], 2) for part in parts}
        if any(gaps.values()):  # one model got the sign of the losses wrong when it had to take them apart itself
            entry["spread_is_made_of"] = {part: gap for part, gap in gaps.items() if gap is not None}
        if key != "all":
            entry["zones"] = [
                {"zone": row["zone"], "price": _round(row["lmp"], 2), **{part: _round(row[part], 2) for part in parts}}
                for row in zones.to_dict("records")
            ]
            if market in NOTES:
                entry["zones_note"] = NOTES[market]
        markets.append(entry)
    markets.sort(key=lambda entry: -entry["average_price"])
    result = {
        "what_this_is": "the newest prices only. Nothing here says what is typical, usual or high for the season, or "
        "whether prices are rising or falling",
        "units": "$/MWh",
        "markets": markets,
    }
    missing = [market for market in MARKETS if market not in set(df["iso"])]
    if key == "all" and missing:
        silent = [REGIONS[market].label for market in missing if not gp.missing_key(market)]
        result["missing"] = " ".join(
            ([_without_key(gp, missing)] if len(silent) < len(missing) else [])
            + ([f"No answer from {', '.join(silent)} right now."] if silent else [])
        )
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


_SETTLED = {
    "what_this_is": "Day-ahead prices: what was settled for each hour in the market's auction of the day before. They "
    "show what the market expected then. They are no forecast of the real-time price, which can end up far from them",
    "age": "settled the day before",
    "source": "the grid operators' own files",
    "units": "$/MWh",
}
_SETTLED_NOTES = {
    "all": "An hour is named by its end: 6:00 PM is the hour from 5:00 to 6:00 PM. The averages count every zone or "
    "hub the same, however much power it uses.",
    "miso": "MISO's days begin at midnight Eastern Standard Time, which is 11 PM Central time in winter.",
    "spp": NOTES["spp"],
}
_NOT_PJM = (
    "PJM is not in here, because its data service wants an account. Its page dataviewer.pjm.com shows the day-ahead "
    "prices of its whole area, its Western Hub, Chicago and Dominion to anyone."
)


def _ahead(gp: GridPulse, iso="all", zone=None) -> dict:
    """What was settled for today and tomorrow. With a zone, all of it is about that zone."""
    key = region_key(iso)
    if key == "pjm":
        return {"error": _NOT_PJM}
    df = gp.day_ahead(key)
    if key == "all":
        rows = {market: df[df["iso"] == market] for market in day_ahead.COME_OUT}
        silent = [REGIONS[market].label for market in rows if rows[market].empty]
        return {
            **_SETTLED,
            "markets": [
                {"market": REGIONS[market].label, "place": REGIONS[market].place, **_settled_days(rows[market], market)}
                for market in rows
                if len(rows[market])
            ],
            "missing": _NOT_PJM + (f" No answer from {', '.join(silent)} right now." if silent else ""),
            "notes": " ".join(_SETTLED_NOTES.values()),
        }
    if zone:
        df = df[df["zone"] == _one_zone(df, zone)]
    return {
        **_SETTLED,
        "market": REGIONS[key].label,
        **({"zone": df["zone"].iloc[0]} if zone else {}),
        **_settled_days(df, key, by_hour=True),
        "newest_real_time_price": _beside_real_time(gp, key, df),
        "notes": " ".join(_SETTLED_NOTES[name] for name in ("all", key) if name in _SETTLED_NOTES),
    }


def _one_zone(df: pd.DataFrame, words: str) -> str:
    names, asked = sorted(df["zone"].unique()), words.strip().lower()
    found = [name for name in names if name.lower() == asked] or [name for name in names if asked in name.lower()]
    if len(found) != 1:
        raise BadQuestion(f"Choose one of these zones: {', '.join(names)}")
    return found[0]


def _average(rows: pd.DataFrame) -> pd.Series:
    """The price of each hour, averaged over the zones of one market. A zone that was asked for alone is the average."""
    zones = comparable(rows) if rows["zone"].nunique() > 1 else rows
    return zones.groupby("datetime")["lmp"].mean().map(lambda price: _round(price, 2))


def _settled_days(df: pd.DataFrame, key: str, by_hour: bool = False) -> dict:
    """Today and tomorrow in one market. For a day without prices it says so, and when they usually come out."""
    today, tomorrow = day_ahead.days(key)
    name = lambda day: f"{day:%a %b} {day.day}"
    return {
        "today": _settled_day(df, key, today, by_hour) or f"GridPulse has no prices for {name(today)}",
        "tomorrow": _settled_day(df, key, tomorrow, by_hour)
        or f"GridPulse has no prices for {name(tomorrow)} yet. They usually come out on {name(today)} "
        f"{day_ahead.COME_OUT[key]}",
    }


def _settled_day(df: pd.DataFrame, key: str, day: dt.date, by_hour: bool) -> dict | None:
    """One day summed up in a few numbers."""
    rows, tz = df[df["datetime"].isin(day_ahead.hours(key, day))], REGIONS[key].tz
    if rows.empty:
        return None
    average = _average(rows)
    return {
        "day": f"{day:%a %b} {day.day}",
        "average_price": _round(average.mean(), 2),
        "most_expensive_hour": {"hour_ending": _hour(average.idxmax(), tz), "price": average.max()},
        "cheapest_hour": {"hour_ending": _hour(average.idxmin(), tz), "price": average.min()},
        **(_zones_and_hours(rows, average, tz) if by_hour else {}),
    }


def _zones_and_hours(rows: pd.DataFrame, average: pd.Series, tz: str) -> dict:
    """One day by zone, and hour by hour as far as the hours aren't over."""
    zones = rows.groupby("zone")["lmp"].mean().sort_values(ascending=False).round(2)
    table = rows.pivot(index="datetime", columns="zone", values="lmp")[list(zones.index)]
    if len(zones) > 8:  # eleven or more prices for every hour would bury the answer
        table = pd.DataFrame(
            {
                "highest": table.max(axis=1),
                "highest_zone": table.idxmax(axis=1),
                "lowest": table.min(axis=1),
                "lowest_zone": table.idxmin(axis=1),
            }
        )
    if len(zones) > 1:
        table.insert(0, "average", average)
    coming = table[table.index > utc_now()]
    return {
        **({"average_price_by_zone": zones.to_dict()} if len(zones) > 1 else {}),
        "prices_in_the_coming_hours": {
            "columns": ["hour_ending", *table],
            "rows": [[_hour(when, tz), *prices] for when, *prices in coming.itertuples(name=None)],
        },
    }


def _beside_real_time(gp: GridPulse, key: str, ahead: pd.DataFrame) -> dict | str:
    """The newest real-time price next to the one that was settled for the same hour, over the zones that have both."""
    if gp.missing_key(key):
        return f"Missing: {REGIONS[key].label} gives it only to people with a free account, and none is set up here"
    try:
        now = gp.lmp(key)
    except RuntimeError as error:
        return f"Missing: {error}"
    when = now["datetime"].max()
    then = ahead[(ahead["datetime"] == when.ceil("h")) & ahead["zone"].isin(now["zone"])]
    if then.empty:
        return "Can't be compared: it is from an hour that is not in these two days"
    real, settled = (_average(rows).iloc[0] for rows in (now[now["zone"].isin(then["zone"])], then))
    return {
        "real_time_price": real,
        "kind": now["market"].iloc[0],
        **_when(when, key),
        "day_ahead_price_for_that_hour": settled,
        "real_time_is_higher_by_usd": _round(real - settled, 2),
    }


def _beside(sums) -> dict:
    """Demand, net load and net imports for the time of the generation. What the source doesn't give is left out."""
    return {name: _round(sums[name]) for name in fuels.BESIDE if not pd.isna(sums[name])}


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
        in_storage = rows["fuel_code"].isin(list(fuels.STORAGE))
        made = rows[~in_storage].groupby("fuel")["mwh"].sum().sort_values(ascending=False)
        stored = rows[in_storage].groupby("fuel")["mwh"].sum()
        regions.append(
            {
                "region": EVERYWHERE[region].label,
                **_beside(total),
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
                **({"storage_mw": {kind: _round(mw) for kind, mw in stored.items()}} if len(stored) else {}),
                "renewable_percent": total["renewable_pct"],
                "carbon_free_percent": total["carbon_free_pct"],
                **_when(total["datetime"], region),
                "source": total["source"],
            }
        )
    result = {
        "regions": regions,
        "notes": "Storage is not generation: a positive number is power it gives back, a negative one is charging. "
        "net_load_mw is demand minus wind and solar. California's is its operator's own figure, in daylight 1 to 2 GW "
        "above what the numbers here give. net_imports_mw is negative when more flows out than in. Where one of these "
        "is absent, GridPulse doesn't have it for that region, which doesn't mean zero. This is one reading, not a "
        "typical, daily or yearly share. Hydro includes pumped storage in PJM, MISO and ISO-NE's own feed, which don't "
        "report it apart. ISO-NE's shows only what batteries give back.",
    }
    if hours > 1 and key != "all":
        try:
            result |= _past_generation(gp, key, hours)
        except RuntimeError as error:  # what runs now is worth having without it
            result["history_notes"] = f"The hourly history is missing. {error}"
    return result


def _past_generation(gp: GridPulse, key: str, hours: int) -> dict:
    """The hours before, and the energy of the days that are complete. As a list of dicts it was twice as long."""
    past, tz = gp.fuel_mix(iso=key, hours=hours).sort_values("datetime"), EVERYWHERE[key].tz
    if past.empty:
        return {"history_notes": "The hourly history is missing, because its source sent nothing."}
    in_storage = past["fuel_code"].isin(list(fuels.STORAGE))
    past["mwh"] = past["mwh"].where(in_storage, past["mwh"].clip(lower=0))
    hourly = [
        {
            "hour_ending": clock(when, tz),
            **_beside(sums.iloc[0]),
            "renewable_percent": sums["renewable_pct"].iloc[0],
            **{fuel: _round(mw) for fuel, mw in rows.groupby("fuel")["mwh"].sum().items()},
        }
        for when, rows in past.groupby("datetime")
        if len(sums := fuels.shares(rows))  # none if all plants stand still
    ]
    columns = list(dict.fromkeys(name for row in hourly for name in row))

    middle = past["datetime"] - pd.Timedelta(minutes=30)  # the hour that ends at midnight is still that day's
    made = past.assign(day=[f"{to_local(t, tz):%a %b %d}" for t in middle])[~in_storage]
    days = {day: rows for day, rows in made.groupby("day", sort=False) if rows["datetime"].nunique() >= 23}

    source, ends = past["source"].iloc[0], sorted(set(past["datetime"]))
    newest = age_text(ends[-1])
    if to_local(middle.iloc[-1], tz).date() < to_local(utc_now(), tz).date():
        newest += ", so today is not in it"
    notes = f"In MW, averaged over the hour that ends at the time shown. Source: {source}. The newest hour is {newest}."
    gaps = [(a, b - HOUR) for a, b in zip(ends, ends[1:], strict=False) if b - a > HOUR]
    if gaps:
        between = ", ".join(f"{clock(a, tz)} to {clock(b, tz)}" for a, b in gaps)
        notes += f" The source has nothing for {between}, and the highest or lowest hour may be among these."
    if source.startswith("EIA") and key in _EIA_HAS:
        missing = f"{_LABEL[key]}'s own hours are missing, and " if key in _OWN_HOURS else ""
        notes += f" {missing}EIA {_EIA_HAS[key]}."
    elif ends[-1] - ends[0] < (hours - 2) * HOUR and not source.startswith("EIA"):
        notes += f" The oldest is {clock(ends[0], tz)}, because {_LABEL[key]} gives nothing before that."
    return {
        "hourly_history_mw": {"columns": columns, "rows": [[row.get(name) for name in columns] for row in hourly]},
        "daily_gwh": [
            {
                "day": day,
                "hours": rows["datetime"].nunique(),
                **{fuel: _round(mwh / 1000, 1) for fuel, mwh in rows.groupby("fuel")["mwh"].sum().items()},
            }
            for day, rows in days.items()
        ],
        "history_notes": notes,
    }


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


def _warnings(table: pd.DataFrame, state: str | None = None) -> dict:
    """The warnings by kind, each state with its own times. What is covered is said, or "none" would mean too much."""
    table = table[table["state"] == state if state else ~table["state"].isin(OFF_THE_MAINLAND)]

    def in_force(
        row,
    ) -> str:  # "2 areas (Coastal Hancock, Knox), from 9:00 PM EST on Dec 25 until 7:00 AM EST on Dec 26"
        names = f" ({', '.join(row.names)})" if row.names and (state or row.areas <= 3) else ""
        begins = f", from {clock(row.begins, row.tz)}" if row.begins > utc_now() else ""
        return f"{row.areas} area{'s' if row.areas > 1 else ''}{names}{begins} until {clock(row.until, row.tz)}"

    kinds = ", ".join(dict.fromkeys(event.rsplit(" ", 1)[0].lower() for event in EVENTS))
    return {
        "weather_warnings": [
            {
                "warning": event,
                "why_it_matters": rows["why"].iloc[0],
                "only_in": {STATE_NAMES[row.state]: in_force(row) for row in rows.itertuples()},
            }
            for event, rows in table.groupby("event", sort=False)
        ],
        "warnings_cover": (STATE_NAMES[state] if state else "The Lower 48 states")
        + f" and these kinds: {kinds}. "
        + ("" if state else "A state that isn't listed has none of them. Ask with a state for the names of its areas. ")
        + "A warning means expected or happening, a watch possible. An area is a county or a forecast zone, and the "
        "times are those of the first and the last one. Floods and advisories are not in here"
        + ("." if state else ", nor are Alaska and Hawaii."),
    }


def _weather(gp: GridPulse, state=None) -> dict:
    state = state_code(state) if state else None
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
        if (city.name in now or city.name in ahead) and state in (None, city.state)
    ]
    if state and not cities:
        cities = f"None of GridPulse's cities is in {STATE_NAMES[state]}. Ask without a state for all of them"
    if now:
        oldest = min(row["datetime"] for row in now.values())
        result = {"age": age_text(oldest), "time_utc": iso_z(oldest)}
        if not state:
            by_warmth = sorted((c for c in cities if "temperature_f" in c), key=lambda c: c["temperature_f"])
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
        **(_warnings(found["warnings"], state) if known else {"weather_warnings": f"Unknown: {why['warnings']}"}),
        "notes": "Sunlight is 0 at night. A city that isn't in its region's demand has a utility with a grid area of "
        "its own. Sources: Open-Meteo, which has the forecast from the Weather Service's blend of models, and the "
        "National Weather Service for the warnings. The forecast of a local office can differ by a few degrees.",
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

    def in_order(column: str, upwards: bool = False) -> dict:
        rows = now.sort_values(column, ascending=upwards)
        return {EVERYWHERE[iso].label: value for iso, value in zip(rows["iso"], rows[column], strict=True)}

    main = df[df["iso"].isin(MAIN)]
    share = lambda column: _round(main[column].sum() / main["total_mwh"].sum() * 100, 1)
    return {
        "highest": highest(now),
        "highest_of_the_seven_markets": highest(now[now["iso"].isin(MARKETS)]),
        **(
            {
                "the_eight_main_regions_together": {
                    "renewable_percent": share("renewable_mwh"),
                    "carbon_free_percent": share("carbon_free_mwh"),
                    "of_these_with_an_old_reading": [
                        REGIONS[row.iso].label for row in main.itertuples() if age_hours(row.datetime) >= LIVE
                    ],
                }
            }
            if len(main) == len(MAIN)
            else {}
        ),
        "carbon_free_percent_now_highest_first": in_order("carbon_free_pct"),
        "co2_lbs_per_mwh_now_lowest_first": in_order("co2_lbs_mwh", upwards=True),
        "regions_now": listed(df[is_live]),
        "regions_with_old_readings_only": listed(df[~is_live]),
        "notes": "The regions are sorted by renewable share. Shares of generation inside the region, without imports. "
        "Renewable means solar, wind, hydro, "
        "geothermal and biomass. Old readings don't belong in a ranking of now: solar is near zero at night. "
        "Each is one reading, not a typical, daily or yearly share. Hydro includes pumped storage in PJM, MISO and "
        "ISO-NE's own feed. "
        "co2_lbs_per_mwh is estimated from U.S. average rates per fuel, not measured. It is the average of all plants "
        "that run, not the marginal rate.",
    }


def _state(gp: GridPulse, state=None, sector="residential") -> dict:
    sector = sector or "residential"
    df = gp.retail_prices(sector)
    if df.empty:
        return {"error": "EIA has no retail prices right now"}
    df = df.sort_values("price_cents_kwh", ascending=False).reset_index(drop=True)
    cents = lambda rows: {row.state_name: _round(row.price_cents_kwh, 2) for row in rows.itertuples()}
    bills = lambda rows: {row.state_name: _round(row.bill_usd_month) for row in rows.itertuples()}
    month = df["period"].max()
    result = {"age": f"from {pd.Timestamp(month):%B %Y}", "sector": sector}
    if state:
        word = state.strip().lower()  # Hawaii and Alaska have prices too, and `state_code` doesn't know them
        if word in ("us", "usa", "united states", "us48"):
            found = gp.retail_prices(sector, nation=True)
        else:
            found = df[(df["state"].str.lower() == word) | (df["state_name"].str.lower() == word)]
        if found.empty:
            raise BadQuestion(f"Unknown state '{state}'. Write it as 'OH' or 'Ohio'")
        row = found.iloc[0]
        more_than = lambda column: int((df[column] > row[column]).sum())
        result |= {
            "state": row["state_name"],
            "price": {
                "month": row["period"],
                "cents_per_kwh": _round(row["price_cents_kwh"], 2),
                "a_year_before_cents_per_kwh": _round(row["year_before_cents_kwh"], 2),
                "average_of_the_12_months_before_cents_per_kwh": _round(row["avg_12m_cents_kwh"], 2),
                "states_with_a_higher_price": more_than("price_cents_kwh"),
            },
            "average_customer_per_month": {
                "bill_usd": _round(row["bill_usd_month"]),
                "use_kwh": _round(row["use_kwh_month"]),
                "states_with_a_higher_bill": more_than("bill_usd_month"),
                "over": "the newest 12 months",
            },
            "power_plants": _made_in(gp, row["state"]),
            "power_plants_by_year": _by_year(gp, row["state"]),
        }
    else:
        by_bill = df.dropna(subset=["bill_usd_month"]).sort_values("bill_usd_month", ascending=False)
        result["highest_average_bills_usd_per_month"] = bills(by_bill.head(5))
        result["lowest_average_bills_usd_per_month"] = bills(by_bill.tail(5)[::-1])
    return result | {
        "states_counted": len(df),
        "most_expensive_cents_per_kwh": cents(df.head(5)),
        "cheapest_cents_per_kwh": cents(df.tail(5)[::-1]),
        "state_in_the_middle_cents_per_kwh": cents(df.iloc[[len(df) // 2]]),
        "notes": "Source: EIA, monthly, with Washington DC as a state. The price is what utilities took in per kWh "
        "sold, with everything on the bill. It moves slowly and doesn't follow the wholesale price of the day. A low "
        "price doesn't mean a low bill, because people in some states use far more. The plants in a state don't make "
        "exactly the power used there, because states trade. GridPulse doesn't know the rates of a single utility.",
    }


def _made_in(gp: GridPulse, state: str) -> dict | str:
    """What the plants in one state ran on over a year."""
    try:
        rows = gp.state_generation()
        rows = rows[rows["iso"] == state]
        sums = fuels.shares(rows).iloc[0]
    except (RuntimeError, IndexError):
        return "missing right now"
    last = rows["datetime"].iloc[0]
    made = rows[rows["mwh"] > 0].sort_values("mwh", ascending=False)
    return {
        "months": f"{last - pd.DateOffset(months=11):%B %Y} to {last:%B %Y}",
        "twh": _round(sums["total_mwh"] / 1e6, 1),
        "percent_by_fuel": {row.fuel: _round(row.mwh / sums["total_mwh"] * 100, 1) for row in made.itertuples()},
        "renewable_percent": sums["renewable_pct"],
        "carbon_free_percent": sums["carbon_free_pct"],
        "without": "solar panels on roofs",
    }


def _by_year(gp: GridPulse, state: str) -> dict | list | str:
    """The mix every five years and in the last five. "Is it getting greener?" has no answer in a single year."""
    try:
        df = gp.generation_by_year(state)
    except RuntimeError:
        return "missing right now"
    rows = []
    for year, made in df.groupby(df["datetime"].dt.year):
        if year % 5 and year <= df["datetime"].dt.year.max() - 5:
            continue
        sums, by_fuel = fuels.shares(made).iloc[0], made.groupby("fuel")["mwh"].sum()
        share = lambda fuel, sums=sums, by_fuel=by_fuel: _round(by_fuel.get(fuel, 0) / sums["total_mwh"] * 100, 1)
        rows.append(
            {
                "year": int(year),
                "twh": _round(sums["total_mwh"] / 1e6, 1),
                "renewable_percent": sums["renewable_pct"],
                "carbon_free_percent": sums["carbon_free_pct"],
                **{f"{name.lower().replace(' ', '_')}_percent": share(name) for name in MAIN_FUELS},
            }
        )
    return _table(rows)


def _gw(mw: float) -> float:
    """Small totals keep three digits: 45 MW must not read like 0.0 GW."""
    return round(mw / 1000, 1 if mw >= 1000 else 3)


def _month(value) -> str | None:
    """A planned date as 2027-06. Some lists give no day, and years ahead a day would only look exact."""
    return None if pd.isna(value) else f"{value:%Y-%m}"


def _groups(rows: list[dict], name: str, counted: str = "projects", most: int = 10) -> list[dict]:
    """One kind of total from `QueueClient.stats`: the largest groups, and the others in one line."""
    lines = [{name: next(iter(row.values())), counted: row["projects"], "gw": _gw(row["total_mw"])} for row in rows]
    if len(lines) > most:
        others = rows[most:]
        count, mw = (sum(row[key] for row in others) for key in ("projects", "total_mw"))
        lines[most:] = [{name: "all others", counted: count, "gw": _gw(mw)}]
    return lines


def _requests(gp: GridPulse, key: str, status: str | None, asked: dict) -> dict:
    """The projects in the operators' queues."""
    if key != "all" and (reason := no_list(key)):
        return {"problem": reason}
    df, unclear = (gp.queue(iso=key, status=status, **asked, unclear=which) for which in (False, True))
    result = {
        "what_this_is": "Requests to connect. Most are never built: of the capacity that asked from 2000 to 2020, "
        "13% was running by the end of 2025 and 75% was withdrawn, says Berkeley Lab.",
        "projects_found": len(df),
        "total_gw": _gw(df["capacity_mw"].sum()),
    }
    if len(df):
        totals = gp.projects.stats(df)
        regions = [{**row, "iso": REGIONS[row["iso"]].label} for row in totals["by_iso"]]
        result |= {
            "by_status": _groups(totals["by_status"], "status"),
            "by_technology": _groups(totals["by_technology"], "technology"),
            "by_planned_year": _groups(totals["by_year"], "year", most=20),
            **({"by_region": _groups(regions, "region")} if len(regions) > 1 else {}),
            **({"by_state": _groups(totals["by_state"], "state")} if len(totals["by_state"]) > 1 else {}),
            "largest": _table(
                [
                    {
                        "project": row["project"],
                        **({"region": REGIONS[row["iso"]].label} if key == "all" else {}),
                        "technology": row["technology"],
                        "capacity_mw": _round(row["capacity_mw"], 1),
                        "state": row["state"] or None,
                        "status": row["status"],
                        "operators_own_word": row["operator_status"] or None,
                        "planned_online": _month(row["online_date"]),
                    }
                    for row in df.head(20).to_dict("records")
                ]
            ),
        }
    if len(unclear):
        result["cannot_tell"] = {
            "projects": len(unclear),
            "gw": _gw(unclear["capacity_mw"].sum()),
            "regions": [REGIONS[region].label for region in unclear["iso"].unique()],
            "why": "Their list leaves out the state, technology or status, so they may belong here too.",
        }
    result["lists_searched"] = [
        {"region": REGIONS[c["iso"]].label, **{k: c.get(k) for k in ("projects", "as_of", "problem") if c.get(k)}}
        for c in gp.projects.coverage()
        if key in ("all", c["iso"])
    ]
    result["notes"] = " ".join(_queue_notes(gp, key, {*df["iso"], *unclear["iso"]}, asked, result))
    return result


def _queue_notes(gp: GridPulse, key: str, regions: set[str], asked: dict, result: dict) -> list[str]:
    """What the lists behind an answer can't show. Without it, a gap would read like "none"."""
    notes = []
    if key == "all":
        notes.append("Regions that are not in lists_searched were not searched.")
    if asked["state"]:
        code = state_code(asked["state"])
        home = STATE_REGION.get(code)
        without = [r.name for r in REGIONS.values() if r.key not in URLS and (r.key == home or code in r.states)]
        if without or not home:
            notes.append(
                f"A large part of {STATE_NAMES[code]} is served by {' and '.join(without) or 'utilities'}, whose "
                "requests are in none of these lists."
            )
    if key not in ("miso", "nyiso"):
        notes.append("Only MISO and NYISO say what is under construction. For the others see planned_or_being_built.")
    if any(row["year"] == "already past" for row in result.get("by_planned_year", [])):
        notes.append("'already past': the planned date is over, but the project still waits.")
    if any(" + " in row["technology"] for row in result.get("by_technology", [])):
        notes.append("The size of a project with two technologies is that of the whole project.")
    for region in sorted(regions):
        if not gp.queue(iso=region)["technology"].str.contains(r" \+ |Hybrid").any():
            notes.append(
                f"{REGIONS[region].label} lists every project with one technology, so none shows up as hybrid."
            )
    if "wind" in (asked["tech"] or "").lower():
        notes.append("Only NYISO marks offshore wind. In ISO-NE and CAISO it is under Wind.")
    if "miso" in regions:
        notes.append(
            "MISO leaves out most states. Where the line owner and the county tell the state it is filled in, which is "
            "right for 99 of 100 projects."
        )
    return notes


def _plants(gp: GridPulse, key: str, asked: dict) -> dict:
    """The plants that are planned or being built, from EIA's monthly list."""
    df, source = gp.projects.planned(iso=key, **asked), gp.projects.planned()["source"].iloc[0]
    result = {
        "what_this_is": f"Plants of 1 MW and more that companies have reported to EIA as planned. {source}.",
        "plants_found": len(df),
        "total_gw": _gw(df["capacity_mw"].sum()),
        "careful": "Companies report the stage themselves, and it can lag by many months. A plant that is listed as "
        "not begun may be under construction by now, so this list can't show that something is not being built.",
    }
    if df.empty:
        return result
    df["status"] = df["status"].str.replace(r"^(Under construction), .*", r"\1", regex=True)
    totals, is_begun = gp.projects.stats(df), df["status"].isin(["Under construction", "Built, not running yet"])
    begun = df[is_begun].head(25)
    others = df[~is_begun].head(35 - len(begun))

    def listed(rows: pd.DataFrame) -> dict | list:
        return _table(
            [
                {
                    "plant": row.project,
                    "company": row.company or None,
                    "technology": row.technology,
                    "capacity_mw": _round(row.capacity_mw, 1),
                    "county": row.county or None,
                    "state": row.state,
                    "stage": row.status,
                    "planned_start": _month(row.online_date),
                }
                for row in rows.itertuples()
            ]
        )

    return {
        **result,
        "by_stage": _groups(totals["by_status"], "stage", "plants"),
        "by_technology": _groups(totals["by_technology"], "technology", "plants"),
        "by_planned_year": _groups(totals["by_year"], "year", "plants", most=20),
        "largest_being_built": listed(begun),
        "largest_not_begun": listed(others),
        "smaller_ones_not_listed": len(df) - len(begun) - len(others),
    }


def _queue(gp: GridPulse, tech=None, iso=None, min_mw=0, state=None, status=None) -> dict:
    key = region_key(iso)
    key = "all" if key == "us48" else key
    asked = {"tech": tech, "min_mw": float(min_mw or 0), "state": state}
    parts = {}
    for name, part in (
        ("asked_to_connect", lambda: _requests(gp, key, status, asked)),
        ("planned_or_being_built", lambda: _plants(gp, key, asked)),
    ):
        try:
            parts[name] = part()
        except RuntimeError as error:  # one source fails, and the other still has its answer
            parts[name] = {"problem": str(error)}
    if all("problem" in part for part in parts.values()):
        return {"error": ". ".join(part["problem"] for part in parts.values())}
    question = {"iso": key, "status": status, **asked}
    searched = {name: value for name, value in question.items() if value}
    if key in _COVERS and not state:
        searched["covers"] = f"{_COVERS[key]}. For everything in a state, search by state instead"
    return {"searched_for": searched, **parts}


_HANDLERS = {
    "get_demand": _demand,
    "get_ai_forecast": _forecast,
    "get_lmp": _prices,
    "get_day_ahead_prices": _ahead,
    "get_fuel_mix": _generation,
    "get_weather": _weather,
    "get_renewable_summary": _renewables,
    "get_interconnection_queue": _queue,
    "get_state_profile": _state,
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
