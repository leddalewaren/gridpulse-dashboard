"""The weather in 46 cities, and the warnings that matter to a grid."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from .._time import age_text, clock, iso_z, utc_now
from .._together import together
from ..nws import EVENTS, OFF_THE_MAINLAND
from ..queue import state_code
from ..regions import CITIES, City
from ..states import STATE_NAMES
from ._shared import LABEL, as_table, rounded

if TYPE_CHECKING:
    from ..client import GridPulse

_CITIES = "; ".join(f"{city.name}, {city.state}" for cities in CITIES.values() for city in cities)
DEFINITIONS = [
    {
        "name": "get_weather",
        "description": (
            f"Weather in {sum(map(len, CITIES.values()))} large cities ({_CITIES}): temperature, feels-like, wind, sky "
            "and sunlight in W/m² now, and the lowest and highest temperature and strongest gust of today, tonight and "
            "tomorrow. Also the National Weather Service's warnings for each state of the Lower 48: storms, tornadoes, "
            "hurricanes, wind, snow, ice, cold, freezes, heat and fire weather. With 'state', only that state, but "
            "every alert there with its places and times, also floods and advisories. Use it when someone names a town."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "state": {"type": "string", "description": "One state, such as Maine, or leave out for all"}
            },
            "required": [],
        },
    },
]


def _city_weather(key: str, city: City, now: dict | None, ahead: dict) -> dict:
    """One city. A city whose utility runs a grid area of its own must not pass for a part of the region's demand."""
    reading = now and {
        "time": clock(now["datetime"], city.tz),
        "temperature_f": rounded(now["temp_f"], 1),
        "feels_like_f": rounded(now["feels_like_f"], 1),
        "wind_mph": rounded(now["wind_mph"], 1),
        "sky": now["sky"],
        "sunlight_w_m2": rounded(now["sunlight_w_m2"]),
    }
    region = f"{LABEL[key]} area, but not in its demand" if city.apart else LABEL[key]
    return {"city": f"{city.name}, {city.state}", "region": region, **(reading or {}), **ahead}


def _end(row) -> str:
    return "further notice" if pd.isna(row.until) else clock(row.until, row.tz)


def _alerts_in(table: pd.DataFrame, state: str) -> dict:
    """Everything for one state. Each line has its own places and times, because a town is only in some of them."""
    lines = [
        {
            "alert": row.event,
            "in": ", ".join(row.areas),
            "from": clock(row.begins, row.tz) if row.begins > utc_now() else "now",
            "until": _end(row),
        }
        for row in table.itertuples()
    ]
    return {
        "weather_warnings": as_table(lines) or f"None in {STATE_NAMES[state]} right now",
        "warnings_cover": f"Everything the National Weather Service has in force or coming for {STATE_NAMES[state]}, "
        "also floods, coasts and advisories. A warning means expected or happening, a watch possible. Places are "
        "counties or forecast zones.",
    }


def _warnings(table: pd.DataFrame) -> dict:
    """The warnings by kind, each state with its own times. What is covered is said, or "none" would mean too much."""
    table = table[~table["state"].isin(OFF_THE_MAINLAND)]

    def in_force(row) -> str:  # "2 areas (Knox, Waldo), from 9:00 PM EST on Dec 25 until 7:00 AM EST on Dec 26"
        names = f" ({', '.join(row.names)})" if row.names and row.areas <= 3 else ""
        begins = f", from {clock(row.begins, row.tz)}" if row.begins > utc_now() else ""
        return f"{row.areas} area{'s' if row.areas > 1 else ''}{names}{begins} until {_end(row)}"

    kinds = ", ".join(dict.fromkeys(event.rsplit(" ", 1)[0].lower() for event in EVENTS))
    return {
        # In the name, because an answer once said "none in the Carolinas" while twelve flood warnings were in force
        "weather_warnings_without_floods_and_advisories": [
            {
                "warning": event,
                "why_it_matters": rows["why"].iloc[0],
                "only_in": {STATE_NAMES[row.state]: in_force(row) for row in rows.itertuples()},
            }
            for event, rows in table.groupby("event", sort=False)
        ],
        "warnings_cover": f"The Lower 48 states and these kinds: {kinds}. A state that isn't listed has none of them. "
        "A warning means expected or happening, a watch possible. An area is a county or a forecast zone, and the "
        "times are those of the first and the last one. Floods, advisories, Alaska and Hawaii are not in here. Ask "
        "with a state for all of its alerts, place by place.",
    }


def weather(gp: GridPulse, state=None) -> dict:
    state = state_code(state) if state else None
    jobs = {
        "now": lambda: gp.market.weather(every_city=True),
        "ahead": gp.market.weather_forecast,
        "warnings": (lambda: gp.alerts_in(state)) if state else gp.alerts_by_state,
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
    warnings = known and (_alerts_in(found["warnings"], state) if state else _warnings(found["warnings"]))
    return {
        **result,
        "cities": cities,
        **(warnings if known else {"weather_warnings": f"Unknown: {why['warnings']}"}),
        "notes": "Sunlight is 0 at night. A city that isn't in its region's demand has a utility with a grid area of "
        "its own. Sources: Open-Meteo, which has the forecast from the Weather Service's blend of models, and the "
        "National Weather Service for the warnings. The forecast of a local office can differ by a few degrees.",
    }
