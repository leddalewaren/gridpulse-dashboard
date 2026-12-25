"""The weather in 42 cities, and the warnings that matter to a grid."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from .._time import age_text, clock, iso_z, utc_now
from .._together import together
from ..nws import EVENTS, OFF_THE_MAINLAND
from ..queue import state_code
from ..regions import CITIES, City
from ..states import STATE_NAMES
from ._shared import LABEL, rounded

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


def weather(gp: GridPulse, state=None) -> dict:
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
