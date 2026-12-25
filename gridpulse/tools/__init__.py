"""The agent's nine look-up tools.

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

from .._json import clean
from ..regions import BadQuestion
from . import demand, generation, prices, projects, states, weather

if TYPE_CHECKING:
    from ..client import GridPulse

log = logging.getLogger("gridpulse.tools")

DEFINITIONS = [
    tool for subject in (demand, prices, states, generation, weather, projects) for tool in subject.DEFINITIONS
]
HANDLERS = {
    "get_demand": demand.demand,
    "get_ai_forecast": demand.forecast,
    "get_lmp": prices.newest_prices,
    "get_day_ahead_prices": prices.day_ahead_prices,
    "get_state_profile": states.state_profile,
    "get_fuel_mix": generation.fuel_mix,
    "get_renewable_summary": generation.renewable_summary,
    "get_weather": weather.weather,
    "get_interconnection_queue": projects.projects,
}


def run(name: str, inputs: dict, gp: GridPulse) -> str:
    """Run one tool. Returns JSON text. Trouble comes back as {"error": ...}, in words that are safe to show."""
    handler = HANDLERS.get(name)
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
