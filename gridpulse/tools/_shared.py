"""What several look-ups need: times, rounding, compact tables and what each region covers."""

from __future__ import annotations

import pandas as pd

from .._time import age_text, clock, iso_z
from ..regions import CITIES, EVERYWHERE, LOWER_48, MAIN, MARKETS, REGIONS

HOUR = pd.Timedelta(hours=1)
AREAS = (
    "caiso (California), ercot (Texas), miso (Midwest), pjm (Mid-Atlantic to Chicago), nyiso (New York), isone (New "
    "England), spp (Great Plains) or bpa (Bonneville, federal power in the Northwest, without Seattle and Portland)"
)
UTILITIES = "; ".join(f"{key} ({REGIONS[key].name})" for key in REGIONS if key not in MAIN)
LABEL = {key: REGIONS[key].label if key in REGIONS else key.title() for key in CITIES}  # also "Southeast"
# What each main region is, for readers who don't know its name, and which places people wrongly look for in it
# California's share and the Northwest's come from a year of EIA's demand by grid operator, and Texas's from ERCOT
COVERS = {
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


def when_read(moment, iso: str) -> dict:
    there = EVERYWHERE.get(iso, LOWER_48).tz
    return {"time": clock(moment, there), "time_utc": iso_z(moment), "age": age_text(moment)}


def hours_asked(value, default: int, most: int) -> int:
    try:
        return max(0, min(int(float(value)), most))
    except (TypeError, ValueError):
        return default


def rounded(value, digits: int = 0):
    """A plain number, or None if the reading is missing."""
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits) if digits else round(float(value))


def as_table(rows: list[dict]) -> dict | list:
    """A long list with its titles only once, which takes half the room."""
    return rows and {"columns": list(rows[0]), "rows": [list(row.values()) for row in rows]}


def kind_of(key: str) -> str:
    """What a region is, so that nobody calls a utility or a federal agency an ISO."""
    return "ISO market" if key in MARKETS else f"{'federal agency' if key == 'bpa' else 'utility'} outside the markets"
