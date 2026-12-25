"""Every region GridPulse knows, in one place: names, clock, weather cities and record demand.

Record demand is the highest hourly demand the U.S. Energy Information Administration (EIA) has on file
for that region from July 2015 to December 2026. Impossible readings are left out: PJM once reads
2,147,480,000 MW. `scripts/record_demand.py` finds the records again and says how it tells them apart.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class City:
    name: str
    lat: float
    lon: float
    tz: str = ""  # only where the clock differs from the region's


@dataclass(frozen=True)
class Region:
    key: str
    eia: str  # EIA's code for the balancing authority
    label: str  # short name for cards and charts
    name: str
    tz: str  # the clock people there use
    record_mw: float  # highest hourly demand on file
    record_day: str  # local date of that hour
    # For the eight main regions only:
    place: str = ""  # where it is, for people who don't know the grid's abbreviations
    cities: tuple[City, ...] = ()  # where the weather is read. The first one is on the region's card
    states: tuple[str, ...] = ()  # states it serves a large part of

    @property
    def city(self) -> str | None:
        return self.cities[0].name if self.cities else None


_EAST, _CENTRAL, _MOUNTAIN, _PACIFIC = ("America/New_York", "America/Chicago", "America/Denver", "America/Los_Angeles")

# fmt: off
REGIONS: dict[str, Region] = {r.key: r for r in (
    # The seven grid markets and the Bonneville Power Administration
    Region("caiso", "CISO", "CAISO", "California ISO", _PACIFIC, 51_097, "2022-09-06"),
    Region("ercot", "ERCO", "ERCOT", "ERCOT (Texas)", _CENTRAL, 91_075, "2026-07-22"),
    Region("miso", "MISO", "MISO", "MISO (Midwest, South)", _CENTRAL, 121_560, "2024-08-26"),
    Region("pjm", "PJM", "PJM", "PJM (Mid-Atlantic)", _EAST, 162_648, "2026-07-02"),
    Region("nyiso", "NYIS", "NYISO", "New York ISO", _EAST, 31_857, "2025-06-24"),
    Region("isone", "ISNE", "ISO-NE", "ISO New England", _EAST, 25_898, "2025-06-24"),
    Region("spp", "SWPP", "SPP", "Southwest Power Pool", _CENTRAL, 57_964, "2026-07-27"),
    Region("bpa", "BPAT", "BPA", "Bonneville Power (Northwest)", _PACIFIC, 11_537, "2025-02-12"),
    # Utilities outside the markets. EIA has their demand and generation, and they have no market price.
    Region("soco", "SOCO", "Southern", "Southern Company (AL, GA, MS)", _CENTRAL, 48_073, "2022-06-15"),
    Region("tva", "TVA", "TVA", "Tennessee Valley Authority", _CENTRAL, 35_086, "2025-01-22"),
    Region("duk", "DUK", "Duke", "Duke Energy Carolinas", _EAST, 22_348, "2026-08-17"),
    Region("fpl", "FPL", "FPL", "Florida Power & Light", _EAST, 29_959, "2026-08-17"),
    Region("fpc", "FPC", "Duke FL", "Duke Energy Florida", _EAST, 13_012, "2026-02-01"),
    Region("azps", "AZPS", "APS", "Arizona Public Service", "America/Phoenix", 8_982, "2026-08-02"),
    Region("nevp", "NEVP", "NV Energy", "NV Energy (Nevada)", _PACIFIC, 9_806, "2026-08-08"),
    Region("pace", "PACE", "PacifiCorp", "PacifiCorp East (UT, WY, ID)", _MOUNTAIN, 10_173, "2026-07-20"),
    Region("psco", "PSCO", "Xcel CO", "Xcel Energy Colorado", _MOUNTAIN, 10_201, "2026-07-21"),
    Region("nwmt", "NWMT", "NorthWestern", "NorthWestern Energy (Montana)", _MOUNTAIN, 2_106, "2026-07-24"),
)}
# fmt: on

# States where a main region serves a large part, for weather warnings. Small corners are left out, such as
# PJM's piece of Michigan. Some states belong to two regions.
_STATES = {
    "caiso": "CA",
    "ercot": "TX",
    "miso": "AR IA IL IN LA MI MN MO MS ND WI",
    "pjm": "DC DE IL IN KY MD NJ OH PA VA WV",
    "nyiso": "NY",
    "isone": "CT MA ME NH RI VT",
    "spp": "KS ND NE OK SD",
    "bpa": "ID OR WA",
}

_PLACES = {
    "caiso": "California",
    "ercot": "Texas",
    "miso": "the Midwest",
    "pjm": "the Mid-Atlantic",
    "nyiso": "New York",
    "isone": "New England",
    "spp": "the Great Plains",
    "bpa": "the Pacific Northwest",
}

# Large cities spread over each main region. The demand forecast uses their average, which made its error 15%
# smaller than with one city per region. Chicago lies in the Midwest, but its grid belongs to PJM. The last two groups
# are outside the main regions and only for the total of the Lower 48. Many homes there heat with electricity, and
# leaving them out made the error of the total a sixth larger.
# fmt: off
_CITIES = {
    "caiso": (("Los Angeles", 34.05, -118.24), ("Riverside", 33.95, -117.40), ("San Diego", 32.72, -117.16),
              ("San Jose", 37.34, -121.89), ("Fresno", 36.74, -119.79)),
    "ercot": (("Dallas", 32.78, -96.80), ("Houston", 29.76, -95.37), ("San Antonio", 29.42, -98.49),
              ("Austin", 30.27, -97.74), ("Midland", 32.00, -102.08)),
    "miso": (("St. Louis", 38.63, -90.20), ("Minneapolis", 44.98, -93.27), ("Detroit", 42.33, -83.05, _EAST),
             ("Indianapolis", 39.77, -86.16, _EAST), ("New Orleans", 29.95, -90.07)),
    "pjm": (("Philadelphia", 39.95, -75.17), ("Chicago", 41.88, -87.63, _CENTRAL), ("Washington", 38.91, -77.04),
            ("Columbus", 39.96, -83.00), ("Richmond", 37.54, -77.44)),
    "nyiso": (("New York City", 40.71, -74.01), ("Albany", 42.65, -73.76), ("Buffalo", 42.89, -78.88)),
    "isone": (("Boston", 42.36, -71.06), ("Hartford", 41.77, -72.67)),
    "spp": (("Kansas City", 39.10, -94.58), ("Oklahoma City", 35.47, -97.52), ("Omaha", 41.26, -95.93),
            ("Wichita", 37.69, -97.34)),
    "bpa": (("Portland", 45.52, -122.68), ("Seattle", 47.61, -122.33), ("Spokane", 47.66, -117.43)),
    "southeast": (("Atlanta", 33.75, -84.39), ("Birmingham", 33.52, -86.80, _CENTRAL),
                  ("Nashville", 36.16, -86.78, _CENTRAL), ("Charlotte", 35.23, -80.84),
                  ("Memphis", 35.15, -90.05, _CENTRAL), ("Raleigh", 35.78, -78.64)),
    "florida": (("Miami", 25.76, -80.19), ("Orlando", 28.54, -81.38), ("Tampa", 27.95, -82.46),
                ("Jacksonville", 30.33, -81.66)),
}
# fmt: on
CITIES: dict[str, tuple[City, ...]] = {key: tuple(City(*city) for city in cities) for key, cities in _CITIES.items()}
for _key, _states in _STATES.items():
    REGIONS[_key] = replace(REGIONS[_key], place=_PLACES[_key], cities=CITIES[_key], states=tuple(_states.split()))

# EIA's own total for the whole mainland. The 18 regions above add up to about 88% of it.
LOWER_48 = Region("us48", "US48", "Lower 48", "the Lower 48 states", _EAST, 758_573, "2025-07-29")
EVERYWHERE: dict[str, Region] = {**REGIONS, LOWER_48.key: LOWER_48}

MAIN = tuple(k for k, r in REGIONS.items() if r.cities)  # the eight on the page's cards
MARKETS = tuple(k for k in MAIN if k != "bpa")  # the seven with market prices

# What people call the regions. The names the tools and the page show, and EIA's codes, come from the table above
_ALIASES = {
    **{name.lower(): key for key, r in EVERYWHERE.items() for name in (r.label, r.eia, r.name, r.name.split(" (")[0])},
    "iso ne": "isone",
    "neiso": "isone",
    "new england": "isone",
    "california": "caiso",
    "texas": "ercot",
    "new york": "nyiso",
    "bonneville": "bpa",
    "us": "us48",
    "u.s.": "us48",
    "usa": "us48",
    "total": "us48",
    "national": "us48",
}


class BadQuestion(ValueError):
    """Someone asked for something that doesn't exist. The text says what does, and is safe to show."""


def region_key(text: str | None, default: str = "all") -> str:
    """Turn what a person or the agent wrote ("PJM", "Duke FL", "ERCO", None) into a region key or "all"."""
    word = (text or default).strip().lower()
    word = _ALIASES.get(word, word)
    if word in ("all", "") or word in EVERYWHERE:
        return word or "all"
    raise BadQuestion(f"Unknown region '{text}'. Choose one of: all, {', '.join(REGIONS)}")


def demand_level(percent_of_record: float) -> str:
    """The one scale the whole page uses for demand as a share of the record.

    The share is rounded first, so that two regions that both show "50%" get the same word.
    """
    percent_of_record = round(percent_of_record)
    if percent_of_record >= 85:
        return "critical"
    if percent_of_record >= 70:
        return "high"
    if percent_of_record >= 50:
        return "moderate"
    return "normal"
