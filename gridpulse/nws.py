"""Weather warnings that matter to power grids, from the U.S. National Weather Service. Free, no key."""

from __future__ import annotations

import pandas as pd

from ._cache import Cache
from ._http import Source, readable
from ._time import utc_now
from .regions import REGIONS
from .states import STATE_NAMES

URL = "https://api.weather.gov/alerts/active"

# The warnings that can strain a grid, and how, the gravest first. The names are the service's own
# (api.weather.gov/alerts/types). In 2024 and 2025 it renamed several: "Wind Chill Warning" is now "Extreme Cold
# Warning", for example. Floods, advisories and warnings at sea are left out. There are hundreds on most days, and
# they would bury the rest.
_WIND, _ICE = "wind can bring down power lines", "snow and ice can bring down power lines"
_HEAT, _COLD = "air conditioning pushes demand up", "heating pushes demand up, and gas supply can freeze"
_FREEZE = "a freeze pushes demand up where homes heat with electricity"
_TORNADO, _STORM = "a tornado can tear down power lines and towers", "gusts and lightning can cut power lines"
_FIRE = "fire weather, so utilities may switch off lines"
EVENTS = {
    "Hurricane Warning": _WIND,
    "Extreme Wind Warning": _WIND,
    "Ice Storm Warning": _ICE,
    "Tornado Warning": _TORNADO,
    "Tropical Storm Warning": _WIND,
    "Blizzard Warning": _ICE,
    "Extreme Cold Warning": _COLD,
    "Extreme Heat Warning": _HEAT,
    "High Wind Warning": _WIND,
    "Winter Storm Warning": _ICE,
    "Severe Thunderstorm Warning": _STORM,
    "Freeze Warning": _FREEZE,
    "Red Flag Warning": _FIRE,
    "Lake Effect Snow Warning": _ICE,
    "Hurricane Watch": _WIND,
    "Tornado Watch": _TORNADO,
    "Tropical Storm Watch": _WIND,
    "Extreme Cold Watch": _COLD,
    "Extreme Heat Watch": _HEAT,
    "High Wind Watch": _WIND,
    "Winter Storm Watch": _ICE,
    "Severe Thunderstorm Watch": _STORM,
    "Freeze Watch": _FREEZE,
    "Fire Weather Watch": _FIRE,
}
OFF_THE_MAINLAND = ("AK", "HI")  # the map shows their warnings too, but none of GridPulse's regions is there

# The clock most people in a state live by. The states that aren't here use Eastern time
_CLOCKS = {
    "America/Chicago": "AL AR IA IL KS LA MN MO MS ND NE OK SD TN TX WI",
    "America/Denver": "CO ID MT NM UT WY",
    "America/Phoenix": "AZ",
    "America/Los_Angeles": "CA NV OR WA",
    "America/Anchorage": "AK",
    "Pacific/Honolulu": "HI",
}
_TZ = {state: tz for tz, states in _CLOCKS.items() for state in states.split()}

_cache = Cache(ttl=300, keep=3600)  # an older list would miss the newest storms, and "none" would be a guess


def _utc(text: str) -> pd.Timestamp:
    """A time like "2026-12-25T07:00:00-05:00" as UTC."""
    return pd.to_datetime(text, utc=True).tz_localize(None)


class NWSClient(Source):
    name = "The National Weather Service"

    def by_state(self) -> pd.DataFrame:
        """
        Active warnings and watches by state, the gravest kind first, and the widest of a kind first. A watch means
        "possible", a warning "expected or happening".

        Columns: state, tz (the clock of most people there), event, why, areas (number of counties or forecast zones),
        names (of these areas, as far as they are known), begins (UTC, in the first of them), until (UTC, in the last
        of them). No rows means no warnings.
        """
        # A quiet day is a real answer, but the cache takes an empty table for a failure. So it stores a list.
        rows = _cache.get("active", readable(self.name, lambda: [self._active()]))[0]
        rows = [row for row in rows if row["until"] > utc_now()]  # an old copy can hold some that have ended
        return pd.DataFrame(rows, columns=["state", "tz", "event", "why", "areas", "names", "begins", "until"])

    def _active(self) -> list[dict]:
        answer = self._http.get(URL, params={"status": "actual", "event": ",".join(EVENTS)})
        now = pd.Timestamp(utc_now())
        found: dict[tuple[str, str], tuple[dict, list, list]] = {}  # (event, state) -> areas, beginnings and ends
        for feature in answer.json()["features"]:
            alert = feature.get("properties") or {}
            ends = [_utc(alert[name]) for name in ("ends", "expires") if alert.get(name)]
            # A watch that was replaced by a warning or called off stays on the service's list until the end it once
            # had. What gives it away is that its message has expired
            over = min(ends, default=now) <= now
            if alert.get("event") not in EVENTS or alert.get("messageType") == "Cancel" or over:
                continue
            begins = _utc(alert["onset"]) if alert.get("onset") else now
            codes = (alert.get("geocode") or {}).get("UGC") or []  # "OHC049": state, kind, number
            names = (alert.get("areaDesc") or "").split("; ")  # in the same order, when there are as many
            if len(names) != len(codes):
                names = [None] * len(codes)
            for area, name in zip(codes, names, strict=True):
                if area[:2] in STATE_NAMES:  # "GMZ033" is the sea off Florida
                    areas, beginnings, endings = found.setdefault((alert["event"], area[:2]), ({}, [], []))
                    areas[area] = name
                    beginnings.append(begins)
                    endings.append(ends[0])
        rows = [
            {
                "state": state,
                "tz": _TZ.get(state, "America/New_York"),
                "event": event,
                "why": EVENTS[event],
                "areas": len(areas),
                "names": sorted({name for name in areas.values() if name}),
                "begins": min(beginnings),
                "until": max(endings),
            }
            for (event, state), (areas, beginnings, endings) in found.items()
        ]
        return sorted(rows, key=lambda row: (list(EVENTS).index(row["event"]), -row["areas"]))

    def alerts(self) -> pd.DataFrame:
        """
        The same by grid region, for the states each main region serves, the gravest kind first. For the cards of the
        page: a state outside these regions, such as Florida, is only in `by_state`.

        Columns: iso, event, states ("OH, PA"). A warning in a state that belongs to two regions shows up for both.
        """
        states = self.by_state()
        rows = [
            {"iso": key, "event": event, "states": ", ".join(sorted(group["state"]))}
            for key, region in REGIONS.items()
            for event, group in states[states["state"].isin(region.states)].groupby("event", sort=False)
        ]
        return pd.DataFrame(rows, columns=["iso", "event", "states"])
