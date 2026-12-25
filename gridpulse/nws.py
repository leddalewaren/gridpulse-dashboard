"""Weather warnings that matter to power grids, from the U.S. National Weather Service. Free, no key."""

from __future__ import annotations

from collections.abc import Iterator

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
OVER = {"CAN", "EXP", "UPG"}  # called off, run out, or replaced by a graver one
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

_state_cache = Cache(ttl=300, keep=3600)
_cache = Cache(ttl=300, keep=3600)  # an older list would miss the newest storms, and "none" would be a guess


def _tz(state: str) -> str:
    return _TZ.get(state, "America/New_York")


def _gravity(event: str) -> tuple[int, str]:
    """Warnings before watches, then advisories and statements."""
    return next((n for n, word in enumerate(("Warning", "Watch", "Advisory")) if event.endswith(word)), 3), event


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
        rows = [row for row in rows if not row["until"] <= utc_now()]  # an old copy can hold some that have ended
        return pd.DataFrame(rows, columns=["state", "tz", "event", "why", "areas", "names", "begins", "until"])

    def in_state(self, state: str) -> pd.DataFrame:
        """
        All that is in force or coming in one state, floods, coasts and advisories included, the gravest kinds first.
        For someone who names a place, because every line has its own areas and times.

        Columns: event, areas (the names of counties or forecast zones), tz, begins, until (UTC, and missing if it is
        until further notice)
        """
        rows = _state_cache.get(state, readable(self.name, lambda: [self._in_state(state)]))[0]
        rows = [row for row in rows if not row["until"] <= utc_now()]
        return pd.DataFrame(rows, columns=["event", "areas", "tz", "begins", "until"])

    def _in_state(self, state: str) -> list[dict]:
        found: dict[tuple, set[str]] = {}
        for event, begins, until, areas in self._messages(area=state):
            names = {(name or code).removesuffix(f", {state}") for code, name in areas.items() if code[:2] == state}
            found.setdefault((event, begins, until), set()).update(names)
        kinds = [*EVENTS, *sorted({event for event, _, _ in found} - set(EVENTS), key=_gravity)]
        rows = [
            {"event": event, "areas": sorted(names), "tz": _tz(state), "begins": begins, "until": until}
            for (event, begins, until), names in found.items()
            if names
        ]
        end = lambda row: pd.Timestamp.max if pd.isna(row["until"]) else row["until"]
        return sorted(rows, key=lambda row: (kinds.index(row["event"]), end(row), row["areas"]))

    def _active(self) -> list[dict]:
        found: dict[tuple[str, str], tuple[dict, list, list]] = {}  # (event, state) -> areas, beginnings and ends
        for event, begins, until, codes in self._messages(event=",".join(EVENTS)):
            for area, name in codes.items():
                if event in EVENTS and area[:2] in STATE_NAMES:  # "GMZ033" is the sea off Florida
                    areas, beginnings, endings = found.setdefault((event, area[:2]), ({}, [], []))
                    areas[area] = name
                    beginnings.append(begins)
                    endings.append(until)
        rows = [
            {
                "state": state,
                "tz": _tz(state),
                "event": event,
                "why": EVENTS[event],
                "areas": len(areas),
                "names": sorted({name for name in areas.values() if name}),
                "begins": min(beginnings),
                "until": pd.NaT if any(map(pd.isna, endings)) else max(endings),
            }
            for (event, state), (areas, beginnings, endings) in found.items()
        ]
        return sorted(rows, key=lambda row: (list(EVENTS).index(row["event"]), -row["areas"]))

    def _messages(self, **asked) -> Iterator[tuple[str, pd.Timestamp, pd.Timestamp, dict[str, str | None]]]:
        """
        Kind, beginning, end and areas, as code and name, of every warning that is in force or coming. The end is
        missing for one that lasts until further notice, such as a flood on a large river.
        """
        answer = self._http.get(URL, params={"status": "actual", **asked})
        now = pd.Timestamp(utc_now())
        for feature in answer.json()["features"]:
            alert = feature.get("properties") or {}
            ends, expires = (_utc(alert[name]) if alert.get(name) else pd.NaT for name in ("ends", "expires"))
            # The code says what a message does: "/O.UPG.KHGX.FZ.A.0003..." ends a watch, because a warning replaced
            # it. Such a watch stays on the service's list until the end it once had. That a message has expired says
            # nothing, because the next one often comes late. On December 25, 2026, that hid 96 warnings in force
            does = {code.split(".")[1] for code in (alert.get("parameters") or {}).get("VTEC") or [] if "." in code}
            if does:
                over = does <= OVER or ends <= now
            else:  # a statement without a code is over when its message is
                over = min((time for time in (ends, expires) if not pd.isna(time)), default=now) <= now
                ends = expires if pd.isna(ends) else ends
            if alert.get("messageType") == "Cancel" or over or not alert.get("event"):
                continue
            codes = (alert.get("geocode") or {}).get("UGC") or []  # "OHC049": state, kind, number
            names = (alert.get("areaDesc") or "").split("; ")  # in the same order, when there are as many
            if len(names) != len(codes):
                names = [None] * len(codes)
            begins = _utc(alert["onset"]) if alert.get("onset") else now
            yield alert["event"], begins, ends, dict(zip(codes, names, strict=True))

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
