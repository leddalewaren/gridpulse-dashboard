"""Weather warnings that matter to power grids, from the U.S. National Weather Service. Free, no key."""

from __future__ import annotations

import pandas as pd

from ._cache import Cache
from ._http import Source, readable
from ._time import utc_now
from .regions import REGIONS
from .states import STATE_NAMES

URL = "https://api.weather.gov/alerts/active"

# The warnings that can strain a grid, and how. The names are the service's own (api.weather.gov/alerts/types).
# In 2024 and 2025 it renamed several: "Wind Chill Warning" is now "Extreme Cold Warning", for example.
_HEAT, _COLD = "air conditioning pushes demand up", "heating pushes demand up, and gas supply can freeze"
_ICE, _WIND = "snow and ice can bring down power lines", "wind can bring down power lines"
EVENTS = {
    "Extreme Heat Warning": _HEAT,
    "Extreme Heat Watch": _HEAT,
    "Extreme Cold Warning": _COLD,
    "Extreme Cold Watch": _COLD,
    "Ice Storm Warning": _ICE,
    "Blizzard Warning": _ICE,
    "Winter Storm Warning": _ICE,
    "Winter Storm Watch": _ICE,
    "High Wind Warning": _WIND,
    "High Wind Watch": _WIND,
    "Hurricane Warning": _WIND,
    "Hurricane Watch": _WIND,
    "Tropical Storm Warning": _WIND,
    "Red Flag Warning": "fire weather, so utilities may switch off lines",
}

_cache = Cache(ttl=300)


class NWSClient(Source):
    name = "The National Weather Service"

    def by_state(self) -> pd.DataFrame:
        """
        Active warnings and watches by state. A watch means "possible", a warning "expected or happening".

        Columns: state, event, why, areas (number of counties or forecast zones), until (UTC). No rows means
        no warnings.
        """
        # A quiet day is a real answer, but the cache takes an empty table for a failure. So it stores a list.
        rows = _cache.get("active", readable(self.name, lambda: [self._active()]))[0]
        rows = [row for row in rows if row["until"] > utc_now()]  # an old copy can hold some that have ended
        return pd.DataFrame(rows, columns=["state", "event", "why", "areas", "until"])

    def _active(self) -> list[dict]:
        answer = self._http.get(URL, params={"status": "actual", "event": ",".join(EVENTS)})
        found: dict[tuple[str, str], dict[str, pd.Timestamp]] = {}  # (state, event) -> {area: until}
        for feature in answer.json()["features"]:
            alert = feature.get("properties") or {}
            until = alert.get("ends") or alert.get("expires")
            if alert.get("event") not in EVENTS or alert.get("messageType") == "Cancel" or not until:
                continue
            end = pd.to_datetime(until, utc=True).tz_localize(None)
            for area in (alert.get("geocode") or {}).get("UGC") or []:  # "OHC049": state, kind, number
                if area[:2] not in STATE_NAMES:  # "GMZ033" is the sea off Florida
                    continue
                areas = found.setdefault((area[:2], alert["event"]), {})
                areas[area] = max(end, areas.get(area, end))
        return [
            {"state": state, "event": event, "why": EVENTS[event], "areas": len(areas), "until": max(areas.values())}
            for (state, event), areas in found.items()
        ]

    def alerts(self) -> pd.DataFrame:
        """
        The same by grid region, for the states each main region serves, widest first.

        Columns: iso, event, why, states ("OH, PA"), areas, until (UTC). A warning in a state that belongs to
        two regions shows up for both.
        """
        states, rows = self.by_state(), []
        for key, region in REGIONS.items():
            for event, group in states[states["state"].isin(region.states)].groupby("event"):
                rows.append(
                    {
                        "iso": key,
                        "event": event,
                        "why": EVENTS[event],
                        "states": ", ".join(sorted(group["state"])),
                        "areas": int(group["areas"].sum()),
                        "until": group["until"].max(),
                    }
                )
        rows.sort(key=lambda row: -row["areas"])
        return pd.DataFrame(rows, columns=["iso", "event", "why", "states", "areas", "until"])
