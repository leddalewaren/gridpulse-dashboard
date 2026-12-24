"""
NOAA/NWS severe weather alert client.

Free, no API key required. https://api.weather.gov/
Alerts are fetched and cached every 5 minutes.

Maps NWS event types to congestion bonus risk scores (0–10) and
identifies which ISOs are covered by active alerts.
"""

import time
from ._http import RetryClient

_NWS_BASE = "https://api.weather.gov"
_ALERT_TTL = 300  # 5-minute cache

_alerts_cache: dict = {"data": None, "ts": 0.0}

# Primary states in each ISO's service territory
ISO_STATES: dict[str, list[str]] = {
    "nyiso": ["NY"],
    "isone": ["ME", "NH", "VT", "MA", "RI", "CT"],
    "pjm":   ["PA", "NJ", "DE", "MD", "VA", "WV", "OH", "IN", "MI", "IL", "KY"],
    "miso":  ["ND", "SD", "MN", "WI", "MI", "IN", "IL", "MO", "IA", "NE",
              "AR", "LA", "MS", "MT"],
    "ercot": ["TX"],
    "spp":   ["KS", "OK", "NE", "WY", "NM", "SD"],
    "caiso": ["CA"],
    "bpa":   ["OR", "WA", "ID"],
}

# Event type → bonus risk score (0–10) added to the base congestion score.
# Reflects how severely each alert type historically stresses grid capacity.
EVENT_SCORES: dict[str, float] = {
    # ── Extreme heat ──────────────────────────────────────────────────────
    "Excessive Heat Warning":        10.0,
    "Extreme Heat Advisory":         10.0,
    "Heat Emergency":                10.0,
    "Heat Advisory":                  6.0,
    "Red Flag Warning":               5.0,   # fire + heat; CAISO/BPA
    # ── Winter / cold ─────────────────────────────────────────────────────
    "Blizzard Warning":               9.0,
    "Winter Storm Warning":           8.0,
    "Wind Chill Warning":             8.0,
    "Ice Storm Warning":              8.0,
    "Hard Freeze Warning":            6.0,
    "Freeze Warning":                 4.0,
    "Winter Storm Watch":             5.0,
    "Freezing Rain Advisory":         5.0,
    "Wind Chill Advisory":            4.0,
    "Freeze Watch":                   3.0,
    # ── High wind (renewable impact + line outage risk) ───────────────────
    "High Wind Warning":              5.0,
    "High Wind Watch":                3.0,
    "Wind Advisory":                  2.0,
    # ── Severe convective ─────────────────────────────────────────────────
    "Tornado Warning":                6.0,
    "Tornado Watch":                  4.0,
    "Severe Thunderstorm Warning":    4.0,
    "Severe Thunderstorm Watch":      3.0,
    # ── Flooding / fog (minor) ─────────────────────────────────────────────
    "Flash Flood Warning":            3.0,
    "Dense Fog Advisory":             2.0,
}


class NWSClient:
    """NOAA/NWS active severe weather alert client — no auth required."""

    def __init__(self):
        self._http = RetryClient(
            timeout=15,
            headers={
                "User-Agent": "GridPulse/0.1 (grid intelligence research)",
                "Accept": "application/geo+json",
            },
        )

    def active_alerts_by_state(self) -> dict[str, list[dict]]:
        """
        Fetch all active US alerts, grouped by 2-letter state code.
        Returns {state: [{"event": str, "severity": str}, ...]}
        Cached 5 minutes.
        """
        global _alerts_cache
        now = time.monotonic()
        if _alerts_cache["data"] is not None and (now - _alerts_cache["ts"]) < _ALERT_TTL:
            return _alerts_cache["data"]

        try:
            resp = self._http.get(
                f"{_NWS_BASE}/alerts/active",
                params={"status": "actual", "limit": 500},
            )
            resp.raise_for_status()
            features = resp.json().get("features", [])
        except Exception:
            # Return stale on error — alerts are rarely needed but shouldn't crash
            return _alerts_cache["data"] or {}

        by_state: dict[str, list[dict]] = {}
        for feat in features:
            props = feat.get("properties", {})
            event = props.get("event", "")
            severity = props.get("severity", "")
            if not event or event == "Test Message":
                continue
            ugc = props.get("geocode", {}).get("UGC", [])
            states = list({a[:2] for a in ugc if len(a) >= 2 and a[:2].isalpha()})
            for state in states:
                by_state.setdefault(state, []).append({"event": event, "severity": severity})

        _alerts_cache["data"] = by_state
        _alerts_cache["ts"] = now
        return by_state

    def iso_scores(self) -> dict[str, dict]:
        """
        Per-ISO severe weather bonus scores (0–10) and active event labels.
        Returns {iso: {"score": float, "events": [str, ...]}}
        """
        by_state = self.active_alerts_by_state()
        result: dict[str, dict] = {}
        for iso, states in ISO_STATES.items():
            events: list[str] = []
            max_score = 0.0
            for state in states:
                for alert in by_state.get(state, []):
                    ev = alert["event"]
                    score = EVENT_SCORES.get(ev, 0.0)
                    if score > 0:
                        events.append(ev)
                        max_score = max(max_score, score)
            result[iso] = {
                "score":  round(max_score, 1),
                "events": sorted(set(events)),
            }
        return result

    def close(self):
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
