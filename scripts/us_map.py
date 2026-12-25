"""Rebuilds web/static/us-states.json, the outlines of the states for the map.

    python scripts/us_map.py

Source: the U.S. Census Bureau's state boundaries, already projected and simplified by the us-atlas project
(github.com/topojson/us-atlas, ISC license). This script turns them into SVG paths, so that the page can draw
the map without a library.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gridpulse._http import RetryClient
from gridpulse.states import STATE_NAMES

ATLAS = "https://cdn.jsdelivr.net/npm/us-atlas@3/states-albers-10m.json"
OUT = Path(__file__).resolve().parents[1] / "web" / "static" / "us-states.json"
SMALLEST = 1.5  # rings with a smaller area, in square pixels of a 975 x 610 map, are left out


def main():
    topology = RetryClient(60, source="us-atlas").get(ATLAS).json()
    (kx, ky), (dx, dy) = topology["transform"]["scale"], topology["transform"]["translate"]

    def points(index: int) -> list[tuple[float, float]]:
        """One border line. Each point is stored as the step from the one before."""
        x = y = 0
        out = []
        for step_x, step_y in topology["arcs"][index if index >= 0 else ~index]:
            x, y = x + step_x, y + step_y
            out.append((x * kx + dx, y * ky + dy))
        return out if index >= 0 else out[::-1]  # a negative number means "the same line backwards"

    def ring(lines: list[int]) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for line in lines:
            out += points(line)[1 if out else 0 :]
        return out

    def area(corners) -> float:
        pairs = zip(corners, corners[1:] + corners[:1], strict=True)
        return abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in pairs)) / 2

    def middle(corners) -> tuple[float, float]:
        """The center of gravity, where a label sits best. A box around California would put it in Nevada."""
        twice = cx = cy = 0.0
        for (x1, y1), (x2, y2) in zip(corners, corners[1:] + corners[:1], strict=True):
            cross = x1 * y2 - x2 * y1
            twice, cx, cy = twice + cross, cx + (x1 + x2) * cross, cy + (y1 + y2) * cross
        return cx / (3 * twice), cy / (3 * twice)

    def path(corners) -> str:
        """An SVG path with one decimal, in short relative steps."""
        rounded = [(round(x, 1), round(y, 1)) for x, y in corners]
        kept = [p for i, p in enumerate(rounded) if i == 0 or p != rounded[i - 1]]
        steps = (f"{b[0] - a[0]:.1f},{b[1] - a[1]:.1f}" for a, b in zip(kept, kept[1:], strict=False))
        return f"M{kept[0][0]},{kept[0][1]}l{' '.join(steps)}z".replace(".0", "")

    codes = {name: code for code, name in STATE_NAMES.items()} | {"District of Columbia": "DC"}
    states = {}
    for shape in topology["objects"]["states"]["geometries"]:
        code = codes.get(shape["properties"]["name"])
        if not code:  # Puerto Rico and the islands
            continue
        polygons = [shape["arcs"]] if shape["type"] == "Polygon" else shape["arcs"]
        rings = [ring(lines) for polygon in polygons for lines in polygon]
        rings = [r for r in rings if area(r) >= SMALLEST] or [max(rings, key=area)]
        x, y = middle(max(rings, key=area))
        states[code] = {"name": STATE_NAMES[code], "d": "".join(map(path, rings)), "x": round(x, 1), "y": round(y, 1)}
    OUT.write_text(json.dumps({"width": 975, "height": 610, "states": states}, separators=(",", ":")))
    print(f"{len(states)} states, {OUT.stat().st_size / 1000:.0f} KB")


if __name__ == "__main__":
    main()
