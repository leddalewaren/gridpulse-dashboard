"""Rebuilds gridpulse/data/data_centers.csv, the number of data centers in each U.S. county.

    python scripts/data_centers.py

Source: IM3 Open Source Data Center Atlas, Pacific Northwest National Laboratory, doi.org/10.57931/17054299.
It is made from OpenStreetMap, so the data is under the Open Database License (ODbL), and so is the CSV.
"""

from __future__ import annotations

import csv
import datetime as dt
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gridpulse._http import RetryClient

ATLAS = "https://raw.githubusercontent.com/IMMM-SFA/datacenter-atlas/main/static/im3_datacenter_centroids.geojson"
OUT = Path(__file__).resolve().parents[1] / "gridpulse" / "data" / "data_centers.csv"


def main():
    counties = defaultdict(list)
    for feature in RetryClient(60, source="The data center atlas").get(ATLAS).json()["features"]:
        about = feature["properties"]
        lon, lat = feature["geometry"]["coordinates"]
        counties[about["state_abb"], about["county"]].append((about["type"], lat, lon, about["sqft"] or 0))
    rows = []
    for (state, county), sites in counties.items():
        # The atlas lists a campus and the buildings on it separately. Count the buildings, and a campus only
        # where no building is mapped. The area of a campus is land, so it doesn't count as floor area.
        built = [site for site in sites if site[0] != "campus"]
        # A campus counts if no building stands within about 1.5 km of its middle
        near = lambda a, b: abs(a[1] - b[1]) < 0.015 and abs(a[2] - b[2]) < 0.02
        counted = built + [s for s in sites if s[0] == "campus" and not any(near(s, b) for b in built)]
        floor = sum(sqft for kind, _, _, sqft in counted if kind == "building")
        lat, lon = (sum(site[i] for site in counted) / len(counted) for i in (1, 2))
        rows.append([state, county, round(lat, 3), round(lon, 3), len(counted), round(floor / 1e6, 2)])
    rows.sort(key=lambda row: (-row[4], row[0], row[1]))
    with OUT.open("w", newline="") as file:
        file.write(
            f"# Read {dt.date.today()} from the IM3 Open Source Data Center Atlas (doi.org/10.57931/17054299).\n"
        )
        file.write("# Made from OpenStreetMap contributors' data, Open Database License (ODbL).\n")
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["state", "county", "lat", "lon", "data_centers", "floor_million_sqft"])
        writer.writerows(rows)
    print(f"{sum(row[4] for row in rows)} data centers in {len(rows)} counties")


if __name__ == "__main__":
    main()
