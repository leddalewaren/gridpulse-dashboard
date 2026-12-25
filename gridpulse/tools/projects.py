"""New power plants: what asked to be connected, and what is planned or being built."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import pandas as pd

from ..queue import URLS, no_list, state_code
from ..regions import REGIONS, region_key
from ..states import STATE_NAMES, STATE_REGION
from ._shared import COVERS, as_table, rounded

if TYPE_CHECKING:
    from ..client import GridPulse

DEFINITIONS = [
    {
        "name": "get_interconnection_queue",
        "description": (
            "New power plants, in two separate parts. 'asked_to_connect': projects in the public queues of the seven "
            "markets, with totals by status, technology, planned year and state, and the "
            "largest ones. Most of these are never built. 'planned_or_being_built': plants that companies have "
            "reported to EIA, for every state and region, with totals by stage and the largest ones under "
            "construction. Use it for what is being built in a place, how much has a signed agreement or what is due "
            "in a year. A plant can be in both parts, so never add them up. It says nothing about plants that run "
            "today or about outages."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "tech": {
                    "type": "string",
                    "description": "solar, wind, offshore wind, battery, gas, nuclear, hydro or hybrid. Leave out for "
                    "all. A project with two technologies counts for both.",
                },
                "iso": {"type": "string", "description": "One region, or leave out for all"},
                "state": {"type": "string", "description": "One state, such as Nevada or NV"},
                "county": {"type": "string", "description": "One county, such as Finney. Give its state, too"},
                "status": {
                    "type": "string",
                    "description": "Only for asked_to_connect: 'agreement signed' (also those on hold or under "
                    "construction), 'under construction', 'study done' or 'in study'",
                },
                "min_mw": {"type": "number", "description": "Smallest project to include, in MW"},
            },
            "required": [],
        },
    },
]


def _gw(mw: float) -> float:
    """Small totals keep three digits: 45 MW must not read like 0.0 GW."""
    return round(mw / 1000, 1 if mw >= 1000 else 3)


def _month(value) -> str | None:
    """A planned date as 2027-06. Some lists give no day, and years ahead a day would only look exact."""
    return None if pd.isna(value) else f"{value:%Y-%m}"


def _groups(rows: list[dict], name: str, counted: str = "projects", most: int = 10) -> list[dict]:
    """One kind of total from `QueueClient.stats`: the largest groups, and the others in one line."""
    lines = [{name: next(iter(row.values())), counted: row["projects"], "gw": _gw(row["total_mw"])} for row in rows]
    if len(lines) > most:
        others = rows[most:]
        count, mw = (sum(row[key] for row in others) for key in ("projects", "total_mw"))
        lines[most:] = [{name: "all others", counted: count, "gw": _gw(mw)}]
    return lines


def _requests(gp: GridPulse, key: str, status: str | None, asked: dict) -> dict:
    """The projects in the operators' queues."""
    if key != "all" and (reason := no_list(key)):
        return {"problem": reason}
    df, unclear = (gp.queue(iso=key, status=status, **asked, unclear=which) for which in (False, True))
    result = {
        "what_this_is": "Requests to connect. Most are never built: of the capacity that asked from 2000 to 2020, "
        "13% was running by the end of 2025 and 75% was withdrawn, says Berkeley Lab.",
        "projects_found": len(df),
        "total_gw": _gw(df["capacity_mw"].sum()),
    }
    if len(df):
        totals = gp.projects.stats(df)
        regions = [{**row, "iso": REGIONS[row["iso"]].label} for row in totals["by_iso"]]
        result |= {
            "by_status": _groups(totals["by_status"], "status"),
            "by_technology": _groups(totals["by_technology"], "technology"),
            "by_planned_year": _groups(totals["by_year"], "year", most=20),
            **({"by_region": _groups(regions, "region")} if len(regions) > 1 else {}),
            **({"by_state": _groups(totals["by_state"], "state")} if len(totals["by_state"]) > 1 else {}),
            "largest": as_table(
                [
                    {
                        "project": row["project"],
                        **({"region": REGIONS[row["iso"]].label} if key == "all" else {}),
                        "technology": row["technology"],
                        "capacity_mw": rounded(row["capacity_mw"], 1),
                        "state": row["state"] or None,
                        "county": row["county"] or None,
                        "status": row["status"],
                        "operators_own_word": row["operator_status"] or None,
                        "planned_online": _month(row["online_date"]),
                    }
                    for row in df.head(20).to_dict("records")
                ]
            ),
        }
    if len(unclear):
        result["cannot_tell"] = {
            "projects": len(unclear),
            "gw": _gw(unclear["capacity_mw"].sum()),
            "regions": [REGIONS[region].label for region in unclear["iso"].unique()],
            "why": "Their list leaves out the state, county, technology or status, so they may belong here too.",
        }
    result["lists_searched"] = [
        {"region": REGIONS[c["iso"]].label, **{k: c.get(k) for k in ("projects", "as_of", "problem") if c.get(k)}}
        for c in gp.projects.coverage()
        if key in ("all", c["iso"])
    ]
    result["notes"] = " ".join(_queue_notes(gp, key, {*df["iso"], *unclear["iso"]}, asked, result))
    return result


def _queue_notes(gp: GridPulse, key: str, regions: set[str], asked: dict, result: dict) -> list[str]:
    """What the lists behind an answer can't show. Without it, a gap would read like "none"."""
    notes = []
    if key == "all":
        notes.append("Regions that are not in lists_searched were not searched.")
    if asked["state"]:
        code = state_code(asked["state"])
        home = STATE_REGION.get(code)
        without = [r.name for r in REGIONS.values() if r.key not in URLS and (r.key == home or code in r.states)]
        if without or not home:
            notes.append(
                f"A large part of {STATE_NAMES[code]} is served by {' and '.join(without) or 'utilities'}, whose "
                "requests are in none of these lists."
            )
    if key not in ("miso", "nyiso", "pjm"):
        notes.append(
            "Only MISO, NYISO and PJM say of every project whether it is under construction. For the others see "
            "planned_or_being_built."
        )
    if any("partly running" in row["status"] for row in result.get("by_status", [])):
        notes.append("'partly running': it may feed the grid already, in part or for tests, and some do so fully.")
    if any(row["year"] == "already past" for row in result.get("by_planned_year", [])):
        notes.append("'already past': the planned date is over, but the project still waits.")
    if any(" + " in row["technology"] for row in result.get("by_technology", [])):
        notes.append("The size of a project with two technologies is that of the whole project.")
    for region in sorted(regions):
        if not gp.queue(iso=region)["technology"].str.contains(r" \+ |Hybrid").any():
            notes.append(
                f"{REGIONS[region].label} lists every project with one technology, so none shows up as hybrid."
            )
    if asked["county"] and "spp" in regions:
        notes.append("SPP names the nearest town for some projects, and not the county.")
    if "wind" in (asked["tech"] or "").lower():
        notes.append("Only NYISO and PJM mark offshore wind. In ISO-NE and CAISO it is under Wind.")
    if "miso" in regions:
        notes.append(
            "MISO leaves out most states. Where the line owner and the county tell the state it is filled in, which is "
            "right for 99 of 100 projects."
        )
    return notes


def _plants(gp: GridPulse, key: str, asked: dict) -> dict:
    """The plants that are planned or being built, from EIA's monthly list."""
    df, source = gp.projects.planned(iso=key, **asked), gp.projects.planned()["source"].iloc[0]
    result = {
        "what_this_is": f"Plants of 1 MW and more that companies have reported to EIA as planned. {source}.",
        "plants_found": df["plant"].nunique(),
        "total_gw": _gw(df["capacity_mw"].sum()),
        "careful": "Companies report the stage themselves, and it can lag by many months. A plant that is listed as "
        "not begun may be under construction by now, so this list can't show that something is not being built.",
    }
    if df.empty:
        return result
    df["status"] = df["status"].str.replace(r"^(Under construction), .*", r"\1", regex=True)
    totals, is_begun = gp.projects.stats(df), df["status"].isin(["Under construction", "Built, not running yet"])
    begun = df[is_begun].head(25)
    others = df[~is_begun].head(35 - len(begun))
    shown = pd.concat([begun, others])
    steps = shown[shown["plant_mw"] > shown["capacity_mw"] + 0.05].drop_duplicates(["plant", "technology"])

    def listed(rows: pd.DataFrame) -> dict | list:
        return as_table(
            [
                {
                    "plant": row.project,
                    "company": row.company or None,
                    "technology": row.technology,
                    "capacity_mw": rounded(row.capacity_mw, 1),
                    "county": row.county or None,
                    "state": row.state,
                    "stage": row.status,
                    "planned_start": _month(row.online_date),
                }
                for row in rows.itertuples()
            ]
        )

    return {
        **result,
        "by_stage": _groups(totals["by_status"], "stage", "plants"),
        "by_technology": _groups(totals["by_technology"], "technology", "plants"),
        "by_planned_year": _groups(totals["by_year"], "year", "plants", most=20),
        "largest_being_built": listed(begun),
        "largest_not_begun": listed(others),
        **(
            {
                "these_plants_come_in_steps_with_a_row_for_each_year_and_stage": as_table(
                    [
                        {"plant": row.project, "technology": row.technology, "all_steps_mw": rounded(row.plant_mw, 1)}
                        for row in steps.itertuples()
                    ]
                )
            }
            if len(steps)
            else {}
        ),
        "smaller_ones_not_listed": df["plant"].nunique() - shown["plant"].nunique(),
    }


def projects(gp: GridPulse, tech=None, iso=None, min_mw=0, state=None, status=None, county=None) -> dict:
    key = region_key(iso)
    key = "all" if key == "us48" else key
    asked = {"tech": tech, "min_mw": float(min_mw or 0), "state": state, "county": county}
    jobs = {
        "asked_to_connect": lambda: _requests(gp, key, status, asked),
        "planned_or_being_built": lambda: _plants(gp, key, asked),
    }

    def answer(job) -> dict:
        try:
            return job()
        except RuntimeError as error:  # one source fails, and the other still has its answer
            return {"problem": str(error)}

    with ThreadPoolExecutor(len(jobs)) as pool:  # both at once, because each can take 40 seconds when it's silent
        parts = dict(zip(jobs, pool.map(answer, jobs.values()), strict=True))
    if all("problem" in part for part in parts.values()):
        return {"error": ". ".join(part["problem"] for part in parts.values())}
    question = {"iso": key, "status": status, **asked}
    searched = {name: value for name, value in question.items() if value}
    if key in COVERS and not state:
        searched["covers"] = f"{COVERS[key]}. For everything in a state, search by state instead"
    return {"searched_for": searched, **parts}
