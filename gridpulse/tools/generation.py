"""What is generating, by fuel, now and in the hours before."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from .. import fuels
from .._time import age_hours, age_text, clock, to_local, utc_now
from ..regions import EVERYWHERE, MAIN, MARKETS, REGIONS, region_key
from ._shared import AREAS, HOUR, LABEL, UTILITIES, as_table, hours_asked, kind_of, rounded, when_read

if TYPE_CHECKING:
    from ..client import GridPulse

_OWN_HOURS = ("caiso", "ercot", "isone", "nyiso", "spp", "bpa")  # their operators publish hourly generation themselves
DEFINITIONS = [
    {
        "name": "get_fuel_mix",
        "description": (
            "What is generating power right now, in MW by fuel, with each fuel's share, storage listed apart, and "
            "the renewable and carbon-free share. For caiso, ercot, isone, miso, spp and bpa also demand and net load "
            "(demand minus wind and solar) at that same minute, and for caiso, isone, miso and bpa net imports. "
            "Readings are minutes old for these and nyiso, and about a day old for pjm and the utilities: the result "
            "says which. For yesterday or this morning, ask for the hours as well. To compare regions, use "
            "get_renewable_summary."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "iso": {
                    "type": "string",
                    "description": f"One region: {AREAS}. Or a utility outside the markets: {UTILITIES}. Or 'all'.",
                },
                "hours": {
                    "type": "integer",
                    "description": "Hours of history to add (default 0, at most 240), with the energy and shares of "
                    "complete days. Beyond 48 only the days are listed, for questions such as 'the last week'. "
                    f"They end with the last full hour for {', '.join(_OWN_HOURS)}, and about a day ago for the "
                    "others. All of yesterday is in 48. ercot's begin with yesterday, and spp's can lack those since "
                    "5 AM.",
                },
            },
            "required": ["iso"],
        },
    },
    {
        "name": "get_renewable_summary",
        "description": (
            "Ranks all regions by renewable share of generation in one call, with the carbon-free share (renewables "
            "plus nuclear), estimated CO2 per MWh and the largest fuel. Regions with a reading from now come first, "
            "and those with only an old one (PJM and the utilities) are listed apart."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"iso": {"type": "string", "description": "One region, or 'all' (default)"}},
            "required": [],
        },
    },
]
LIVE = 2  # hours. An older reading doesn't belong in a ranking of now
# How EIA's generation by fuel is unlike the operator's own
_EIA_HAS = {
    **dict.fromkeys(_OWN_HOURS, "sorts some fuels differently"),
    "caiso": "has less solar, wind and batteries there, so don't compare these hours with now",
    "isone": "counts imports as 3 to 12% more of every fuel there, so don't compare these hours with now",
    "miso": "lists hydro apart, which is in Other in MISO's reading of now",
}


def _silent(df: pd.DataFrame) -> str | None:
    """Which regions sent nothing. Without this they would be missing from a ranking without a word."""
    names = [region.label for key, region in REGIONS.items() if key not in set(df["iso"])]
    return f"No reading from {', '.join(names)} right now" if names else None


def _beside(sums) -> dict:
    """Demand, net load and net imports for the time of the generation. What the source doesn't give is left out."""
    return {name: rounded(sums[name]) for name in fuels.BESIDE if not pd.isna(sums[name])}


def fuel_mix(gp: GridPulse, iso="all", hours=None) -> dict:
    key, hours = region_key(iso), hours_asked(hours, 0, 240)
    df = gp.generation_now(key)
    if df.empty:
        return {"error": "No generation data is available right now"}
    totals = fuels.shares(df).set_index("iso")
    order = totals.sort_values("total_mwh", ascending=False).index
    regions = []
    for region in order:
        rows, total = df[df["iso"] == region], totals.loc[region]
        in_storage = rows["fuel_code"].isin(list(fuels.STORAGE))
        made = rows[~in_storage].groupby("fuel")["mwh"].sum().sort_values(ascending=False)
        stored = rows[in_storage].groupby("fuel")["mwh"].sum()
        regions.append(
            {
                "region": EVERYWHERE[region].label,
                **_beside(total),
                "total_generation_mw": rounded(total["total_mwh"]),
                "by_fuel": [
                    # Solar farms read a little below zero at night, which is what they use themselves
                    {
                        "fuel": fuel,
                        "mw": rounded(max(mw, 0)),
                        "percent": rounded(max(mw, 0) / total["total_mwh"] * 100, 1),
                    }
                    for fuel, mw in made.items()
                ],
                **({"storage_mw": {kind: rounded(mw) for kind, mw in stored.items()}} if len(stored) else {}),
                "renewable_percent": total["renewable_pct"],
                "carbon_free_percent": total["carbon_free_pct"],
                **when_read(total["datetime"], region),
                "source": total["source"],
            }
        )
    result = {
        "regions": regions,
        "notes": "Storage is not generation: a positive number is power it gives back, a negative one is charging. "
        "net_load_mw is demand minus wind and solar. California's is its operator's own figure, in daylight 1 to 2 GW "
        "above what the numbers here give. net_imports_mw is negative when more flows out than in. Where one of these "
        "is absent, GridPulse doesn't have it for that region, which doesn't mean zero. This is one reading, not a "
        "typical, daily or yearly share. Hydro includes pumped storage in PJM, MISO and ISO-NE's own feed, which don't "
        "report it apart. ISO-NE's shows only what batteries give back.",
    }
    if key == "all" and (silent := _silent(df)):
        result["missing"] = silent
    if hours > 1 and key != "all":
        try:
            result |= _past_generation(gp, key, hours)
        except RuntimeError as error:  # what runs now is worth having without it
            result["history_notes"] = f"The hourly history is missing. {error}"
    return result


def _past_generation(gp: GridPulse, key: str, hours: int) -> dict:
    """The hours before, and the energy of the days that are complete. As a list of dicts it was twice as long."""
    past, tz = gp.fuel_mix(iso=key, hours=hours).sort_values("datetime"), EVERYWHERE[key].tz
    if past.empty:
        return {"history_notes": "The hourly history is missing, because its source sent nothing."}
    in_storage = past["fuel_code"].isin(list(fuels.STORAGE))
    past["mwh"] = past["mwh"].where(in_storage, past["mwh"].clip(lower=0))
    hourly = [
        {
            "hour_ending": clock(when, tz),
            **_beside(sums.iloc[0]),
            "renewable_percent": sums["renewable_pct"].iloc[0],
            **{fuel: rounded(mw) for fuel, mw in rows.groupby("fuel")["mwh"].sum().items()},
        }
        for when, rows in past.groupby("datetime")
        if len(sums := fuels.shares(rows))  # none if all plants stand still
    ]
    columns = list(dict.fromkeys(name for row in hourly for name in row))

    middle = past["datetime"] - pd.Timedelta(minutes=30)  # the hour that ends at midnight is still that day's
    made = past.assign(day=[f"{to_local(t, tz):%a %b %d}" for t in middle])[~in_storage]
    days = {day: rows for day, rows in made.groupby("day", sort=False) if rows["datetime"].nunique() >= 23}

    source, ends = past["source"].iloc[0], sorted(set(past["datetime"]))
    newest = age_text(ends[-1])
    if to_local(middle.iloc[-1], tz).date() < to_local(utc_now(), tz).date():
        newest += ", so today is not in it"
    notes = f"In MW, averaged over the hour that ends at the time shown. Source: {source}. The newest hour is {newest}."
    gaps = [(a, b - HOUR) for a, b in zip(ends, ends[1:], strict=False) if b - a > HOUR]
    if gaps:
        between = ", ".join(f"{clock(a, tz)} to {clock(b, tz)}" for a, b in gaps)
        notes += f" The source has nothing for {between}, and the highest or lowest hour may be among these."
    if source.startswith("EIA") and key in _EIA_HAS:
        missing = f"{LABEL[key]}'s own hours are missing, and " if key in _OWN_HOURS else ""
        notes += f" {missing}EIA {_EIA_HAS[key]}."
    elif ends[-1] - ends[0] < (hours - 2) * HOUR and not source.startswith("EIA"):
        notes += f" The oldest is {clock(ends[0], tz)}, because {LABEL[key]} gives nothing before that."
    result = {}
    if hours <= 48:  # ten days hour by hour would bury the answer
        result["hourly_history_mw"] = {
            "columns": columns,
            "rows": [[row.get(name) for name in columns] for row in hourly],
        }
    names = sorted(made["fuel"].unique())
    result["daily_gwh"] = as_table(
        [{"day": day, "hours": rows["datetime"].nunique(), **_energy(rows, names)} for day, rows in days.items()]
    )
    if len(days) > 1:
        sums = _energy(pd.concat(days.values()), names)
        result["these_days_together"] = {
            "days": len(days),
            "total_gwh": sums["total"],
            "renewable_percent": sums["renewable_percent"],
            "percent_by_fuel": {name: rounded(sums[name] / sums["total"] * 100, 1) for name in names},
        }
    short = [day for day, rows in days.items() if rows["datetime"].nunique() < 24]
    if short:  # or it is the day in spring that has 23
        notes += f" {' and '.join(short)} has only 23 hours in the data, so its energy is a little low."
    return result | {"history_notes": notes}


def _energy(rows: pd.DataFrame, names: list[str]) -> dict:
    """GWh by fuel, and what share of all is renewable."""
    gwh, renewable = rows.groupby("fuel")["mwh"].sum() / 1000, rows.loc[rows["is_renewable"], "mwh"].sum() / 1000
    return {
        "total": rounded(gwh.sum(), 1),
        "renewable_percent": rounded(renewable / gwh.sum() * 100, 1),
        **{name: rounded(gwh.get(name, 0), 1) for name in names},
    }


def renewable_summary(gp: GridPulse, iso="all") -> dict:
    df = gp.renewable_summary(region_key(iso))
    if df.empty:
        return {"error": "No generation data is available right now"}
    is_live = df["datetime"].map(age_hours) < LIVE
    now = df[is_live] if is_live.any() else df

    def highest(rows) -> dict | None:  # the table is sorted, highest share first
        rows = rows.to_dict("records")
        return (
            {"region": EVERYWHERE[rows[0]["iso"]].label, "renewable_percent": rows[0]["renewable_pct"]}
            if rows
            else None
        )

    def listed(rows) -> list[dict]:
        return [
            {
                "region": EVERYWHERE[row.iso].label,
                "kind": kind_of(row.iso),
                "renewable_percent": row.renewable_pct,
                "carbon_free_percent": row.carbon_free_pct,
                "total_generation_mw": rounded(row.total_mwh),
                "co2_lbs_per_mwh": row.co2_lbs_mwh,
                "largest_fuel": row.top_fuel,
                **when_read(row.datetime, row.iso),
                "source": row.source,
            }
            for row in rows.itertuples()
        ]

    def in_order(column: str, upwards: bool = False) -> dict:
        rows = now.sort_values(column, ascending=upwards)
        return {EVERYWHERE[iso].label: value for iso, value in zip(rows["iso"], rows[column], strict=True)}

    main = df[df["iso"].isin(MAIN)]
    share = lambda column: rounded(main[column].sum() / main["total_mwh"].sum() * 100, 1)
    return {
        "highest": highest(now),
        "highest_of_the_seven_markets": highest(now[now["iso"].isin(MARKETS)]),
        **(
            {
                "the_eight_main_regions_together": {
                    "renewable_percent": share("renewable_mwh"),
                    "carbon_free_percent": share("carbon_free_mwh"),
                    "of_these_with_an_old_reading": [
                        REGIONS[row.iso].label for row in main.itertuples() if age_hours(row.datetime) >= LIVE
                    ],
                }
            }
            if len(main) == len(MAIN)
            else {}
        ),
        "carbon_free_percent_now_highest_first": in_order("carbon_free_pct"),
        "co2_lbs_per_mwh_now_lowest_first": in_order("co2_lbs_mwh", upwards=True),
        "regions_now": listed(df[is_live]),
        "regions_with_old_readings_only": listed(df[~is_live]),
        "notes": "The regions are sorted by renewable share. Shares of generation inside the region, without imports. "
        "Renewable means solar, wind, hydro, "
        "geothermal and biomass. Old readings don't belong in a ranking of now: solar is near zero at night. "
        "Each is one reading, not a typical, daily or yearly share. Hydro includes pumped storage in PJM, MISO and "
        "ISO-NE's own feed. "
        "co2_lbs_per_mwh is estimated from U.S. average rates per fuel, not measured. It is the average of all plants "
        "that run, not the marginal rate.",
    }
