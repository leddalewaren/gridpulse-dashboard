"""Wholesale prices: the newest ones, and what was settled in advance for today and tomorrow."""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

import pandas as pd

from .. import day_ahead
from .._time import clock, to_local, utc_now
from ..prices import NOTES, comparable
from ..regions import EVERYWHERE, LOWER_48, MARKETS, REGIONS, BadQuestion, region_key
from ._shared import rounded, when_read

if TYPE_CHECKING:
    from ..client import GridPulse

DEFINITIONS = [
    {
        "name": "get_lmp",
        "description": (
            "The newest wholesale electricity prices in $/MWh by zone or hub, with the average, the highest and the "
            "lowest, and for a single market the parts for energy, congestion and losses where it publishes them. "
            "Real-time prices for nyiso, caiso, ercot, miso and spp. PJM and New England need a key that may not be "
            "set. BPA is in none of these markets. It has a price in California's Western Energy Imbalance Market, but "
            "GridPulse doesn't have it. The newest reading only, without a history. For the hours ahead use "
            "get_day_ahead_prices. Also has the newest daily price of natural gas at Henry Hub, a few days old, "
            "because gas plants often set the power price."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "iso": {
                    "type": "string",
                    "description": "A market: nyiso, caiso, ercot, miso, spp, pjm or isone. Or 'all' to compare them.",
                },
            },
            "required": ["iso"],
        },
    },
    {
        "name": "get_day_ahead_prices",
        "description": (
            "What each market settled in advance for every hour of today and, once it is out, of tomorrow, in $/MWh. "
            "The right tool for 'will prices go up tonight?' and 'what does power cost tomorrow evening?'. For one "
            "market: the average of each day and of each zone, the most expensive and the cheapest hour, every "
            "hour one by one, and the newest real-time price beside the one that was settled for the same hour. For "
            "'all': the days of the markets side by side. It has caiso, ercot, miso, nyiso, isone and spp, but not "
            "pjm. PJM's own page dataviewer.pjm.com shows them to anyone, but only for its whole area, its Western "
            "Hub, Chicago and Dominion. Tomorrow's prices come out between about 9:30 AM Eastern (nyiso) and 1 PM "
            "Pacific time (caiso). It has nothing from before today or after tomorrow."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "iso": {
                    "type": "string",
                    "description": "A market: caiso, ercot, miso, nyiso, isone or spp. Or 'all' to compare them.",
                },
                "zone": {
                    "type": "string",
                    "description": "One zone or hub of that market, such as 'New York City' or 'Houston Hub', for its "
                    "own price in every coming hour. nyiso and ercot have so many of them that without this the hours "
                    "only have the average, the highest and the lowest.",
                },
            },
            "required": ["iso"],
        },
    },
]
PRICE_PARTS = ("energy", "congestion", "loss", "greenhouse_gas")
_SETTLED = {
    "what_this_is": "Day-ahead prices: what was settled for each hour in the market's auction of the day before. They "
    "show what the market expected then. They are no forecast of the real-time price, which can end up far from them",
    "age": "settled the day before",
    "source": "the grid operators' own files",
    "units": "$/MWh",
}
_SETTLED_NOTES = {
    "all": "An hour is named by its end: 6:00 PM is the hour from 5:00 to 6:00 PM. The averages count every zone or "
    "hub the same, however much power it uses.",
    "miso": "MISO's days begin at midnight Eastern Standard Time, which is 11 PM Central time in winter.",
    "spp": NOTES["spp"],
}
_NOT_PJM = (
    "PJM is not in here, because its data service wants an account. Its page dataviewer.pjm.com shows the day-ahead "
    "prices of its whole area, its Western Hub, Chicago and Dominion to anyone."
)


def _hour(when, tz: str) -> str:
    """A clock time without the day: "5:00 PM PST"."""
    return clock(when, tz).split(" on ")[0]


def _day(value) -> str | None:
    """A date as 2026-12-24, or None if it is missing."""
    return None if value is None or pd.isna(value) else f"{pd.Timestamp(value):%Y-%m-%d}"


def _without_key(gp: GridPulse, markets) -> str:
    """Why there is no price, for someone who only asks a question and doesn't run GridPulse."""
    names = " and ".join(REGIONS[key].label for key in markets if gp.missing_key(key))
    return f"This copy of GridPulse has no prices from {names}: that needs a free account, and none is set up here."


def newest_prices(gp: GridPulse, iso="all") -> dict:
    key = region_key(iso)
    if key in MARKETS and gp.missing_key(key):
        return {"error": _without_key(gp, [key])}
    df = gp.lmp(key)
    if df.empty:
        return {
            "error": f"No price is available for {EVERYWHERE[key].name if key != 'all' else 'any market'} right now"
        }
    markets = []
    for market, zones in df.groupby("iso", sort=False):
        if market == "caiso":  # its price has a fourth part. The file has it too, and it is what the others leave
            zones = zones.assign(greenhouse_gas=zones["lmp"] - zones["energy"] - zones["congestion"] - zones["loss"])
        group = comparable(zones)
        if group.empty:
            continue
        top, bottom = group.loc[group["lmp"].idxmax()], group.loc[group["lmp"].idxmin()]
        entry = {
            "market": REGIONS[market].label,
            "kind": group["market"].iloc[0],
            "average_price": rounded(group["lmp"].mean(), 2),
            "highest": {"zone": top["zone"], "price": rounded(top["lmp"], 2)},
            "lowest": {"zone": bottom["zone"], "price": rounded(bottom["lmp"], 2)},
            "spread": rounded(top["lmp"] - bottom["lmp"], 2),
            **when_read(group["datetime"].max(), market),
        }
        parts = [part for part in zones.columns if part in PRICE_PARTS and zones[part].notna().any()]
        if parts:
            entry["average_is_made_of"] = {f"{part}_usd": rounded(group[part].mean(), 2) for part in parts}
        gaps = {f"{part}_usd": rounded(top[part] - bottom[part], 2) for part in parts}
        if any(gaps.values()):  # one model got the sign of the losses wrong when it had to take them apart itself
            entry["spread_is_made_of"] = {part: gap for part, gap in gaps.items() if gap is not None}
        if key != "all":
            entry["zones"] = [
                {
                    "zone": row["zone"],
                    "price": rounded(row["lmp"], 2),
                    **{part: rounded(row[part], 2) for part in parts},
                }
                for row in zones.to_dict("records")
            ]
            if market in NOTES:
                entry["zones_note"] = NOTES[market]
        markets.append(entry)
    markets.sort(key=lambda entry: -entry["average_price"])
    result = {
        "what_this_is": "the newest prices only. Nothing here says what is typical, usual or high for the season, or "
        "whether prices are rising or falling",
        "units": "$/MWh",
        "markets": markets,
    }
    missing = [market for market in MARKETS if market not in set(df["iso"])]
    if key == "all" and missing:
        silent = [REGIONS[market].label for market in missing if not gp.missing_key(market)]
        result["missing"] = " ".join(
            ([_without_key(gp, missing)] if len(silent) < len(missing) else [])
            + ([f"No answer from {', '.join(silent)} right now."] if silent else [])
        )
    result["notes"] = (
        "The average is over the zones or hubs listed and is not weighted by how much power each one uses."
    )
    try:
        gas = gp.market.henry_hub(10).iloc[-1]
        days = (to_local(utc_now(), LOWER_48.tz).date() - gas["date"].date()).days  # by the calendar, as people count
        result["natural_gas"] = {
            "henry_hub_usd_per_mmbtu": rounded(gas["price_mmbtu"], 2),
            "day": _day(gas["date"]),
            "age": f"a daily price, {days} days old",
        }
    except (RuntimeError, IndexError):
        result["natural_gas"] = None
    return result


def day_ahead_prices(gp: GridPulse, iso="all", zone=None) -> dict:
    """What was settled for today and tomorrow. With a zone, all of it is about that zone."""
    key = region_key(iso)
    if key == "pjm":
        return {"error": _NOT_PJM}
    df = gp.day_ahead(key)
    if key == "all":
        rows = {market: df[df["iso"] == market] for market in day_ahead.COME_OUT}
        silent = [REGIONS[market].label for market in rows if rows[market].empty]
        return {
            **_SETTLED,
            "markets": [
                {"market": REGIONS[market].label, "place": REGIONS[market].place, **_settled_days(rows[market], market)}
                for market in rows
                if len(rows[market])
            ],
            "missing": _NOT_PJM + (f" No answer from {', '.join(silent)} right now." if silent else ""),
            "notes": " ".join(_SETTLED_NOTES.values()),
        }
    if zone:
        df = df[df["zone"] == _one_zone(df, zone)]
    return {
        **_SETTLED,
        "market": REGIONS[key].label,
        **({"zone": df["zone"].iloc[0]} if zone else {}),
        **_settled_days(df, key, by_hour=True),
        "newest_real_time_price": _beside_real_time(gp, key, df),
        "notes": " ".join(_SETTLED_NOTES[name] for name in ("all", key) if name in _SETTLED_NOTES),
    }


def _one_zone(df: pd.DataFrame, words: str) -> str:
    names, asked = sorted(df["zone"].unique()), words.strip().lower()
    found = [name for name in names if name.lower() == asked] or [name for name in names if asked in name.lower()]
    if len(found) != 1:
        raise BadQuestion(f"Choose one of these zones: {', '.join(names)}")
    return found[0]


def _average(rows: pd.DataFrame) -> pd.Series:
    """The price of each hour, averaged over the zones of one market. A zone that was asked for alone is the average."""
    zones = comparable(rows) if rows["zone"].nunique() > 1 else rows
    return zones.groupby("datetime")["lmp"].mean().map(lambda price: rounded(price, 2))


def _settled_days(df: pd.DataFrame, key: str, by_hour: bool = False) -> dict:
    """Today and tomorrow in one market. For a day without prices it says so, and when they usually come out."""
    today, tomorrow = day_ahead.days(key)
    name = lambda day: f"{day:%a %b} {day.day}"
    return {
        "today": _settled_day(df, key, today, by_hour) or f"GridPulse has no prices for {name(today)}",
        "tomorrow": _settled_day(df, key, tomorrow, by_hour)
        or f"GridPulse has no prices for {name(tomorrow)} yet. They usually come out on {name(today)} "
        f"{day_ahead.COME_OUT[key]}. Later than that, the source is late or didn't answer",
    }


def _settled_day(df: pd.DataFrame, key: str, day: dt.date, by_hour: bool) -> dict | None:
    """One day summed up in a few numbers."""
    rows, tz = df[df["datetime"].isin(day_ahead.hours(key, day))], REGIONS[key].tz
    if rows.empty:
        return None
    average = _average(rows)
    return {
        "day": f"{day:%a %b} {day.day}",
        "average_price": rounded(average.mean(), 2),
        "most_expensive_hour": {"hour_ending": _hour(average.idxmax(), tz), "price": average.max()},
        "cheapest_hour": {"hour_ending": _hour(average.idxmin(), tz), "price": average.min()},
        **(_zones_and_hours(rows, average, tz) if by_hour else {}),
    }


def _zones_and_hours(rows: pd.DataFrame, average: pd.Series, tz: str) -> dict:
    """One day by zone, and hour by hour. The hours that are over count too, as in "the average from 7 AM to 10 PM"."""
    zones = rows.groupby("zone")["lmp"].mean().sort_values(ascending=False).round(2)
    table = rows.pivot(index="datetime", columns="zone", values="lmp")[list(zones.index)]
    if len(zones) > 8:  # eleven or more prices for every hour would bury the answer
        table = pd.DataFrame(
            {
                "highest": table.max(axis=1),
                "highest_zone": table.idxmax(axis=1),
                "lowest": table.min(axis=1),
                "lowest_zone": table.idxmin(axis=1),
            }
        )
    if len(zones) > 1:
        table.insert(0, "average", average)
    return {
        **({"average_price_by_zone": zones.to_dict()} if len(zones) > 1 else {}),
        "prices_by_hour": {
            "columns": ["hour_ending", *table],
            "rows": [[_hour(when, tz), *prices] for when, *prices in table.itertuples(name=None)],
        },
    }


def _beside_real_time(gp: GridPulse, key: str, ahead: pd.DataFrame) -> dict | str:
    """The newest real-time price next to the one that was settled for the same hour, over the zones that have both."""
    if gp.missing_key(key):
        return f"Missing: {REGIONS[key].label} gives it only to people with a free account, and none is set up here"
    try:
        now = gp.lmp(key)
    except RuntimeError as error:
        return f"Missing: {error}"
    when = now["datetime"].max()
    then = ahead[(ahead["datetime"] == when.ceil("h")) & ahead["zone"].isin(now["zone"])]
    if then.empty:
        return "Can't be compared: it is from an hour that is not in these two days"
    real, settled = (_average(rows).iloc[0] for rows in (now[now["zone"].isin(then["zone"])], then))
    return {
        "real_time_price": real,
        "kind": now["market"].iloc[0],
        **when_read(when, key),
        "day_ahead_price_for_that_hour": settled,
        "real_time_is_higher_by_usd": rounded(real - settled, 2),
    }
