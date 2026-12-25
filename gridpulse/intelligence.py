"""What stands out right now: short statements worked out from the live numbers by fixed rules.

There is no AI in this file. Every rule is a comparison with a limit, and every statement carries the numbers
it is based on. The limits were set by hand, to give a handful of statements on a normal day.
"""

from __future__ import annotations

import pandas as pd

from . import demand_model, fuels
from ._time import age_hours, clock, utc_now
from .nws import OFF_THE_MAINLAND
from .prices import comparable
from .regions import MAIN, REGIONS
from .states import STATE_NAMES

# Limits
HIGH_DEMAND, VERY_HIGH_DEMAND = 70, 85  # percent of the region's record, as in regions.demand_level
MISSED_FORECAST = 4  # percent between demand and the operator's own forecast
HIGH_PRICE, VERY_HIGH_PRICE = 75, 200  # $/MWh, average of a market
WIDE_SPREAD = 25  # $/MWh between the dearest and the cheapest zone of one market
RENEWABLE_HEAVY = 50  # percent of generation, hydro-heavy Bonneville excepted
LOWEST_WORTH_SAYING = -1  # $/MWh. A cent below zero is no news
GAS_MOVE = 10  # percent in a week
STORAGE_GAP = 5  # percent from the five-year average
# Hours after which a reading isn't "now" any more, as on the page
OLD_DEMAND, OLD_PRICE, OLD_MIX = 4, 1.5, 3

_ORDER = {"alert": 0, "warning": 1, "info": 2}


def _signal(level: str, kind: str, iso: str | None, headline: str, detail: str) -> dict:
    return {"level": level, "category": kind, "iso": iso, "headline": headline, "detail": detail}


def _where(iso: str) -> str:
    """A region in words anyone understands, with the abbreviation the page uses: "the Midwest (MISO)"."""
    return f"{REGIONS[iso].place} ({REGIONS[iso].label})"


def _recent(df: pd.DataFrame, hours: float) -> pd.DataFrame:
    return df[df["datetime"] > pd.Timestamp(utc_now()) - pd.Timedelta(hours=hours)]


def _dollars(price: float) -> str:
    return f"{'−' if price < 0 else ''}${abs(price):,.2f}"


def _and(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def from_demand(load: pd.DataFrame) -> list[dict]:
    """Demand close to its record, and demand that the grid operator didn't expect."""
    out = []
    demand = load[(load["type"] == "Demand") & load["iso"].isin(MAIN)].sort_values("datetime").groupby("iso").tail(1)
    demand = _recent(demand, OLD_DEMAND)
    expected = load[load["type"] != "Demand"].set_index(["iso", "datetime"])["mw"].to_dict()
    for row in demand.itertuples():
        region = REGIONS[row.iso]
        share, when = row.mw / region.record_mw * 100, clock(row.datetime, region.tz)
        if share >= HIGH_DEMAND:
            out.append(
                _signal(
                    "alert" if share >= VERY_HIGH_DEMAND else "warning",
                    "demand",
                    row.iso,
                    f"Demand in {_where(row.iso)} is at {share:.0f}% of its record",
                    f"{row.mw / 1000:.1f} GW at {when}. The record is {region.record_mw / 1000:.1f} GW, "
                    f"from {pd.Timestamp(region.record_day):%B %Y}.",
                )
            )
        forecast = expected.get((row.iso, row.datetime))
        usable = demand_model.operator_gap(row.iso) is None
        usual = 1 + demand_model.usual_gap(row.iso) / 100
        if forecast and usable and abs(gap := (row.mw * usual / forecast - 1) * 100) >= MISSED_FORECAST:
            word = "higher" if gap > 0 else "lower"
            usually = f", which is usually {abs(usual - 1):.1%} {'above' if usual > 1 else 'below'} demand"
            out.append(
                _signal(
                    "warning" if gap > 0 else "info",
                    "demand",
                    row.iso,
                    f"Demand in {_where(row.iso)} is {abs(gap):.0f}% {word} than its operator expected",
                    f"{row.mw / 1000:.1f} GW at {when}, against a day-ahead forecast of {forecast / 1000:.1f} GW"
                    f"{usually if usual != 1 else ''}.",
                )
            )
    return out


def from_outlook(outlook: pd.DataFrame, load: pd.DataFrame) -> list[dict]:
    """The busiest hour ahead that comes close to a region's record and is clearly busier than that region is now."""
    if outlook.empty:
        return []
    now = load[load["type"] == "Demand"].sort_values("datetime").groupby("iso")["mw"].last()
    tops = outlook.loc[outlook.groupby("iso")["percent_of_record"].idxmax()]
    share_now = tops["iso"].map(lambda iso: now.get(iso, 0) / REGIONS[iso].record_mw * 100)
    # Bonneville is close to its record for weeks in winter, and that must not hide a cold day in the Mid-Atlantic
    tops = tops[(tops["percent_of_record"] >= HIGH_DEMAND) & (tops["percent_of_record"] >= share_now + 5)]
    if tops.empty:
        return []
    top = tops.loc[tops["percent_of_record"].idxmax()]
    region = REGIONS[top["iso"]]
    return [
        _signal(
            "alert" if top["percent_of_record"] >= VERY_HIGH_DEMAND else "warning",
            "outlook",
            top["iso"],
            f"Demand in {_where(top['iso'])} is likely to reach {top['percent_of_record']:.0f}% of its record",
            f"About {top['mw'] / 1000:.0f} GW in the hour to {clock(top['datetime'], region.tz)}, says GridPulse's own "
            "forecast.",
        )
    ]


def from_prices(prices: pd.DataFrame) -> list[dict]:
    out = []
    for iso, zones in comparable(prices).groupby("iso"):
        if age_hours(zones["datetime"].max()) > OLD_PRICE:  # PJM's prices are a day old and more
            continue
        average, when = zones["lmp"].mean(), clock(zones["datetime"].max(), REGIONS[iso].tz)
        top, bottom = zones.loc[zones["lmp"].idxmax()], zones.loc[zones["lmp"].idxmin()]
        if average >= HIGH_PRICE:
            out.append(
                _signal(
                    "alert" if average >= VERY_HIGH_PRICE else "warning",
                    "price",
                    iso,
                    f"Power costs ${average:,.0f}/MWh in {_where(iso)}",
                    f"Average of {len(zones)} zones or hubs at {when}. The highest is {top['zone']} at "
                    f"{_dollars(top['lmp'])}.",
                )
            )
        # A price also differs from place to place because power gets lost on the way. Full lines are the part that a
        # market calls congestion. Texas doesn't publish the parts
        parts = zones["congestion"]
        by_full_lines = parts.max() - parts.min() if parts.notna().all() else top["lmp"] - bottom["lmp"]
        if top["lmp"] <= 0 and bottom["lmp"] <= LOWEST_WORTH_SAYING:
            out.append(
                _signal(
                    "info",
                    "price",
                    iso,
                    f"Prices below zero in all of {_where(iso)}",
                    f"From {_dollars(bottom['lmp'])}/MWh in {bottom['zone']} to {_dollars(top['lmp'])} in "
                    f"{top['zone']}, at {when}. There is more power than the whole market needs.",
                )
            )
        elif bottom["lmp"] <= LOWEST_WORTH_SAYING:
            out.append(
                _signal(
                    "info",
                    "price",
                    iso,
                    f"Negative price in {_where(iso)}: {bottom['zone']}",
                    f"{_dollars(bottom['lmp'])}/MWh at {when}. Plants there make more than the power lines can take "
                    "away.",
                )
            )
        elif by_full_lines >= WIDE_SPREAD:
            out.append(
                _signal(
                    "warning",
                    "price",
                    iso,
                    f"Full power lines split {_where(iso)}",
                    f"{top['zone']} pays {_dollars(top['lmp'])}/MWh, "
                    f"and {bottom['zone']} only {_dollars(bottom['lmp'])}, at {when}.",
                )
            )
    return out


def from_generation(generation: pd.DataFrame) -> list[dict]:
    """Regions that run mostly on renewables."""
    now = generation[generation["iso"].isin(MAIN)]
    now = _recent(now, OLD_MIX)
    out = []
    for row in fuels.shares(now).itertuples() if len(now) else ():
        if row.iso == "bpa" or row.renewable_pct < RENEWABLE_HEAVY:
            continue
        mix = now[(now["iso"] == row.iso) & now["is_renewable"]].groupby("fuel")["mwh"].sum()
        largest, most = mix.idxmax(), mix.max() > mix.sum() / 2
        out.append(
            _signal(
                "info",
                "generation",
                row.iso,
                f"{row.renewable_pct:.0f}% renewable power in {_where(row.iso)}",
                f"{'Mostly' if most else 'Led by'} {largest.lower()}, {mix.max() / 1000:.1f} of "
                f"{row.total_mwh / 1000:.1f} GW, "
                f"at {clock(row.datetime, REGIONS[row.iso].tz)}.",
            )
        )
    return out


def from_gas(gas: pd.DataFrame, storage: dict) -> list[dict]:
    out = []
    # Around holidays five trading days take up to two weeks, so the calendar counts
    earlier = gas[gas["date"] <= gas["date"].max() - pd.Timedelta(days=7)]
    if len(earlier):
        last, before = gas.iloc[-1], earlier.iloc[-1]
        move = (last["price_mmbtu"] / before["price_mmbtu"] - 1) * 100
        if abs(move) >= GAS_MOVE:
            out.append(
                _signal(
                    "warning" if move > 0 else "info",
                    "gas",
                    None,
                    f"Natural gas is {abs(move):.0f}% {'dearer' if move > 0 else 'cheaper'} than a week before",
                    f"${last['price_mmbtu']:.2f} per million Btu at Henry Hub on {last['date']:%B} {last['date'].day}, "
                    f"from ${before['price_mmbtu']:.2f} on {before['date']:%B} {before['date'].day}. Gas plants often "
                    "set the price of power.",
                )
            )
    gap = storage.get("difference_percent")
    if gap is not None and abs(gap) >= STORAGE_GAP:
        out.append(
            _signal(
                "warning" if gap < 0 else "info",
                "gas",
                None,
                f"Gas in storage is {abs(gap):.0f}% {'below' if gap < 0 else 'above'} the five-year average",
                f"{storage['bcf']:,} billion cubic feet in the week to {pd.Timestamp(storage['week_ending']):%B %d}.",
            )
        )
    return out


def from_alerts(alerts: pd.DataFrame) -> list[dict]:
    """
    One statement for each kind of warning on the mainland, the gravest first. It takes the table by state, because
    the one by region knows nothing of Florida or Arizona. Watches are left to the map.
    """
    if alerts.empty:
        return []
    warnings = alerts[~alerts["event"].str.endswith("Watch") & ~alerts["state"].isin(OFF_THE_MAINLAND)]
    return [
        _signal(
            "warning",
            "weather",
            None,
            f"{event} in {', '.join(sorted(rows['state']))}",
            f"{'Widest in' if len(rows) > 1 else 'In'} {STATE_NAMES[rows['state'].iloc[0]]}. "
            f"Why it matters: {rows['why'].iloc[0]}.",
        )
        for event, rows in warnings.groupby("event", sort=False)
    ]


def rank(signals: list[dict], most: int = 8) -> list[dict]:
    """The most serious first, and not more than three of one kind, so that one topic can't fill the list."""
    out, seen = [], {}
    for signal in sorted(signals, key=lambda s: _ORDER[s["level"]]):
        kind = signal["category"]
        seen[kind] = seen.get(kind, 0) + 1
        if seen[kind] <= 3:
            out.append(signal)
    return out[:most]


def not_checked(topics: list[str]) -> list[dict]:
    """An entry that says what is missing, so that an empty list never passes for a quiet day."""
    if not topics:
        return []
    detail = "A source didn't answer, so nothing can be said about it. GridPulse keeps trying."
    return [_signal("info", "missing", None, f"Not checked right now: {_and(topics)}", detail)]
