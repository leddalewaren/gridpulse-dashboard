"""Demand: the newest hour, whole days, any day since 2019, every year, and the forecasts."""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

import pandas as pd

from .. import demand_model
from .._time import clock, to_local, to_utc, utc_now
from ..eia import LABELLED_BY_START
from ..holidays import special_days
from ..regions import EVERYWHERE, LOWER_48, MAIN, MARKETS, REGIONS, BadQuestion, region_key
from ._shared import AREAS, COVERS, HOUR, UTILITIES, as_table, hours_asked, kind_of, rounded, when_read

if TYPE_CHECKING:
    from ..client import GridPulse

DEFINITIONS = [
    {
        "name": "get_demand",
        "description": (
            "Hourly electricity demand in MW and the grid operator's own day-ahead forecast of it. For one region, or "
            "for the Lower 48 states together: the newest hour, the last N hours with the highest, lowest and average, "
            "every whole day in GWh, the share of the record, how far off the operator's forecast was, and that "
            "forecast for the coming hours. For 'all': the newest hour of 18 regions side by side. Demand is usually "
            "1 to 3 hours old, and get_fuel_mix has it from the last minutes for caiso, ercot, isone, miso, spp and "
            "bpa. With 'day', every hour of one past day since 2019 instead, beside the newest reading and beside the "
            "newest day so far, to compare with last year for example. "
            "With 'by_year', the total of every year since 2019, to see whether demand grows."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "iso": {
                    "type": "string",
                    "description": (
                        f"One region: {AREAS}. Or a utility outside the markets: {UTILITIES}. 'us48' for the Lower "
                        "48 states as a whole, over hours or days. Or 'all' to compare them now."
                    ),
                },
                "hours": {
                    "type": "integer",
                    "description": "How many recent hours to return (default 12, at most 240). Not used with 'all'.",
                },
                "day": {
                    "type": "string",
                    "description": "One past day such as 2025-12-25, for one region or us48. A fair match for an "
                    "ordinary day a year ago is the same weekday, 364 days earlier.",
                },
                "by_year": {
                    "type": "boolean",
                    "description": "true for the total of each year, for one region or us48",
                },
            },
            "required": ["iso"],
        },
    },
    {
        "name": "get_ai_forecast",
        "description": (
            "GridPulse's demand forecast for the next 36 hours, in GW, with the expected peak and low, a likely "
            "range and its measured error, for judging how far to trust it. Without a region: the total of the Lower "
            "48 states hour by hour, and the peak of each of the eight main regions. With a region: that region hour "
            "by hour. It is made from recent demand, the calendar and the weather forecast, and until midnight from "
            "the grid operators' own forecasts, too."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "iso": {"type": "string", "description": f"One region: {AREAS}. Leave out for the Lower 48."},
            },
            "required": [],
        },
    },
]
FIRST_DAY = dt.date(2019, 1, 1)  # of EIA's hourly demand
# Where demand comes from. California's own operator has it without the charging of batteries
_SOURCE = {
    "caiso": "Source: California ISO, hourly averages of its 5-minute demand, without the charging of batteries.",
    "us48": "Source: EIA, hourly, without the charging of California's batteries, which EIA counts as demand.",
    "all": "Source: EIA, hourly, and California ISO for California.",
    "miso": "Source: EIA, hourly. EIA shows today's demand here as the operator counts it, and replaces it the next "
    "morning with numbers about 2.2% lower. GridPulse lowers today's by that much already, so days can be compared.",
    "soco": "Source: EIA, hourly. About a week later, EIA's copies of this utility's forecasts are replaced by numbers "
    "that nearly equal the demand. So on older days its forecast looks better than it was.",
}
_RECORD = "the highest hour at EIA since July 2015. The operator's own all-time peak can be higher or older"


def demand(gp: GridPulse, iso="all", hours=None, day=None, by_year=False) -> dict:
    key = region_key(iso)
    if day:
        return _past_day(gp, key, day)
    if by_year:
        return _demand_by_year(gp, key)
    if key == "all":
        return _demand_everywhere(gp)
    region, hours, usual = EVERYWHERE[key], hours_asked(hours, 12, 240) or 12, demand_model.usual_gap(key)
    df = gp.load(iso=key, hours=max(hours, 72))  # enough for the two whole days before today
    gap = demand_model.operator_gap(key)
    expected = {} if gap else df[df["type"] != "Demand"].set_index("datetime")["mw"].to_dict()
    history = df[df["type"] == "Demand"].sort_values("datetime")
    demand = history.tail(hours)
    if demand.empty:
        return {"error": f"There is no recent demand for {region.name}"}
    newest = demand.iloc[-1]
    before = history[history["datetime"] == newest["datetime"] - HOUR]["mw"]  # none if that hour is missing

    def point(row) -> dict:
        return {"mw": rounded(row["mw"]), "time": clock(row["datetime"], region.tz)}

    def against_forecast(mw, when) -> dict:
        """Demand next to the operator's forecast, with the difference worked out."""
        if when not in expected:
            return {"operator_forecast_mw": None}
        gap = mw - expected[when]
        return {
            "operator_forecast_mw": rounded(expected[when]),
            "above_forecast_mw": rounded(gap),
            "above_forecast_percent": rounded(gap / expected[when] * 100, 1),
            **_beyond(usual, mw, expected[when]),
        }

    result = {
        "region": region.name,
        "covers": COVERS.get(key),
        "newest": {
            "demand_mw": rounded(newest["mw"]),
            "demand_gw": rounded(newest["mw"] / 1000, 1),
            "change_from_the_hour_before_mw": rounded(newest["mw"] - before.iloc[0]) if len(before) else None,
            **against_forecast(newest["mw"], newest["datetime"]),
            "percent_of_record": rounded(newest["mw"] / region.record_mw * 100, 1),
            **when_read(newest["datetime"], key),
        },
        "record": {"mw": rounded(region.record_mw), "day": region.record_day, "meaning": _RECORD},
        f"last_{len(demand)}_hours": {
            "average_mw": rounded(demand["mw"].mean()),
            "highest": point(demand.loc[demand["mw"].idxmax()]),
            "lowest": point(demand.loc[demand["mw"].idxmin()]),
            "operator_forecast_was_off": _forecast_error(demand, expected, usual),
        },
        "days": _whole_days(history, region.tz, expected, usual),
    }
    if not result["covers"]:
        del result["covers"]
    if len(demand) <= 48:  # ten days hour by hour would bury the answer
        result["hourly"] = [
            {
                "time": clock(row.datetime, region.tz),
                "demand_mw": rounded(row.mw),
                **against_forecast(row.mw, row.datetime),
            }
            for row in demand.itertuples()
        ]
    ahead = sorted((t, mw) for t, mw in expected.items() if t > newest["datetime"])
    result["operator_forecast_ahead"] = [{"time": clock(t, region.tz), "forecast_mw": rounded(mw)} for t, mw in ahead]
    result["notes"] = (
        f"Demand is the average over the hour that ends at the time shown. {_SOURCE.get(key, 'Source: EIA, hourly.')} "
        "A day with fewer than 24 hours isn't over or has gaps, and its gwh are only those hours."
    )
    if key in LABELLED_BY_START:
        result["notes"] += " EIA lists PJM's forecast an hour early. GridPulse puts it at the hour it is for."
    if gap:
        result["notes"] += (
            f" The operator's forecast is left out: at EIA it doesn't measure the same thing as the demand here, and "
            f"the two are {gap:.0f}% apart on average."
        )
        if key in MAIN:
            result["notes"] += " For the coming hours use get_ai_forecast."
    elif newest["datetime"] not in expected:
        result["notes"] += (
            " EIA doesn't have all operators' forecasts for the newest hour."
            if key == "us48"
            else " EIA doesn't have the operator's forecast for the newest hour yet."
        )
    if key == "us48":
        result["notes"] += " The forecast is the sum of all operators', and hours without some of them are left out."
    if usual:
        result["notes"] += f" {demand_model.gap_in_words(key)}"
    return result


_BEYOND = "above_forecast_percent_beyond_the_usual_gap"
_MISSES = (
    "average_miss_mw",
    "average_miss_percent_of_demand",
    "average_miss_percent_without_the_usual_gap",
    "demand_was_above_it_by_mw_on_average",
)


def _beyond(usual: float, mw: float, forecast: float) -> dict:
    """The part of a gap that isn't there in every hour. See `demand_model.usual_gap`."""
    return {_BEYOND: rounded((mw * (1 + usual / 100) / forecast - 1) * 100, 1)} if usual else {}


def _forecast_error(demand: pd.DataFrame, expected: dict, usual: float = 0) -> dict | None:
    """How far the operator's forecast was from demand, over the hours that have both."""
    both = demand[demand["datetime"].isin(list(expected))]
    if both.empty:
        return None
    forecast = both["datetime"].map(expected)
    above = both["mw"] - forecast
    return {
        "hours_compared": len(both),
        "average_miss_mw": rounded(above.abs().mean()),
        "average_miss_percent_of_demand": rounded((above.abs() / both["mw"]).mean() * 100, 2),
        **(
            {_MISSES[2]: rounded(((forecast / (1 + usual / 100) / both["mw"]) - 1).abs().mean() * 100, 2)}
            if usual
            else {}
        ),
        "demand_was_above_it_by_mw_on_average": rounded(above.mean()),
        "demand_was_above_it_by_percent_on_average": rounded(above.sum() / forecast.sum() * 100, 1),
        "hours_with_demand_above_it": int((above > 0).sum()),
    }


def _whole_days(history: pd.DataFrame, tz: str, expected: dict | None = None, usual: float = 0) -> list[dict]:
    """
    Demand by local day, newest first, and how far off the operator's forecast was. The oldest day is left out if the
    hours asked for only have its end.
    """
    now = history["datetime"].iloc[-1]
    middle = history["datetime"] - pd.Timedelta(minutes=30)  # the hour that ends at midnight is still that day's
    local = pd.Series([to_local(moment, tz) for moment in middle], index=history.index)
    hour = to_local(now, tz).hour  # on the clock, because a day can have 23 or 25 hours
    at_this_hour = pd.Series([to_local(moment, tz).hour == hour for moment in history["datetime"]], index=history.index)
    days = []
    for _, hours in history.groupby(local.dt.date):
        top = hours.loc[hours["mw"].idxmax()]
        same = hours[at_this_hour[hours.index]]["mw"]
        off = _forecast_error(hours, expected or {}, usual)
        days.append(
            {
                "day": f"{local[hours.index[0]]:%a %b} {local[hours.index[0]].day}",
                "hours": len(hours),
                "gwh": rounded(hours["mw"].sum() / 1000, 1),
                "average_mw": rounded(hours["mw"].mean()),
                "highest_mw": rounded(top["mw"]),
                "highest_in_hour_ending": clock(top["datetime"], tz).split(" on ")[0],
                "lowest_mw": rounded(hours["mw"].min()),
                "at_the_newest_readings_hour_mw": rounded(same.iloc[0]) if len(same) else None,
                # The agent once added up the 24 misses of a day by itself, and made a mistake
                **({f"operator_forecast_{name}": off[name] for name in _MISSES if name in off} if off else {}),
            }
        )
    if len(days) > 1 and days[0]["hours"] < 23:
        days = days[1:]
    return days[::-1]


def _past_day(gp: GridPulse, key: str, day) -> dict:
    """One day on the region's own clock, hour by hour, and what the same hour is today. For "more than last year?"."""
    if key == "all":
        raise BadQuestion("A past day is there for one region at a time, or for us48")
    region, date = EVERYWHERE[key], pd.to_datetime(str(day), errors="coerce")
    date = date if pd.isna(date) else date.tz_localize(None).normalize()  # "2025-12-25T17:00Z" is a day too
    if pd.isna(date) or not FIRST_DAY <= date.date() <= to_local(utc_now(), region.tz).date():
        raise BadQuestion(f"Choose a day from {FIRST_DAY} until today, written like 2025-12-25")
    midnight, next_midnight = to_utc([date, date + pd.Timedelta(days=1)], region.tz)
    df = gp.load(iso=key, start=f"{midnight + HOUR:%Y-%m-%dT%H}", end=f"{next_midnight:%Y-%m-%dT%H}")
    demand = df[df["type"] == "Demand"].sort_values("datetime")
    if demand.empty:
        return {"error": f"There is no demand for {region.name} on {date:%Y-%m-%d}"}
    planned = df[df["type"] != "Demand"].set_index("datetime")["mw"].to_dict()
    if key == "us48" or demand_model.operator_gap(key):  # the sum of all forecasts lacks some of them on many days
        planned = {}
    whole = _whole_days(demand, region.tz)[0]
    del whole["day"], whole["at_the_newest_readings_hour_mw"]  # the second is about the hour the day ended with
    date_text = f"{date:%A, %B} {date.day}, {date.year}"
    special = next((name for name, when in special_days(date.year).items() if when == date), None)

    def against_forecast(row) -> dict:
        forecast = planned.get(row.datetime)
        return {"operator_forecast": rounded(forecast), "above_forecast": forecast and rounded(row.mw - forecast)}

    result = {
        "region": region.name,
        **({"covers": COVERS[key]} if key in COVERS else {}),
        "past_day": {"date": date_text, **({"holiday": special} if special else {}), **whole},
        "operator_forecast_was_off": _forecast_error(demand, planned, demand_model.usual_gap(key)),
        "hourly_mw": as_table(
            [
                {
                    "hour_ending": clock(row.datetime, region.tz).split(" on ")[0],
                    "demand": rounded(row.mw),
                    **(against_forecast(row) if planned else {}),
                }
                for row in demand.itertuples()
            ]
        ),
    }
    recent = gp.load(iso=key, hours=72)
    recent = recent[recent["type"] == "Demand"].sort_values("datetime")
    if len(recent):
        now, hour = recent.iloc[-1], lambda moment: to_local(moment, region.tz).hour
        then = demand[[hour(moment) == hour(now["datetime"]) for moment in demand["datetime"]]]
        if len(then):
            more = now["mw"] - then["mw"].iloc[0]
            result["newest_reading_beside_the_same_hour_that_day"] = {
                "newest_mw": rounded(now["mw"]),
                **when_read(now["datetime"], key),
                "that_day_mw": rounded(then["mw"].iloc[0]),
                "newest_is_higher_by_mw": rounded(more),
                "newest_is_higher_by_percent": rounded(more / then["mw"].iloc[0] * 100, 1),
            }
        if so_far := _day_so_far(recent, demand, region.tz):
            result["newest_day_so_far_beside_the_same_hours_that_day"] = so_far
    result["notes"] = (
        f"Demand is the average over the hour that ends at the time shown. {_SOURCE.get(key, 'Source: EIA, hourly.')} "
        "One day against another also shows the weather, the weekday and holidays, and not only growth. GridPulse has "
        "no weather of past days."
    )
    if planned and demand_model.usual_gap(key):
        result["notes"] += f" {demand_model.gap_in_words(key)}"
    return result


def _day_so_far(recent: pd.DataFrame, demand: pd.DataFrame, tz: str) -> dict | None:
    """The newest day beside the same hours of an earlier one, so that the agent doesn't add them up by itself."""
    during = lambda rows: [to_local(moment - HOUR / 2, tz) for moment in rows["datetime"]]
    clocks, then = during(recent), during(demand)
    today = clocks[-1].date()
    if today == then[-1].date():
        return None
    so_far = {when.hour: mw for when, mw in zip(clocks, recent["mw"], strict=True) if when.date() == today}
    that_day = {when.hour: mw for when, mw in zip(then, demand["mw"], strict=True)}
    both = so_far.keys() & that_day.keys()  # an hour that is missing on one day is left out of the other, too
    if not both:
        return None
    now_mwh, then_mwh = (sum(day[hour] for hour in both) for day in (so_far, that_day))
    return {
        "newest_day": f"{today:%A, %B} {today.day}",
        "until": clock(recent["datetime"].iloc[-1], tz).split(" on ")[0],
        "hours_compared": len(both),
        "newest_day_gwh": rounded(now_mwh / 1000, 1),
        "that_day_gwh": rounded(then_mwh / 1000, 1),
        "newest_day_is_higher_by_percent": rounded((now_mwh / then_mwh - 1) * 100, 1),
    }


def _demand_by_year(gp: GridPulse, key: str) -> dict:
    """Is demand growing? A single day can't show it, because the weather hides it."""
    if key == "all":
        raise BadQuestion("Demand by year is there for one region at a time, or for us48")
    df = gp.demand_by_year(key)
    if df.empty:
        return {"error": f"EIA has no demand by year for {EVERYWHERE[key].name}"}
    over = lambda day: (day.month, day.day) == (12, 31)
    return {
        "region": EVERYWHERE[key].name,
        **({"covers": COVERS[key]} if key in COVERS else {}),
        "demand_by_year": as_table(
            [
                {
                    "year": f"{row.year}"
                    if over(row.last_day)
                    else f"{row.year} until {row.last_day:%B} {row.last_day.day}",
                    "twh": rounded(row.twh, 1),
                    "change_percent": rounded(row.change_pct, 1),
                }
                for row in df.itertuples()
            ]
        ),
        "notes": "change_percent is against the year before, and for a year that isn't over against the same days of "
        "the year before. Source: EIA's daily totals"
        + (", in which the charging of California's batteries counts as demand" if key in ("caiso", "us48") else "")
        + ". A hot summer or a cold winter moves a year by a few percent, and a region can gain or lose utilities. "
        "Panels on roofs lower what the grid has to deliver.",
    }


def _demand_everywhere(gp: GridPulse) -> dict:
    df = gp.load(iso="all", hours=24)
    demand = df[df["type"] == "Demand"].sort_values("datetime")
    now = demand.groupby("iso").tail(1).sort_values("mw", ascending=False)
    # Forecasts are published a day at a time. After midnight the last hour that has both is from the evening before
    both = demand.merge(df[df["type"] != "Demand"], on=["iso", "datetime"], suffixes=("", "_expected"))
    both = both.groupby("iso").tail(1).set_index("iso")
    total = gp.total_demand()

    def closest(rows) -> dict:
        shares = rows["mw"] / rows["iso"].map(lambda key: REGIONS[key].record_mw) * 100
        return {
            "region": REGIONS[rows.loc[shares.idxmax(), "iso"]].label,
            "percent_of_record": rounded(shares.max(), 1),
        }

    def together_mw(keys) -> int | None:
        """The sum, if every one has a reading. With one missing it would look like a drop."""
        return rounded(now[now["iso"].isin(list(keys))]["mw"].sum()) if set(keys) <= set(now["iso"]) else None

    def against_forecast(key: str) -> dict | str:
        if demand_model.operator_gap(key):
            return "can't be compared: the forecast at EIA doesn't measure the same thing as the demand"
        if key not in both.index:
            return "no forecast for the last 24 hours"
        row = both.loc[key]
        return {
            "above_forecast_mw": rounded(row["mw"] - row["mw_expected"]),
            "above_forecast_percent": rounded((row["mw"] / row["mw_expected"] - 1) * 100, 1),
            **_beyond(demand_model.usual_gap(key), row["mw"], row["mw_expected"]),
            "in_the_hour_ending": clock(row["datetime"], REGIONS[key].tz),
        }

    regions = [
        {
            "region": REGIONS[row.iso].label,
            "place": REGIONS[row.iso].place or REGIONS[row.iso].name,
            "kind": kind_of(row.iso),
            "demand_mw": rounded(row.mw),
            "percent_of_record": rounded(row.mw / REGIONS[row.iso].record_mw * 100, 1),
            **when_read(row.datetime, row.iso),
            "against_operator_forecast": against_forecast(row.iso),
        }
        for row in now.itertuples()
    ]
    compared = [row for row in regions if isinstance(row["against_operator_forecast"], dict)]
    miss = lambda row: row["against_operator_forecast"]
    compared.sort(key=lambda row: miss(row).get(_BEYOND, miss(row)["above_forecast_percent"]))
    return {
        "closest_to_its_record": {
            "of_the_eight_main_regions": closest(now[now["iso"].isin(MAIN)]) if now["iso"].isin(MAIN).any() else None,
            "of_all_18": closest(now),
        }
        if len(now)
        else None,
        "largest_and_smallest_demand_of_all_18": [
            {"region": REGIONS[row["iso"]].label, "demand_mw": rounded(row["mw"])}
            for row in now.iloc[[0, -1]].to_dict("records")
        ]
        if len(now)
        else None,
        "furthest_above_and_below_the_operators_forecast": [
            {"region": row["region"], **row["against_operator_forecast"]} for row in (compared[-1], compared[0])
        ]
        if compared
        else None,
        "lower_48_total": {
            "demand_gw": rounded(total["mw"] / 1000, 1),
            "percent_of_record": total["percent_of_record"],
            "record_gw": rounded(LOWER_48.record_mw / 1000, 1),
            **when_read(total["datetime"], "us48"),
        }
        if total
        else None,
        "sums_of_the_newest_hours_mw": {
            "the_seven_markets": together_mw(MARKETS),
            "the_eight_main_regions": together_mw(MAIN),
            "the_ten_utilities": together_mw([key for key in REGIONS if key not in MAIN]),
        },
        "percent_of_record_in_order": {
            row["region"]: row["percent_of_record"]
            for row in sorted(regions, key=lambda row: -row["percent_of_record"])
        },
        "regions": regions,
        "notes": "The regions are sorted by demand. For a national figure use lower_48_total, because these 18 add up "
        "to only about 88% of it. For the whole country over hours or days ask for 'us48'. The record is "
        f"{_RECORD}. BPA is not the whole Northwest: Seattle, Tacoma, Portland and Spokane are not in it. This is "
        "demand now, with no average for the season to "
        "compare it with. Where a region has a value beyond_the_usual_gap, its operator's forecast is above or below "
        f"this demand in every usual hour, and only that value shows a surprise. {_SOURCE['all']}",
    }


def forecast(gp: GridPulse, iso=None) -> dict:
    key = region_key(iso, "us48")
    key = "us48" if key == "all" else key
    if key not in (*MAIN, "us48"):
        raise BadQuestion(
            f"GridPulse has no forecast for {REGIONS[key].name}, only for the Lower 48 and {', '.join(MAIN)}"
        )
    region = EVERYWHERE[key]
    df = gp.forecast.demand_forecast(hours=36, iso=key)
    df = df[df["hours_ahead"] > 0]  # the first rows can be hours that are over but not published yet
    if df.empty:
        return {"error": f"There isn't enough recent demand data to make a forecast for {region.name}"}

    def point(row) -> dict:
        return {
            "demand_gw": rounded(row["gw"], 1),
            "low_gw": rounded(row["low_gw"], 1),
            "high_gw": rounded(row["high_gw"], 1),
            "percent_of_record": rounded(row["percent_of_record"]),
            "hour_ending": clock(row["datetime"], region.tz),
            "hours_from_now": int(row["hours_ahead"]),
        }

    rows = df.to_dict("records")
    result = {
        "covers": f"Demand in {region.name}, a forecast made now by GridPulse",
        "peak": point(max(rows, key=lambda row: row["gw"])),
        "low": point(min(rows, key=lambda row: row["gw"])),
        "hourly": [point(row) for row in rows],
        "forecast_ends": clock(rows[-1]["datetime"], region.tz),
        "usual_error": demand_model.typical_error(key),
        "notes": "low_gw to high_gw is the range that held the true value 8 times out of 10 in the backtest. The row "
        "with hours_from_now 5 is the hour in which it is five hours later than now.",
    }
    if key == "us48":
        outlook = gp.forecast.outlook(36)
        tops = outlook.loc[outlook.groupby("iso")["mw"].idxmax()].sort_values("percent_of_record", ascending=False)
        result["peak_by_region"] = [
            {
                "region": REGIONS[row.iso].label,
                "demand_gw": rounded(row.mw / 1000, 1),
                "percent_of_record": rounded(row.percent_of_record),
                "hour_ending": clock(row.datetime, REGIONS[row.iso].tz),
                "usual_error_percent": demand_model.usual_error(row.iso),
            }
            for row in tops.itertuples()
        ]
    return result
