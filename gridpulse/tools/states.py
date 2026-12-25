"""One state: what its people pay for power, and what its power plants run on."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from .. import fuels
from ..regions import BadQuestion
from ._shared import as_table, rounded

if TYPE_CHECKING:
    from ..client import GridPulse

DEFINITIONS = [
    {
        "name": "get_state_profile",
        "description": (
            "One state, or the whole country with 'US', over the last 12 months on file, about two months old: what "
            "customers pay per kWh, the average monthly bill and use, how that compares with the other states and with "
            "a year before, and what the power plants ran on, in TWh and percent, also in earlier years since 2005. "
            "The right tool for questions about bills, moving to another state, 'is the grid getting greener' and "
            "'where does Ohio's power come from'. Without a state: the most expensive and the cheapest ones. This is "
            "the price on people's bills. The wholesale price in get_lmp is something else."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "state": {
                    "type": "string",
                    "description": "A state, such as 'OH', or 'US'. Leave out to compare all states",
                },
                "sector": {
                    "type": "string",
                    "description": "Whose price: residential (default), commercial, industrial or all sectors",
                },
            },
            "required": [],
        },
    },
]
MAIN_FUELS = ("Coal", "Natural Gas", "Nuclear", "Hydro", "Wind", "Solar")


def state_profile(gp: GridPulse, state=None, sector="residential") -> dict:
    sector = sector or "residential"
    df = gp.retail_prices(sector)
    if df.empty:
        return {"error": "EIA has no retail prices right now"}
    df = df.sort_values("price_cents_kwh", ascending=False).reset_index(drop=True)
    cents = lambda rows: {row.state_name: rounded(row.price_cents_kwh, 2) for row in rows.itertuples()}
    bills = lambda rows: {row.state_name: rounded(row.bill_usd_month) for row in rows.itertuples()}
    month = df["period"].max()
    result = {"age": f"from {pd.Timestamp(month):%B %Y}", "sector": sector}
    if state:
        word = state.strip().lower()  # Hawaii and Alaska have prices too, and `state_code` doesn't know them
        if word in ("us", "usa", "united states", "us48"):
            found = gp.retail_prices(sector, nation=True)
        else:
            found = df[(df["state"].str.lower() == word) | (df["state_name"].str.lower() == word)]
        if found.empty:
            raise BadQuestion(f"Unknown state '{state}'. Write it as 'OH' or 'Ohio'")
        row = found.iloc[0]
        more_than = lambda column: int((df[column] > row[column]).sum())
        result |= {
            "state": row["state_name"],
            "price": {
                "month": row["period"],
                "cents_per_kwh": rounded(row["price_cents_kwh"], 2),
                "a_year_before_cents_per_kwh": rounded(row["year_before_cents_kwh"], 2),
                "average_of_the_12_months_before_cents_per_kwh": rounded(row["avg_12m_cents_kwh"], 2),
                "states_with_a_higher_price": more_than("price_cents_kwh"),
            },
            "average_customer_per_month": {
                "bill_usd": rounded(row["bill_usd_month"]),
                "use_kwh": rounded(row["use_kwh_month"]),
                "states_with_a_higher_bill": more_than("bill_usd_month"),
                "over": "the newest 12 months",
            },
            "power_plants": _made_in(gp, row["state"]),
            "power_plants_by_year": _by_year(gp, row["state"]),
        }
    else:
        by_bill = df.dropna(subset=["bill_usd_month"]).sort_values("bill_usd_month", ascending=False)
        result["highest_average_bills_usd_per_month"] = bills(by_bill.head(5))
        result["lowest_average_bills_usd_per_month"] = bills(by_bill.tail(5)[::-1])
    return result | {
        "states_counted": len(df),
        "most_expensive_cents_per_kwh": cents(df.head(5)),
        "cheapest_cents_per_kwh": cents(df.tail(5)[::-1]),
        "state_in_the_middle_cents_per_kwh": cents(df.iloc[[len(df) // 2]]),
        "notes": "Source: EIA, monthly, with Washington DC as a state. The price is what utilities took in per kWh "
        "sold, with everything on the bill. It moves slowly and doesn't follow the wholesale price of the day. A low "
        "price doesn't mean a low bill, because people in some states use far more. The plants in a state don't make "
        "exactly the power used there, because states trade. GridPulse doesn't know the rates of a single utility.",
    }


def _made_in(gp: GridPulse, state: str) -> dict | str:
    """What the plants in one state ran on over a year."""
    try:
        rows = gp.state_generation()
        rows = rows[rows["iso"] == state]
        sums = fuels.shares(rows).iloc[0]
    except (RuntimeError, IndexError):
        return "missing right now"
    last = rows["datetime"].iloc[0]
    made = rows[rows["mwh"] > 0].sort_values("mwh", ascending=False)
    return {
        "months": f"{last - pd.DateOffset(months=11):%B %Y} to {last:%B %Y}",
        "twh": rounded(sums["total_mwh"] / 1e6, 1),
        "percent_by_fuel": {row.fuel: rounded(row.mwh / sums["total_mwh"] * 100, 1) for row in made.itertuples()},
        "wind_and_solar_percent": rounded(
            made.loc[made["fuel"].isin(["Wind", "Solar"]), "mwh"].sum() / sums["total_mwh"] * 100, 1
        ),
        "renewable_percent": sums["renewable_pct"],
        "carbon_free_percent": sums["carbon_free_pct"],
        "without": "solar panels on roofs. What EIA doesn't publish by fuel is in Other",
    }


def _by_year(gp: GridPulse, state: str) -> dict | list | str:
    """The mix every five years and in the last five. "Is it getting greener?" has no answer in a single year."""
    try:
        df = gp.generation_by_year(state)
    except RuntimeError:
        return "missing right now"
    rows = []
    for year, made in df.groupby(df["datetime"].dt.year):
        if year % 5 and year <= df["datetime"].dt.year.max() - 5:
            continue
        sums, by_fuel = fuels.shares(made).iloc[0], made.groupby("fuel")["mwh"].sum()
        share = lambda *names, sums=sums, by_fuel=by_fuel: rounded(
            sum(by_fuel.get(name, 0) for name in names) / sums["total_mwh"] * 100, 1
        )
        rows.append(
            {
                "year": int(year),
                "twh": rounded(sums["total_mwh"] / 1e6, 1),
                "renewable_percent": sums["renewable_pct"],
                "carbon_free_percent": sums["carbon_free_pct"],
                **{f"{name.lower().replace(' ', '_')}_percent": share(name) for name in MAIN_FUELS},
                "wind_and_solar_percent": share("Wind", "Solar"),  # people ask for the two together
            }
        )
    return as_table(rows)
