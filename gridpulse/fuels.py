"""Fuel names and the sums made from them: renewable share, carbon-free share, CO2 per MWh.

Batteries and pumped storage move energy in time and don't make any, so they are never counted as
generation. Solar farms read slightly negative at night, which counts as zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Fuel:
    label: str
    kind: str  # renewable, nuclear, fossil, other or storage
    co2: float = 0.0  # pounds of CO2 per MWh made


# CO2 at the power plant, U.S. averages from EIA's "How much carbon dioxide is produced per kilowatthour
# of U.S. electricity generation?" (eia.gov/tools/faqs/faq.php?id=74). Biomass and geothermal follow the
# usual convention and count as zero there. "Other" is mostly small gas and waste plants, so it gets the
# gas figure.
FUELS: dict[str, Fuel] = {
    "COL": Fuel("Coal", "fossil", 2310),
    "NG": Fuel("Natural Gas", "fossil", 960),
    "OIL": Fuel("Oil", "fossil", 2460),
    "NUC": Fuel("Nuclear", "nuclear"),
    "WAT": Fuel("Hydro", "renewable"),
    "WND": Fuel("Wind", "renewable"),
    "SUN": Fuel("Solar", "renewable"),
    "GEO": Fuel("Geothermal", "renewable"),
    "BIO": Fuel("Biomass", "renewable"),
    "SNB": Fuel("Solar + Battery", "renewable"),
    "WNB": Fuel("Wind + Battery", "renewable"),
    "OTH": Fuel("Other", "other", 960),
    "UNK": Fuel("Other", "other", 960),
    # Names that only the operators' own feeds use, because they publish these fuels together or apart
    "REN": Fuel("Other Renewables", "renewable"),  # New York: solar farms, landfill gas, wood, waste
    "VER": Fuel("Wind + Solar", "renewable"),  # Bonneville
    "FOS": Fuel("Fossil + Biomass", "fossil", 960),  # Bonneville, mostly gas
    "SHY": Fuel("Small Hydro", "renewable"),  # California, where only small plants count toward the state's target
    "LHY": Fuel("Large Hydro", "renewable"),
    "BAT": Fuel("Battery", "storage"),
    "PS": Fuel("Pumped Storage", "storage"),
    "OES": Fuel("Other Storage", "storage"),
    "UES": Fuel("Other Storage", "storage"),
}
RENEWABLE = {code for code, fuel in FUELS.items() if fuel.kind == "renewable"}
STORAGE = {code for code, fuel in FUELS.items() if fuel.kind == "storage"}
WIND_AND_SOLAR = {"WND", "SUN", "VER", "SNB", "WNB"}

# What some operators publish for the same minute. It belongs to the moment and not to a fuel, so all rows of a moment
# have the same, and it is empty where the source doesn't give it. Net imports below zero are power that flows out.
BESIDE = ["demand_mw", "net_load_mw", "net_imports_mw"]
COLUMNS = ["datetime", "iso", "fuel", "fuel_code", "mwh", "is_renewable", "source", *BESIDE]


def table(rows: pd.DataFrame, source: str) -> pd.DataFrame:
    """Give rows with datetime, iso, fuel_code and mwh the columns every generation table has."""
    out = rows.copy()
    codes = out["fuel_code"].where(out["fuel_code"].isin(list(FUELS)), "OTH")
    out["fuel_code"] = codes
    out["fuel"] = codes.map({code: fuel.label for code, fuel in FUELS.items()})
    out["is_renewable"] = codes.isin(list(RENEWABLE))
    out["source"] = source
    return out.reindex(columns=COLUMNS)


def reading(iso: str, when, megawatts, source: str, demand=None, net_load=None, net_imports=None) -> pd.DataFrame:
    """One moment of one region as a generation table. `megawatts` is a list of (fuel code, MW).

    A code may come more than once, such as biomass and biogas, and is then added up. Missing values are
    left out.
    """
    rows = pd.DataFrame(list(megawatts), columns=["fuel_code", "mwh"])
    rows["mwh"] = pd.to_numeric(rows["mwh"], errors="coerce")
    rows = rows.dropna().groupby("fuel_code", as_index=False)["mwh"].sum()
    rows = rows.assign(datetime=pd.Timestamp(when), iso=iso)
    rows = rows.assign(demand_mw=demand, net_load_mw=net_load, net_imports_mw=net_imports)
    rows[BESIDE] = rows[BESIDE].apply(pd.to_numeric, errors="coerce")
    return table(rows, source)


def newest(df: pd.DataFrame) -> pd.DataFrame:
    """Only the most recent reading of each region."""
    return df[df["datetime"] == df.groupby("iso")["datetime"].transform("max")]


def shares(df: pd.DataFrame) -> pd.DataFrame:
    """Renewable and carbon-free share and CO2 per MWh, for the newest reading of each region.

    Columns: iso, datetime, total_mwh, renewable_mwh, renewable_pct, nuclear_mwh, carbon_free_mwh,
    carbon_free_pct, co2_lbs_mwh, top_fuel, source, demand_mw, net_load_mw, net_imports_mw. The last three are for the
    same minute and empty where the source has no demand or imports. Net load is demand minus wind and solar.
    """
    if df.empty:
        return pd.DataFrame()
    out = []
    for iso, group in newest(df).groupby("iso"):
        made = group[~group["fuel_code"].isin(list(STORAGE))].groupby("fuel_code")["mwh"].sum().clip(lower=0)
        total = float(made.sum())
        if total <= 0:
            continue
        by_kind = made.groupby(lambda code: FUELS[code].kind).sum()
        renewable, nuclear = float(by_kind.get("renewable", 0)), float(by_kind.get("nuclear", 0))
        by_label = made.groupby(lambda code: FUELS[code].label).sum()
        demand, net_load, net_imports = group[BESIDE].iloc[0]
        if pd.isna(net_load):  # only California publishes its own
            net_load = demand - made[made.index.isin(list(WIND_AND_SOLAR))].sum()
        out.append(
            {
                "iso": iso,
                "datetime": group["datetime"].iloc[0],
                "total_mwh": round(total, 1),
                "renewable_mwh": round(renewable, 1),
                "renewable_pct": round(renewable / total * 100, 1),
                "nuclear_mwh": round(nuclear, 1),
                "carbon_free_mwh": round(renewable + nuclear, 1),
                "carbon_free_pct": round((renewable + nuclear) / total * 100, 1),
                "co2_lbs_mwh": round(sum(FUELS[code].co2 * mwh for code, mwh in made.items()) / total),
                "top_fuel": by_label.idxmax(),
                "source": group["source"].iloc[0],
                "demand_mw": demand,
                "net_load_mw": net_load,
                "net_imports_mw": net_imports,
            }
        )
    return (
        pd.DataFrame(out).sort_values("renewable_pct", ascending=False).reset_index(drop=True)
        if out
        else pd.DataFrame()
    )
