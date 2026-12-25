"""The one shape every price table has, whichever grid operator it came from."""

from __future__ import annotations

import pandas as pd

# datetime  UTC end of the interval the price is for
# zone      a name people can read, such as "New York City" or "Houston Hub"
# lmp       locational marginal price in $/MWh, which is energy + congestion + loss. California adds the
#           cost of its carbon market, so there the three parts are a little less than the price
# market    how the price was made: "real-time, 5-min", "real-time, 15-min" or "real-time, hourly, verified"
COLUMNS = ["datetime", "iso", "zone", "lmp", "energy", "congestion", "loss", "market"]

# SPP runs a second market in the Rocky Mountains. It has an energy price of its own and hardly any lines to the
# Great Plains, and SPP's demand and generation leave it out. So it doesn't belong in SPP's average or spread.
SPP_WEST = "West Hub (Rockies)"


def comparable(zones: pd.DataFrame) -> pd.DataFrame:
    """The zones that can be averaged and compared, because they are in one market."""
    return zones[zones["zone"] != SPP_WEST]


def table(rows, iso: str, market: str) -> pd.DataFrame:
    """Rows with at least datetime, zone and lmp as a price table, highest price first."""
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    df["iso"], df["market"] = iso, market
    for column in ("lmp", "energy", "congestion", "loss"):
        df[column] = pd.to_numeric(df[column], errors="coerce").round(2) if column in df else float("nan")
    df = df.dropna(subset=["datetime", "zone", "lmp"])
    return df[COLUMNS].sort_values(["lmp", "zone"], ascending=[False, True]).reset_index(drop=True)
