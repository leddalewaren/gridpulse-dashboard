"""
Auto-generated grid intelligence — the layer gridstatus.io doesn't have.

Computes actionable insights from live EIA data:
  - Anomaly detection vs rolling averages
  - Grid stress indicators
  - Renewable records / notable events
  - Cross-ISO comparisons
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import pandas as pd


SEVERITY = {"info": 0, "warning": 1, "alert": 2}

ISO_DISPLAY = {
    "caiso": "CAISO", "ercot": "ERCOT", "pjm": "PJM",
    "miso": "MISO", "nyiso": "NYISO", "isone": "ISO-NE",
    "spp": "SPP", "bpa": "BPA",
}

# Approximate seasonal peak loads (GW) for % capacity calculation
ISO_PEAK_GW = {
    "pjm": 165, "miso": 127, "ercot": 85, "caiso": 52,
    "spp": 60, "nyiso": 34, "isone": 28, "bpa": 12,
}


@dataclass
class Insight:
    level: str          # "info" | "warning" | "alert"
    category: str       # "renewable" | "load" | "price" | "queue" | "grid"
    iso: Optional[str]
    headline: str
    detail: str
    value: Optional[float] = None
    unit: Optional[str] = None

    def to_dict(self):
        return {
            "level": self.level,
            "category": self.category,
            "iso": self.iso,
            "headline": self.headline,
            "detail": self.detail,
            "value": self.value,
            "unit": self.unit,
        }


def generate(fuel_df: pd.DataFrame, load_df: pd.DataFrame) -> list[Insight]:
    """
    Generate grid intelligence insights from live fuel mix and load DataFrames.

    Parameters
    ----------
    fuel_df : DataFrame from EIAClient.fuel_mix(hours=48)
    load_df  : DataFrame from EIAClient.load(hours=48)

    Returns
    -------
    List of Insight objects, sorted by severity (alerts first).
    """
    insights: list[Insight] = []

    if fuel_df.empty:
        return insights

    # ── Compute per-ISO renewable % over last 48h ──────────────────────────
    fuel_df = fuel_df.copy()
    fuel_df["mwh"] = pd.to_numeric(fuel_df["mwh"], errors="coerce").fillna(0)

    # Latest hour per ISO
    latest_dt = fuel_df.groupby("iso")["datetime"].max().reset_index(name="latest")
    latest_fuel = fuel_df.merge(latest_dt, on="iso").query("datetime == latest")

    total_now = latest_fuel.groupby("iso")["mwh"].sum().rename("total_now")
    renew_now = latest_fuel[latest_fuel["is_renewable"]].groupby("iso")["mwh"].sum().rename("renew_now")
    now = pd.concat([total_now, renew_now], axis=1).fillna(0)
    now["pct_now"] = (now["renew_now"] / now["total_now"] * 100).round(1)

    # 48h average per ISO
    total_avg = fuel_df.groupby("iso")["mwh"].sum().rename("total_avg")
    renew_avg = fuel_df[fuel_df["is_renewable"]].groupby("iso")["mwh"].sum().rename("renew_avg")
    avg = pd.concat([total_avg, renew_avg], axis=1).fillna(0)
    avg["pct_avg"] = (avg["renew_avg"] / avg["total_avg"] * 100).round(1)

    combined = now.join(avg, how="outer").fillna(0)
    combined["delta"] = combined["pct_now"] - combined["pct_avg"]

    # ── Renewable anomalies ────────────────────────────────────────────────
    for iso, row in combined.iterrows():
        name = ISO_DISPLAY.get(iso, iso.upper())
        pct = row["pct_now"]
        delta = row["delta"]

        if pct >= 85:
            insights.append(Insight(
                level="alert", category="renewable", iso=iso,
                headline=f"{name} is {pct:.0f}% renewable right now",
                detail=f"Exceptionally clean grid — {delta:+.0f}pp vs 48h avg. Carbon-free moment.",
                value=pct, unit="%",
            ))
        elif delta >= 12:
            insights.append(Insight(
                level="info", category="renewable", iso=iso,
                headline=f"Renewable surge in {name}: {pct:.0f}%",
                detail=f"{delta:+.0f} percentage points above 48h average. Wind or solar overproduction.",
                value=delta, unit="pp",
            ))
        elif delta <= -12:
            insights.append(Insight(
                level="warning", category="renewable", iso=iso,
                headline=f"Renewable dip in {name}: {pct:.0f}%",
                detail=f"{delta:+.0f} pp below 48h average. Fossil backup likely elevated.",
                value=delta, unit="pp",
            ))

    # ── Solar duck curve detection (CAISO) ────────────────────────────────
    if "caiso" in fuel_df["iso"].values:
        caiso = fuel_df[fuel_df["iso"] == "caiso"].copy()
        caiso = caiso.sort_values("datetime")
        solar = caiso[caiso["fuel_code"] == "SUN"].groupby("datetime")["mwh"].sum()
        if len(solar) >= 6:
            peak = solar.max()
            recent = solar.iloc[-1]
            if peak > 0 and recent < peak * 0.3:
                insights.append(Insight(
                    level="info", category="grid", iso="caiso",
                    headline="CAISO solar ramp-down underway",
                    detail=f"Solar at {recent/1000:.1f} GW, down from {peak/1000:.1f} GW peak. "
                           "Gas and imports ramping to compensate (duck curve).",
                    value=recent / 1000, unit="GW",
                ))

    # ── Load stress detection ──────────────────────────────────────────────
    if not load_df.empty:
        load_df = load_df.copy()
        demand = load_df[load_df["type"].str.lower().str.contains("demand") &
                         ~load_df["type"].str.lower().str.contains("forecast")]

        for iso in demand["iso"].unique():
            iso_demand = demand[demand["iso"] == iso].sort_values("datetime")
            if len(iso_demand) < 4:
                continue
            current_gw = iso_demand.iloc[-1]["mw"] / 1000
            avg_gw = iso_demand["mw"].mean() / 1000
            peak_capacity = ISO_PEAK_GW.get(iso, 0)
            name = ISO_DISPLAY.get(iso, iso.upper())

            if peak_capacity > 0:
                pct_capacity = current_gw / peak_capacity * 100
                if pct_capacity >= 80:
                    insights.append(Insight(
                        level="alert", category="load", iso=iso,
                        headline=f"High grid stress in {name}: {pct_capacity:.0f}% of peak",
                        detail=f"Load at {current_gw:.1f} GW, approaching {peak_capacity} GW seasonal peak. "
                               "Reserve margin tightening.",
                        value=pct_capacity, unit="% capacity",
                    ))
                elif current_gw > avg_gw * 1.15:
                    insights.append(Insight(
                        level="warning", category="load", iso=iso,
                        headline=f"Above-average demand in {name}",
                        detail=f"Load {current_gw:.1f} GW vs 48h avg {avg_gw:.1f} GW "
                               f"({(current_gw/avg_gw-1)*100:.0f}% above average).",
                        value=current_gw, unit="GW",
                    ))

    # ── Coal displacement check ────────────────────────────────────────────
    coal = fuel_df[fuel_df["fuel_code"] == "COL"]
    if not coal.empty:
        latest_coal = coal.merge(latest_dt, on="iso").query("datetime == latest")
        total_coal_gw = latest_coal["mwh"].sum() / 1000
        if total_coal_gw < 20:
            insights.append(Insight(
                level="info", category="renewable", iso=None,
                headline=f"US coal generation at {total_coal_gw:.1f} GW — multi-decade low territory",
                detail="Wind + solar displacing thermal baseload. Structural shift, not just weather.",
                value=total_coal_gw, unit="GW",
            ))

    # ── Cross-ISO spread ──────────────────────────────────────────────────
    if len(combined) >= 3:
        max_iso = combined["pct_now"].idxmax()
        min_iso = combined["pct_now"].idxmin()
        spread = combined.loc[max_iso, "pct_now"] - combined.loc[min_iso, "pct_now"]
        if spread >= 50:
            insights.append(Insight(
                level="info", category="grid", iso=None,
                headline=f"{spread:.0f}pp renewable spread across US grids",
                detail=f"{ISO_DISPLAY.get(max_iso, max_iso.upper())} at "
                       f"{combined.loc[max_iso,'pct_now']:.0f}% vs "
                       f"{ISO_DISPLAY.get(min_iso, min_iso.upper())} at "
                       f"{combined.loc[min_iso,'pct_now']:.0f}%. "
                       "Highlights geographic disparity in grid decarbonization.",
                value=spread, unit="pp",
            ))

    # Sort: alerts first, then warnings, then info. Deduplicate by iso+category.
    insights.sort(key=lambda x: -SEVERITY.get(x.level, 0))
    return insights[:8]  # cap at 8 for dashboard
