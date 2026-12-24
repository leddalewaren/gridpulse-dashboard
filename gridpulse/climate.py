"""
US Climate Intelligence — NOAA 1991-2020 Climate Normals.

Why climate matters for energy trading and data center siting:

1. COOLING DEGREE DAYS (CDD): Each CDD unit above 65°F drives ~0.5-1% load increase.
   States with high CDD = summer-peaking ISOs = highest power prices in July-August.
   FL, TX, AZ, LA = highest summer load stress.

2. HEATING DEGREE DAYS (HDD): Cold states have winter peak demand.
   New England, Upper Midwest = winter peaking. PJM winter risk post-2014 polar vortex.

3. DATA CENTER PUE (Power Usage Effectiveness):
   PUE = Total Facility Power / IT Equipment Power
   - Ideal: 1.0 (100% efficient)
   - Average US data center: 1.58 (2021 DOE estimate)
   - Free cooling (ambient < 50°F): drops PUE to ~1.10-1.20
   - Phoenix summer (110°F): PUE ~1.70+ (enormous cooling overhead)
   - Oregon/Washington: PUE ~1.10-1.20 year-round (why Microsoft/Amazon built there)

4. FREE COOLING DAYS: Days where outdoor air can cool IT equipment directly.
   Each free-cooling day saves ~$15-25/kW in cooling cost.
   This is why AWS, Google, and Microsoft concentrated hyperscale in PNW + Iowa.

Source: NOAA NCEI 1991-2020 Climate Normals
https://www.ncei.noaa.gov/products/land-based-station/us-climate-normals
"""

import pandas as pd
from typing import Optional


# NOAA 1991-2020 Annual Cooling Degree Days (Base 65°F) by state
# Higher = hotter climate = more A/C load, worse for data center PUE
STATE_CDD: dict[str, int] = {
    "AL": 2689, "AK": 3,    "AZ": 4015, "AR": 2407, "CA": 1058,
    "CO": 536,  "CT": 742,  "DE": 1101, "FL": 4686, "GA": 2545,
    "HI": 4960, "ID": 536,  "IL": 1121, "IN": 1004, "IA": 808,
    "KS": 1434, "KY": 1296, "LA": 3050, "ME": 362,  "MD": 1222,
    "MA": 692,  "MI": 689,  "MN": 590,  "MS": 2714, "MO": 1526,
    "MT": 284,  "NE": 1050, "NV": 2434, "NH": 505,  "NJ": 1023,
    "NM": 1397, "NY": 733,  "NC": 1685, "ND": 488,  "OH": 927,
    "OK": 2167, "OR": 406,  "PA": 868,  "RI": 611,  "SC": 2251,
    "SD": 695,  "TN": 1831, "TX": 3121, "UT": 823,  "VT": 426,
    "VA": 1283, "WA": 248,  "WV": 779,  "WI": 607,  "WY": 351,
    "DC": 1348,
}

# NOAA 1991-2020 Annual Heating Degree Days (Base 65°F) by state
STATE_HDD: dict[str, int] = {
    "AL": 2870,  "AK": 13987, "AZ": 1350,  "AR": 3155,  "CA": 2458,
    "CO": 6123,  "CT": 6004,  "DE": 4640,  "FL": 720,   "GA": 2813,
    "HI": 0,     "ID": 6263,  "IL": 5839,  "IN": 5441,  "IA": 6543,
    "KS": 4619,  "KY": 4556,  "LA": 2027,  "ME": 7869,  "MD": 4706,
    "MA": 5638,  "MI": 6680,  "MN": 8076,  "MS": 2474,  "MO": 4797,
    "MT": 8184,  "NE": 5780,  "NV": 4543,  "NH": 7136,  "NJ": 5065,
    "NM": 3878,  "NY": 6133,  "NC": 3395,  "ND": 9044,  "OH": 5498,
    "OK": 3504,  "OR": 4611,  "PA": 5378,  "RI": 5693,  "SC": 2430,
    "SD": 7374,  "TN": 3506,  "TX": 1952,  "UT": 5702,  "VT": 7876,
    "VA": 4261,  "WA": 5185,  "WV": 5087,  "WI": 7314,  "WY": 8078,
    "DC": 4328,
}

STATE_NAMES: dict[str, str] = {
    "AL": "Alabama",      "AK": "Alaska",        "AZ": "Arizona",
    "AR": "Arkansas",     "CA": "California",    "CO": "Colorado",
    "CT": "Connecticut",  "DE": "Delaware",      "FL": "Florida",
    "GA": "Georgia",      "HI": "Hawaii",        "ID": "Idaho",
    "IL": "Illinois",     "IN": "Indiana",       "IA": "Iowa",
    "KS": "Kansas",       "KY": "Kentucky",      "LA": "Louisiana",
    "ME": "Maine",        "MD": "Maryland",      "MA": "Massachusetts",
    "MI": "Michigan",     "MN": "Minnesota",     "MS": "Mississippi",
    "MO": "Missouri",     "MT": "Montana",       "NE": "Nebraska",
    "NV": "Nevada",       "NH": "New Hampshire", "NJ": "New Jersey",
    "NM": "New Mexico",   "NY": "New York",      "NC": "North Carolina",
    "ND": "North Dakota", "OH": "Ohio",          "OK": "Oklahoma",
    "OR": "Oregon",       "PA": "Pennsylvania",  "RI": "Rhode Island",
    "SC": "South Carolina","SD": "South Dakota", "TN": "Tennessee",
    "TX": "Texas",        "UT": "Utah",          "VT": "Vermont",
    "VA": "Virginia",     "WA": "Washington",    "WV": "West Virginia",
    "WI": "Wisconsin",    "WY": "Wyoming",       "DC": "Washington DC",
}


def climate_stats() -> pd.DataFrame:
    """
    State climate metrics from NOAA 1991-2020 normals.

    Returns columns:
        state, state_name, cdd, hdd,
        pue_estimate    — estimated data center PUE from cooling load
        free_cooling_days — annual days with ambient < 50°F (economizer possible)
        dc_grade        — A/B/C/D/F data center climate rating
        dc_grade_label  — human-readable description
        peak_season     — summer | winter | shoulder (which season peaks load)
    """
    rows = []
    for state, cdd in STATE_CDD.items():
        hdd = STATE_HDD.get(state, 0)

        # PUE estimate: base PUE 1.30 + cooling overhead
        # Source: ASHRAE 90.4 / Uptime Institute benchmarks
        # ~0.03 PUE per 1000 CDD above baseline (derived from industry data)
        pue = round(1.28 + (cdd / 1_000) * 0.028, 3)
        pue = min(pue, 1.80)  # physical ceiling

        # Free-cooling days: rough estimate from HDD
        # Cold enough for economizer (~ambient < 50°F) for hdd/24 days
        free_cooling_days = min(365, round(hdd / 24))

        # DC climate grade
        if cdd < 600:
            grade, label = "A", "Excellent — free cooling >200 days/yr (PNW model)"
        elif cdd < 1200:
            grade, label = "B", "Good — moderate cooling load, economizer viable"
        elif cdd < 2200:
            grade, label = "C", "Adequate — significant mechanical cooling required"
        elif cdd < 3200:
            grade, label = "D", "Poor — high cooling OPEX, elevated PUE"
        else:
            grade, label = "F", "Challenging — tropical/desert heat, max cooling load"

        # Peak load season (determines when power prices spike)
        if cdd > hdd * 1.5:
            peak_season = "summer"
        elif hdd > cdd * 1.5:
            peak_season = "winter"
        else:
            peak_season = "shoulder"

        rows.append({
            "state":            state,
            "state_name":       STATE_NAMES.get(state, state),
            "cdd":              cdd,
            "hdd":              hdd,
            "pue_estimate":     pue,
            "free_cooling_days": free_cooling_days,
            "dc_grade":         grade,
            "dc_grade_label":   label,
            "peak_season":      peak_season,
        })

    return (pd.DataFrame(rows)
            .sort_values("cdd")
            .reset_index(drop=True))
