"""A GridPulse with made-up data in the same shapes as the real one, for the tests of the tools and the page."""

import pandas as pd

from gridpulse import day_ahead, fuels, prices
from gridpulse.client import GridPulse
from gridpulse.queue import QueueClient, _fits
from gridpulse.regions import MAIN, REGIONS, demand_level

NOW = "2026-12-25 02:08"
T = pd.Timestamp


def demand_rows(iso, mw, forecast, hours=30, ahead=5):
    end = T("2026-12-25 01:00")
    rows = [
        {"datetime": end - pd.Timedelta(hours=h), "iso": iso, "type": "Demand", "mw": mw - 100.0 * h}
        for h in range(hours)
    ]
    rows += [
        {"datetime": end - pd.Timedelta(hours=h), "iso": iso, "type": "Day-ahead demand forecast", "mw": forecast}
        for h in range(-ahead, hours)
    ]
    return rows


def generation(iso, when, source, beside=(None, None, None), **mwh):
    """`beside` is demand, net load and net imports at the same time."""
    rows = [{"datetime": T(when), "iso": iso, "fuel_code": k, "mwh": float(v)} for k, v in mwh.items()]
    moment = {name: float("nan") if mw is None else mw for name, mw in zip(fuels.BESIDE, beside, strict=True)}
    return fuels.table(pd.DataFrame(rows).assign(**moment), source)


class Grid:
    """Plays the GridPulse object and all of its parts at once."""

    def __init__(self):
        self.market = self.forecast = self.projects = self.sites = self

    # ── Demand ────────────────────────────────────────────────────────────

    def load(self, iso="all", hours=48):
        rows = demand_rows("pjm", 94760.0, 93600.0) + demand_rows("ercot", 57885.0, 58100.0)
        rows += demand_rows("spp", 37500.0, 41000.0) + demand_rows("us48", 511000.0, 505000.0)
        df = pd.DataFrame(rows)
        return df[df["iso"] != "us48"] if iso == "all" else df[df["iso"] == iso]

    def demand_by_year(self, iso):
        ends = pd.to_datetime(["2024-12-31", "2025-12-31", "2026-12-23"])
        return pd.DataFrame(
            {"year": ends.year, "last_day": ends, "twh": [460.0, 480.0, 500.0], "change_pct": [None, 4.3, 5.0]}
        )

    def total_demand(self):
        return {"datetime": T("2026-12-25 00:00"), "mw": 511076.0, "percent_of_record": 67.1}

    def grid_stress(self):
        rows = [
            {"iso": iso, "datetime": T("2026-12-25 01:00"), "current_mw": mw, "peak_mw": REGIONS[iso].record_mw}
            for iso, mw in (("pjm", 94760.0), ("ercot", 57885.0))
        ]
        df = pd.DataFrame(rows)
        df["stress_pct"] = (df["current_mw"] / df["peak_mw"] * 100).round(1)
        return df.assign(stress_level=df["stress_pct"].map(demand_level))

    def demand_forecast(self, hours=36, iso="us48"):
        """Two hours that are over already, then `hours` more, with the peak in the 20th hour from now."""
        start = {"us48": 500.0, "pjm": 90.0, "ercot": 55.0}[iso]
        ahead = [h - 0.13 for h in range(-1, hours + 1)]
        gw = [start * 2 if h < 0 else start + 20 - abs(h - 19.87) for h in ahead]  # a peak in the past is no forecast
        return pd.DataFrame(
            {
                "datetime": [(T(NOW) + pd.Timedelta(hours=h)).floor("min") for h in ahead],
                "gw": gw,
                "low_gw": [x * 0.95 for x in gw],
                "high_gw": [x * 1.05 for x in gw],
                "hours_ahead": ahead,
                "percent_of_record": 70.0,
            }
        )

    def outlook(self, hours=48):
        rows = [
            {"iso": iso, "datetime": T("2026-12-25 03:00") + pd.Timedelta(hours=h), "mw": 1000.0 * (i + 1) + h}
            for i, iso in enumerate(MAIN)
            for h in range(hours)
        ]
        extra = {"low_mw": 1.0, "high_mw": 2.0, "percent_of_record": 60.0, "level": "moderate", "temp_f": 40.0}
        return pd.DataFrame(rows).assign(**extra)

    # ── Generation and prices ─────────────────────────────────────────────

    def generation_now(self, iso="all"):
        caiso = {"SUN": -66, "WND": 4370, "NG": 8427, "NUC": 2228, "LHY": 1626, "BAT": 6698}
        beside = (26528, 22238, 2158)
        df = pd.concat(
            [
                generation("caiso", "2026-12-25 01:50", "CAISO, 5-min", beside, **caiso),
                generation("pjm", "2026-12-24 04:00", "EIA hourly", NG=40000, NUC=30000, COL=20000, WND=10000),
            ]
        )
        return df if iso == "all" else df[df["iso"] == iso]

    def fuel_mix(self, iso, hours):
        return generation(iso, "2026-12-24 07:00", "EIA hourly", SUN=-62, NG=9000)

    def renewable_summary(self, iso="all"):
        return fuels.shares(self.generation_now(iso))

    def lmp(self, iso="all"):
        rows = [
            {"datetime": T("2026-12-25 02:00"), "zone": z, "lmp": p, "congestion": -1.0}
            for z, p in (("New York City", 28.154), ("West", 20.0))
        ]
        return prices.table(rows, "nyiso", "real-time, 5-min")

    def day_ahead(self, iso="all"):
        """
        Every place costs a dollar more each hour. New York has two days, and the second is $5 cheaper. In Texas
        tomorrow's prices aren't out yet, and the other markets don't answer.
        """
        places = [("nyiso", 0, "New York City", 30.0), ("nyiso", 0, "West", 10.0), ("ercot", 0, "Houston Hub", 1.5)]
        places += [("nyiso", 1, "New York City", 25.0), ("nyiso", 1, "West", 5.0)]
        rows = {"nyiso": [], "ercot": []}
        for market, day, zone, price in places:
            for number, end in enumerate(day_ahead.hours(market, day_ahead.days(market)[day]), 1):
                rows[market].append({"datetime": end, "zone": zone, "lmp": price + number})
        tables = [prices.table(rows[key], key, "day-ahead, hourly") for key in rows if iso in ("all", key)]
        return pd.concat(tables) if tables else pd.DataFrame(columns=prices.COLUMNS)

    silent_markets = GridPulse.silent_markets

    def missing_key(self, market):
        return ["Make a free account."] if market in ("pjm", "isone") else None

    def state_prices(self, state):
        return self.lmp("nyiso")

    # ── Gas and weather ───────────────────────────────────────────────────

    def henry_hub(self, days=45):
        return pd.DataFrame({"date": pd.date_range(end="2026-12-22", periods=8), "price_mmbtu": [3.0] * 7 + [2.704]})

    def gas_storage(self):
        return {"week_ending": "2026-12-18", "bcf": 3655, "difference_percent": 6.3, "change_bcf": -101, "regions": []}

    def weather(self, every_city=False):
        reading = {"temp_f": 58.1, "feels_like_f": 57.0, "wind_mph": 3.2, "sunlight_w_m2": 0.0}
        where = {"iso": "caiso", "city": "Los Angeles", "datetime": T("2026-12-25 02:00"), "sky": "clear", "icon": "🌙"}
        return pd.DataFrame([{**where, **reading}])

    def weather_forecast(self):
        rows = [("tonight", 49.7, 58.0, 14.6), ("tomorrow", 48.6, 66.2, 9.8)]
        df = pd.DataFrame(rows, columns=["part", "low_f", "high_f", "gust_mph"])
        return df.assign(city="Los Angeles")

    def alerts_in(self, state):
        rows = [("High Wind Warning", ["Knox", "Waldo"], T("2026-12-25 01:00"), T("2026-12-25 15:00"))]
        rows.append(("Flood Watch", ["Penobscot"], T("2026-12-25 05:00"), T("2026-12-26 00:00")))
        df = pd.DataFrame(rows, columns=["event", "areas", "begins", "until"]).assign(tz="America/New_York")
        return df if state == "ME" else df.iloc[:0]

    def alerts_by_state(self):
        storm = {"tz": "America/New_York", "event": "Winter Storm Warning", "why": "snow", "areas": 26, "names": []}
        times = {"begins": T("2026-12-24 22:00"), "until": T("2026-12-25 15:00")}
        return pd.DataFrame([{"state": "MI", **storm, **times}])

    def alerts(self):
        return pd.DataFrame([{"iso": "miso", "event": "Winter Storm Warning", "states": "MI"}])

    # ── Projects and places ───────────────────────────────────────────────

    def queue(self, iso="all", unclear=False, **asked):
        day, none = T("2025-10-08"), pd.NaT
        rows = [
            ("miso", "=J1", "Solar", 200.0, "IA", "Waiting or in study", "Active, Phase 2", day, none),
            ("miso", "J2", "Not stated", 90.0, "", "Waiting or in study", "Active", day, T("2030-05-01")),
            ("ercot", "Big BESS", "Battery", 45.0, "TX", "Agreement signed", "IA", day, T("2027-08-31")),
            ("caiso", "Dry Lake", "Solar + Battery", 150.0, "NV", "Agreement signed", "Executed", day, T("2024-06-01")),
        ]
        names = "iso project technology capacity_mw state status operator_status queue_date online_date".split()
        df = pd.DataFrame(rows, columns=names).assign(county="", source="A list")
        fits = _fits(df, **asked)
        df = df[fits.isna() if unclear else fits.fillna(False)]
        return df if iso in (None, "all") else df[df["iso"] == iso]

    stats = staticmethod(QueueClient.stats)

    def coverage(self):
        return [
            {"iso": "miso", "projects": 2, "as_of": "2026-12-24", "problem": None},
            {"iso": "ercot", "projects": 1, "as_of": "2026-12-01", "problem": None},
            {"iso": "caiso", "projects": 1, "as_of": "2026-12-24", "problem": None},
            {"iso": "pjm", "projects": None, "as_of": None, "problem": "PJM has no public file"},
        ]

    def planned(self, iso="all", **asked):
        plant = {"iso": "pjm", "project": "Big Sun", "technology": "Solar", "capacity_mw": 60.0, "state": "OH"}
        plant |= {"company": "Sun & Co.", "county": "", "plant": 1}
        place = {"status": "Planned", "planned_year": 2028.0, "lat": 40.0, "lon": -83.0, "source": "EIA Form 860M"}
        begun = {"status": "Under construction, more than half done", "planned_year": 2027.0}
        small = {"project": "Small Sun", "capacity_mw": 5.0, "plant": 2}
        df = pd.DataFrame([{**plant, **place}, {**plant, **place, **begun, **small}])
        df["plant_mw"] = df["capacity_mw"]
        df["online_date"] = pd.to_datetime(df["planned_year"].astype(int).astype(str) + "-06-01")
        df = df[_fits(df, **asked).fillna(False)]
        return (df if iso == "all" else df[df["iso"] == iso]).reset_index(drop=True)

    def retail_prices(self, sector="industrial", nation=False):
        columns = ["state", "state_name", "price_cents_kwh", "bill_usd_month", "use_kwh_month"]
        states = [("OH", "Ohio", 17.7, 164, 877), ("OK", "Oklahoma", 14.7, 154, 1107), ("HI", "Hawaii", 49.7, 237, 516)]
        rows = pd.DataFrame([*states, ("CO", "Colorado", 17.0, 116, 697)], columns=columns)
        nothing = dict.fromkeys(["avg_12m_cents_kwh", "delta_pct", "year_before_cents_kwh"], float("nan"))
        if nation:
            rows = rows.head(1).assign(state="US", state_name="United States", price_cents_kwh=18.64)
        return rows.assign(period="2026-10", **nothing)

    def generation_by_year(self, state):
        years = [
            generation(state, f"{y}-12-31", "EIA, a year", COL=9e6 * (2030 - y), WND=1e6 * y) for y in range(2001, 2026)
        ]
        return pd.concat(years, ignore_index=True)

    def state_generation(self):
        return generation("OK", "2026-10-01", "EIA, 12 months", WND=45e6, NG=43e6, COL=7e6, GEO=0)

    def degree_days(self):
        return pd.DataFrame([{"state": "OH", "cooling": 900, "heating": 5000, "until": T("2026-12-22")}])

    def data_centers(self):
        return pd.DataFrame(
            [
                {
                    "state": "OH",
                    "county": "Licking",
                    "lat": 40.1,
                    "lon": -82.6,
                    "data_centers": 9,
                    "floor_million_sqft": 5.1,
                }
            ]
        )

    def signals(self):
        return [{"level": "info", "category": "gas", "iso": None, "headline": "Gas is cheap", "detail": "$2.70"}]
