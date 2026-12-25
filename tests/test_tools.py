"""What the agent is told. Each test under "real mistakes" is a wrong answer the first version gave."""

import json

import pandas as pd
import pytest

from gridpulse import prices, tools
from gridpulse._http import SourceError
from gridpulse.nws import EVENTS
from tests.grid import NOW, Grid, demand_rows, generation


@pytest.fixture
def use(clock_at):
    clock_at(NOW)
    return lambda name, gp=None, **inputs: json.loads(tools.run(name, inputs, gp or Grid()))


# ── Real mistakes ────────────────────────────────────────────────────────────


def test_demand_starts_from_the_newest_hour_and_says_how_old_it_is(use):
    newest = use("get_demand", iso="PJM", hours=12)["newest"]
    assert (
        newest["demand_mw"] == 94760 and newest["age"] == "68 minutes old" and newest["time"] == "8:00 PM EST on Dec 24"
    )


def test_wind_that_is_a_day_old_is_marked_as_a_day_old(use):
    pjm = use("get_fuel_mix", iso="pjm")["regions"][0]
    assert pjm["age"] == "22.1 hours old" and pjm["source"] == "EIA hourly"


def test_times_are_on_the_regions_own_clock_with_the_zone_named(use):
    caiso = use("get_fuel_mix", iso="caiso")["regions"][0]
    assert caiso["time"] == "5:50 PM PST on Dec 24" and caiso["time_utc"] == "2026-12-25T01:50:00Z"


def test_sunlight_is_a_real_reading_now(use):
    assert use("get_weather")["cities"][0]["sunlight_w_m2"] == 0


def test_an_empty_queue_search_does_not_read_like_all_is_well(use):
    result = use("get_interconnection_queue", tech="nuclear")
    assert result["projects_found"] == 0 and "were not searched" in result["notes"]
    assert {"region": "PJM", "problem": "PJM has no public file"} in result["lists_searched"]
    # Another region's list has another date, and one question about Texas got the wrong one
    assert [r["region"] for r in use("get_interconnection_queue", iso="pjm")["lists_searched"]] == ["PJM"]


def test_the_national_total_is_given_in_gigawatts_and_not_left_to_adding_up(use):
    total = use("get_demand", iso="all")["lower_48_total"]
    assert total["demand_gw"] == 511.1 and total["percent_of_record"] == 67.1


# ── The rest ─────────────────────────────────────────────────────────────────


def test_demand_for_one_region(use):
    r = use("get_demand", iso="ercot", hours=5)
    assert (
        len(r["hourly"]) == 5 and r["hourly"][-1]["demand_mw"] == 57885 and r["last_5_hours"]["lowest"]["mw"] == 57485
    )
    assert r["newest"]["percent_of_record"] == 63.6 and len(r["operator_forecast_ahead"]) == 5


def test_the_gap_to_the_forecast_is_worked_out(use):
    r = use("get_demand", iso="pjm", hours=3)  # 94,760, 94,660 and 94,560 MW against 93,600
    assert r["newest"]["above_forecast_mw"] == 1160 and r["newest"]["above_forecast_percent"] == 1.2
    summary = r["last_3_hours"]
    assert summary["average_above_operator_forecast_mw"] == 1060 and summary["hours_above_operator_forecast"] == 3


def test_many_hours_are_summed_up_by_day(use):
    class Long(Grid):
        def load(self, iso="all", hours=48):
            return pd.DataFrame(demand_rows("pjm", 94760.0, 93600.0, hours=100))

    r = use("get_demand", Long(), iso="pjm", hours=100)
    assert "hourly" not in r and [d["hours"] for d in r["daily"]] == [8, 24, 24, 24, 20]


def test_batteries_are_apart_and_shares_are_worked_out(use):
    caiso = use("get_fuel_mix", iso="caiso")["regions"][0]
    assert caiso["batteries_and_pumped_storage_mw"] == 6698 and caiso["total_generation_mw"] == 16651
    assert "Battery" not in [f["fuel"] for f in caiso["by_fuel"]] and caiso["renewable_percent"] == 36.0


def test_history_says_where_it_ends(use):
    r = use("get_fuel_mix", iso="caiso", hours=6)
    assert r["hourly_history_mw"][0]["Solar"] == 0 and "19.1 hours old" in r["history_notes"]


def test_the_renewable_share_of_an_earlier_hour_is_worked_out_too(use, monkeypatch):
    """The agent reckoned it from eight numbers itself. It was right, but the check couldn't follow."""
    hour = generation(
        "caiso", "2026-12-23 21:00", "EIA hourly", SUN=16182, WND=1773, WAT=731, NG=5256, NUC=2231, BAT=-900
    )
    monkeypatch.setattr(Grid, "fuel_mix", lambda self, iso, hours: hour)
    row = use("get_fuel_mix", iso="caiso", hours=6)["hourly_history_mw"][0]
    assert row["renewable_percent"] == round(100 * (16182 + 1773 + 731) / (16182 + 1773 + 731 + 5256 + 2231), 1) == 71.4


def test_prices_come_with_average_spread_and_kind(use):
    m = use("get_lmp", iso="nyiso")["markets"][0]
    assert (m["average_price"], m["spread"], m["kind"], m["age"]) == (24.07, 8.15, "real-time, 5-min", "8 minutes old")
    assert m["zones"][0] == {"zone": "New York City", "price": 28.15, "congestion": -1.0}


def test_comparing_markets_names_the_ones_that_are_missing(use):
    assert "CAISO, ERCOT, MISO, PJM, ISO-NE, SPP" in use("get_lmp", iso="all")["missing"].replace("No price from ", "")


def test_the_forecast_peak_lies_in_the_future_and_the_error_is_stated(use):
    r = use("get_ai_forecast")
    assert r["peak"]["demand_gw"] == 520 and r["low"]["demand_gw"] < 505 and len(r["hourly"]) == 36
    assert r["peak"]["hour_ending"] == "5:00 PM EST on Dec 25" and "off by" in r["usual_error"]
    assert len({x["region"] for x in r["peak_by_region"]}) == 8


def test_a_forecast_for_one_region_and_for_one_without(use):
    assert use("get_ai_forecast", iso="Texas")["covers"].startswith("Demand in ERCOT (Texas)")
    assert "no forecast for Tennessee Valley Authority" in use("get_ai_forecast", iso="tva")["error"]


def test_a_forecast_that_measures_something_else_is_left_out(use):
    # SPP's published forecast is 10% off all year, which once read like "demand is far below what was expected"
    r = use("get_demand", iso="spp")
    assert r["newest"]["operator_forecast_mw"] is None and r["operator_forecast_ahead"] == []
    assert "10% apart" in r["notes"]
    rows = {x["region"]: x["operator_forecast_mw"] for x in use("get_demand", iso="all")["regions"]}
    assert rows == {"PJM": 93600, "ERCOT": 58100, "SPP": None}


def test_demand_against_the_forecast_is_worked_out_in_percent_too(use):
    """A small model once divided by the demand instead of the forecast."""
    last = use("get_demand", iso="pjm", hours=3)["last_3_hours"]
    assert last["average_above_operator_forecast_mw"] == 1060  # 94,660 on average, and 93,600 expected
    assert last["average_above_operator_forecast_percent"] == 1.1


def test_which_region_is_closest_to_its_record(use):
    result = use("get_demand", iso="all")
    assert result["closest_to_its_record"]["of_the_eight_main_regions"] == {"region": "SPP", "percent_of_record": 64.7}


def test_a_region_says_what_it_is(use):
    """Bonneville is a federal agency. A small model once called it the ISO with the highest renewable share."""
    result = use("get_renewable_summary")
    rows = result["regions_now"] + result["regions_with_old_readings_only"]
    assert {r["region"]: r["kind"] for r in rows} == {"CAISO": "ISO market", "PJM": "ISO market"}
    assert [tools._kind(key) for key in ("bpa", "tva")] == ["federal agency, no market", "utility, no market"]
    assert result["highest"] == result["highest_of_the_seven_markets"]


def test_the_source_of_demand_is_named_correctly(use):
    notes = {key: use("get_demand", iso=key)["notes"] for key in ("pjm", "us48")}
    assert notes["pjm"].endswith("Source: EIA, hourly.") and "California's batteries" in notes["us48"]


def test_a_solar_farm_at_night_makes_nothing(use):
    """It reads -66 MW, which is its own use. A small model took that for charging."""
    result = use("get_fuel_mix", iso="caiso", hours=3)
    fuels = {row["fuel"]: row["mw"] for row in result["regions"][0]["by_fuel"]}
    assert fuels["Solar"] == 0 and fuels["Natural Gas"] == 8427
    assert result["hourly_history_mw"][0]["Solar"] == 0


def test_a_city_has_its_own_clock(use, monkeypatch):
    """Chicago belongs to PJM, which keeps Eastern time."""
    here = Grid().weather().assign(iso="pjm", city="Chicago")
    monkeypatch.setattr(Grid, "weather", lambda self, every_city=False: here)
    assert city(use("get_weather"), "Chicago, IL")["time"] == "8:00 PM CST on Dec 24"


def test_a_forecast_says_where_it_ends(use):
    result = use("get_ai_forecast", iso="us48")
    assert result["forecast_ends"] == result["hourly"][-1]["hour_ending"]
    assert "hours 25 to 48" in result["usual_error"]


def test_the_rocky_mountains_are_not_in_the_average_of_the_plains(use):
    class Plains(Grid):
        def lmp(self, iso="all"):
            hubs = ((prices.SPP_WEST, 18.2), ("North Hub", 12.0), ("South Hub", 6.0))
            rows = [{"datetime": pd.Timestamp("2026-12-25 02:00"), "zone": z, "lmp": p} for z, p in hubs]
            return prices.table(rows, "spp", "real-time, 5-min")

    (market,) = use("get_lmp", Plains(), iso="spp")["markets"]
    assert (market["average_price"], market["spread"], market["highest"]["zone"]) == (9, 6, "North Hub")
    assert len(market["zones"]) == 3 and "market of its own" in market["zones_note"]


def test_prices_bring_the_gas_price_with_its_day(use):
    assert use("get_lmp", iso="all")["natural_gas"] == {
        "henry_hub_usd_per_mmbtu": 2.70,
        "day": "2026-12-22",
        "age": "a daily price, 3 days old",
    }


def test_prices_say_first_that_they_are_not_typical(use):
    """A warning at the end wasn't enough: a small model called the newest price typical, three times out of three."""
    first, *_ = use("get_lmp", iso="nyiso").items()
    assert first[0] == "what_this_is" and "typical" in first[1]


# ── Weather ──────────────────────────────────────────────────────────────────


def city(result, name):
    return next(row for row in result["cities"] if row["city"] == name)


def test_the_warmest_and_the_coldest_city_are_named(use):
    result = use("get_weather")
    assert result["warmest"] == result["coldest"] == {"city": "Los Angeles, CA", "temperature_f": 58.1}
    assert result["age"] == "8 minutes old"


def test_every_city_has_a_tonight_and_a_tomorrow_and_the_hours_are_named(use):
    """There was nothing about Houston tonight, and what there was about Boston ended at half past five."""
    result = use("get_weather")
    here = city(result, "Los Angeles, CA")
    assert (here["tonight"], here["tomorrow"]) == ("50 to 58°F, gusts to 15 mph", "49 to 66°F, gusts to 10 mph")
    assert "tonight from 6 PM to 6 AM" in result["forecast"] and "today" not in here  # it is over there


def test_a_city_with_a_grid_area_of_its_own_is_not_in_the_demand_around_it(use, monkeypatch):
    """Seattle passed for a part of Bonneville's demand, and Portland too."""
    west = [Grid().weather().assign(city=name) for name in ("Seattle", "Portland", "Riverside")]
    monkeypatch.setattr(Grid, "weather", lambda self, every_city=False: pd.concat(west))
    regions = {row["city"]: row["region"] for row in use("get_weather")["cities"]}
    assert regions["Seattle, WA"] == regions["Portland, OR"] == "BPA area, but not in its demand"
    assert regions["Los Angeles, CA"] == "CAISO area, but not in its demand" and regions["Riverside, CA"] == "CAISO"


def test_each_state_has_its_own_warning(use, monkeypatch):
    storms = [("OR", 2, "2026-12-25 09:00", "2026-12-26 06:00"), ("WA", 1, "2026-12-24 21:00", "2026-12-25 18:00")]
    storms.append(("AK", 3, "2026-12-24 21:00", "2026-12-25 18:00"))
    table = pd.DataFrame(storms, columns=["state", "areas", "begins", "until"]).assign(
        tz="America/Los_Angeles", event="Winter Storm Warning", why="snow"
    )
    table[["begins", "until"]] = table[["begins", "until"]].apply(pd.to_datetime)
    monkeypatch.setattr(Grid, "alerts_by_state", lambda self: table)
    (warning,) = use("get_weather")["weather_warnings"]
    assert warning == {
        "warning": "Winter Storm Warning",
        "why_it_matters": "snow",
        "only_in": {
            "Oregon": "2 areas, from 1:00 AM PST on Dec 25 until 10:00 PM PST on Dec 25",
            "Washington": "1 area until 10:00 AM PST on Dec 25",
        },
    }


def test_no_warnings_says_which_ones_were_looked_for(use, monkeypatch):
    """Houston was under a freeze warning, and the tool said there was none. It had never asked for that kind."""
    nothing = Grid().alerts_by_state().iloc[:0]
    monkeypatch.setattr(Grid, "alerts_by_state", lambda self: nothing)
    result = use("get_weather")
    assert result["weather_warnings"] == []
    assert all(event.rsplit(" ", 1)[0].lower() in result["warnings_cover"] for event in EVENTS)
    assert "Floods, advisories, Alaska and Hawaii are not in here" in result["warnings_cover"]


@pytest.mark.parametrize(
    "broken, field, words",
    [
        ("weather", "weather_now", "Missing: Open-Meteo did not answer in time"),
        ("weather_forecast", "forecast", "Missing: Open-Meteo did not answer in time"),
        ("alerts_by_state", "weather_warnings", "Unknown: Open-Meteo did not answer in time"),
    ],
)
def test_a_source_that_fails_costs_only_its_own_part_and_never_reads_like_none(use, monkeypatch, broken, field, words):
    def fail(self, **kwargs):
        raise SourceError("Open-Meteo", "did not answer in time")

    monkeypatch.setattr(Grid, broken, fail)
    result = use("get_weather")
    assert result[field] == words and "error" not in result
    assert result["cities"] and ("warnings_cover" in result) == (broken != "alerts_by_state")
    for name in ("weather", "weather_forecast", "alerts_by_state"):
        monkeypatch.setattr(Grid, name, fail)
    assert use("get_weather") == {"error": "Open-Meteo did not answer in time"}


@pytest.mark.parametrize("name", [tool["name"] for tool in tools.DEFINITIONS])
def test_no_tool_has_a_fault_of_its_own(use, name):
    assert "error" not in use(name, **({"iso": "pjm"} if name == "get_demand" else {}))


def test_a_ranking_keeps_old_readings_apart(use):
    """In one list, a small model presented PJM's share from the day before as the present."""
    result = use("get_renewable_summary")
    ages = {name: {r["region"]: r["age"] for r in result[name]} for name in result if name.startswith("regions")}
    assert ages == {
        "regions_now": {"CAISO": "18 minutes old"},
        "regions_with_old_readings_only": {"PJM": "22.1 hours old"},
    }
    assert result["highest"]["region"] == "CAISO"
    assert use("get_renewable_summary", iso="pjm")["highest"]["region"] == "PJM"  # better an old one than none


def test_missing_numbers_become_null_and_the_text_is_valid_json(use):
    assert use("get_interconnection_queue")["largest"][0]["planned_online"] is None


@pytest.mark.parametrize(
    "trouble, words",
    [
        (SourceError("EIA", "did not answer in time"), "EIA did not answer in time"),
        (KeyError("secret-looking-detail"), "fault in GridPulse"),
    ],
)
def test_trouble_is_reported_in_safe_words(use, trouble, words):
    class Broken(Grid):
        def load(self, **kwargs):
            raise trouble

    error = use("get_demand", Broken(), iso="pjm")["error"]
    assert words in error and "secret" not in error


def test_nonsense_from_the_model_is_answered_and_not_fatal(use):
    assert "Unknown region 'Ohio'" in use("get_demand", iso="Ohio")["error"]
    assert "no tool called" in use("get_outages")["error"]
    assert use("get_demand", iso="pjm", hours="many", colour="red")["newest"]["demand_mw"] == 94760


def test_the_seven_names_and_their_descriptions():
    assert [tool["name"] for tool in tools.DEFINITIONS] == [
        "get_demand",
        "get_ai_forecast",
        "get_lmp",
        "get_fuel_mix",
        "get_weather",
        "get_renewable_summary",
        "get_interconnection_queue",
    ]
    assert all(len(t["description"]) > 150 and t["input_schema"]["type"] == "object" for t in tools.DEFINITIONS)


def test_the_whole_country_has_a_fuel_mix(use):
    class Country(Grid):
        def generation_now(self, iso="all"):
            assert iso == "us48"
            return generation("us48", "2026-12-24 04:00", "EIA hourly", NG=180000, NUC=95000, WND=60000)

    mix = use("get_fuel_mix", Country(), iso="us48")["regions"][0]
    assert mix["region"] == "Lower 48" and mix["total_generation_mw"] == 335000


def test_the_hour_that_ends_at_midnight_belongs_to_the_day_before(use):
    class Night(Grid):
        def load(self, iso="all", hours=48):
            low = pd.Timestamp("2026-12-24 05:00")  # midnight in the East, so the last hour of December 23
            rows = pd.DataFrame(demand_rows("pjm", 94760.0, 93600.0, hours=60))
            return rows.assign(mw=rows["mw"].where(rows["datetime"] != low, 50000.0))

    days = {d["day"]: d["lowest_mw"] for d in use("get_demand", Night(), iso="pjm", hours=60)["daily"]}
    assert days["Wed Dec 23"] == 50000 and days["Thu Dec 24"] > 80000
