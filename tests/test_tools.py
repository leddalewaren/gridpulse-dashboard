"""What the agent is told. Each test under "real mistakes" is a wrong answer the first version gave."""

import json

import pandas as pd
import pytest

from gridpulse import GridPulse, day_ahead, fuels, prices, tools
from gridpulse._http import SourceError
from gridpulse._time import to_local
from gridpulse.checks import check
from gridpulse.nws import EVENTS
from gridpulse.nyiso import ZONES
from gridpulse.regions import MAIN, REGIONS
from gridpulse.tools._shared import COVERS, kind_of
from gridpulse.tools.generation import _OWN_HOURS
from tests.grid import NOW, Grid, demand_rows, generation


@pytest.fixture
def use(clock_at):
    clock_at(NOW)
    return lambda name, gp=None, **inputs: json.loads(tools.run(name, inputs, gp or Grid()))


def listed(table):
    """A table with its titles only once as one dict for each row."""
    return [dict(zip(table["columns"], row, strict=True)) for row in table["rows"]]


def by_hour(result):
    return listed(result["hourly_history_mw"])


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

    class Silent(Grid):
        def coverage(self):
            return [{**row, "problem": f"{row['iso']} is down"} for row in Grid.coverage(self)]

    result = use("get_interconnection_queue", Silent(), tech="nuclear")["asked_to_connect"]
    assert result["projects_found"] == 0 and "were not searched" in result["notes"]
    assert result["lists_searched"][-1]["region"] == "PJM" and result["lists_searched"][-1]["problem"] == "pjm is down"
    # Another region's list has another date, and one question about Texas got the wrong one
    lists = use("get_interconnection_queue", iso="ercot")["asked_to_connect"]["lists_searched"]
    assert lists == [{"region": "ERCOT", "projects": 1, "as_of": "2026-12-01"}]


def test_projects_in_a_state_are_counted(use):
    """ "I can't give you a Nevada total", said the agent. The table had 22 projects."""
    result = use("get_interconnection_queue", state="Nevada", tech="battery")["asked_to_connect"]
    assert (result["projects_found"], result["total_gw"]) == (1, 0.15)
    assert "A large part of Nevada is served by NV Energy" in result["notes"] and "cannot_tell" not in result
    assert "whole project" in result["notes"]  # 150 MW is the solar farm with its battery


def test_the_agent_can_ask_for_a_county(use):
    result = use("get_interconnection_queue", state="IA", county="Muscatine")
    assert result["searched_for"] == {"iso": "all", "state": "IA", "county": "Muscatine"}
    assert result["asked_to_connect"]["projects_found"] == 0
    assert result["asked_to_connect"]["cannot_tell"]["projects"] == 2  # the made-up lists name no county
    assert "county" in use("get_interconnection_queue")["asked_to_connect"]["largest"]["columns"]


def test_signed_agreements_are_counted_by_year(use):
    """Of 36 GW of storage with an agreement in Texas, the agent saw 0.6, and nothing of when it is due."""
    result = use("get_interconnection_queue", iso="ercot", tech="battery", status="agreement signed")
    assert result["asked_to_connect"]["by_planned_year"] == [{"year": "2027", "projects": 1, "gw": 0.045}]
    assert "ERCOT lists every project with one technology" in result["asked_to_connect"]["notes"]
    assert "hybrid" not in use("get_interconnection_queue", iso="caiso")["asked_to_connect"]["notes"]


def test_what_is_being_built_stands_apart_from_what_was_asked_for(use):
    result = use("get_interconnection_queue", state="OH")
    assert result["asked_to_connect"]["projects_found"] == 0
    built = result["planned_or_being_built"]
    assert built["by_stage"] == [
        {"stage": "Planned", "plants": 1, "gw": 0.06},
        {"stage": "Under construction", "plants": 1, "gw": 0.005},  # and not 0.0
    ]
    assert [row["plant"] for row in listed(built["largest_being_built"])] == ["Small Sun"]
    assert listed(built["largest_not_begun"])[0]["planned_start"] == "2028-06" and built["smaller_ones_not_listed"] == 0


def test_the_list_of_plants_cannot_show_that_something_is_not_being_built(use):
    """Asked about two plants, the agent said that they aren't being built. They are. EIA's list lags behind."""
    plants = use("get_interconnection_queue", iso="miso")["planned_or_being_built"]
    assert "can't show that something is not being built" in plants["careful"]


def test_a_region_is_not_taken_for_a_state(use):
    """The projects in ERCOT were called all of Texas."""
    assert "El Paso" in use("get_interconnection_queue", iso="ercot")["searched_for"]["covers"]
    assert "covers" not in use("get_interconnection_queue", state="Texas")["searched_for"]


def test_a_region_without_a_list_still_has_its_planned_plants(use):
    """The agent used to say it had nothing on new plants in PJM, whose list was missing for a while."""
    result = use("get_interconnection_queue", iso="BPA", min_mw=50)
    assert "Bonneville's queue is not included" in result["asked_to_connect"]["problem"]
    assert result["planned_or_being_built"]["plants_found"] == 0
    assert result["searched_for"].items() >= {"iso": "bpa", "min_mw": 50}.items()  # or "over 50 MW" counts as made up
    assert use("get_interconnection_queue", iso="PJM")["planned_or_being_built"]["plants_found"] == 2


def test_plants_that_are_not_begun_fill_the_list_when_few_are(use):
    """With at most four of them, the agent could name only four of the five gas plants planned in PJM."""

    class Many(Grid):
        def planned(self, **asked):
            more = [Grid.planned(self).head(1).assign(plant=number) for number in range(3, 43)]
            return pd.concat([Grid.planned(self), *more], ignore_index=True)

    built = use("get_interconnection_queue", Many())["planned_or_being_built"]
    begun, others = listed(built["largest_being_built"]), listed(built["largest_not_begun"])
    assert (built["plants_found"], len(begun), len(others), built["smaller_ones_not_listed"]) == (42, 1, 34, 7)
    assert others[0]["company"] == "Sun & Co." and others[0]["county"] is None


def test_a_plant_that_comes_in_steps(use):
    """Project Matador was put into 2028 with all of its 11.7 GW, and 8.8 of them are due in 2030."""

    class Steps(Grid):
        def planned(self, **asked):
            df = Grid.planned(self).assign(plant=1, plant_mw=65.0, project="Big Sun")
            return pd.concat([df, df.head(1).assign(technology="Battery", capacity_mw=9.0, plant_mw=9.0)])

    built = use("get_interconnection_queue", Steps())["planned_or_being_built"]
    assert built["plants_found"] == 1 and built["total_gw"] == 0.074
    assert built["by_planned_year"] == [
        {"year": "2027", "plants": 1, "gw": 0.005},
        {"year": "2028", "plants": 1, "gw": 0.069},
    ]
    steps = listed(built["these_plants_come_in_steps_with_a_row_for_each_year_and_stage"])
    assert steps == [{"plant": "Big Sun", "technology": "Solar", "all_steps_mw": 65.0}]
    assert not [
        name for name in use("get_interconnection_queue")["planned_or_being_built"] if name.startswith("these_plants")
    ]


def test_projects_whose_list_leaves_out_the_answer_are_named(use):
    unclear = use("get_interconnection_queue", state="IA")["asked_to_connect"]["cannot_tell"]
    assert (unclear["projects"], unclear["gw"], unclear["regions"]) == (1, 0.09, ["MISO"])


def test_one_source_of_new_plants_can_fail_alone(use):
    class Half(Grid):
        def planned(self, **asked):
            raise SourceError("EIA", "did not answer in time")

    class None_(Half):
        def queue(self, **asked):
            raise SourceError("The grid operators' queue lists", "could not be read")

    result = use("get_interconnection_queue", Half())
    assert result["planned_or_being_built"] == {"problem": "EIA did not answer in time"}
    assert result["asked_to_connect"]["projects_found"] == 4
    error = use("get_interconnection_queue", None_())["error"]
    assert "could not be read" in error and "EIA did not answer in time" in error


def test_the_same_words_for_the_whole_country_and_a_clear_no_for_other_countries(use):
    assert use("get_interconnection_queue", iso="us") == use("get_interconnection_queue")
    assert "Unknown state 'Ontario'" in use("get_interconnection_queue", state="Ontario")["error"]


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
    assert r["newest"]["change_from_the_hour_before_mw"] == 100
    assert r["last_3_hours"]["operator_forecast_was_off"] == {
        "hours_compared": 3,
        "average_miss_mw": 1060,
        "average_miss_percent_of_demand": 1.12,
        "average_miss_percent_without_the_usual_gap": 0.49,  # at EIA, PJM's forecast is always 1.6% below demand
        "demand_was_above_it_by_mw_on_average": 1060,  # 94,660 on average, and 93,600 expected
        "demand_was_above_it_by_percent_on_average": 1.1,  # a small model once divided by the demand instead
        "hours_with_demand_above_it": 3,
    }


def test_a_steady_gap_to_the_forecast_is_explained(use):
    """The Midwest's operator had missed by 0.7%, and the agent said 4%, because EIA counts less demand there."""
    pjm, texas = (use("get_demand", iso=iso) for iso in ("pjm", "ercot"))
    assert "1.6% below this demand" in pjm["notes"] and "Only what goes beyond it is a surprise" in pjm["notes"]
    assert pjm["newest"]["above_forecast_percent_beyond_the_usual_gap"] == -0.4
    assert "usual hour" not in texas["notes"] and "beyond" not in str(texas["newest"])
    assert "beyond_the_usual_gap" in use("get_demand", iso="all")["notes"]


def test_misses_in_both_directions_do_not_cancel_out(use):
    """Asked for the mean error of a forecast, the agent had to reckon it from 21 pairs of numbers."""

    class Uneven(Grid):
        def load(self, iso="all", hours=48):
            rows = pd.DataFrame(demand_rows("pjm", 94760.0, 93600.0))
            low = (rows["type"] == "Demand") & (rows["datetime"] == pd.Timestamp("2026-12-25 00:00"))
            return rows.assign(mw=rows["mw"].mask(low, 92000.0))

    off = use("get_demand", Uneven(), iso="pjm", hours=2)["last_2_hours"]["operator_forecast_was_off"]
    assert off["average_miss_mw"] == 1380 and off["demand_was_above_it_by_mw_on_average"] == -220


class Long(Grid):
    def load(self, iso="all", hours=48):
        return pd.DataFrame(demand_rows("pjm", 94760.0, 93600.0, hours=100))


def test_many_hours_are_summed_up_by_day(use):
    """How much did Texas use yesterday? The agent needed eight look-ups for that."""
    r = use("get_demand", Long(), iso="pjm", hours=100)
    assert "hourly" not in r and [(d["day"], d["hours"]) for d in r["days"]] == [
        ("Thu Dec 24", 20),  # not over yet
        ("Wed Dec 23", 24),
        ("Tue Dec 22", 24),
        ("Mon Dec 21", 24),  # of December 20 there are only the last 8 hours, so it is left out
    ]
    wednesday = r["days"][1]
    readings = [94760 - 100 * hours_ago for hours_ago in range(20, 44)]
    assert wednesday["gwh"] == round(sum(readings) / 1000, 1) and wednesday["highest_mw"] == readings[0]
    assert wednesday["highest_in_hour_ending"] == "12:00 AM EST"
    assert wednesday["at_the_newest_readings_hour_mw"] == 94760 - 100 * 24


def test_each_day_says_how_far_off_the_operator_was(use):
    """The agent added up the 24 misses of a day by itself, and was wrong by 143 MW."""
    wednesday = use("get_demand", Long(), iso="pjm", hours=3)["days"][1]
    misses = [94760 - 100 * hours_ago - 93600 for hours_ago in range(20, 44)]
    assert wednesday["operator_forecast_average_miss_mw"] == round(sum(map(abs, misses)) / 24)
    assert wednesday["operator_forecast_demand_was_above_it_by_mw_on_average"] == round(sum(misses) / 24)


def test_a_missing_hour_and_a_changed_clock_are_no_trap(use, clock_at):
    """With an hour missing, the change from "the hour before" covered two. And 6 PM stood beside 7 PM in November."""

    class Gap(Grid):
        def load(self, iso="all", hours=48):
            rows = pd.DataFrame(demand_rows("pjm", 94760.0, 93600.0))
            return rows[rows["datetime"] != pd.Timestamp("2026-12-25 00:00")]

    assert use("get_demand", Gap(), iso="pjm")["newest"]["change_from_the_hour_before_mw"] is None

    class Autumn(Grid):
        def load(self, iso="all", hours=48):
            times = pd.date_range("2026-10-31 05:00", "2026-11-02 23:00", freq="h")  # the clocks go back on Nov 1
            local = [pd.Timestamp(to_local(t, "America/New_York")).hour for t in times]
            return pd.DataFrame({"datetime": times, "iso": "pjm", "type": "Demand", "mw": [1000.0 + h for h in local]})

    clock_at("2026-11-02 23:30")
    days = use("get_demand", Autumn(), iso="pjm")["days"]
    assert [day["hours"] for day in days] == [18, 25, 24]
    assert [day["at_the_newest_readings_hour_mw"] for day in days] == [1018, 1018, 1018]  # 6 PM on all three days


def test_the_days_are_there_for_a_short_question_too(use):
    r = use("get_demand", Long(), iso="pjm", hours=3)
    assert len(r["hourly"]) == 3 and r["days"][1]["hours"] == 24


def test_a_region_says_what_it_covers_and_what_its_record_is(use):
    """Seattle isn't in Bonneville's demand, and EIA's highest hour isn't the operator's all-time peak."""
    r = use("get_demand", iso="ercot")
    assert "90% of Texas" in r["covers"] and "since July 2015" in r["record"]["meaning"]
    assert set(COVERS) == set(MAIN) and "Seattle" in COVERS["bpa"]
    everywhere = use("get_demand", iso="all")
    assert "since July 2015" in everywhere["notes"] and "Seattle" in everywhere["notes"]


class LastYear(Grid):
    """Texas as in the grid of the tests, and on the day that is asked for 40,000 MW and 100 more every hour."""

    def load(self, iso="all", hours=48, start=None, end=None):
        if not start:
            return super().load(iso, hours)
        self.asked = (start, end)
        times = pd.date_range(start, end, freq="h")
        mw = [40000.0 + 100 * n for n in range(len(times))]
        demand, forecast = (pd.DataFrame({"datetime": times, "iso": iso, "type": kind, "mw": mw}) for kind in KINDS)
        return pd.concat([demand, forecast.assign(mw=41000.0)], ignore_index=True)


KINDS = ("Demand", "Day-ahead demand forecast")


def test_a_day_of_last_year_beside_now(use):
    """ "Does Texas use more than last Christmas?" The agent had nothing older than ten days."""
    grid = LastYear()
    r = use("get_demand", grid, iso="ercot", day="2025-12-25")
    assert grid.asked == ("2025-12-25T07", "2025-12-26T06")  # from midnight to midnight in Texas
    day = r["past_day"]
    assert (day["date"], day["holiday"], day["hours"]) == ("Thursday, December 25, 2025", "Christmas", 24)
    assert (day["gwh"], day["highest_mw"], day["highest_in_hour_ending"]) == (987.6, 42300, "12:00 AM CST")
    assert r["hourly_mw"]["columns"] == ["hour_ending", "demand", "operator_forecast", "above_forecast"]
    assert r["hourly_mw"]["rows"][0] == ["1:00 AM CST", 40000, 41000, -1000] and len(r["hourly_mw"]["rows"]) == 24
    beside = r["newest_reading_beside_the_same_hour_that_day"]  # 7 PM, the 19th hour of the day
    assert (beside["time"], beside["newest_mw"], beside["that_day_mw"]) == ("7:00 PM CST on Dec 24", 57885, 41800)
    assert (beside["newest_is_higher_by_mw"], beside["newest_is_higher_by_percent"]) == (16085, 38.5)
    # Midnight to 7 PM on both days. The agent once added up last Christmas by itself, 14 numbers in the answer
    assert r["newest_day_so_far_beside_the_same_hours_that_day"] == {
        "newest_day": "Thursday, December 24",
        "until": "7:00 PM CST",
        "hours_compared": 19,
        "newest_day_gwh": 1082.7,
        "that_day_gwh": 777.1,
        "newest_day_is_higher_by_percent": 39.3,
    }
    same_day = use("get_demand", grid, iso="ercot", day="2026-12-24")
    assert not [name for name in same_day if name.startswith("newest_day_so_far")]
    off = r["operator_forecast_was_off"]  # the agent once added up 24 gaps by itself
    assert (off["hours_compared"], off["average_miss_mw"], off["hours_with_demand_above_it"]) == (24, 608, 13)


@pytest.mark.parametrize(("day", "hours"), [("2026-03-08", 23), ("2026-11-01", 25), ("2026-06-10", 24)])
def test_a_past_day_is_as_long_as_it_was(use, day, hours):
    r = use("get_demand", LastYear(), iso="us48", day=day)
    assert r["past_day"]["hours"] == hours and "holiday" not in r["past_day"]
    assert r["hourly_mw"]["columns"] == ["hour_ending", "demand"]  # the sum of all forecasts often lacks some


@pytest.mark.parametrize(
    ("iso", "day", "words"),
    [
        ("all", "2025-12-25", "one region at a time"),
        ("ercot", "2018-12-31", "from 2019-01-01 until today"),
        ("ercot", "2026-12-25", "until today"),  # it is still the evening of the 24th in Texas
        ("ercot", "last Christmas", "written like 2025-12-25"),
    ],
)
def test_a_day_that_is_not_there_is_refused_in_clear_words(use, iso, day, words):
    assert words in use("get_demand", LastYear(), iso=iso, day=day)["error"]


def test_does_demand_grow(use):
    r = use("get_demand", iso="ercot", by_year=True)
    assert [(row["year"], row["twh"], row["change_percent"]) for row in listed(r["demand_by_year"])] == [
        ("2024", 460.0, None),
        ("2025", 480.0, 4.3),
        ("2026 until December 23", 500.0, 5.0),
    ]
    assert "charging" not in r["notes"] and "charging" in use("get_demand", iso="caiso", by_year=True)["notes"]
    assert "one region at a time" in use("get_demand", iso="all", by_year=True)["error"]


def test_pjms_forecast_is_said_to_have_been_moved(use):
    assert "an hour early" in use("get_demand", iso="pjm")["notes"]
    assert "an hour early" not in use("get_demand", iso="ercot")["notes"]


def test_batteries_are_apart_and_shares_are_worked_out(use):
    caiso = use("get_fuel_mix", iso="caiso")["regions"][0]
    assert caiso["storage_mw"] == {"Battery": 6698} and caiso["total_generation_mw"] == 16651
    assert "Battery" not in [f["fuel"] for f in caiso["by_fuel"]] and caiso["renewable_percent"] == 36.0


def test_storage_has_its_own_name_and_is_not_there_where_nobody_reports_it(use, monkeypatch):
    """California's and Texas's was called "batteries and pumped storage", and the agent said it couldn't tell which."""
    mixed = generation("isone", "2026-12-24 04:00", "EIA hourly", NG=5000, BAT=8, PS=-684)
    none = generation("bpa", "2026-12-25 02:00", "BPA, 5-min", WAT=5000)
    monkeypatch.setattr(Grid, "generation_now", lambda self, iso="all": pd.concat([mixed, none]))
    by_region = {r["region"]: r for r in use("get_fuel_mix", iso="all")["regions"]}
    assert by_region["ISO-NE"]["storage_mw"] == {"Battery": 8, "Pumped Storage": -684}
    assert "storage_mw" not in by_region["BPA"]


def test_demand_net_load_and_imports_are_there_only_where_the_source_has_them(use):
    """The agent subtracted wind at 2:30 from the demand of 1 to 2 AM, and was 700 MW off. Imports were 600 off."""
    regions = {r["region"]: r for r in use("get_fuel_mix", iso="all")["regions"]}
    assert [regions["CAISO"][x] for x in ("demand_mw", "net_load_mw", "net_imports_mw")] == [26528, 22238, 2158]
    assert not {"demand_mw", "net_load_mw", "net_imports_mw"} & set(regions["PJM"])


def test_history_says_where_it_ends_and_whose_it_is(use, monkeypatch):
    r = use("get_fuel_mix", iso="pjm", hours=6)  # up to 2 AM today
    assert by_hour(r)[0]["Solar"] == 0
    assert r["history_notes"].endswith("Source: EIA hourly. The newest hour is 19.1 hours old.")
    # In California that was still yesterday. And if its operator doesn't answer, EIA's numbers there are lower
    notes = use("get_fuel_mix", iso="caiso", hours=6)["history_notes"]
    assert "so today is not in it. CAISO's own hours are missing, and EIA has less solar, wind and batteries" in notes
    own = generation("caiso", "2026-12-25 01:00", "CAISO, hourly averages", (26473, 22201, 2199), SUN=-66, NG=8324)
    monkeypatch.setattr(Grid, "fuel_mix", lambda self, iso, hours: own)
    r = use("get_fuel_mix", iso="caiso", hours=2)
    assert r["history_notes"].endswith("Source: CAISO, hourly averages. The newest hour is 68 minutes old.")
    assert by_hour(r)[0] == {
        "hour_ending": "5:00 PM PST on Dec 24",
        "demand_mw": 26473,
        "net_load_mw": 22201,
        "net_imports_mw": 2199,
        "renewable_percent": 0,
        "Natural Gas": 8324,
        "Solar": 0,
    }


def test_a_history_that_begins_late_says_so(use, monkeypatch):
    """Texas's file begins with yesterday, and nobody should take that for the first hour that was asked for."""
    ends = pd.date_range("2026-12-24 07:00", "2026-12-25 02:00", freq="h")
    past = pd.concat([generation("ercot", t, "ERCOT, hourly averages", WND=9000, NG=9000) for t in ends])
    monkeypatch.setattr(Grid, "generation_now", lambda self, iso="all": past.tail(2))
    monkeypatch.setattr(Grid, "fuel_mix", lambda self, iso, hours: past)
    notes = lambda hours: use("get_fuel_mix", iso="ercot", hours=hours)["history_notes"]
    late = "The oldest is 1:00 AM CST on Dec 24, because ERCOT gives nothing before that."
    assert notes(48).endswith(f"The newest hour is 8 minutes old. {late}") and late not in notes(20)


def test_hours_that_are_missing_in_between_are_named(use, monkeypatch):
    ends = [*pd.date_range("2026-12-24 07:00", "2026-12-24 10:00", freq="h"), pd.Timestamp("2026-12-25 02:00")]
    past = pd.concat([generation("spp", t, "SPP, hourly averages", WND=9000) for t in ends])
    monkeypatch.setattr(Grid, "generation_now", lambda self, iso="all": past.tail(1))
    monkeypatch.setattr(Grid, "fuel_mix", lambda self, iso, hours: past)
    r = use("get_fuel_mix", iso="spp", hours=20)
    assert "nothing for 4:00 AM CST on Dec 24 to 7:00 PM CST on Dec 24, and" in r["history_notes"]
    assert len(by_hour(r)) == 5 and r["daily_gwh"] == []


def test_the_agent_knows_which_operators_publish_their_hours():
    operators = GridPulse(eia_api_key="k").operators
    assert set(_OWN_HOURS) == {key for key, one in operators.items() if hasattr(one, "generation_history")}
    (about,) = [d for d in tools.DEFINITIONS if d["name"] == "get_fuel_mix"]
    minutes_old = about["description"].split("Readings are minutes old")[0]
    assert all(key in minutes_old for key, one in operators.items() if hasattr(one, "generation") and key != "nyiso")


@pytest.mark.parametrize("missing", [SourceError("EIA", "did not answer in time"), None])
def test_the_reading_of_now_stays_when_the_history_is_missing(use, missing):
    class Forgetful(Grid):
        def fuel_mix(self, iso, hours):
            if missing:
                raise missing
            return pd.DataFrame(columns=fuels.COLUMNS)

    r = use("get_fuel_mix", Forgetful(), iso="caiso", hours=24)
    assert r["regions"][0]["total_generation_mw"] == 16651 and "hourly_history_mw" not in r
    assert r["history_notes"].startswith("The hourly history is missing")


def test_the_energy_of_a_whole_day_is_added_up(use, monkeypatch):
    """Asked for the solar energy of a day, the agent gave ten numbers and no sum."""
    ends = pd.date_range("2026-12-23 07:00", "2026-12-24 12:00", freq="h")  # 11 PM on Dec 22 to 4 AM on Dec 24
    past = pd.concat([generation("caiso", t, "CAISO, hourly averages", SUN=500, NG=9000, BAT=-50) for t in ends])
    monkeypatch.setattr(Grid, "fuel_mix", lambda self, iso, hours: past)
    result = use("get_fuel_mix", iso="caiso", hours=48)
    assert listed(result["daily_gwh"]) == [
        {"day": "Wed Dec 23", "hours": 24, "total": 228, "renewable_percent": 5.3, "Natural Gas": 216, "Solar": 12}
    ]
    assert "hourly_history_mw" in result and "these_days_together" not in result


def test_a_week_of_generation_comes_day_by_day(use, monkeypatch):
    """What was wind's share in the last seven days? There were two days at most."""
    ends = pd.date_range("2026-12-21 09:00", "2026-12-24 08:00", freq="h")  # three days in California
    parts = [generation("caiso", t, "CAISO, hourly averages", WND=100 * (t.day - 20), NG=300) for t in ends]
    monkeypatch.setattr(Grid, "fuel_mix", lambda self, iso, hours: pd.concat(parts))
    result = use("get_fuel_mix", iso="caiso", hours=168)
    assert "hourly_history_mw" not in result and [row["day"] for row in listed(result["daily_gwh"])] == [
        "Mon Dec 21",
        "Tue Dec 22",
        "Wed Dec 23",
    ]
    week = result["these_days_together"]
    assert (week["days"], week["total_gwh"], week["percent_by_fuel"]["Wind"]) == (3, 38.7, 44.2)


def test_the_renewable_share_of_an_earlier_hour_is_worked_out_too(use, monkeypatch):
    """The agent reckoned it from eight numbers itself. It was right, but the check couldn't follow."""
    hour = generation(
        "caiso", "2026-12-23 21:00", "EIA hourly", SUN=16182, WND=1773, WAT=731, NG=5256, NUC=2231, BAT=-900
    )
    monkeypatch.setattr(Grid, "fuel_mix", lambda self, iso, hours: hour)
    row = by_hour(use("get_fuel_mix", iso="caiso", hours=6))[0]
    assert row["renewable_percent"] == round(100 * (16182 + 1773 + 731) / (16182 + 1773 + 731 + 5256 + 2231), 1) == 71.4


def test_prices_come_with_average_spread_and_kind(use):
    m = use("get_lmp", iso="nyiso")["markets"][0]
    assert (m["average_price"], m["spread"], m["kind"], m["age"]) == (24.07, 8.15, "real-time, 5-min", "8 minutes old")
    assert m["zones"][0] == {"zone": "New York City", "price": 28.15, "congestion": -1.0}


def test_a_price_comes_with_the_parts_its_market_publishes(use, monkeypatch):
    """The agent said that New York publishes no losses, and that nobody can tell what part of a Texan spread is
    congestion."""
    parts = {"energy": 5.9, "congestion": 11.28, "loss": 0.52}
    row = {"datetime": pd.Timestamp("2026-12-25 02:00"), "zone": "New York City", "lmp": 17.7}
    monkeypatch.setattr(Grid, "lmp", lambda self, iso: prices.table([{**row, **parts}], iso, "real-time, 5-min"))
    (market,) = use("get_lmp", iso="nyiso")["markets"]
    assert market["zones"] == [{"zone": "New York City", "price": 17.7, **parts}] and "zones_note" not in market
    monkeypatch.setattr(Grid, "lmp", lambda self, iso: prices.table([row], iso, "real-time, 15-min"))
    (market,) = use("get_lmp", iso="ercot")["markets"]
    assert market["zones"] == [{"zone": "New York City", "price": 17.7}] and "is congestion" in market["zones_note"]


def test_the_gap_between_two_zones_is_taken_apart(use, monkeypatch):
    """Asked why two hubs differ, the agent gave the losses the wrong sign."""
    dear = {"zone": "Dear", "lmp": 30.0, "energy": 25.0, "congestion": 5.5, "loss": -0.5}
    cheap = {"zone": "Cheap", "lmp": 20.0, "energy": 25.0, "congestion": -6.0, "loss": 1.0}
    rows = [{"datetime": pd.Timestamp("2026-12-25 02:00"), **zone} for zone in (dear, cheap)]
    monkeypatch.setattr(Grid, "lmp", lambda self, iso: prices.table(rows, "miso", "real-time, 5-min"))
    for iso in ("miso", "all"):
        (market,) = use("get_lmp", iso=iso)["markets"]
        assert market["spread"] == 10
        assert market["spread_is_made_of"] == {"energy_usd": 0.0, "congestion_usd": 11.5, "loss_usd": -1.5}


def test_californias_carbon_market_is_a_part_of_its_price(use, monkeypatch):
    """A third of the price was in none of the parts, and the agent had to find out by itself what it is."""
    row = {"zone": "NP15", "lmp": 40.27, "energy": 28.15, "congestion": 0.35, "loss": -0.41}
    rows = [{"datetime": pd.Timestamp("2026-12-25 02:00"), **row}]
    monkeypatch.setattr(Grid, "lmp", lambda self, iso: prices.table(rows, "caiso", "real-time, 5-min"))
    (market,) = use("get_lmp", iso="caiso")["markets"]
    assert market["zones"][0]["greenhouse_gas"] == 12.18 and "carbon market" in market["zones_note"]
    (one_of_all,) = use("get_lmp", iso="all")["markets"]  # for "why does power cost more in California?"
    assert one_of_all["average_is_made_of"]["greenhouse_gas_usd"] == 12.18 and "zones" not in one_of_all
    result = [json.dumps(market)]
    assert check("Of the $40.27/MWh, $12.18 is for carbon.", result)["unsourced"] == []


def test_a_market_without_parts_has_no_empty_ones(use, monkeypatch):
    rows = [
        {"datetime": pd.Timestamp("2026-12-25 02:00"), "zone": zone, "lmp": p} for zone, p in (("A", 9.0), ("B", 5.0))
    ]
    monkeypatch.setattr(Grid, "lmp", lambda self, iso: prices.table(rows, "ercot", "real-time, 15-min"))
    market = use("get_lmp", iso="ercot")["markets"][0]
    assert "spread_is_made_of" not in market and "average_is_made_of" not in market


def test_comparing_markets_names_the_ones_that_are_missing_and_why(use):
    missing = use("get_lmp", iso="all")["missing"]
    assert "no prices from PJM and ISO-NE: that needs a free account" in missing
    assert "No answer from CAISO, ERCOT, MISO, SPP right now." in missing


def test_a_visitor_is_not_told_to_edit_files(use):
    """Someone who asked for a price got instructions for the .env file."""
    error = use("get_lmp", iso="pjm")["error"]
    assert error == "This copy of GridPulse has no prices from PJM: that needs a free account, and none is set up here."


def test_the_forecast_peak_lies_in_the_future_and_the_error_is_stated(use):
    r = use("get_ai_forecast")
    assert r["peak"]["demand_gw"] == 520 and r["low"]["demand_gw"] < 505 and len(r["hourly"]) == 36
    assert r["peak"]["hour_ending"] == "5:00 PM EST on Dec 25" and "off by" in r["usual_error"]
    assert [row["hours_from_now"] for row in r["hourly"]] == list(range(36))  # one model took the last row for "in 5 h"
    assert len({x["region"] for x in r["peak_by_region"]}) == 8
    assert all(0 < x["usual_error_percent"] < 10 for x in r["peak_by_region"])  # it once said there were none
    assert "Christmas" in r["usual_error"]


def test_a_forecast_for_one_region_and_for_one_without(use):
    assert use("get_ai_forecast", iso="Texas")["covers"].startswith("Demand in ERCOT (Texas)")
    assert "no forecast for Tennessee Valley Authority" in use("get_ai_forecast", iso="tva")["error"]


def test_a_forecast_that_measures_something_else_is_left_out(use):
    # SPP's published forecast is 10% off all year, which once read like "demand is far below what was expected"
    r = use("get_demand", iso="spp")
    assert r["newest"]["operator_forecast_mw"] is None and r["operator_forecast_ahead"] == []
    assert "10% apart" in r["notes"]
    rows = {x["region"]: x["against_operator_forecast"] for x in use("get_demand", iso="all")["regions"]}
    assert rows["PJM"]["above_forecast_mw"] == 1160 and rows["ERCOT"]["above_forecast_mw"] == -215
    assert "can't be compared" in rows["SPP"]


def test_a_forecast_that_is_not_out_yet_is_no_reason_to_give_up(use):
    """After midnight EIA has no forecasts for the new day. The agent said that none could be compared."""

    class AfterMidnight(Grid):
        def load(self, iso="all", hours=48):
            df = super().load(iso, hours)
            late = (df["type"] != "Demand") & (df["datetime"] > pd.Timestamp("2026-12-24 22:00"))
            return df[~late & ~((df["type"] != "Demand") & (df["iso"] == "ercot"))]

    result = use("get_demand", AfterMidnight(), iso="all")
    rows = {x["region"]: x["against_operator_forecast"] for x in result["regions"]}
    assert rows["PJM"] == {
        "above_forecast_mw": 860,
        "above_forecast_percent": 0.9,
        "above_forecast_percent_beyond_the_usual_gap": -0.7,
        "in_the_hour_ending": "5:00 PM EST on Dec 24",
    }
    assert rows["ERCOT"] == "no forecast for the last 24 hours"
    assert [x["region"] for x in result["furthest_above_and_below_the_operators_forecast"]] == ["PJM", "PJM"]
    assert "yet" in use("get_demand", AfterMidnight(), iso="pjm")["notes"]


def test_a_state_has_a_price_a_bill_and_a_year_of_power(use):
    """The agent sent someone to Oklahoma for its low price. Homes there use so much that the bill is higher."""
    for name in ("OK", "oklahoma"):
        state = use("get_state_profile", state=name)
        assert state["price"]["cents_per_kwh"] == 14.7 and state["price"]["states_with_a_higher_price"] == 3
        customer = state["average_customer_per_month"]
        assert (customer["bill_usd"], customer["use_kwh"], customer["states_with_a_higher_bill"]) == (154, 1107, 2)
        made = state["power_plants"]
        assert made["months"] == "November 2025 to October 2026" and made["twh"] == 95.0
        assert made["percent_by_fuel"] == {"Wind": 47.4, "Natural Gas": 45.3, "Coal": 7.4}
        assert made["wind_and_solar_percent"] == 47.4
    everywhere = use("get_state_profile")
    assert everywhere["age"] == "from October 2026" and "price" not in everywhere
    assert list(everywhere["most_expensive_cents_per_kwh"])[0] == "Hawaii"
    assert everywhere["cheapest_cents_per_kwh"]["Oklahoma"] == 14.7
    assert list(everywhere["lowest_average_bills_usd_per_month"])[0] == "Colorado"
    assert "Unknown state 'Toronto'" in use("get_state_profile", state="Toronto")["error"]


def test_a_state_keeps_its_price_when_the_plants_are_missing(use):
    class Silent(Grid):
        def state_generation(self):
            raise SourceError("EIA", "did not answer in time")

    state = use("get_state_profile", Silent(), state="OK")
    assert state["price"]["cents_per_kwh"] == 14.7 and state["power_plants"] == "missing right now"
    assert use("get_state_profile", state="HI")["power_plants"] == "missing right now"


def test_is_the_grid_getting_greener(use):
    """There was one year, so nobody could tell."""
    nation = use("get_state_profile", state="US")
    assert nation["state"] == "United States" and nation["price"]["cents_per_kwh"] == 18.64
    years = listed(nation["power_plants_by_year"])
    assert [row["year"] for row in years] == [2005, 2010, 2015, 2020, 2021, 2022, 2023, 2024, 2025]
    assert (years[0]["coal_percent"], years[0]["wind_percent"], years[0]["renewable_percent"]) == (10.1, 89.9, 89.9)
    assert years[-1]["coal_percent"] < years[0]["coal_percent"] and years[-1]["nuclear_percent"] == 0
    assert all(row["wind_and_solar_percent"] == row["wind_percent"] for row in years)  # no solar in this one

    class Silent(Grid):
        def generation_by_year(self, state):
            raise SourceError("EIA", "did not answer in time")

    assert use("get_state_profile", Silent(), state="OK")["power_plants_by_year"] == "missing right now"


def test_which_region_is_closest_to_its_record(use):
    result = use("get_demand", iso="all")
    assert result["closest_to_its_record"]["of_the_eight_main_regions"] == {"region": "SPP", "percent_of_record": 64.7}
    assert list(result["percent_of_record_in_order"]) == ["SPP", "ERCOT", "PJM"]
    # Five of the eight have no reading here, and a sum of three would look like a drop
    assert result["sums_of_the_newest_hours_mw"]["the_eight_main_regions"] is None

    class Whole(Grid):
        def load(self, iso="all", hours=48):
            return pd.DataFrame([row for key in REGIONS for row in demand_rows(key, 1000.0, 1100.0)])

    sums = use("get_demand", Whole(), iso="all")["sums_of_the_newest_hours_mw"]
    assert sums == {"the_seven_markets": 7000, "the_eight_main_regions": 8000, "the_ten_utilities": 10000}


def test_a_region_says_what_it_is(use):
    """Bonneville is a federal agency. A small model once called it the ISO with the highest renewable share."""
    result = use("get_renewable_summary")
    rows = result["regions_now"] + result["regions_with_old_readings_only"]
    assert {r["region"]: r["kind"] for r in rows} == {"CAISO": "ISO market", "PJM": "ISO market"}
    assert [kind_of(key) for key in ("bpa", "tva")] == [
        "federal agency outside the markets",
        "utility outside the markets",
    ]
    assert result["highest"] == result["highest_of_the_seven_markets"]
    assert list(result["co2_lbs_per_mwh_now_lowest_first"]) == ["CAISO"]  # PJM's reading is from yesterday


def test_the_source_of_demand_is_named_correctly(use):
    notes = {key: use("get_demand", iso=key)["notes"] for key in ("pjm", "us48")}
    assert "Source: EIA, hourly. " in notes["pjm"] and "California's batteries" in notes["us48"]


def test_a_solar_farm_at_night_makes_nothing(use):
    """It reads -66 MW, which is its own use. A small model took that for charging."""
    result = use("get_fuel_mix", iso="caiso", hours=3)
    fuels = {row["fuel"]: row["mw"] for row in result["regions"][0]["by_fuel"]}
    assert fuels["Solar"] == 0 and fuels["Natural Gas"] == 8427
    assert by_hour(result)[0]["Solar"] == 0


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
        "age": "a daily price, 2 days old",  # it is still December 24 in the East
    }


def test_prices_say_first_that_they_are_not_typical(use):
    """A warning at the end wasn't enough: a small model called the newest price typical, three times out of three."""
    first, *_ = use("get_lmp", iso="nyiso").items()
    assert first[0] == "what_this_is" and "typical" in first[1]


# ── Day-ahead prices ─────────────────────────────────────────────────────────


def test_what_was_settled_for_today_and_tomorrow(use):
    """ "Will prices go up tonight?" and "what does power cost tomorrow evening?" had no answer."""
    r = use("get_day_ahead_prices", iso="nyiso")  # it is 9:08 PM on December 24 in New York
    assert list(r)[0] == "what_this_is" and "no forecast of the real-time price" in r["what_this_is"]
    today, tomorrow = r["today"], r["tomorrow"]
    # In the first hour the two places cost $31 and $11, and a dollar more in each of the 23 hours after it
    assert (today["day"], today["average_price"]) == ("Thu Dec 24", 21 + 23 / 2)
    assert today["cheapest_hour"] == {"hour_ending": "1:00 AM EST", "price": 21}
    assert today["most_expensive_hour"] == {"hour_ending": "12:00 AM EST", "price": 44}
    assert today["average_price_by_zone"] == {"New York City": 42.5, "West": 22.5}
    by_hour = today["prices_by_hour"]  # also the hours that are over, for "the average of the day so far"
    assert by_hour["columns"] == ["hour_ending", "average", "New York City", "West"] and len(by_hour["rows"]) == 24
    assert by_hour["rows"][0] == ["1:00 AM EST", 21, 31, 11] and by_hour["rows"][-1] == ["12:00 AM EST", 44, 54, 34]
    assert (tomorrow["day"], tomorrow["average_price"]) == ("Fri Dec 25", 27.5)
    assert len(tomorrow["prices_by_hour"]["rows"]) == 24
    assert tomorrow["prices_by_hour"]["rows"][17] == ["6:00 PM EST", 33, 43, 23]


def test_the_newest_price_stands_beside_the_one_settled_for_its_hour(use):
    now = use("get_day_ahead_prices", iso="nyiso")["newest_real_time_price"]
    assert (now["real_time_price"], now["time"]) == (24.07, "9:00 PM EST on Dec 24")  # the last minutes of that hour
    assert now["day_ahead_price_for_that_hour"] == (51 + 31) / 2 and now["real_time_is_higher_by_usd"] == -16.93


@pytest.mark.parametrize(
    "when, words",
    [
        ("2026-12-24 05:00", "is from an hour that is not in these two days"),  # just before midnight on the 23rd
        (SourceError("NYISO", "did not answer in time"), "Missing: NYISO did not answer in time"),
    ],
)
def test_a_missing_comparison_has_a_reason(use, monkeypatch, when, words):
    def lmp(self, iso):
        if isinstance(when, Exception):
            raise when
        return prices.table([{"datetime": pd.Timestamp(when), "zone": "West", "lmp": 9.0}], iso, "real-time, 5-min")

    monkeypatch.setattr(Grid, "lmp", lmp)
    r = use("get_day_ahead_prices", iso="nyiso")
    assert words in r["newest_real_time_price"] and r["today"]["average_price"] == 32.5


def test_prices_that_are_not_out_yet_come_with_the_time_they_usually_do(use):
    r = use("get_day_ahead_prices", iso="ercot")
    assert r["today"]["average_price"] == 14 and r["tomorrow"] == (
        "GridPulse has no prices for Fri Dec 25 yet. They usually come out on Thu Dec 24 between 12:30 and 1:00 PM "
        "Central time. Later than that, the source is late or didn't answer"
    )


def test_one_place_can_be_asked_for_by_name(use):
    """New York City is one of eleven zones, and without its name only the extremes are listed by hour."""
    r = use("get_day_ahead_prices", iso="nyiso", zone="new york")
    assert r["zone"] == "New York City" and r["today"]["average_price"] == 42.5
    assert r["today"]["prices_by_hour"]["columns"] == ["hour_ending", "New York City"]
    assert r["newest_real_time_price"]["real_time_is_higher_by_usd"] == round(28.15 - 51, 2)
    error = use("get_day_ahead_prices", iso="nyiso", zone="Zone J")["error"]
    assert error == "Choose one of these zones: New York City, West"


class Auctions(Grid):
    """The same prices in many places: one dollar more for each place and for each hour."""

    zones = []

    def day_ahead(self, iso="all"):
        rows = [
            {"datetime": end, "zone": zone, "lmp": 10.01 + place + hour}
            for day in day_ahead.days(iso)
            for hour, end in enumerate(day_ahead.hours(iso, day))
            for place, zone in enumerate(self.zones)
        ]
        return prices.table(rows, iso, "day-ahead, hourly")


def test_many_zones_are_summed_up_and_the_result_stays_short(use, clock_at, monkeypatch):
    clock_at("2026-12-24 14:35")  # when New York's prices come out and the list of the coming hours is longest
    monkeypatch.setattr(Auctions, "zones", list(ZONES.values()))
    r = use("get_day_ahead_prices", Auctions(), iso="nyiso")
    table = r["today"]["prices_by_hour"]
    assert table["columns"] == ["hour_ending", "average", "highest", "highest_zone", "lowest", "lowest_zone"]
    assert table["rows"][9] == ["10:00 AM EST", 24.01, 29.01, "Long Island", 19.01, "West (Buffalo)"]
    assert len(r["today"]["average_price_by_zone"]) == 11 and len(json.dumps(r)) < 6000


def test_the_rocky_mountains_have_their_own_column_and_no_say_in_the_average(use, monkeypatch):
    monkeypatch.setattr(Auctions, "zones", ["North Hub", "South Hub", prices.SPP_WEST])
    r = use("get_day_ahead_prices", Auctions(), iso="spp")
    table = r["tomorrow"]["prices_by_hour"]
    assert dict(zip(table["columns"], table["rows"][0], strict=True)) == {
        "hour_ending": "1:00 AM CST",
        "average": 10.51,
        prices.SPP_WEST: 12.01,
        "South Hub": 11.01,
        "North Hub": 10.01,
    }
    assert "market of its own" in r["notes"]
    alone = use("get_day_ahead_prices", Auctions(), iso="spp", zone="Rockies")
    assert alone["tomorrow"]["cheapest_hour"]["price"] == 12.01


def test_the_midwest_says_when_its_day_begins(use, monkeypatch):
    monkeypatch.setattr(Auctions, "zones", ["Illinois Hub", "Texas Hub"])
    r = use("get_day_ahead_prices", Auctions(), iso="miso")
    assert r["tomorrow"]["cheapest_hour"]["hour_ending"] == "12:00 AM CST"  # its first hour is from 11 PM to midnight
    assert "11 PM Central time in winter" in r["notes"]


def test_the_hour_that_comes_twice_has_two_names(use, clock_at, monkeypatch):
    clock_at("2026-11-01 04:30")  # 12:30 AM in New York, on the night when the clocks go back
    monkeypatch.setattr(Auctions, "zones", ["New York City", "West"])
    rows = use("get_day_ahead_prices", Auctions(), iso="nyiso")["today"]["prices_by_hour"]["rows"]
    assert [row[0] for row in rows[:3]] == ["1:00 AM EDT", "1:00 AM EST", "2:00 AM EST"] and len(rows) == 25


def test_the_markets_side_by_side_and_the_ones_that_are_missing(use):
    r = use("get_day_ahead_prices")
    texas, new_york = r["markets"]
    assert new_york["market"] == "NYISO" and new_york["tomorrow"]["average_price"] == 27.5
    assert texas["place"] == "Texas" and "between 12:30 and 1:00 PM" in texas["tomorrow"]
    assert "prices_by_hour" not in new_york["today"]
    assert "wants an account" in r["missing"] and "No answer from CAISO, MISO, ISO-NE, SPP right now" in r["missing"]


def test_pjms_day_ahead_prices_are_said_to_be_missing_and_where_to_look(use):
    assert "dataviewer.pjm.com" in use("get_day_ahead_prices", iso="PJM")["error"]


def test_the_check_follows_an_answer_about_tomorrow(use):
    results = [json.dumps(use("get_day_ahead_prices", iso="nyiso"))]
    honest = (
        "No. In New York (NYISO), power was settled at $32.50/MWh on average for today and $27.50 for tomorrow, $5.00 "
        "less. Tomorrow evening it costs $33.00 in the hour ending 6 PM, and in New York City $43.00. Right now "
        "real-time power is at $24.07, which is $16.93 below the $41.00 that was settled for this hour.\n\n"
        "| Hour ending | Average | New York City |\n|---|---|---|\n| 10 PM EST | $42.00 | $52.00 |"
    )
    assert check(honest, results)["unsourced"] == []
    assert check("Tomorrow evening it costs $36.40/MWh.", results)["unsourced"] == ["$36.40/MWh"]


# ── Weather ──────────────────────────────────────────────────────────────────


def city(result, name):
    return next(row for row in result["cities"] if row["city"] == name)


def test_a_ranking_names_the_regions_that_sent_nothing(use):
    assert "No reading from ERCOT, MISO, NYISO, ISO-NE, SPP, BPA" in use("get_fuel_mix", iso="all")["missing"]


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
        tz="America/Los_Angeles", event="Winter Storm Warning", why="snow", names=[["Coast", "Hills"], [], []]
    )
    table[["begins", "until"]] = table[["begins", "until"]].apply(pd.to_datetime)
    monkeypatch.setattr(Grid, "alerts_by_state", lambda self: table)
    (warning,) = use("get_weather")["weather_warnings_without_floods_and_advisories"]
    assert warning == {
        "warning": "Winter Storm Warning",
        "why_it_matters": "snow",
        "only_in": {
            "Oregon": "2 areas (Coast, Hills), from 1:00 AM PST on Dec 25 until 10:00 PM PST on Dec 25",
            "Washington": "1 area until 10:00 AM PST on Dec 25",
        },
    }


def test_the_alerts_of_one_state_come_with_their_places_and_times(use):
    """Someone in Bangor asked about their flood, and the agent only knew of the wind in the next county."""
    result = use("get_weather", state="Maine")
    assert listed(result["weather_warnings"]) == [
        {"alert": "High Wind Warning", "in": "Knox, Waldo", "from": "now", "until": "10:00 AM EST on Dec 25"},
        {
            "alert": "Flood Watch",
            "in": "Penobscot",
            "from": "12:00 AM EST on Dec 25",
            "until": "7:00 PM EST on Dec 25",
        },
    ]
    assert "also floods" in result["warnings_cover"] and "None of GridPulse" in result["cities"]
    assert use("get_weather", state="Iowa")["weather_warnings"] == "None in Iowa right now"
    everywhere = use("get_weather")
    assert "warmest" in everywhere and "Ask with a state" in everywhere["warnings_cover"]


def test_one_state_has_only_its_own_cities(use):
    result = use("get_weather", state="ca")
    assert [row["city"] for row in result["cities"]] == ["Los Angeles, CA"] and "warmest" not in result
    assert "Unknown state 'Bavaria'" in use("get_weather", state="Bavaria")["error"]


def test_no_warnings_says_which_ones_were_looked_for(use, monkeypatch):
    """Houston was under a freeze warning, and the tool said there was none. It had never asked for that kind."""
    nothing = Grid().alerts_by_state().iloc[:0]
    monkeypatch.setattr(Grid, "alerts_by_state", lambda self: nothing)
    result = use("get_weather")
    assert result["weather_warnings_without_floods_and_advisories"] == []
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
    assert "not measured" in result["notes"]  # the CO2. Someone in carbon accounting took it for a measurement


def test_missing_numbers_become_null_and_the_text_is_valid_json(use):
    assert use("get_interconnection_queue")["asked_to_connect"]["largest"]["rows"][0][-1] is None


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


def test_the_names_and_their_descriptions():
    assert [tool["name"] for tool in tools.DEFINITIONS] == [
        "get_demand",
        "get_ai_forecast",
        "get_lmp",
        "get_day_ahead_prices",
        "get_state_profile",
        "get_fuel_mix",
        "get_renewable_summary",
        "get_weather",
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

    days = {d["day"]: d["lowest_mw"] for d in use("get_demand", Night(), iso="pjm", hours=60)["days"]}
    assert days["Wed Dec 23"] == 50000 and days["Thu Dec 24"] > 80000
