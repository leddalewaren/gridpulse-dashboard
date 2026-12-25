"""The demand forecast, on a made-up region whose demand follows known rules."""

import numpy as np
import pandas as pd
import pytest

from gridpulse import demand_model, holidays
from gridpulse._cache import Cache
from gridpulse._http import SourceError
from gridpulse.forecasting import ForecastEngine
from gridpulse.regions import MAIN, REGIONS

HOUR, DAY = pd.Timedelta(hours=1), pd.Timedelta(days=1)
NOW = pd.Timestamp("2026-07-15 16:00")  # a Wednesday, 9 AM in Los Angeles
ZONE = "America/Los_Angeles"


def world(now=NOW, days=70, holidays=()):
    """Demand and weather by hour, up to three days after `now`. People use less on days off and more in the heat."""
    times = pd.date_range(now - days * DAY, now + 3 * DAY, freq="h")
    local = (times - HOUR / 2).tz_localize("UTC").tz_convert(ZONE)
    day = np.arange(len(times)) // 24
    temp = 72 + 14 * np.sin((local.hour - 9) / 24 * 2 * np.pi) + 6 * np.sin(day / 3)
    off = (local.day_of_week >= 5) | np.isin(local.strftime("%m-%d"), holidays)
    mw = 20_000 * (1 + 0.15 * np.sin((local.hour - 10) / 24 * 2 * np.pi)) * np.where(off, 0.9, 1.0)
    mw = mw * (1 + 0.012 * np.clip(temp - 65, 0, None))
    sun = np.clip(900 * np.sin((local.hour - 6) / 12 * np.pi), 0, None)
    table = lambda values: pd.DataFrame({"caiso": np.asarray(values, float)}, index=times)
    return table(mw)["caiso"], table(temp), table(sun)


def predict(demand, temps, sun, now=NOW):
    return demand_model.forecast(demand[:now], temps, sun, ZONE, now + 2 * DAY)


def off_by(forecast, truth):
    return ((forecast / truth.reindex(forecast.index) - 1) * 100).abs()


def test_it_learns_hours_days_and_heat():
    now = pd.Timestamp("2026-07-17 04:00")  # Thursday evening, so a workday and a Saturday are ahead
    demand, temps, sun = world(now)
    forecast = predict(demand, temps, sun, now)
    assert len(forecast) == 48 and forecast.index[0] == now + HOUR
    two_days_before = demand.shift(48).reindex(forecast.index)
    assert off_by(forecast, demand).mean() < 1 < 3 < off_by(two_days_before, demand).mean()


def test_a_holiday_counts_as_a_day_off():
    now = pd.Timestamp("2026-07-02 16:00")  # July 4 is a Saturday in 2026, so Friday the 3rd is the day off
    demand, temps, sun = world(now, holidays=("07-03",))
    forecast = predict(demand, temps, sun, now)
    friday = forecast["2026-07-03 08:00":"2026-07-04 06:00"]
    assert off_by(friday, demand).mean() < 4  # it would be 11 without the calendar


def test_columbus_day_is_a_workday_and_labor_day_is_not():
    off = holidays.is_day_off(pd.DatetimeIndex(["2026-10-12", "2026-11-11", "2026-02-16", "2026-09-07", "2026-11-26"]))
    assert off.tolist() == [False, False, False, True, True]


def test_a_holiday_on_a_weekend_is_made_up_for():
    days = ["2026-07-03", "2026-07-04", "2027-07-05", "2027-12-24", "2027-12-31", "2028-01-03"]
    assert holidays.is_day_off(pd.DatetimeIndex(days)).tolist() == [True, True, True, True, True, False]


def test_the_special_days_fall_where_they_should():
    dates = {name: f"{day:%m-%d}" for name, day in holidays.special_days(2026).items()}
    assert dates["Thanksgiving"] == "11-26" and dates["Good Friday"] == "04-03" and dates["Easter"] == "04-05"
    assert set(dates) == set(holidays.stored_curves()) and all(len(c) == 24 for c in holidays.stored_curves().values())


def test_what_past_years_taught_about_christmas_is_used():
    now = pd.Timestamp("2026-12-24 16:00")
    demand, temps, sun = world(now)
    plain = demand_model.forecast(demand[:now], temps, sun, ZONE, now + 2 * DAY, curves={})
    difference = predict(demand, temps, sun, now) / plain - 1
    evening = difference["2026-12-26 02:00"]  # 6 PM on Christmas Day in Los Angeles
    assert -0.10 < evening < -0.04
    # Many people are still off the next morning. Without a curve of its own, December 26 came out 3% too high
    assert -0.07 < difference["2026-12-26 16:00"] < -0.03


def test_a_heat_wave_in_the_weather_forecast_raises_demand():
    demand, temps, sun = world()
    hotter = temps.copy()
    hotter[NOW + HOUR :] += 15
    assert (predict(demand, hotter, sun) > predict(demand, temps, sun)).all()


def test_nothing_after_now_can_leak_in():
    demand, temps, sun = world()
    changed = demand.copy()
    changed[NOW + HOUR :] = 99_999
    pd.testing.assert_series_equal(predict(demand, temps, sun), predict(changed, temps, sun))


def test_a_miss_of_the_last_hours_is_carried_on_and_fades():
    demand, temps, sun = world()
    usual = predict(demand, temps, sun)
    higher = demand.copy()
    higher[NOW - 2 * HOUR : NOW] *= 1.05  # something the formula can't know about
    lift = (predict(higher, temps, sun) / usual - 1) * 100
    assert 3.5 < lift.iloc[0] < 5.5 and lift.iloc[0] > lift.iloc[6] > lift.iloc[14]
    assert abs(lift.iloc[14:20]).max() < 1.2 and 0.5 < lift.iloc[23] < 3  # part of it returns at the same hour


def test_gaps_in_the_data_do_no_harm():
    demand, temps, sun = world()
    holes = demand.copy()
    holes[NOW - 9 * DAY : NOW - 7 * DAY] = np.nan
    holes[NOW - 30 * HOUR] = 0  # a bad reading, not a power cut
    temps[NOW - 5 * DAY : NOW - 5 * DAY + 3 * HOUR] = np.nan
    assert off_by(predict(holes, temps, sun), demand).mean() < 2


def test_too_little_to_go_on_is_said_and_not_guessed():
    demand, temps, sun = world()
    with pytest.raises(ValueError, match="14 days"):
        predict(demand[NOW - 10 * DAY :], temps, sun)
    with pytest.raises(ValueError, match="weather"):
        predict(demand, temps[: NOW + 20 * HOUR], sun)


# ── What the backtest found ──────────────────────────────────────────────────


def test_every_series_has_a_measured_error():
    for key in (*MAIN, "us48"):
        row = demand_model.backtest()["regions"][key]
        assert 0 < row["error_day_1"] <= row["error_day_2"], key
        assert row["error_day_1"] < row["yesterday_day_1"] and row["error_day_2"] < row["yesterday_day_2"], key
        assert row["error_day_1"] < row["range_80_day_1"] and abs(row["bias"]) < 1.5, key


def test_operators_forecasts_that_measure_something_else_are_known():
    assert demand_model.operator_gap("ercot") is None and demand_model.operator_gap("spp") > 5
    assert demand_model.operator_gap("nowhere") is None


def test_a_steady_gap_is_not_a_bad_forecast():
    """
    GridPulse said that it beats the operators in the Midwest and in the whole country. The Midwest's operator counts 2%
    more demand than EIA does, and the national sum of forecasts often lacked one of them.
    """
    assert demand_model.usual_gap("miso") > 1.5 and demand_model.usual_gap("nyiso") < -1.5
    assert demand_model.usual_gap("ercot") == demand_model.usual_gap("nowhere") == 0
    assert "2.2% above this demand" in demand_model.gap_in_words("miso")
    assert demand_model.gap_in_words("ercot") == demand_model.gap_in_words("spp") == ""  # Texas has none, SPP 10%
    for key in ("miso", "us48"):
        row = demand_model.backtest()["regions"][key]
        assert row["operators_day_1"] < row["operators_as_listed_day_1"] and "better on the first day" in (
            demand_model.typical_error(key)
        )
    assert "operator" not in demand_model.typical_error("spp")


def test_the_range_is_wider_on_the_second_day_and_careful_where_nothing_was_measured():
    assert demand_model.likely_range("us48", 20) < demand_model.likely_range("us48", 30)
    assert demand_model.likely_range("tva", 20) == 0.1
    assert demand_model.typical_error("tva") == "The error of this forecast has not been measured."
    assert "%" in demand_model.typical_error("us48")


# ── The engine ───────────────────────────────────────────────────────────────


class Sources:
    """EIA and the weather service in one. Texas has no weather, and New York has hardly any demand."""

    def __init__(self):
        demand, temps, sun = world()
        cities = [key for key in MAIN if key != "ercot"]
        self.demand = pd.DataFrame({key: demand for key in (*MAIN, "us48")})[: NOW - HOUR]
        self.demand.loc[: NOW - 5 * DAY, "nyiso"] = np.nan
        self.weather = tuple(pd.DataFrame({key: table["caiso"] for key in cities}) for table in (temps, sun))
        self.asked = 0

    def demand_history(self, days):
        self.asked += 1
        return self.demand

    def model_weather(self, days):
        return self.weather


@pytest.fixture
def engine(clock_at):
    clock_at(f"{NOW + pd.Timedelta(minutes=20)}")

    def make():
        sources = Sources()
        return ForecastEngine(sources, sources), sources

    return make


def test_the_nation_uses_the_weather_outside_the_main_regions_too(engine):
    """Florida gets much colder tomorrow. The regions' forecasts must not change, and the nation's must."""
    before, sources = engine()
    first = {key: before.demand_forecast(iso=key)["gw"].sum() for key in ("us48", "caiso")}
    temps, sun = sources.weather
    cold = (temps["caiso"] - 25).where(temps.index > NOW, temps["caiso"])
    sources.weather = temps.assign(florida=cold), sun.assign(florida=sun["caiso"])
    Cache.clear_all()
    after = {key: before.demand_forecast(iso=key)["gw"].sum() for key in first}
    assert after["caiso"] == first["caiso"] and after["us48"] != first["us48"]


def test_demand_forecast_ends_where_it_was_asked_to(engine):
    forecast = engine()[0].demand_forecast(hours=24, iso="caiso")
    assert forecast["hours_ahead"].max() <= 24 and len(forecast) == 25
    assert (forecast["low_gw"] < forecast["gw"]).all() and (forecast["gw"] < forecast["high_gw"]).all()


def test_the_outlook_has_only_hours_to_come_and_leaves_out_what_it_cannot_know(engine):
    outlook = engine()[0].outlook()
    assert set(outlook["iso"]) == set(MAIN) - {"ercot", "nyiso"}
    assert outlook["datetime"].min() == NOW + HOUR and outlook["datetime"].max() == NOW + 48 * HOUR
    row = outlook[outlook["iso"] == "caiso"].iloc[0]
    assert row["percent_of_record"] == round(row["mw"] / REGIONS["caiso"].record_mw * 100, 1)
    assert outlook["temp_f"].notna().all()


def test_an_hour_that_has_passed_since_the_forecast_was_made_is_over(engine, clock_at):
    """After three hours of sleep, the stored forecast began with three hours that were over."""
    forecast, sources = engine()
    forecast.outlook()
    clock_at(f"{NOW + pd.Timedelta(hours=3, minutes=20)}")
    assert forecast.outlook()["datetime"].min() == NOW + 4 * HOUR and sources.asked == 1
    ahead = forecast.demand_forecast(iso="caiso").set_index("datetime")["hours_ahead"]
    assert ahead[NOW + 4 * HOUR] == pytest.approx(2 / 3)


def test_the_work_is_done_once(engine):
    forecast, sources = engine()
    forecast.outlook(), forecast.demand_forecast(), forecast.demand_forecast(iso="pjm")
    assert sources.asked == 1


def test_no_data_at_all_is_an_error_with_words(engine):
    forecast, sources = engine()
    sources.demand = sources.demand[NOW - 3 * DAY :]
    with pytest.raises(SourceError, match="too little recent data"):
        forecast.outlook()
