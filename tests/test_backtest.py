"""The replay of past days: it must not know anything that nobody knew at that hour."""

import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridpulse import demand_model
from gridpulse.regions import CITIES, EVERYWHERE, GROUPS, MAIN, REGIONS


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


backtest = script("backtest")
HOUR, DAY = pd.Timedelta(hours=1), pd.Timedelta(days=1)
T = pd.Timestamp


@pytest.mark.parametrize(
    "now, last",
    [  # in Eastern time: when it is, and the last hour with a forecast for New England, the Midwest and California
        ("2026-12-15 15:00", ("2026-12-15 05:00", "2026-12-15 05:00", "2026-12-15 08:00")),  # 10 AM: nothing new yet
        ("2026-12-15 16:00", ("2026-12-16 05:00", "2026-12-16 05:00", "2026-12-16 08:00")),  # 11 AM
        ("2026-12-16 06:00", ("2026-12-16 05:00", "2026-12-16 05:00", "2026-12-16 08:00")),  # 1 AM, still the 15th
        ("2026-07-15 14:00", ("2026-07-15 04:00", "2026-07-15 05:00", "2026-07-15 07:00")),  # 10 AM in summer
        ("2026-07-15 15:00", ("2026-07-16 04:00", "2026-07-16 05:00", "2026-07-16 07:00")),  # 11 AM in summer
        ("2026-11-01 15:00", ("2026-11-01 04:00", "2026-11-01 05:00", "2026-11-01 07:00")),  # the clocks changed: 10 AM
        ("2026-11-01 16:00", ("2026-11-02 05:00", "2026-11-02 05:00", "2026-11-02 08:00")),
        ("2026-03-08 15:00", ("2026-03-09 04:00", "2026-03-09 05:00", "2026-03-09 07:00")),  # and in spring: 11 AM
    ],
)
def test_the_operators_forecasts_come_at_eleven_and_end_at_their_own_midnight(now, last):
    times = pd.date_range(T(now) - 3 * DAY, T(now) + 3 * DAY, freq="h")
    seen = backtest.published(pd.DataFrame(1.0, times, ["isone", "miso", "caiso"]), T(now))
    assert tuple(f"{seen[key].last_valid_index():%Y-%m-%d %H:%M}" for key in seen) == last


def known(key, times, now):
    """The same rule in other words: an hour's forecast is there from 11 AM Eastern of the day the hour belongs to."""
    clock = "Etc/GMT+5" if key == "miso" else EVERYWHERE[key].tz
    days = (times - HOUR).tz_localize("UTC").tz_convert(clock).strftime("%Y-%m-%d")
    return np.array([T(f"{day} 11:00", tz="America/New_York") <= now.tz_localize("UTC") for day in days])


@pytest.mark.parametrize("day", ["2026-12-15", "2026-07-15", "2026-11-01", "2026-03-08"])
def test_no_region_has_a_forecast_before_its_time(day):
    for now in pd.date_range(day, periods=30, freq="h"):
        times = pd.date_range(now - 2 * DAY, now + 3 * DAY, freq="h")
        seen = backtest.published(pd.DataFrame(1.0, times, list(EVERYWHERE)), now).reindex(times)
        for key in EVERYWHERE:
            assert (seen[key].notna().to_numpy() == known(key, times, now)).all(), (key, now)


def test_every_hour_has_the_newest_weather_that_was_out():
    """A run of the weather model counts from seven hours after its start."""
    now = T("2026-12-15 20:00")
    times = pd.date_range(now - 10 * DAY, now + 3 * DAY, freq="h")
    weather = {("temps", lead): pd.DataFrame({"pjm": i}, times) for i, lead in enumerate(backtest.LEADS)}
    seen = backtest.as_seen(weather, "temps", now)["pjm"]
    assert seen.index.equals(times[times <= now + 65 * HOUR])  # every hour once
    for days, newest in enumerate((now - 7 * HOUR, now + 17 * HOUR, now + 41 * HOUR, now + 65 * HOUR)):
        assert seen[seen == days].index[-1] == newest


def test_the_archive_is_asked_for_every_day_once_and_for_the_same_weather(web):
    """The page and the replay must use the same weather model, and the same sunlight on a roof."""
    start, end = T("2025-10-12"), T("2026-12-23")

    def answer(request):
        asked = dict(request.url.params)
        hours = pd.date_range(asked["start_date"], T(asked["end_date"]) + 23 * HOUR, freq="h")
        level = 1000 * ("irradiance" in asked["hourly"].split(",")[0])
        names = asked["hourly"].split(",")
        assert names[:4] == ["temperature_2m"] + [f"temperature_2m_previous_day{days}" for days in (1, 2, 3)]
        rows = {name: [level + 100 * i + float(asked["latitude"])] * len(hours) for i, name in enumerate(names)}
        return {"hourly": {"time": [f"{hour:%Y-%m-%dT%H:%M}" for hour in hours], **rows}}

    web.on("previous-runs-api.open-meteo.com", answer)
    weather = backtest.read_weather(start, end)
    asked = [dict(request.url.params) for request in web.asked("previous-runs-api")]
    assert {params["models"] for params in asked} == {"ecmwf_aifs025_single"}
    assert {(params["tilt"], params["azimuth"]) for params in asked} == {("25", "0")}
    assert len({(params["latitude"], params["longitude"]) for params in asked}) == 54
    boston = sorted((p["start_date"], p["end_date"]) for p in asked if p["latitude"] == "42.36")
    days = [day for first, last in boston for day in pd.date_range(first, last)]
    assert days == list(pd.date_range(start, end))
    order = [("temps", lead) for lead in backtest.LEADS] + [("sun", lead) for lead in backtest.LEADS]
    north = sum(city.lat for city in CITIES["bpa"]) / len(CITIES["bpa"])
    for i, key in enumerate(order):
        assert weather[key]["bpa"].tolist() == pytest.approx([north + 100 * i] * (24 * len(days)))


def test_the_special_days_are_learned_with_the_same_sunlight(web):
    hours = [f"2026-12-20T{hour:02}:00" for hour in range(24)]
    web.on(
        "archive-api.open-meteo.com",
        lambda r: {"hourly": dict.fromkeys(r.url.params["hourly"].split(","), 1.0) | {"time": hours}},
    )
    temps, sun = script("holidays").read_weather(T("2026-12-20"))
    asked = [dict(request.url.params) for request in web.asked("archive-api")]
    assert {(p["hourly"], p["tilt"], p["azimuth"]) for p in asked} == {
        ("temperature_2m,global_tilted_irradiance", "25", "0")
    }
    assert set(temps) == set(sun) == set(MAIN) - {"caiso"}


def country(now, days=70):
    """Made-up demand, forecasts and weather for all regions, from 70 days before `now` to three days after."""
    times = pd.date_range(now - days * DAY, now + 3 * DAY, freq="h")
    clock, day = np.asarray(times.hour), np.arange(len(times)) / 24
    temps = pd.DataFrame(
        {key: 55 + 2 * i + 12 * np.sin(clock / 24 * 2 * np.pi) for i, key in enumerate((*MAIN, *GROUPS))}, times
    )
    mw = {
        key: (5000 + 500 * i) * (1 + 0.1 * np.sin((clock - i) / 24 * 2 * np.pi) + 0.02 * np.sin(day / 3 + i))
        for i, key in enumerate(REGIONS)
    }
    demand = pd.DataFrame(mw, times)
    demand["us48"] = 1.15 * demand.sum(axis=1)
    weather = {(name, lead): temps for name in backtest.MODEL_VALUES for lead in backtest.LEADS}
    return demand, demand * 1.01, weather


@pytest.mark.parametrize("now", ["2026-12-15 13:00", "2026-12-15 20:00", "2026-07-15 04:00"])
def test_absurd_numbers_in_everything_unknown_change_no_forecast(now, monkeypatch):
    now, seen = T(now), []
    demand, operators, weather = country(now)
    everywhere = demand_model.everywhere
    monkeypatch.setattr(demand_model, "everywhere", lambda *args: seen.append(everywhere(*args)) or seen[-1])
    backtest.replay((now, demand, operators, weather))

    demand, operators = demand.copy(), operators.copy()
    demand.loc[now - HOUR :] = 1.0  # the newest known hour is two hours old
    for key in operators:
        operators.loc[~known(key, operators.index, now), key] = 1.0
    # What was out by `now`: a run of the weather model comes seven hours after its start
    wrong = {key: table.copy() for key, table in weather.items()}
    for (_, lead), table in wrong.items():
        table.loc[now + {"known": -6, "day1": 18, "day2": 42, "day3": 66}[lead] * HOUR :] = 999.0
    backtest.replay((now, demand, operators, wrong))
    assert set(seen[0]) == {*MAIN, "us48"}
    for key in seen[0]:
        pd.testing.assert_series_equal(seen[0][key], seen[1][key])


def test_hours_without_a_real_reading_are_no_truth():
    """The national total holds an estimate then, often the operator's own forecast."""
    now = T("2026-12-15 20:00")
    demand, operators, weather = country(now)
    demand.loc[now + 3 * HOUR : now + 5 * HOUR, "spp"] = np.nan
    rows = pd.DataFrame(backtest.replay((now, demand, operators, weather)))
    count = rows.groupby("iso")["ours"].count()
    assert count["us48"] == count["spp"] == 45 and count["pjm"] == 48
    assert set(rows["iso"]) == {*MAIN, "us48"} <= set(EVERYWHERE)


def test_moments_without_weather_are_left_out_and_not_counted(monkeypatch, tmp_path):
    """Open-Meteo's archive has gaps. Two weeks in April 2026 lack the sunlight that was forecast three days before."""
    end = T("2026-12-20")
    demand, operators, weather = country(end, days=440)
    weather["sun", "day3"] = weather["sun", "day3"].copy()
    weather["sun", "day3"].loc["2026-04-17":"2026-07-30"] = np.nan
    demand.loc["2026-11-01":"2026-11-07", "spp"] = np.nan  # so the country has no real total on November 3
    monkeypatch.setattr(backtest, "read_demand", lambda first, last: (demand, operators))
    monkeypatch.setattr(backtest, "read_weather", lambda first, last: weather)
    monkeypatch.setattr(backtest, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(demand_model, "STORED", tmp_path / "backtest.json")
    monkeypatch.setattr(sys, "argv", ["backtest.py", "--moments", "8", "--end", "2026-12-20"])
    backtest.main()
    found = json.loads((tmp_path / "backtest.json").read_text())
    # The four moments are on January 26, April 30, August 1 and November 3
    assert (found["moments"], found["from"], found["to"]) == (3, "Jan 26, 2026", "Nov 3, 2026")
    assert set(found["regions"]) == {*MAIN, "us48"} and found["regions"]["us48"]["error_day_1"] < 3
    count = {key: row["moments"] for key, row in found["regions"].items()}
    assert count == dict.fromkeys(MAIN, 3) | {"spp": 2, "us48": 2}
    monkeypatch.setattr(demand_model, "backtest", lambda: found)
    assert "on 2 moments" in demand_model.typical_error("us48") and "on 3 moments" in demand_model.typical_error("pjm")
    # Any other period, such as a summer that nobody looked at before
    monkeypatch.setattr(sys, "argv", ["backtest.py", "--moments", "2", "--begin", "2026-08-01", "--end", "2026-12-20"])
    backtest.main()
    assert json.loads((tmp_path / "backtest.json").read_text())["from"] == "Oct 10, 2026"


def test_yesterday_may_copy_an_estimate():
    """Otherwise "the same as yesterday" would look eleven days back when the Great Plains fall silent."""
    now = T("2026-12-15 20:00")
    demand, operators, weather = country(now)
    demand.loc[now - 5 * DAY : now, "spp"] = np.nan
    rows = pd.DataFrame(backtest.replay((now, demand, operators, weather)))
    first = rows[(rows["iso"] == "us48") & (rows["ahead"] == 10)].iloc[0]
    hour = now + 10 * HOUR
    assert first["yesterday"] == pytest.approx((demand["us48"][hour - DAY] / demand["us48"][hour] - 1) * 100)


def test_the_operators_gap_is_learned_from_the_past_only():
    now = T("2026-12-15 20:00")
    demand, operators, _ = country(now)
    operators = operators.mul(1 + 0.001 * np.arange(len(operators)) / 24, axis=0)  # the gap grows from day to day
    changed = demand.copy()
    changed.loc[now - HOUR :] *= 1.3
    for key in ("pjm", "us48"):
        ahead = slice(now + HOUR, now + 48 * HOUR)
        before, after = (
            backtest._theirs(key, now, table, operators)["operators"]
            * (table[key] - (table["soco"] if key == "us48" else 0))[ahead]
            for table in (demand, changed)
        )
        pd.testing.assert_series_equal(before, after)


def test_southern_companys_rewritten_forecasts_are_not_used():
    now = T("2026-12-15 20:00")
    demand, operators, weather = country(now)
    temps, sun = (backtest.as_seen(weather, name, now) for name in backtest.MODEL_VALUES)
    changed = operators.copy()
    changed["us48"] += 0.5 * changed["soco"]
    changed["soco"] *= 1.5
    forecasts = [
        demand_model.everywhere(demand[: now - 2 * HOUR], backtest.published(table, now), temps, sun, now + 2 * DAY)
        for table in (operators, changed)
    ]
    pd.testing.assert_series_equal(forecasts[0]["us48"], forecasts[1]["us48"])
    fair = [backtest._theirs("us48", now, demand, table)["operators"] for table in (operators, changed)]
    pd.testing.assert_series_equal(*fair)


def test_a_steady_gap_is_taken_out_for_the_operators_too():
    now = T("2026-12-15 20:00")
    demand, operators, weather = country(now)
    rows = pd.DataFrame(backtest.replay((now, demand, operators, weather)))
    miss = rows.groupby("iso")[["operators", "as_listed"]].mean()
    assert miss["operators"].abs().max() < 1e-6 and miss["as_listed"].round(6).eq(1).all()
