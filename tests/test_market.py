"""The price of gas, gas in storage, and the weather.

The gas numbers in tests/data are from EIA and the weather is from Open-Meteo, both read on December 24, 2026.
What the storage numbers should add up to is what EIA printed itself in its Weekly Natural Gas Storage Report of
December 23, 2026 (ir.eia.gov/ngs/wngsr.csv).
"""

import datetime as dt
import json
import threading
from pathlib import Path

import httpx
import pandas as pd
import pytest

from gridpulse import market as module
from gridpulse._http import SourceError
from gridpulse.market import EVERY, FIRST, MarketClient, sky
from gridpulse.regions import CITIES, MAIN, MORE_PLACES, REGIONS

DATA = Path(__file__).parent / "data"
NOW = "2026-12-25 03:10"
KEY = "k" * 40
T = pd.Timestamp

STOCKS = json.loads((DATA / "gas_storage.json").read_text())  # area -> {week: billion cubic feet}
AREAS = {
    "Lower 48": "R48",
    "East": "R31",
    "Midwest": "R32",
    "South Central": "R33",
    "Mountain": "R34",
    "Pacific": "R35",
}


def storage(stocks=STOCKS, newest_first=True):
    """EIA's answer. Numbers come as text, and the weeks of all areas are mixed."""
    rows = [
        {"period": week, "duoarea": area, "process": "SWO", "value": None if bcf is None else str(bcf), "units": "BCF"}
        for area, weeks in stocks.items()
        for week, bcf in weeks.items()
    ]
    rows.sort(key=lambda row: row["period"], reverse=newest_first)
    return {"response": {"total": str(len(rows)), "data": rows}}


SUN = 500  # so much larger are the numbers of the pretend sunlight than those of the temperature


class Sky:
    """Plays Open-Meteo. Every place is one degree warmer each hour, and starts at its own latitude."""

    def __init__(self, now):
        self.now = dt.datetime.fromisoformat(now).replace(minute=0)

    def __call__(self, request):
        asked = dict(request.url.params)
        assert asked["timezone"] == "GMT" and asked["temperature_unit"] == "fahrenheit"
        if "forecast_hours" in asked:
            first, hours = self.now, int(asked["forecast_hours"])
        else:  # whole days: some that are over, today, and the next ones
            first = self.now.replace(hour=0) - dt.timedelta(days=int(asked["past_days"]))
            hours = 24 * (int(asked["past_days"]) + int(asked["forecast_days"]))
        times = [f"{first + dt.timedelta(hours=h):%Y-%m-%dT%H:%M}" for h in range(hours)]
        warmer = 10 if asked.get("models") == "best_match" else 0  # its usual choice is ten degrees too warm
        above = {name: warmer + SUN * ("irradiance" in name) for name in asked["hourly"].split(",")}
        return [
            {
                "hourly": {
                    "time": times,
                    **{name: [float(lat) + h + off for h in range(hours)] for name, off in above.items()},
                }
            }
            for lat in asked["latitude"].split(",")
        ]


@pytest.fixture
def market(web, clock_at):
    clock_at(NOW)
    web.on("natural-gas/pri/fut", (DATA / "gas_prices.json").read_bytes())
    web.on("natural-gas/stor/wkly", storage())
    web.on("open-meteo.com", Sky(NOW))
    return MarketClient(KEY)


def wait(monkeypatch, cache, hours):
    then = cache._now() + hours * 3600
    monkeypatch.setattr(cache, "_now", lambda: then)


# ── Gas ──────────────────────────────────────────────────────────────────────


def test_the_gas_price_runs_from_old_to_new(market, web):
    df = market.henry_hub(8)
    assert df["price_mmbtu"].tolist() == [2.87, 3.16, 3.29, 3.55, 3.26, 3.22, 2.99, 2.7]
    assert df["date"].iloc[[0, -1]].tolist() == [T("2026-12-11"), T("2026-12-22")]
    request = web.asked("pri/fut")[0]
    assert request.url.params["length"] == "8" and request.headers["x-api-key"] == KEY and KEY not in str(request.url)


def test_a_day_without_a_price_is_left_out(market, web):
    answer = json.loads((DATA / "gas_prices.json").read_text())
    answer["response"]["data"][1]["value"] = None
    web.on("natural-gas/pri/fut", answer)
    assert market.henry_hub(8)["price_mmbtu"].tolist() == [2.87, 3.16, 3.29, 3.55, 3.26, 3.22, 2.7]


def test_gas_in_storage_and_the_change_in_a_week(market):
    report = market.gas_storage()
    assert (report["week_ending"], report["bcf"], report["change_bcf"]) == ("2026-12-18", 3655, -101)
    assert {row["region"]: (row["bcf"], row["change_bcf"]) for row in report["regions"]} == {
        "East": (872, -22),
        "Midwest": (1025, -39),
        "South Central": (1238, -22),
        "Mountain": (239, -8),
        "Pacific": (281, -9),
    }


# EIA's report: average of 2021-25, percent from it, and the stocks on December 18, 2025. For the Mountain region
# a year ago, the report says 267 and EIA's database gives 256 by the same method, and no reason is given. So that
# region is left out here, and the total of a year ago may be 12 lower.
@pytest.mark.parametrize(
    "region, average, percent, year_ago, slack",
    [
        ("Lower 48", 3428, 6.6, 3437, 12),
        ("East", 792, 10.1, 758, 1),
        ("Midwest", 960, 6.8, 913, 1),
        ("South Central", 1188, 4.2, 1197, 1),
        ("Pacific", 261, 7.7, 303, 1),
    ],
)
def test_the_five_year_average_is_the_one_in_eias_own_report(market, region, average, percent, year_ago, slack):
    report = market.gas_storage()
    row = report if region == "Lower 48" else next(row for row in report["regions"] if row["region"] == region)
    assert row["average_bcf"] == pytest.approx(average, abs=3 if region == "Lower 48" else 1)
    assert row["difference_percent"] == pytest.approx(percent, abs=0.11)
    assert row["year_ago_bcf"] == pytest.approx(year_ago, abs=slack)


@pytest.mark.parametrize("first_week, year_ago_known", [("2022-01-01", True), ("2026-01-01", False)])
def test_without_five_full_years_there_is_no_average(market, web, first_week, year_ago_known):
    short = {area: {week: bcf for week, bcf in weeks.items() if week > first_week} for area, weeks in STOCKS.items()}
    web.on("natural-gas/stor/wkly", storage(short))
    report = market.gas_storage()
    assert report["bcf"] == 3655 and report["average_bcf"] is None and report["difference_percent"] is None
    assert (report["year_ago_bcf"] is not None) == year_ago_known


def test_the_order_of_the_rows_does_not_matter(market, web):
    first = market.gas_storage()
    module._storage_cache.clear()
    web.on("natural-gas/stor/wkly", storage(newest_first=False))
    assert market.gas_storage() == first


def test_an_area_without_numbers_is_left_out(market, web):
    web.on("natural-gas/stor/wkly", storage({**STOCKS, "R35": dict.fromkeys(STOCKS["R35"])}))
    assert [row["region"] for row in market.gas_storage()["regions"]] == [
        "East",
        "Midwest",
        "South Central",
        "Mountain",
    ]


@pytest.mark.parametrize(
    "power, gas, right", [(38.76, 2.7, 19.86), (18, 2.7, -0.9), (-5, 2.7, -23.9), (30, -0.5, 33.5)]
)
def test_the_spark_spread(power, gas, right):
    assert MarketClient.spark_spread(power, gas) == right  # 7 million Btu of gas for one MWh


# ── The weather now ──────────────────────────────────────────────────────────


def test_every_city_gets_its_own_weather(market, web):
    saved = json.loads((DATA / "weather_now.json").read_text())

    def answer(request):  # whichever order the cities are asked in
        lats, lons = ([float(x) for x in request.url.params[name].split(",")] for name in ("latitude", "longitude"))
        far = lambda city, lat, lon: abs(city["latitude"] - lat) + abs(city["longitude"] - lon)
        return [min(saved, key=lambda city, p=place: far(city, *p)) for place in zip(lats, lons, strict=True)]

    web.on("open-meteo.com", answer)
    df = market.weather().set_index("city")
    assert df["temp_f"].to_dict() == {
        "Los Angeles": 49.5,
        "Dallas": 32.4,
        "St. Louis": 28.4,
        "Philadelphia": 48.3,
        "New York City": 57.0,
        "Boston": 60.7,
        "Kansas City": 24.9,
        "Portland": 42.4,
    }
    assert set(df["datetime"]) == {T("2026-12-25 05:30")}
    assert (df.loc["Dallas", "sky"], df.loc["Dallas", "icon"]) == ("clear", "🌙")
    everywhere = market.weather(every_city=True).set_index("city")
    assert len(everywhere) == 46 and everywhere["temp_f"].idxmin() == "Minneapolis"
    assert everywhere.loc["Atlanta", "iso"] == "southeast" and everywhere.loc["Denver", "iso"] == "west"
    chicago = everywhere.loc["Chicago", ["iso", "feels_like_f", "wind_mph", "sunlight_w_m2", "sky"]]
    assert chicago.tolist() == ["pjm", 6.5, 12.9, 0, "clear"]


def test_a_city_without_a_reading_is_left_out(market, web):
    saved = json.loads((DATA / "weather_now.json").read_text())
    names = [city.name for _, city in EVERY]
    saved[names.index("Los Angeles")]["current"]["temperature_2m"] = None
    del saved[names.index("Boston")]["current"]
    web.on("open-meteo.com", saved)
    assert market.weather()["iso"].tolist() == ["ercot", "miso", "pjm", "nyiso", "spp", "bpa"]
    assert len(market.weather(every_city=True)) == 44


# The codes as Open-Meteo explains them on open-meteo.com/en/docs
@pytest.mark.parametrize(
    "code, word",
    [(0, "clear"), (2, "partly cloudy"), (3, "overcast"), (45, "fog"), (48, "fog"), (51, "drizzle"), (56, "drizzle")]
    + [(61, "rain"), (66, "rain"), (71, "snow"), (77, "snow"), (80, "rain showers"), (85, "snow showers")]
    + [(95, "thunderstorm"), (99, "thunderstorm"), (120, "unknown")],
)
def test_the_sky_in_words(code, word):
    assert sky(code)[0] == word


# ── The weather ahead ────────────────────────────────────────────────────────


def ahead(market, city):
    """{"tonight": (hours after the first one of the forecast, first and last), ...}. The latitude is taken off."""
    lat = next(c.lat for _, c in EVERY if c.name == city)
    rows = market.weather_forecast().query("city == @city")
    return {r.part: (round(r.low_f - lat), round(r.high_f - lat)) for r in rows.itertuples()}


def test_tonight_and_tomorrow_are_on_each_citys_own_clock(market):
    """It is 10:10 PM in Boston and 7:10 PM in Seattle, so nothing is left of today."""
    assert ahead(market, "Boston") == {"tonight": (0, 7), "tomorrow": (8, 19)}  # from 10 PM to 5 AM, from 6 AM to 5 PM
    assert ahead(market, "Chicago") == {"tonight": (0, 8), "tomorrow": (9, 20)}  # PJM keeps Boston's clock
    assert ahead(market, "Seattle") == {"tonight": (0, 10), "tomorrow": (11, 22)}
    df = market.weather_forecast()
    assert df["city"].nunique() == 46 and df["gust_mph"].equals(df["high_f"])  # in this pretend world they are the same


@pytest.mark.parametrize(
    "now, parts",
    [
        ("2026-12-25 16:20", {"today": (0, 6), "tonight": (7, 18), "tomorrow": (19, 30)}),  # 11:20 AM
        ("2026-12-25 05:30", {"today": (0, 17), "tonight": (18, 29), "tomorrow": (30, 41)}),  # half past midnight
        ("2026-12-25 22:59", {"today": (0, 0), "tonight": (1, 12), "tomorrow": (13, 24)}),  # 5:59 PM
    ],
)
def test_the_day_is_divided_the_same_way_at_every_hour(market, web, clock_at, now, parts):
    clock_at(now)
    web.on("open-meteo.com", Sky(now))
    assert ahead(market, "Boston") == parts


def test_an_old_forecast_begins_with_this_hour_too(market, web, clock_at, monkeypatch):
    market.weather_forecast()
    web.on("open-meteo.com", 503)
    wait(monkeypatch, module._hourly_cache, 3)
    clock_at("2026-12-25 06:10")  # 1:10 AM in Boston, so tonight is the evening to come
    assert ahead(market, "Boston") == {"today": (3, 19), "tonight": (20, 31), "tomorrow": (32, 43)}


def test_a_forecast_without_numbers_is_empty(market, web):
    nothing = {"time": ["2026-12-25T03:00"], "temperature_2m": [None], "wind_gusts_10m": [None]}
    web.on("open-meteo.com", [{"hourly": nothing}] * len(EVERY))
    assert market.weather_forecast().empty


def test_the_coming_hours_are_from_the_weather_services_blend_and_now_is_not(market, web):
    """Open-Meteo's usual model stuck at 32°F in cities that were to freeze. For this very hour it is the better one."""
    market.weather_forecast()
    market.model_weather(8)
    web.on("open-meteo.com", [{"current": {}}] * len(EVERY))
    market.weather()
    asked = [r.url.params for r in web.asked("open-meteo")]
    assert [params.get("models") for params in asked] == ["ncep_nbm_conus", "ecmwf_aifs025_single", None]
    assert "forecast_hours" in asked[0] and "past_days" in asked[1] and "current" in asked[2]


def test_the_key_never_follows_a_redirect(web):
    web.on("api.eia.gov", httpx.Response(302, headers={"location": "https://elsewhere.example/x"}))
    for ask in (MarketClient("a-key").henry_hub, MarketClient("a-key").gas_storage):
        with pytest.raises(SourceError, match="error 302"):
            ask()
    assert not web.asked("elsewhere.example")


def test_the_model_gets_days_back_and_three_days_ahead(market):
    temps, sun = market.model_weather(10)
    assert temps.index[0] == T("2026-12-15 00:00") and temps.index[-1] == T("2026-12-28 23:00")
    assert len(temps) == 14 * 24 and temps.index.is_monotonic_increasing and set(temps.columns) == set(CITIES)
    # A region has the average of its cities, and in this pretend world the first hour is as warm as the latitude
    places = {key: [city.lat for city in (*cities, *MORE_PLACES.get(key, ()))] for key, cities in CITIES.items()}
    north = {key: sum(lats) / len(lats) for key, lats in places.items()}
    assert temps.iloc[0].to_dict() == pytest.approx(north)
    assert (sun.iloc[0] - SUN).to_dict() == pytest.approx(north)


def test_what_the_demand_forecast_asks_for(market, web, monkeypatch):
    """The sunlight is the one on a roof that slopes to the south, and not the one on flat ground."""
    market.model_weather(200)
    asked = dict(web.asked("open-meteo")[0].url.params)
    assert asked["models"] == "ecmwf_aifs025_single" and asked["hourly"] == "temperature_2m,global_tilted_irradiance"
    assert (asked["tilt"], asked["azimuth"]) == ("25", "0")
    assert (asked["past_days"], asked["forecast_days"]) == ("92", "4")  # more days back than 92 aren't there
    assert len(asked["latitude"].split(",")) == len(asked["longitude"].split(",")) == 54
    # The model runs every six hours, and this question counts as 230 of the 10,000 that are free each day
    for hours, questions in ((2, 1), (2, 2)):
        wait(monkeypatch, module._history_cache, hours)
        market.model_weather(200)
        assert len(web.asked("open-meteo")) == questions


def test_a_city_without_a_forecast_is_left_out_and_nothing_is_made_up(market, web):
    play = Sky(NOW)
    web.on("open-meteo.com", lambda request: [{}, *play(request)[1:]])  # Los Angeles
    assert set(market.weather_forecast()["city"]) == {city.name for _, city in EVERY} - {"Los Angeles"}
    others = [city.lat for city in REGIONS["caiso"].cities[1:]]
    assert market.model_weather(10)[0]["caiso"].iloc[0] == pytest.approx(sum(others) / len(others))


TO_NOW = 10 * 24 + 3  # hours from the start of the pretend weather to this one


@pytest.mark.parametrize(
    "first, hours, warmer",
    [(50, 6, 0), (50, 7, 10), (TO_NOW + 20, 1, 0), (TO_NOW + 20, 7, 10), (TO_NOW + 49, 7, 0)],
)
def test_a_long_hole_in_the_ai_models_weather_brings_the_usual_model(market, web, caplog, first, hours, warmer):
    """Up to six missing hours are bridged. With seven, all hours come from the usual model, and the log says so."""
    play, missing = Sky(NOW), slice(first, first + hours)

    def with_gaps(request):
        answer = play(request)
        for place in answer if request.url.params["models"] == module.AI_MODEL else []:
            for name in module.MODEL_VALUES.values():
                values = place["hourly"][name]
                values[missing] = [None] * len(values[missing])
        return answer

    web.on("open-meteo.com", with_gaps)
    temps, sun = (table["bpa"][: T(NOW) + pd.Timedelta(days=2)] for table in market.model_weather(10))
    north = sum(city.lat for city in CITIES["bpa"]) / len(CITIES["bpa"])
    assert len(temps) == len(sun) == TO_NOW + 49
    for values, start in ((temps, north + warmer), (sun, north + warmer + SUN)):
        assert values.tolist() == pytest.approx([start + hour for hour in range(len(values))])
    assert ("usual weather model: Open-Meteo has gaps" in caplog.text) == bool(warmer)


@pytest.mark.parametrize("places, names", [(54, 2), (54, 1), (1, 2)])
def test_empty_columns_of_the_ai_model_bring_the_usual_model(market, web, caplog, places, names):
    """Everything is empty, there is no sunlight, or one place of 54 has no values."""
    play = Sky(NOW)

    def with_nothing(request):
        answer = play(request)
        for place in answer[:places] if request.url.params["models"] == module.AI_MODEL else []:
            for name in [*module.MODEL_VALUES.values()][-names:]:
                place["hourly"][name] = [None] * len(place["hourly"][name])
        return answer

    web.on("open-meteo.com", with_nothing)
    north = sum(city.lat for city in CITIES["bpa"]) / len(CITIES["bpa"])
    assert market.model_weather(10)[0]["bpa"].iloc[0] == pytest.approx(north + 10)
    assert "usual weather model: Open-Meteo has gaps" in caplog.text


@pytest.mark.parametrize("status, questions", [(400, 2), (500, 4), (429, 3)])
def test_the_usual_model_steps_in_when_the_ai_model_is_gone(market, web, status, questions):
    """Open-Meteo answers an unknown name with error 400. After too many questions, one more would be no help."""
    play = Sky(NOW)
    gone = lambda request: status if request.url.params["models"] == module.AI_MODEL else play(request)
    web.on("open-meteo.com", gone)
    if status == 429:
        with pytest.raises(SourceError, match="429"):
            market.model_weather(10)
    else:
        north = sum(city.lat for city in CITIES["bpa"]) / len(CITIES["bpa"])
        assert market.model_weather(10)[0]["bpa"].iloc[0] == pytest.approx(north + 10)
    assert len(web.asked("open-meteo")) == questions


def test_a_region_without_any_weather_has_no_column(market, web):
    play, dallas = Sky(NOW), [i for i, (key, _) in enumerate(EVERY) if key == "ercot"]
    web.on("open-meteo.com", lambda request: [{} if i in dallas else a for i, a in enumerate(play(request))])
    assert set(market.model_weather(10)[0].columns) == set(CITIES) - {"ercot"}


def test_the_first_city_is_the_one_on_the_card():
    assert [city.name for _, city in FIRST] == [REGIONS[key].city for key in MAIN]


# ── When a source misbehaves ─────────────────────────────────────────────────

QUESTIONS = {
    "henry_hub": lambda market: market.henry_hub(8),
    "gas_storage": lambda market: market.gas_storage(),
    "weather": lambda market: market.weather(),
    "weather_forecast": lambda market: market.weather_forecast(),
    "model_weather": lambda market: market.model_weather(10),
}
PAGE = "<!doctype html><html><body>We are down, sorry, come back soon</body></html>"


@pytest.mark.parametrize("name", QUESTIONS)
@pytest.mark.parametrize("answer", [500, {"error": True, "reason": "Daily limit exceeded"}], ids=["down", "refused"])
def test_a_source_that_refuses_is_a_failure(market, web, name, answer):
    web.on("http", answer)
    with pytest.raises(SourceError, match="EIA|Open-Meteo"):
        QUESTIONS[name](market)


@pytest.mark.parametrize(
    "name, answer",
    [*((name, PAGE) for name in QUESTIONS)]
    + [("henry_hub", {"response": {"data": [{"period": "2026-12-22", "price": "2.7"}]}})]
    + [("gas_storage", storage({area: weeks for area, weeks in STOCKS.items() if area != "R48"}))]
    + [("weather_forecast", [{}] * 46), ("weather_forecast", [{"hourly": {"time": ["2026-12-25T03:00"]}}] * 46)],
)
def test_an_answer_that_cannot_be_read_is_the_fault_of_the_source(market, web, name, answer):
    web.on("http", answer)
    with pytest.raises(SourceError):
        QUESTIONS[name](market)


def test_seven_cities_are_not_eight(market, web):
    web.on("open-meteo.com", json.loads((DATA / "weather_now.json").read_text())[:7])
    with pytest.raises(SourceError, match="Open-Meteo sent an incomplete answer"):
        market.weather()


@pytest.mark.parametrize(
    "name, cache, fine, too_old",
    [
        ("henry_hub", module._gas_cache, 48, 80),  # hours
        ("gas_storage", module._storage_cache, 100, 200),
        ("weather", module._now_cache, 5, 7),
        ("weather_forecast", module._hourly_cache, 5, 7),
        ("model_weather", module._history_cache, 11, 13),
    ],
)
def test_old_numbers_stay_when_a_source_goes_down_but_not_for_ever(
    market, web, monkeypatch, name, cache, fine, too_old
):
    if name == "weather":
        web.on("open-meteo.com", (DATA / "weather_now.json").read_bytes())
    first = QUESTIONS[name](market)
    web.on("http", 503)
    wait(monkeypatch, cache, fine)
    assert str(QUESTIONS[name](market)) == str(first)
    wait(monkeypatch, cache, too_old - fine)
    with pytest.raises(SourceError, match="error 503"):
        QUESTIONS[name](market)


def test_five_visitors_at_once_cause_one_request(market, web):
    seen = []
    visitors = [threading.Thread(target=lambda: seen.append(market.gas_storage())) for _ in range(5)]
    [visitor.start() for visitor in visitors]
    [visitor.join() for visitor in visitors]
    assert len(web.asked("stor/wkly")) == 1 and seen == [seen[0]] * 5


def test_there_is_no_sun_at_night():
    assert [sky(code, daytime=False)[1] for code in (0, 2, 3, 53, 63)] == ["🌙", "☁️", "☁️", "🌧️", "🌧️"]
    assert [sky(code)[1] for code in (0, 2, 53)] == ["☀️", "🌤️", "🌦️"]
