"""What drives power prices: natural gas and the weather.

Gas price and storage come from EIA, weather from Open-Meteo (open-meteo.com, free, no key).
"""

from __future__ import annotations

import logging

import pandas as pd

from ._cache import Cache
from ._http import RetryClient, SourceError, readable
from ._time import to_local, utc_now
from .regions import CITIES, MAIN, MORE_PLACES, City

EIA_BASE = "https://api.eia.gov/v2"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
# The National Blend of Models of the Weather Service, for the coming hours. Compared with the Service's own forecast
# for 42 cities on December 25, 2026, its lows were 2.0°F off and its highs 0.9. Open-Meteo's usual choice was 3.0 and
# 2.6 off, and stuck at 32°F in cities that were to freeze. For the weather right now the usual choice is better.
BLEND = "ncep_nbm_conus"
# The demand forecast gets its weather from the AI model of the European weather centre (ECMWF). With Open-Meteo's usual
# choice it was worse in every region. For the country it was off by 1.2 instead of 1.1% on the first day, and by 1.8
# instead of 1.5% on the second. That choice still steps in, for all hours, when the AI model has gaps or is gone.
AI_MODEL, USUAL = "ecmwf_aifs025_single", "best_match"
# What the demand forecast needs: the temperature, and the sunlight on a roof that slopes by 25 degrees to the south
MODEL_VALUES = {"temps": "temperature_2m", "sun": "global_tilted_irradiance"}
ROOF = {"tilt": 25, "azimuth": 0}

# MMBtu of gas for one MWh in a fairly new combined-cycle plant. This is the figure EIA uses for the spark
# spread it publishes (eia.gov/todayinenergy/detail.php?id=9911). The U.S. fleet averages about 7.6.
HEAT_RATE = 7.0

# EIA's storage regions
STORAGE_REGIONS = {
    "R48": "Lower 48",
    "R31": "East",
    "R32": "Midwest",
    "R33": "South Central",
    "R34": "Mountain",
    "R35": "Pacific",
}

# Weather codes of the World Meteorological Organization, as Open-Meteo lists them: highest code, word, icon
_SKY = (
    (0, "clear", "☀️"),
    (2, "partly cloudy", "🌤️"),
    (3, "overcast", "☁️"),
    (48, "fog", "🌫️"),
    (57, "drizzle", "🌦️"),
    (67, "rain", "🌧️"),
    (77, "snow", "❄️"),
    (82, "rain showers", "🌧️"),
    (86, "snow showers", "❄️"),
    (99, "thunderstorm", "⛈️"),
)
_AT_NIGHT = {"☀️": "🌙", "🌤️": "☁️", "🌦️": "🌧️"}  # the icons with a sun in them

log = logging.getLogger("gridpulse")
_gas_cache = Cache(ttl=3600, keep=3 * 86400)
_storage_cache = Cache(ttl=6 * 3600, keep=7 * 86400)
_now_cache = Cache(ttl=900)
_hourly_cache = Cache(ttl=1800)
# The largest question, and Open-Meteo counts by size. A new run of the weather model comes every six hours
_history_cache = Cache(ttl=3 * 3600, keep=12 * 3600)


def sky(code, daytime=True) -> tuple[str, str]:
    """The words and the icon for a weather code."""
    words, icon = next(((words, icon) for highest, words, icon in _SKY if code <= highest), ("unknown", ""))
    return words, icon if daytime else _AT_NIGHT.get(icon, icon)


# The parts of a day in hours since the last midnight. 30 is 6 AM tomorrow
PARTS = {"today": (0, 18), "tonight": (18, 30), "tomorrow": (30, 42)}
FIRST = [(key, CITIES[key][0]) for key in MAIN]  # one city for each main region
EVERY = [(key, city) for key, cities in CITIES.items() for city in cities]
FOR_THE_MODEL = [*EVERY, *((key, city) for key, cities in MORE_PLACES.items() for city in cities)]


class MarketClient:
    def __init__(self, eia_api_key: str):
        # The key is in the headers, and a redirect would take it along to any address
        self._eia = RetryClient(20, source="EIA", headers={"X-Api-Key": eia_api_key}, follow_redirects=False)
        self._sky = RetryClient(20, source="Open-Meteo")

    # ── Natural gas ───────────────────────────────────────────────────────

    def _series(self, path: str, frequency: str, facets: dict, length: int) -> pd.DataFrame:
        params = {
            "frequency": frequency,
            "data[0]": "value",
            "sort[0][column]": "period",
            "sort[0][direction]": "desc",
            "length": length,
            **facets,
        }
        rows = self._eia.get(f"{EIA_BASE}{path}", params=params).json().get("response", {}).get("data") or []
        if not rows:
            raise SourceError("EIA", "sent no data")
        df = pd.DataFrame(rows)
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df["period"] = pd.to_datetime(df["period"])
        return df.dropna(subset=["value"])

    def henry_hub(self, days: int = 45) -> pd.DataFrame:
        """
        The U.S. benchmark price of natural gas, one row per trading day, about two to seven days behind.
        Columns: date, price_mmbtu ($ per million Btu). Oldest first.
        """

        def fetch():
            df = self._series("/natural-gas/pri/fut/data/", "daily", {"facets[series][0]": "RNGWHHD"}, days)
            df = df.rename(columns={"period": "date", "value": "price_mmbtu"})
            return df[["date", "price_mmbtu"]].sort_values("date").reset_index(drop=True)

        return _gas_cache.get(days, readable("EIA", fetch))

    def gas_storage(self) -> dict:
        """
        Natural gas in underground storage in the Lower 48 states, from EIA's weekly report.

        Keys: week_ending, bcf, average_bcf (same week of the last five years), difference_percent,
        change_bcf (from the week before), year_ago_bcf, regions (the same comparison by region)
        """
        return _storage_cache.get("storage", readable("EIA", self._gas_storage))

    def _gas_storage(self) -> dict:
        codes = {f"facets[duoarea][{i}]": code for i, code in enumerate(STORAGE_REGIONS)}
        weeks = 53 * 5 + 4
        # "SWO" is all working gas. The South Central region is also published in two parts, which are left out
        df = self._series(
            "/natural-gas/stor/wkly/data/", "weekly", {"facets[process][0]": "SWO", **codes}, weeks * len(codes)
        )

        def compare(rows: pd.DataFrame) -> dict:
            by_week = rows.set_index("period")["value"].sort_index()
            week, now = by_week.index[-1], float(by_week.iloc[-1])
            # EIA compares with the same day of the year and draws a line between two Fridays to get it
            daily = by_week.resample("D").interpolate()
            earlier = [daily.get(week - pd.DateOffset(years=y)) for y in range(1, 6)]
            earlier = [float(value) for value in earlier if pd.notna(value)]
            average = sum(earlier) / len(earlier) if len(earlier) == 5 else None
            return {
                "week_ending": f"{week:%Y-%m-%d}",
                "bcf": round(now),
                "average_bcf": round(average) if average else None,
                "difference_percent": round((now / average - 1) * 100, 1) if average else None,
                "change_bcf": round(now - float(by_week.iloc[-2])) if len(by_week) > 1 else None,
                "year_ago_bcf": round(earlier[0]) if earlier else None,
            }

        tables = {name: df[df["duoarea"] == code] for code, name in STORAGE_REGIONS.items()}
        result = compare(tables.pop("Lower 48"))
        result["regions"] = [{"region": name, **compare(rows)} for name, rows in tables.items() if len(rows)]
        return result

    @staticmethod
    def spark_spread(power_price: float, gas_price: float) -> float:
        """What a gas plant earns per MWh above its fuel cost: power price minus gas price times HEAT_RATE."""
        return round(power_price - gas_price * HEAT_RATE, 2)

    # ── Weather ───────────────────────────────────────────────────────────

    def _places(self, places: list[tuple[str, City]], **params) -> list[tuple[str, str, dict]]:
        """One question to Open-Meteo for several cities. Returns region, city and answer. Every time is UTC."""
        answer = self._sky.get(
            WEATHER_URL,
            params={
                "latitude": ",".join(str(city.lat) for _, city in places),
                "longitude": ",".join(str(city.lon) for _, city in places),
                "temperature_unit": "fahrenheit",
                "wind_speed_unit": "mph",
                "timezone": "GMT",
                **params,
            },
        ).json()
        if not isinstance(answer, list) or len(answer) != len(places):
            raise SourceError("Open-Meteo", "sent an incomplete answer")
        return [(key, city.name, found) for (key, city), found in zip(places, answer, strict=True)]

    def weather(self, every_city: bool = False) -> pd.DataFrame:
        """
        The weather now in the first city of each main region, or in all 46 cities. A city without a reading is
        left out. `iso` is "southeast", "florida" or "west" for the cities outside the main regions.

        Columns: iso, city, datetime, temp_f, feels_like_f, wind_mph, sunlight_w_m2, sky, icon
        """

        def fetch():
            names = {
                "temperature_2m": "temp_f",
                "apparent_temperature": "feels_like_f",
                "wind_speed_10m": "wind_mph",
                "shortwave_radiation": "sunlight_w_m2",
            }
            rows = []
            for key, city, found in self._places(EVERY, current=",".join([*names, "weather_code", "is_day"])):
                now = found.get("current") or {}
                if any(now.get(name) is None for name in (*names, "weather_code", "time")):
                    continue
                words, icon = sky(now["weather_code"], now.get("is_day", 1))
                rows.append(
                    {
                        "iso": key,
                        "city": city,
                        "datetime": pd.Timestamp(now["time"]),
                        **{ours: float(now[theirs]) for theirs, ours in names.items()},
                        "sky": words,
                        "icon": icon,
                    }
                )
            return pd.DataFrame(rows)

        df = _now_cache.get("now", readable("Open-Meteo", fetch))
        firsts = [city.name for _, city in FIRST]
        return df if every_city or df.empty else df[df["city"].isin(firsts)].reset_index(drop=True)

    def _hourly(self, places: list[tuple[str, City]], names: dict[str, str], **params) -> pd.DataFrame:
        tables = []
        for key, city, found in self._places(places, hourly=",".join(names), **params):
            df = pd.DataFrame(found.get("hourly") or {}).rename(columns={"time": "datetime", **names})
            tables.append(df.assign(iso=key, city=city))
        df = pd.concat(tables, ignore_index=True)
        df["datetime"] = pd.to_datetime(df["datetime"])
        return df[["iso", "city", "datetime", *names.values()]]

    def weather_forecast(self) -> pd.DataFrame:
        """
        What is coming in all 46 cities, one row for each city and part of the day on its own clock: "today" from this
        hour to 6 PM, "tonight" from 6 PM to 6 AM, "tomorrow" from 6 AM to 6 PM. A part that is over has no row.

        Columns: city, part, low_f, high_f, gust_mph (the strongest gust, because gusts bring down lines)
        """
        names = {"temperature_2m": "temp_f", "wind_gusts_10m": "gust_mph"}
        fetch = lambda: self._hourly(EVERY, names, forecast_hours=72, models=BLEND).dropna()
        df = _hourly_cache.get("72h", readable("Open-Meteo", fetch))
        now = pd.Timestamp(utc_now())
        df = df[df["datetime"] >= now.floor("h")]
        clocks, rows = {city.name: city.tz for _, city in EVERY}, []
        for city, hours in df.groupby("city", sort=False):
            local = hours["datetime"].dt.tz_localize("UTC").dt.tz_convert(clocks[city]).dt.tz_localize(None)
            hour = (local - pd.Timestamp(to_local(now, clocks[city]).date())) / pd.Timedelta(hours=1)
            for part, (start, end) in PARTS.items():
                inside = hours[(hour >= start) & (hour < end)]
                if len(inside):
                    temps = inside["temp_f"]
                    rows.append((city, part, temps.min(), temps.max(), inside["gust_mph"].max()))
        return pd.DataFrame(rows, columns=["city", "part", "low_f", "high_f", "gust_mph"])

    def model_weather(self, days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Temperature and sunlight for the demand model, see `MODEL_VALUES`: `days` days back and three days ahead.
        Two tables with one row per hour and one column per main region, which is the average of its places, and
        one each for the Southeast, Florida and the West.
        """

        def fetch():
            # One model for all hours. A change from one to the other would look like a change of the weather
            try:
                return self.ai_weather(days)
            except SourceError as error:
                if error.status in (None, 429):  # no answer, or too many questions: the other model won't help
                    raise
                log.warning("The demand forecast takes Open-Meteo's usual weather model: %s", error)
                return self._weather_of(USUAL, days)

        df = _history_cache.get(days, readable("Open-Meteo", fetch))
        average = lambda places: places.T.groupby(level="iso").mean().T.dropna(axis="columns", how="all")
        return tuple(average(df[name]) for name in MODEL_VALUES)

    def ai_weather(self, days: int) -> pd.DataFrame:
        """The AI model's values, place by place. An error if hours are missing until two days from now."""
        df = self._weather_of(AI_MODEL, days)
        if df[: pd.Timestamp(utc_now()) + pd.Timedelta(days=2)].isna().any(axis=None):
            raise SourceError("Open-Meteo", "has gaps in the weather of the AI model", 200)
        return df

    def _weather_of(self, model: str, days: int) -> pd.DataFrame:
        """What one weather model says: a row for each hour, and a column for each value, region and place."""
        names = {theirs: ours for ours, theirs in MODEL_VALUES.items()}
        span = {"past_days": min(days, 92), "forecast_days": 4}
        df = self._hourly(FOR_THE_MODEL, names, models=model, **span, **ROOF)
        df = df.pivot(index="datetime", columns=["iso", "city"], values=[*MODEL_VALUES])
        # Up to six missing hours are bridged. A place without any value isn't a number to pandas until it is told so
        return df.astype(float).interpolate(limit=6, limit_area="inside")

    def close(self):
        self._eia.close()
        self._sky.close()
