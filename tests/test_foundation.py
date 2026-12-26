"""The parts every data client stands on: requests, memory, time and the table of regions."""

import threading
import time
import traceback

import httpx
import pandas as pd
import pytest

import gridpulse._http as http
from gridpulse import GridPulse, day_ahead, fuels, prices
from gridpulse._cache import Cache
from gridpulse._http import USER_AGENT, RetryClient, SourceError
from gridpulse._time import age_text, clock, iso_z, to_utc, utc_now
from gridpulse._together import INNER, SECONDS, optional, together
from gridpulse.client import NeedsKey
from gridpulse.regions import (
    CITIES,
    EVERYWHERE,
    GROUPS,
    MAIN,
    MARKETS,
    MORE_PLACES,
    REGIONS,
    BadQuestion,
    demand_level,
    region_key,
)
from gridpulse.states import STATE_NAMES, STATE_REGION

# ── Requests ─────────────────────────────────────────────────────────────────


def test_error_text_never_holds_the_address_or_a_key(web):
    secret = "".join(["SEC", "RET", "123"])
    for answer, text in ((403, "EIA answered with error 403"), (httpx.ReadTimeout("x"), "EIA did not answer in time")):
        web.on("api.example.com", answer)
        with pytest.raises(SourceError) as error:
            RetryClient(source="EIA").get("https://api.example.com/v2/data", params={"api_key": secret})
        assert str(error.value) == text
        everything = "".join(traceback.format_exception(error.type, error.value, error.tb))
        assert secret not in everything and "/v2/data?" not in everything


def test_a_busy_source_is_asked_three_times_and_a_refusal_once(web):
    web.on("busy.example.com", 503)
    web.on("closed.example.com", 403)
    for host, times in (("busy", 3), ("closed", 1)):
        with pytest.raises(SourceError):
            RetryClient().get(f"https://{host}.example.com/x")
        assert len(web.asked(host)) == times


def test_it_recovers_when_a_later_try_works(web):
    answers = iter([httpx.ReadTimeout("slow"), 429, {"ok": True}])
    web.on("flaky.example.com", lambda request: next(answers))
    assert RetryClient().get("https://flaky.example.com/").json() == {"ok": True}


def test_waits_grow_and_follow_what_the_source_asks_for(web, monkeypatch):
    waited = []
    monkeypatch.setattr(http.time, "sleep", waited.append)
    asks = {"Retry-After": "2"}, {"Retry-After": "600"}
    for answer, waits in (
        (503, [1, 3]),
        (429, [6, 6]),  # California's price server refuses whoever comes back within 5 seconds
        (httpx.Response(429, headers=asks[0]), [2, 2]),
        (httpx.Response(503, headers=asks[1]), [10, 10]),
    ):
        waited.clear()
        web.on("busy.example.com", answer)
        with pytest.raises(SourceError):
            RetryClient().get("https://busy.example.com/")
        assert waited == waits


def test_unreachable_and_slow_sources_are_named(web):
    web.on("slow.example.com", httpx.ReadTimeout("x"))
    with pytest.raises(SourceError, match="NYISO did not answer in time"):
        RetryClient(source="NYISO").get("https://slow.example.com/")
    with pytest.raises(SourceError, match="nowhere.example.com could not be reached"):
        RetryClient().get("https://nowhere.example.com/")


def test_a_request_never_says_who_runs_gridpulse(web):
    web.on("example.com", "ok")
    RetryClient(headers={"Accept": "text/csv"}).get("https://example.com/")
    sent = web.requests[0].headers
    assert sent["user-agent"] == USER_AGENT and USER_AGENT.startswith("python-httpx/")
    assert sent["accept"] == "text/csv" and "github" not in str(sent).lower()


# ── Memory ───────────────────────────────────────────────────────────────────


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_a_fresh_copy_is_reused_and_an_old_one_is_replaced():
    now, calls = Clock(), []
    cache = Cache(ttl=60, now=now)
    fetch = lambda: calls.append(1) or [len(calls)]
    assert cache.get("k", fetch) == cache.get("k", fetch) == [1]
    now.t += 61
    assert cache.get("k", fetch) == [2]


@pytest.mark.parametrize("bad", [lambda: 1 / 0, lambda: None, pd.DataFrame, list, dict])
def test_when_a_fetch_fails_or_is_empty_the_last_good_copy_is_used(bad):
    now = Clock()
    cache = Cache(ttl=60, keep=600, now=now)
    cache.get("k", lambda: [1])
    now.t += 100
    assert cache.get("k", bad) == [1]
    now.t += 1000  # too old to pass off as an answer
    with pytest.raises(ZeroDivisionError):
        cache.get("k", lambda: 1 / 0)


def test_a_failing_source_is_left_alone_for_a_moment():
    now, calls = Clock(), []

    def fetch():
        calls.append(1)
        raise SourceError("EIA", "is down")

    cache = Cache(ttl=60, retry=20, now=now)
    for _ in range(5):
        with pytest.raises(SourceError):
            cache.get("k", fetch)
    assert len(calls) == 1
    now.t += 21
    with pytest.raises(SourceError):
        cache.get("k", fetch)
    assert len(calls) == 2


def test_a_slow_source_does_not_hide_the_last_good_copy():
    now, calls, release = Clock(), [], threading.Event()
    cache = Cache(ttl=60, patience=0.2, now=now)
    cache.get("k", lambda: ["old"])
    now.t += 100

    def slow():
        calls.append(1)
        release.wait(5)
        return ["new"]

    started = time.perf_counter()
    # The others find the first still at work, and don't wait as long again
    assert [cache.get("k", slow) for _ in range(20)] == [["old"]] * 20
    assert time.perf_counter() - started < 1 and len(calls) == 1
    release.set()
    while not cache.fresh("k") and time.perf_counter() - started < 5:
        pass
    assert cache.get("k", slow) == ["new"] and len(calls) == 1


def test_the_first_answer_is_worth_waiting_for():
    cache = Cache(ttl=60, patience=0.01)
    assert cache.get("k", lambda: threading.Event().wait(0.1) or ["there"]) == ["there"]


def test_callers_cannot_change_what_is_stored():
    cache = Cache(ttl=60)
    first = cache.get("df", lambda: pd.DataFrame({"a": [1]}))
    first.loc[0, "a"] = 99
    assert cache.get("df", dict)["a"].tolist() == [1]
    cache.get("deep", lambda: {"list": [1]})["list"].append(2)
    assert cache.get("deep", dict) == {"list": [1]}


def test_ten_threads_at_once_cause_one_request():
    calls, results = [], []
    cache = Cache(ttl=60)

    def slow():
        calls.append(1)
        time.sleep(0.05)
        return [42]

    threads = [threading.Thread(target=lambda: results.append(cache.get("k", slow))) for _ in range(10)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(calls) == 1 and results == [[42]] * 10


# ── Time ─────────────────────────────────────────────────────────────────────


def test_local_clocks_become_utc_in_winter_and_summer():
    assert to_utc(["12/24/2026 20:00"], "America/New_York")[0] == pd.Timestamp("2026-12-25 01:00")
    assert to_utc(["7/4/2026 20:00"], "America/New_York")[0] == pd.Timestamp("2026-07-05 00:00")
    assert to_utc(["7/4/2026 20:00"], "America/Phoenix")[0] == pd.Timestamp("2026-07-05 03:00")
    assert pd.isna(to_utc(["not a time"], "America/New_York")[0])


def test_the_hour_that_happens_twice_and_the_one_that_is_skipped():
    twice = to_utc(["11/1/2026 00:30", "11/1/2026 01:30", "11/1/2026 01:30", "11/1/2026 02:30"], "America/New_York")
    assert [t.hour for t in twice] == [4, 5, 6, 7]
    unsorted = to_utc(["11/1/2026 01:30", "11/1/2026 01:30", "11/1/2026 01:30"], "America/New_York")
    assert set(unsorted) == {pd.Timestamp("2026-11-01 06:30")}
    assert to_utc(["3/8/2026 02:30"], "America/New_York")[0] == pd.Timestamp("2026-03-08 07:00")


def test_times_in_words(clock_at):
    clock_at("2026-12-25 02:00")
    assert clock("2026-12-25 01:45", "America/Los_Angeles") == "5:45 PM PST on Dec 24"
    assert clock("2026-07-01 04:05", "America/New_York") == "12:05 AM EDT on Jul 1"
    assert age_text("2026-12-25 01:53") == "7 minutes old" and age_text("2026-12-25 01:59") == "1 minute old"
    assert age_text("2026-12-24 07:00") == "19.0 hours old"
    assert age_text("2026-12-20 02:00") == "5.0 days old"
    assert age_text("2026-12-25 05:00") == "a forecast for a time still to come"
    assert iso_z("2026-12-25 01:00") == "2026-12-25T01:00:00Z"


# ── Regions ──────────────────────────────────────────────────────────────────


def test_the_table_of_regions_is_complete():
    assert len(REGIONS) == 18 and len(MAIN) == 8 and set(MARKETS) == set(MAIN) - {"bpa"}
    assert len({r.eia for r in REGIONS.values()}) == 18
    assert all(r.record_mw > 1000 for r in REGIONS.values())
    cities = [city for group in CITIES.values() for city in group]
    assert len(cities) == len({city.name for city in cities}) == 46 and set(CITIES) - set(MAIN) == set(GROUPS)
    grouped = [key for keys in GROUPS.values() for key in keys]
    assert len(grouped) == 10 and {*grouped, *MAIN} == set(REGIONS)
    cities += [city for group in MORE_PLACES.values() for city in group]
    assert all(25 < city.lat < 48 and -123 < city.lon < -70 and city.state in STATE_NAMES for city in cities)
    assert all(STATE_REGION[city.state] == key for key, group in MORE_PLACES.items() for city in group)
    assert {city.name for city in cities if city.apart} == {"Los Angeles", "Portland", "Seattle", "Spokane"}
    assert all(REGIONS[key].place and REGIONS[key].states and REGIONS[key].city for key in MAIN)
    assert "Chicago" in {city.name for city in REGIONS["pjm"].cities}  # not in MISO, although it is in the Midwest


@pytest.mark.parametrize(
    "said, key", [("PJM", "pjm"), (" ISO-NE ", "isone"), ("Texas", "ercot"), (None, "all"), ("", "all"), ("ALL", "all")]
)
def test_what_people_write_is_understood(said, key):
    assert region_key(said) == key


def test_the_names_on_the_page_and_eias_codes_are_understood():
    """The tools answered with "APS" and "Duke FL", and refused both as a question."""
    for key, region in EVERYWHERE.items():
        for name in (region.label, region.eia, region.name, region.eia.lower(), region.label.upper()):
            assert region_key(name) == key, name
    assert region_key("Southern Company") == "soco"  # the table says "Southern Company (AL, GA, MS)"


def test_an_unknown_region_gets_a_helpful_answer():
    with pytest.raises(ValueError, match="Unknown region 'Ohio'. Choose one of: all, caiso"):
        region_key("Ohio")


def test_one_scale_for_demand():
    assert [demand_level(p) for p in (10, 49.4, 49.6, 69.4, 69.6, 84.4, 84.6, 130)] == [
        "normal",
        "normal",
        "moderate",
        "moderate",
        "high",
        "high",
        "critical",
        "critical",
    ]


# ── Fuel sums ────────────────────────────────────────────────────────────────


def mix(**mwh):
    rows = pd.DataFrame(
        [{"datetime": pd.Timestamp("2026-12-25 01:00"), "iso": "x", "fuel_code": k, "mwh": v} for k, v in mwh.items()]
    )
    return fuels.table(rows, "test")


def test_batteries_are_not_generation_and_night_solar_is_zero():
    s = fuels.shares(mix(NG=50, WND=30, NUC=20, SUN=-5, BAT=40, PS=-60)).iloc[0]
    assert s["total_mwh"] == 100 and s["renewable_pct"] == 30 and s["carbon_free_pct"] == 50
    assert s["co2_lbs_mwh"] == 480 and s["top_fuel"] == "Natural Gas"


def test_solar_with_a_battery_counts_as_solar_and_an_unknown_code_as_other():
    df = mix(SNB=10, SUN=10, XYZ=20)
    assert df.set_index("fuel_code")["fuel"].to_dict() == {"SNB": "Solar + Battery", "SUN": "Solar", "OTH": "Other"}
    assert fuels.shares(df).iloc[0]["renewable_pct"] == 50


def test_shares_use_each_regions_own_newest_hour():
    old = mix(NG=100).assign(iso="slow", datetime=pd.Timestamp("2026-12-20"))
    older = mix(WND=100).assign(iso="fast", datetime=pd.Timestamp("2026-12-24"))
    new = mix(NG=50, WND=50).assign(iso="fast")
    s = fuels.shares(pd.concat([old, older, new])).set_index("iso")
    assert s.loc["fast", "renewable_pct"] == 50 and s.loc["slow", "renewable_pct"] == 0


def test_a_region_that_makes_nothing_is_left_out():
    assert fuels.shares(mix(BAT=10)).empty and fuels.shares(pd.DataFrame()).empty


def test_regions_without_generation_at_eia_do_not_spoil_the_others():
    class Feed:
        def generation(self):
            now = pd.DataFrame({"SUN": 100.0, "NG": 300.0}, index=[pd.Timestamp("2026-12-25 01:50")])
            return fuels.tabulate(now, "caiso", "CAISO", "5-min")

        def fuel_mix(self, iso, hours):
            return pd.DataFrame(columns=fuels.COLUMNS)

        def close(self):
            pass

    gp = GridPulse(eia_api_key="k")
    gp.operators, gp._eia = {"caiso": Feed()}, Feed()
    assert gp.renewable_summary().set_index("iso")["renewable_pct"].to_dict() == {"caiso": 25.0}
    assert gp.generation_now("caiso")["mwh"].sum() == 400  # read from the same copy, not asked for again

    class Back(Feed):  # EIA was late once, and for minutes there was "no generation data" for PJM
        def fuel_mix(self, iso, hours):
            now = pd.DataFrame({"COL": 700.0}, index=[pd.Timestamp("2026-12-25 01:00")])
            return fuels.tabulate(now, iso, "EIA", "hourly")

    gp._eia = Back()
    assert gp.generation_now("pjm")["mwh"].sum() == 700


class Source:
    """Plays an operator or EIA. It has the last `hours` hours, and notes what it is asked for."""

    def __init__(self, source, *regions, hours=80, trouble=None):
        self.source, self.regions, self.hours, self.trouble, self.asked = source, regions, hours, trouble, []

    def generation_history(self, first, last):
        self.asked.append((first, last))
        if self.trouble:
            raise self.trouble
        ends = pd.date_range(end=pd.Timestamp(last).floor("h"), periods=self.hours, freq="h")
        rows = [{"datetime": t, "iso": iso, "fuel_code": "NG", "mwh": 1.0} for t in ends for iso in self.regions]
        return fuels.table(pd.DataFrame(rows), self.source).query("@first <= datetime <= @last")

    def fuel_mix(self, iso, start=None, end=None, hours=48):
        df = self.generation_history(pd.Timestamp("2026-12-24 07:00") - pd.Timedelta(hours=hours), "2026-12-24 07:00")
        return df if iso == "all" else df[df["iso"] == iso]

    def close(self):
        pass


def test_californias_hours_are_its_operators_and_eia_stands_in(clock_at):
    clock_at("2026-12-25 05:28")
    gp = GridPulse(eia_api_key="k")
    own, eia = Source("CAISO", "caiso"), Source("EIA", "caiso", "pjm")
    gp.operators, gp._eia = {"caiso": own}, eia
    df = gp.fuel_mix("caiso", hours=3)
    assert set(df["source"]) == {"CAISO"} and not eia.asked
    assert df["datetime"].tolist() == [pd.Timestamp(f"2026-12-25 0{hour}:00") for hour in (5, 4, 3)]
    everywhere = gp.fuel_mix("all", hours=3)
    assert everywhere.groupby("iso")["source"].unique().str.join("").to_dict() == {"caiso": "CAISO", "pjm": "EIA"}
    assert everywhere["datetime"].is_monotonic_decreasing
    assert set(gp.fuel_mix("pjm")["source"]) == {"EIA"} and len(own.asked) == 2

    own.trouble = SourceError("CAISO", "answered with error 503")
    assert set(gp.fuel_mix("caiso")["source"]) == set(gp.fuel_mix("all")["source"]) == {"EIA"}
    before = len(own.asked)
    gp.fuel_mix("caiso", start="2020-01-01T00")  # it has a file for each day, so nobody asks it for years
    assert len(own.asked) == before


def test_yesterday_and_today_are_worth_more_than_two_older_days_but_not_than_a_week(clock_at):
    """Texas has a file that begins with yesterday. EIA has all the hours before that, and ends about a day ago."""
    clock_at("2026-12-25 07:20")  # 1:20 AM in Texas
    gp = GridPulse(eia_api_key="k")
    gp.operators, gp._eia = {"ercot": Source("ERCOT", "ercot", hours=25)}, Source("EIA", "ercot")
    whose = lambda **asked: set(gp.fuel_mix("ercot", **asked)["source"])
    assert whose(hours=48) == {"ERCOT"} and whose(hours=168) == {"EIA"}
    assert whose(start="2026-12-24T07") == {"ERCOT"} and whose(start="2026-12-20T07") == {"EIA"}


def test_one_silent_operator_costs_only_its_own_hours(clock_at, monkeypatch):
    clock_at("2026-12-25 05:28")
    gp = GridPulse(eia_api_key="k")
    silent = Source("BPA", "bpa")
    silent.generation_history = lambda first, last: threading.Event().wait(2)
    gp.operators = {"bpa": silent, "nyiso": Source("NYISO", "nyiso")}
    gp._eia = Source("EIA", "bpa", "nyiso", "pjm")
    monkeypatch.setattr("gridpulse.client.together", lambda jobs, seconds: together(jobs, seconds / 50))
    whose = gp.fuel_mix("all", hours=3).groupby("iso")["source"].unique().str.join("").to_dict()
    assert whose == {"bpa": "EIA", "nyiso": "NYISO", "pjm": "EIA"}


def test_new_england_wants_an_account_for_its_prices_only():
    gp = GridPulse(eia_api_key="k")
    assert hasattr(gp.operators["isone"], "generation") and "isone" not in repr(gp)
    with pytest.raises(NeedsKey, match="Make a free account"):
        gp.lmp("isone")
    gp = GridPulse(eia_api_key="k", isone_username="a-name", isone_password="a-word")
    assert gp.missing_key("isone") is None and "isone" in repr(gp)


# ── Slow sources ─────────────────────────────────────────────────────────────


def test_nobody_waits_long_for_an_extra():
    assert optional(lambda: 5) == 5
    assert optional(lambda: threading.Event().wait(0.2), seconds=0.01) is None


def test_a_silent_source_is_given_up_after_a_while(web, monkeypatch):
    """Three tries of a minute each would outlast everyone who waits for the page."""
    clock = [0.0]
    monkeypatch.setattr("gridpulse._http.time.monotonic", lambda: clock[0])

    def silent(request):
        clock[0] += 20
        return httpx.ReadTimeout("nothing")

    web.on("api.example.com", silent)
    with pytest.raises(SourceError, match="did not answer in time"):
        RetryClient(source="EIA").get("https://api.example.com/")
    assert clock[0] == 40


def test_one_slow_look_up_does_not_hold_up_the_others(caplog):
    release = threading.Event()

    def broken():
        raise KeyError("a column")

    started = time.perf_counter()
    jobs = {"quick": lambda: 1, "slow": lambda: release.wait(5), "broken": broken}
    results, errors = together(jobs, seconds=0.1)
    release.set()
    assert time.perf_counter() - started < 1 and results == {"quick": 1}
    assert str(errors["slow"]) == "The source hasn't answered yet" and isinstance(errors["broken"], KeyError)
    assert "broken failed" in caplog.text and "slow" not in caplog.text
    assert together({}) == ({}, {})


def test_what_could_not_be_checked_is_said_and_never_looks_like_a_quiet_day():
    gp = GridPulse(eia_api_key="k")  # every source is down, because the stand-in for the internet knows none
    signals = gp.signals()
    assert len(signals) == 1 and signals[0]["category"] == "missing"
    assert signals[0]["headline"] == (
        "Not checked right now: demand, the days ahead, prices, generation, natural gas and weather warnings"
    )


def test_a_market_that_does_not_answer_is_named(monkeypatch):
    """Texas, the Midwest and California were down, and the list of what stands out didn't say so."""
    gp = GridPulse(eia_api_key="k")
    one = prices.table([{"datetime": utc_now(), "zone": "North Hub", "lmp": 30.0}], "ercot", "real-time, 5-min")
    monkeypatch.setattr(gp.operators["ercot"], "prices", lambda: one)
    assert gp.silent_markets(gp.lmp("all")) == ["caiso", "miso", "nyiso", "spp"]  # the other two need a key
    (signal,) = gp.signals()
    assert (
        "prices in California, prices in the Midwest, prices in New York and prices in the Great" in signal["headline"]
    )


class Auctions:
    """Plays an operator whose prices of today are out. Tomorrow's come, are missing, or make trouble."""

    def __init__(self, iso, today=20.0, tomorrow=None):
        self.iso, self.prices = iso, dict(zip(day_ahead.days(iso), (today, tomorrow), strict=True))

    def day_ahead(self, day):
        price = self.prices[day]
        if isinstance(price, Exception):
            raise price
        rows = [{"datetime": end, "zone": "Hub", "lmp": price} for end in day_ahead.hours(self.iso, day)]
        return prices.table(rows if price else None, self.iso, "day-ahead, hourly")


def test_the_prices_of_today_and_tomorrow_come_together_and_fail_apart(clock_at, caplog):
    clock_at("2026-12-25 19:00")
    trouble, gp = SourceError("MISO", "answered with error 503"), GridPulse(eia_api_key="k")
    gp.operators = {
        "caiso": Auctions("caiso"),
        "ercot": Auctions("ercot", trouble, None),
        "miso": Auctions("miso", 30.0, trouble),
        "nyiso": Auctions("nyiso", None, None),
        "isone": Auctions("isone", 25.0, 26.0),
        "spp": Auctions("spp", 10.0, 11.0),
    }
    df = gp.day_ahead("isone")
    assert df["lmp"].tolist() == [25.0] * 24 + [26.0] * 24 and df["datetime"].is_monotonic_increasing
    assert df["datetime"].iloc[0] == pd.Timestamp("2026-12-25 06:00")  # 1 AM in New England
    assert gp.day_ahead("miso")["lmp"].tolist() == [30.0] * 24 and "MISO answered with error 503" in caplog.text
    with pytest.raises(SourceError, match="error 503"):
        gp.day_ahead("ercot")
    with pytest.raises(SourceError, match="NYISO gave no day-ahead prices for today"):  # they came out yesterday
        gp.day_ahead("nyiso")
    assert gp.day_ahead("all").groupby("iso").size().to_dict() == {"caiso": 24, "miso": 24, "isone": 48, "spp": 48}
    for iso in ("pjm", "bpa"):
        with pytest.raises(BadQuestion, match="Markets with them: caiso, ercot, miso, nyiso, isone, spp"):
            gp.day_ahead(iso)


def test_one_slow_market_costs_only_its_own_prices(monkeypatch):
    """The limit for the markets has to end before the page's own, or the page would lose all of them."""
    assert INNER + 1 < SECONDS
    price = lambda iso: prices.table([{"datetime": pd.Timestamp("2026-12-25"), "zone": iso, "lmp": 20.0}], iso, "test")

    class Market:
        def __init__(self, iso, wait):
            self.prices = lambda: threading.Event().wait(wait) or price(iso)  # the tests switch off time.sleep

    gp = GridPulse(eia_api_key="k" * 40)
    gp.operators = {iso: Market(iso, 2 if iso == "caiso" else 0) for iso in ("caiso", "ercot", "miso", "nyiso", "spp")}
    monkeypatch.setattr("gridpulse.client.INNER", 0.3)
    assert set(gp.lmp("all")["iso"]) == {"ercot", "miso", "nyiso", "spp"}
