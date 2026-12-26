"""The federal data client, against a stand-in that pages, runs late and makes mistakes like the real one."""

import datetime as dt
import threading
import time

import httpx
import numpy as np
import pandas as pd
import pytest

from gridpulse._http import SourceError
from gridpulse._together import together
from gridpulse.eia import EIAClient
from gridpulse.regions import REGIONS, BadQuestion

NOW = "2026-12-25 02:00"
KEY = "k" * 40


class FakeEIA:
    """Holds rows and answers like EIA: filters, sorts, at most 5,000 rows, a total as text."""

    def __init__(self, rows, kind):
        self.rows, self.kind = rows, kind

    def __call__(self, request):
        assert request.headers["x-api-key"] == KEY and KEY not in str(request.url)
        p = dict(request.url.params)
        who = {v for k, v in p.items() if k.startswith("facets[respondent]")}
        rows = [
            r
            for r in self.rows
            if r["respondent"] in who and r["period"] >= p["start"] and r["period"] <= p.get("end", "9")
        ]
        rows.sort(key=lambda r: (r["respondent"], r[self.kind]))
        rows.sort(key=lambda r: r["period"], reverse=True)
        first, size = int(p["offset"]), min(5000, int(p["length"]))
        return {"response": {"total": str(len(rows)), "data": rows[first : first + size]}}


def hour(back):
    return f"{dt.datetime.fromisoformat(NOW) - dt.timedelta(hours=back):%Y-%m-%dT%H}"


def demand(code, back, mw, kind="D"):
    return {
        "period": hour(back),
        "respondent": code,
        "type": kind,
        "value": mw,
        "type-name": "Demand" if kind == "D" else "Day-ahead demand forecast",
    }


def live(mw, back):
    """Demand that moves a little from hour to hour, as the real one does. No number comes twice within 250 hours."""
    return mw + back * back % 499


def run(code, hours, mw, kind="D"):
    """One row for each hour."""
    return [demand(code, back, live(mw, back), kind) for back in hours]


@pytest.fixture
def eia(web, clock_at):
    clock_at(NOW)

    def make(rows, kind="type"):
        web.on("api.eia.gov", FakeEIA(rows, kind))
        return EIAClient(KEY)

    return make


def test_long_questions_are_read_page_by_page(eia, web):
    rows = [row for r in REGIONS.values() for row in run(r.eia, range(1, 241), 2000)]
    rows += [row for r in REGIONS.values() for row in run(r.eia, range(1, 241), 2100, "DF")]
    df = eia(rows).load(hours=240)
    assert len(df) == 18 * 240 * 2 and not df.duplicated().any()
    assert len(web.asked("region-data")) == 2


def test_one_region_gets_the_hours_asked_for(eia):
    assert len(eia(run("SWPP", range(1, 400), 30000)).load("SPP", hours=48)) == 48


def test_missing_and_impossible_readings_are_left_out_and_never_zero(eia):
    rows = [
        demand("PJM", 1, None),
        demand("PJM", 2, "2147480000"),
        demand("PJM", 3, "0"),
        demand("PJM", 4, "-5"),
        demand("PJM", 5, "90000"),
    ]
    df = eia(rows).load("pjm", hours=48)
    assert df["mw"].tolist() == [90000]


def test_a_sudden_collapse_is_a_bad_reading_and_a_quiet_night_is_not(eia):
    """On December 24, 2026, Arizona Public Service went from 4,818 to 1,705 MW within an hour, at EIA only."""
    rows = run("AZPS", range(2, 60), 4800) + [demand("AZPS", 1, "1705")]
    rows += run("SOCO", range(1, 9), 24000) + run("SOCO", range(9, 60), 30000)
    newest = eia(rows).grid_stress().set_index("iso")
    assert newest.loc["azps", "current_mw"] == live(4800, 2)
    assert newest.loc["azps", "datetime"] == pd.Timestamp("2026-12-25")
    assert newest.loc["soco", "current_mw"] == live(24000, 1)


def test_the_operators_forecast_is_no_reading(eia):
    """EIA shows it as demand until the reading arrives. SPP's 45,435 MW became 37,534 a quarter of an hour later."""
    rows = [*run("SWPP", range(2, 30), 37500), demand("SWPP", 1, "45435"), demand("SWPP", 1, "45435", "DF")]
    rows += [demand("SWPP", 2, "45997", "DF"), *run("PJM", range(1, 30), 92000), demand("PJM", 1, "87976", "DF")]
    client = eia(rows)
    newest = client.grid_stress().set_index("iso")
    assert newest.loc["spp", "current_mw"] == live(37500, 2)
    assert newest.loc["spp", "datetime"] == pd.Timestamp("2026-12-25")
    assert newest.loc["pjm", "current_mw"] == live(92000, 1)
    # The forecast itself stays where it belongs
    df = client.load("spp", hours=3)
    assert df[df["type"] != "Demand"]["mw"].tolist() == [45435, 45997]


def ago(times):
    """How many hours before NOW each time is."""
    return [round((pd.Timestamp(NOW) - t) / pd.Timedelta(hours=1)) for t in times]


def newest_hours(client, *regions):
    """How many hours ago each region's newest believable demand was."""
    s = client.grid_stress().set_index("iso")["datetime"]
    return ago(s[key] for key in regions)


def test_a_reading_can_hit_the_forecast_by_chance(eia):
    """New England used 15,360 MW in the hour to 8 PM on December 23, 2026, just as forecast. Montana does it often."""
    rows = [demand("ISNE", h, 16500 if h == 30 else live(15300, h)) for h in range(1, 60)]
    # 10 is a reading. 2 is too new to tell, 20 and 21 are two in a row, and 30 is far from the hours beside it
    rows += [demand("ISNE", h, rows[h - 1]["value"], "DF") for h in (2, 10, 20, 21, 30)]
    df = eia(rows).load("isone", hours=48)
    assert set(range(1, 49)) - set(ago(df[df["type"] == "Demand"]["datetime"])) == {2, 20, 21, 30}


def test_a_feed_that_stands_still_has_stopped(eia):
    """In March 2026 SPP stood at 32,864 MW for eleven days. Two equal hours can be chance."""
    rows = [demand("SWPP", h, "32864") for h in range(1, 30)] + run("SWPP", range(30, 60), 31000)
    rows += [demand("BPAT", h, "7100" if h in (8, 9) else live(6900, h)) for h in range(1, 60)]
    rows += [demand("BPAT", h, "6500", "DF") for h in range(1, 60)]  # a flat forecast is odd, but it is one
    client = eia(rows)
    assert newest_hours(client, "spp", "bpa") == [30, 1]
    df = client.load("bpa", hours=10)
    assert (df["type"] == "Demand").sum() == 10 and (df["type"] != "Demand").sum() == 10


def test_after_midnight_the_newest_hours_can_repeat_an_older_one(eia):
    """At 3 AM on Christmas 2026 EIA had the Midwest's midnight again for 1 AM, and Christmas Eve's 2 AM for 2 AM."""
    rows = run("MISO", range(3, 60), 80000) + [demand("MISO", 2, live(80000, 3)), demand("MISO", 1, live(80000, 25))]
    rows += [demand("TVA", h, live(18000, h + (h == 2))) for h in range(1, 60)]  # here the next hour is there already
    client = eia(rows)
    assert newest_hours(client, "miso", "tva") == [3, 1]
    assert 2 not in ago(client.load("tva", hours=10)["datetime"])


@pytest.mark.parametrize(
    "now, todays_forecast, first",
    [
        ("2026-12-25 03:10", True, "2026-12-24 06:00"),  # 10:10 PM Eastern. Its day began at 05:00 UTC
        ("2026-12-25 09:10", False, "2026-12-24 06:00"),  # 4:10 AM. The file with yesterday's final numbers isn't out
        ("2026-12-25 13:10", True, "2026-12-25 06:00"),  # 8:10 AM. It is, because the forecast of the 25th is there
        ("2026-12-25 16:10", False, "2026-12-24 06:00"),  # 11:10 AM, and the file is late
        ("2026-07-15 04:30", True, "2026-07-14 06:00"),  # 12:30 AM in summer. In its own time it's 11:30 PM
    ],
)
def test_the_midwests_first_readings_are_put_on_the_scale_of_the_final_ones(eia, clock_at, now, todays_forecast, first):
    """On December 24, 2026, they were 2.6 to 3.6% higher than what stood there the next day."""
    hours = pd.date_range(pd.Timestamp(now).normalize() - pd.Timedelta(days=5), now, freq="h")
    final = pd.Series([live(80000, i) for i in range(len(hours))], index=hours, dtype=float)
    shown = final * np.where(hours >= first, 1.022, 1)
    row = lambda t, mw, kind: demand("MISO", 0, mw, kind) | {"period": f"{t:%Y-%m-%dT%H}"}
    ends = pd.Timestamp(first) + pd.Timedelta(hours=23)  # the last forecast is for the day that has first readings
    ends -= pd.Timedelta(days=0 if todays_forecast else 1)
    rows = [row(t, mw, "D") for t, mw in shown.items()]
    rows += [row(t, 81000 + i, "DF") for i, t in enumerate(pd.date_range(hours[0], ends, freq="h"))]
    rows += [row(t, 500000 + mw, "D") | {"respondent": "US48"} for t, mw in shown.items()]
    client = eia(rows)
    clock_at(now)
    begin = f"{hours[24]:%Y-%m-%dT%H}"
    df = client.load("miso", start=begin).query("type == 'Demand'").set_index("datetime")["mw"].sort_index()
    assert len(df) > 48 and (df / final.reindex(df.index) - 1).abs().max() < 1e-9
    # A question that ends yesterday holds no forecast of today. It gets the same numbers, and no hour more
    end = (pd.Timestamp(now) - pd.Timedelta(hours=5)).normalize() + pd.Timedelta(hours=5)
    alone = client.load("miso", start=begin, end=f"{end:%Y-%m-%dT%H}").set_index("datetime")
    assert alone.index.max() == end
    alone = alone.query("type == 'Demand'")["mw"]
    assert (alone / final.reindex(alone.index) - 1).abs().max() < 1e-9
    client._california = lambda *_: pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    total = client.load("us48", start=begin).query("type == 'Demand'").set_index("datetime")["mw"]
    assert (total - 500000 - final.reindex(total.index)).abs().max() < 1e-6  # the national total fits


def test_a_straight_line_is_no_reading(eia):
    """EIA draws one across missing hours. On June 23, 2026 SPP's was 3,000 MW too high in the middle."""
    rows = run("SWPP", [1, *range(7, 60)], 33000)
    ends = live(33000, 1), live(33000, 7)
    rows += [demand("SWPP", h, round(ends[0] + (ends[1] - ends[0]) * (h - 1) / 6)) for h in range(2, 7)]
    assert set(ago(eia(rows).load("spp", hours=12)["datetime"])) == {1, *range(7, 13)}


def test_a_day_that_repeats_the_one_before_is_no_reading(eia):
    """Colorado had the same numbers every day from December 8 to 12, 2026."""
    rows = run("PSCO", range(25, 80), 5000) + [demand("PSCO", h, live(5000, h + 24)) for h in range(1, 25)]
    client = eia(rows)
    assert newest_hours(client, "psco") == [25]
    # Also at the start of a question, where the day before isn't part of the answer
    assert client.load("psco", start=hour(20)).empty


def test_an_hour_that_jumps_and_comes_back_is_no_reading(eia):
    """The Tennessee Valley once went from 17,594 to 44,377 MW and back within two hours."""
    rows = [demand("TVA", 1, "44377"), *run("TVA", range(2, 60), 17600)]
    rows += [demand("AZPS", 5, "6900"), *run("AZPS", [h for h in range(1, 60) if h != 5], 4000)]
    rows += run("ERCO", range(1, 9), 50000) + run("ERCO", range(9, 60), 60000)  # a steep evening is real
    client = eia(rows)
    assert newest_hours(client, "tva", "azps", "ercot") == [2, 1, 1]
    assert client.load("azps", hours=8)["mw"].max() < 4100
    assert len(client.load("ercot", hours=20)) == 20


def test_a_region_with_a_forecast_and_no_demand_is_left_out(eia):
    assert eia(run("PJM", range(-3, 9), 90000, "DF")).load("pjm", hours=4).empty


def test_the_forecast_never_sees_a_number_that_is_no_reading(eia):
    rows = [demand("PJM", 1, "300"), *run("PJM", range(2, 200), 90000)]
    rows += [demand("SWPP", 1, "45435"), demand("SWPP", 1, "45435", "DF"), *run("SWPP", range(2, 200), 37500)]
    # The newest hours of the national total don't hold every utility yet
    rows += [demand("US48", 1, "300000"), *run("US48", range(2, 200), 500000)]
    history, operators = eia(rows).demand_history(58)
    least = min(live(0, h) for h in range(2, 200))
    assert history.min().to_dict() == {"pjm": 90000 + least, "spp": 37500 + least, "us48": 500000 + least}
    assert history.notna().sum().to_dict() == {"pjm": 198, "spp": 198, "us48": 198}
    assert operators.columns.tolist() == ["spp"] and operators["spp"].notna().sum() == 1


def test_a_region_that_is_days_behind_is_still_found(eia):
    rows = run("PJM", range(1, 60), 90000) + run("SOCO", range(140, 200), 30000)
    df = eia(rows).load(hours=6)
    newest = df.groupby("iso")["datetime"].max()
    assert newest["pjm"] == pd.Timestamp("2026-12-25 01:00") and newest["soco"] == pd.Timestamp("2026-12-19 06:00")
    assert df.groupby("iso").size().to_dict() == {"pjm": 6, "soco": 6}


def test_forecast_hours_ahead_do_not_count_as_the_newest_demand(eia):
    df = eia(run("NYIS", range(1, 40), 19000) + run("NYIS", range(-6, 40), 18000, "DF")).load("nyiso", hours=3)
    assert (df["type"] == "Demand").sum() == 3 and (df["type"] != "Demand").sum() == 3 + 7


def test_demand_against_the_record_uses_each_regions_newest_hour(eia):
    rows = [
        demand("ERCO", 1, "45537.5"),
        demand("ERCO", 2, "50000"),
        demand("MISO", 1, None),
        demand("MISO", 2, 110000 * 1.022),  # a first reading, see below
    ]
    s = eia(rows).grid_stress().set_index("iso")
    assert s.loc["ercot", "stress_pct"] == 50 and s.loc["ercot", "stress_level"] == "moderate"
    assert s.loc["miso", "current_mw"] == pytest.approx(110000) and s.loc["miso", "stress_level"] == "critical"
    assert s.loc["miso", "datetime"] == pd.Timestamp("2026-12-25 00:00")


def test_the_national_total_skips_the_hour_that_is_still_filling_up(eia):
    rows = [demand("US48", 1, "400000"), demand("US48", 2, "455143.8"), demand("US48", 3, "500000")]
    total = eia(rows).total_demand()
    assert total == {"datetime": pd.Timestamp("2026-12-25 00:00"), "mw": 455143.8, "percent_of_record": 60.0}


def test_the_national_total_is_never_added_to_the_regions(eia):
    rows = [demand("PJM", 1, "90000"), demand("US48", 1, "500000")]
    assert set(eia(rows).load(hours=3)["iso"]) == {"pjm"}


def test_generation_by_fuel(eia):
    row = lambda fuel, back, mwh: {"period": hour(back), "respondent": "CISO", "fueltype": fuel, "value": mwh}
    rows = [
        row("NG", 22, "8000"),
        row("SUN", 22, "-60"),
        row("BAT", 22, "-900"),
        row("COL", 22, None),
        row("NG", 23, "7000"),
    ]
    df = eia(rows, "fueltype").fuel_mix("caiso", hours=1)
    assert df.set_index("fuel")["mwh"].to_dict() == {"Battery": -900, "Natural Gas": 8000, "Solar": -60}
    assert df["is_renewable"].tolist() == [False, False, True] and set(df["source"]) == {"EIA hourly"}


def test_a_wrong_key_is_explained_and_never_repeated(web, clock_at):
    clock_at(NOW)
    web.on("api.eia.gov", 403)
    with pytest.raises(SourceError) as error:
        EIAClient(KEY).load("pjm")
    assert str(error.value) == "EIA refused the request. Check EIA_API_KEY in .env"


def test_when_eia_goes_down_the_last_good_numbers_stay(eia, web, monkeypatch):
    client = eia([demand("PJM", 1, "90000")])
    first = client.load("pjm", hours=2)
    from gridpulse import eia as module

    later = module._load_cache._now() + 1000
    monkeypatch.setattr(module._load_cache, "_now", lambda: later)
    web.on("api.eia.gov", 504)
    pd.testing.assert_frame_equal(client.load("pjm", hours=2), first)


# ── California, where EIA counts the charging of batteries ───────────────────

NOON = [demand("CISO", h, live(29600, h)) for h in range(1, 60)] + [demand("CISO", 1, "19700", "DF")]
NATION = run("US48", range(1, 60), 500000)


def its_own(first, last):
    """What the state's grid operator says: 10,700 MW less in every hour."""
    hours = pd.date_range(first, last, freq="h")
    back = ((pd.Timestamp(NOW) - hours) / pd.Timedelta(hours=1)).astype(int)
    return pd.Series([live(29600, b) - 10700.0 for b in back], index=hours)


def test_california_has_its_own_demand_and_the_nation_is_corrected(eia):
    client = eia(NOON + NATION)
    client._california = its_own
    here = client.load("caiso", hours=3)
    assert here[here["type"] == "Demand"]["mw"].iloc[0] == 18900 and (here["type"] != "Demand").sum() == 1
    assert client.total_demand()["mw"] == live(500000, 2) - 10700
    assert client.demand_history(58)[0]["caiso"].max() < 20000
    # Also for a question about the nation alone, and California doesn't slip into the answer
    alone = client.load("us48", start=hour(9), end=hour(4))
    assert set(alone["iso"]) == {"us48"} and alone["mw"].max() < 490000


def test_without_californias_own_numbers_its_demand_is_left_out(eia):
    def silent(first, last):
        raise SourceError("CAISO", "did not answer in time")

    client = eia([*NOON, *NATION, demand("CISO", 2, "19700", "DF")])
    client._california = silent
    assert "Demand" not in set(client.load("caiso", hours=3)["type"])
    # The operator's forecast leaves the charging out too, so the total can still be put right
    assert client.total_demand()["mw"] == live(500000, 2) - (live(29600, 2) - 19700)


def test_the_other_regions_do_not_wait_long_for_california(eia, web, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr("gridpulse.eia.together", lambda jobs, seconds: together(jobs, min(seconds, 0.05)))
    client = eia(NOON + NATION + run("PJM", range(1, 60), 90000))
    client._california = lambda first, last: release.wait(5)
    started = time.perf_counter()
    assert set(client.grid_stress()["iso"]) == {"pjm"}
    release.set()
    assert time.perf_counter() - started < 1
    # It looks further back for regions that are days behind, and not for California
    first, second = (str(r.url) for r in web.asked("region-data"))
    assert "CISO" in first and "CISO" not in second and "MISO" in second


def test_what_is_wrong_in_a_region_is_taken_out_of_the_national_total(eia):
    """A false 44,377 MW in the Tennessee Valley once made the whole country 27 GW too high for an hour."""
    usual = {"TVA": 17600, "SWPP": 36000, "ERCO": 50000}
    seen = {(code, h): live(mw, h) for code, mw in usual.items() for h in range(1, 60)}
    right = {h: 400000 + sum(seen[code, h] for code in usual) for h in range(1, 60)}
    seen |= {("TVA", 5): 44377} | {("SWPP", h): 32864 for h in range(10, 20)}  # one stands still, one jumps
    rows = [demand(code, h, mw) for (code, h), mw in seen.items()]
    rows += [demand("SWPP", h, live(36000, h) * 1.1, "DF") for h in range(1, 60)]  # always a tenth too high
    rows += [demand("US48", h, 400000 + sum(seen[code, h] for code in usual)) for h in range(1, 60)]
    client = eia(rows)
    client._california = its_own
    total = client.load("us48", hours=40)
    assert len(total) == 40 and set(total["iso"]) == {"us48"}
    assert total["mw"].tolist() == pytest.approx([right[h] for h in ago(total["datetime"])], abs=2)


def test_the_national_total_with_a_region_that_has_no_reading(eia):
    """EIA leaves such a region out of its sum. On November 2, 2026, two of them were missing, and 14 GW with them."""
    here = {h: live(8000, h) for h in range(1, 60)}
    steps = {3: "newest", 20: "alone", 30: "day before", 31: "day before"}
    rows = [demand("DUK", h, mw) for h, mw in here.items() if h > 3 and h not in steps]
    rows += [demand("DUK", h, mw * 0.8, "DF") for h, mw in here.items() if h not in (30, 31)]
    has = {row["period"] for row in rows if row["type"] == "D"}
    rows += [demand("US48", h, 400000 + (mw if hour(h) in has else 0)) for h, mw in here.items()]
    client = eia(rows)
    client._california = its_own
    total = client.load("us48", hours=40).set_index("datetime")["mw"]
    off = {h: round(mw - 400000 - here[h]) for h, mw in zip(ago(total.index), total, strict=True)}
    # From the hours beside it at 20, and from the day before at 30 and 31. The rest is exact, within a rounding error
    assert len(off) == 40 and {h for h, miss in off.items() if abs(miss) > 2} <= {20, 30, 31}
    assert max(map(abs, off.values())) < 600  # EIA's own sum is 8,000 too low there


# ── Generation ───────────────────────────────────────────────────────────────


def mix(code, back, **mw):
    return [{"period": hour(back), "respondent": code, "fueltype": k, "value": str(v)} for k, v in mw.items()]


def lively(code, hours, **more):
    """Gas and wind that move, and a nuclear plant that doesn't."""
    return [row for h in hours for row in mix(code, h, NG=live(8000, h), WND=live(900, h + 5), NUC=2200, **more)]


@pytest.mark.parametrize("stopped, last", [("a day that repeats the one before", 44), ("a feed that stands still", 45)])
def test_generation_that_repeats_itself_is_no_reading(eia, stopped, last):
    """From June 2 to 8, 2026, PJM had the numbers of June 1 every day."""
    rows = lively("PJM", range(44, 120))
    for h in range(20, 44):
        same = h + 24 if "day" in stopped else 44
        rows += mix("PJM", h, NG=live(8000, same), WND=live(900, same + 5), NUC=2200)
    newest = eia(rows, "fueltype").fuel_mix("pjm", hours=1)
    assert ago(newest["datetime"]) == [last] * 3


def test_generation_that_stood_still_for_days_is_no_reading(eia):
    """In January 2026 the Great Plains had 9,176 MW of wind for days, and 19,000 in truth."""
    rows = lively("SWPP", range(130, 200)) + [r for h in range(20, 130) for r in mix("SWPP", h, NG=8000, WND=9176)]
    assert ago(eia(rows, "fueltype").fuel_mix("spp", hours=1)["datetime"]) == [130] * 3


def test_an_hour_of_nothing_or_of_far_too_much_is_no_generation(eia):
    """New England had 0 MW between 13,695 and 12,073, and the Tennessee Valley 60,653 between 26,445 and 25,036."""
    rows = lively("TVA", [h for h in range(21, 90) if h != 25])
    rows += mix("TVA", 20, NG=0, WND=0, NUC=0) + mix("TVA", 25, NG=30000, WND=900, NUC=2200)
    assert set(ago(eia(rows, "fueltype").fuel_mix("tva", hours=6)["datetime"])) == {21, 22, 23, 24, 26}


def test_what_other_means_in_california_and_new_england(eia):
    rows = [row for code in ("CISO", "ISNE", "ERCO") for row in lively(code, range(22, 60), OTH=600)]
    client = eia(rows, "fueltype")
    named = lambda key: set(client.fuel_mix(key, hours=1)["fuel"]) - {"Natural Gas", "Wind", "Nuclear"}
    assert [named(key) for key in ("caiso", "isone", "ercot")] == [{"Battery"}, {"Biomass"}, {"Other"}]


# ── State prices ─────────────────────────────────────────────────────────────


def test_state_prices_skip_totals_and_compare_with_the_year_before(web, clock_at):
    clock_at(NOW)
    months = [f"2026-{m:02d}" for m in range(10, 0, -1)] + ["2025-12", "2025-11", "2025-10"]
    rows = [
        {
            "period": p,
            "stateid": s,
            "stateDescription": n,
            "price": "11" if i == 0 else "10",
            "customers": "2000000",
            "sales": "2000",
            "revenue": "200",
        }
        for s, n in (("OR", "Oregon"), ("US", "U.S. Total"), ("NEW", "New England"))
        for i, p in enumerate(months)
    ]
    rows.append({"period": "2026-10", "stateid": "HI", "stateDescription": "Hawaii", "price": None})
    web.on("retail-sales", {"response": {"total": str(len(rows)), "data": rows}})
    df = EIAClient(KEY).state_retail_prices("Industrial").set_index("state", drop=False)
    assert list(df.index) == ["OR", "US"] and df["state_name"]["US"] == "United States"  # "NEW" is New England
    assert df.loc[["OR"]].to_dict("records") == [
        {
            "state": "OR",
            "state_name": "Oregon",
            "price_cents_kwh": 11.0,
            "period": "2026-10",
            "avg_12m_cents_kwh": 10.0,
            "delta_pct": 10.0,
            "year_before_cents_kwh": 10.0,
            "bill_usd_month": 100.0,  # 200 million dollars from 2 million customers
            "use_kwh_month": 1000,
        }
    ]
    with pytest.raises(ValueError, match="Unknown sector"):
        EIAClient(KEY).state_retail_prices("bakery")


def test_a_year_of_power_in_each_state(web, clock_at):
    clock_at(NOW)
    months = [f"2026-{m:02d}" for m in range(10, 0, -1)] + ["2025-12", "2025-11", "2025-10"]
    fuel = lambda place, code, gwh: [
        {"period": p, "location": place, "fueltypeid": code, "generation": str(gwh)} for p in months
    ]
    rows = fuel("OK", "ALL", 100) + fuel("OK", "WND", 60) + fuel("OK", "NG", 30) + fuel("US", "ALL", 9000)
    rows += fuel("PR", "ALL", 5) + fuel("CT", "ALL", 50) + fuel("CT", "NUC", 55)  # pumping water takes the difference
    web.on("electric-power-operational-data", {"response": {"total": str(len(rows)), "data": rows}})
    df = EIAClient(KEY).state_generation()
    made = {iso: dict(zip(g["fuel_code"], g["mwh"] / 1000, strict=True)) for iso, g in df[df["mwh"] > 0].groupby("iso")}
    states = {"OK": {"WND": 720, "NG": 360, "OTH": 120}, "CT": {"NUC": 660}}  # 12 months, and not 13
    assert made == {**states, "US": {"OTH": 108000}}
    assert set(df["datetime"]) == {pd.Timestamp("2026-10-01")}


def test_the_year_that_is_not_over_is_compared_with_the_same_days(web, clock_at):
    clock_at("2025-03-02 12:00")  # 7 AM Eastern
    days = pd.date_range("2024-01-01", "2025-03-02")
    use = {2024: 1000, 2025: 1100}
    rows = [{"period": f"{d:%Y-%m-%d}", "respondent": "ERCO", "value": str(use[d.year] * 1000)} for d in days]
    rows[-1]["value"] = "5"  # today has only a few hours
    web.on("daily-region-data", {"response": {"total": str(len(rows)), "data": rows[::-1]}})
    df = EIAClient(KEY).demand_by_year("ercot")
    assert df["year"].tolist() == [2024, 2025] and df["twh"].tolist() == [366.0, 66.0]  # 31 + 28 days, and March 1
    assert df["last_day"].dt.strftime("%Y-%m-%d").tolist() == ["2024-12-31", "2025-03-01"]
    assert pd.isna(df["change_pct"][0]) and df["change_pct"][1] == 8.2  # 60 days with 1,100 against 61 with 1,000


def test_the_key_never_follows_a_redirect(web, clock_at):
    clock_at(NOW)
    web.on("api.eia.gov", httpx.Response(302, headers={"location": "https://elsewhere.example/x"}))
    with pytest.raises(SourceError, match="error 302"):
        EIAClient(KEY).state_generation()
    assert not web.asked("elsewhere.example")


def test_a_place_without_the_total_of_a_month_is_left_out(web, clock_at):
    """Washington, D.C. had 53% renewable power, because the gas of four months and one total were missing."""
    clock_at(NOW)
    months = [f"2026-{m:02d}" for m in range(10, 0, -1)] + ["2025-12", "2025-11"]
    rows = [
        {
            "period": p,
            "location": place,
            "fueltypeid": "ALL",
            "generation": None if (place, p) == ("DC", "2026-10") else "5",
        }
        for place in ("DC", "OK")
        for p in months
    ]
    web.on("electric-power-operational-data", {"response": {"total": str(len(rows)), "data": rows}})
    assert set(EIAClient(KEY).state_generation()["iso"]) == {"OK"}


def test_every_year_of_one_state(web, clock_at):
    clock_at(NOW)
    amounts = {("2005", "ALL"): 100, ("2005", "COW"): 80, ("2025", "ALL"): 120, ("2025", "WND"): 60}
    rows = [
        {"period": year, "location": "OK", "fueltypeid": code, "generation": str(gwh)}
        for (year, code), gwh in amounts.items()
    ]
    web.on("electric-power-operational-data", {"response": {"total": str(len(rows)), "data": rows}})
    client = EIAClient(KEY)
    df = client.generation_by_year("OK")
    made = {(f"{r.datetime:%Y-%m-%d}", r.fuel_code): r.mwh / 1000 for r in df[df["mwh"] > 0].itertuples()}
    old = {("2005-12-31", "COL"): 80, ("2005-12-31", "OTH"): 20}
    assert made == {**old, ("2025-12-31", "WND"): 60, ("2025-12-31", "OTH"): 60} and set(df["iso"]) == {"OK"}
    client.generation_by_year("OK")
    (asked,) = web.asked("electric-power-operational-data")
    assert asked.url.params["frequency"] == "annual" and asked.url.params["facets[location][0]"] == "OK"


def test_pjm_labels_its_forecast_by_the_start_of_the_hour(eia):
    # The hour that ends at 01:00 is called 00:00 in PJM's forecast and 01:00 in New York's
    rows = [row for code in ("PJM", "NYIS") for row in run(code, (1, 2, 3), 10000)]
    df = eia([*rows, demand("PJM", 2, "91000", "DF"), demand("NYIS", 1, "15000", "DF")]).load(hours=3)
    expected = df[df["type"] != "Demand"].set_index("iso")["datetime"]
    assert set(expected) == {pd.Timestamp("2026-12-25 01:00")} and set(expected.index) == {"pjm", "nyiso"}


def test_the_national_forecast_holds_pjms_at_the_right_hour(eia):
    """EIA adds PJM's forecast to everyone else's by its label, an hour early. In the evening that is up to 11 GW."""
    pjm = {h: 90000 - 2000 * h for h in range(-3, 9)}
    rows = run("US48", range(1, 9), 500000) + [demand("PJM", h, mw, "DF") for h, mw in pjm.items()]
    client = eia(rows + [demand("US48", h, 400000 + mw, "DF") for h, mw in pjm.items()])
    client._california = its_own
    df = client.load("us48", hours=8).query("type != 'Demand'")
    assert {h: mw - 400000 for h, mw in zip(ago(df["datetime"]), df["mw"], strict=True) if h < 8} == {
        h: pjm[h + 1] for h in range(-3, 8)
    }


def test_a_sum_without_one_of_the_forecasts_is_no_national_forecast(eia):
    """The operators' sum was 6% too low in every fifth hour, and GridPulse seemed to be better than they are."""
    rows = [row for code in ("US48", "PJM", "SWPP") for row in run(code, range(1, 9), 30000)]
    for code in ("US48", "PJM", "SWPP"):
        rows += [demand(code, h, 31000, "DF") for h in range(9) if (code, h) != ("SWPP", 4)]
    client = eia(rows)
    client._california = its_own
    df = client.load("us48", hours=8).query("type != 'Demand'")
    hours = set(ago(df["datetime"]))
    assert 4 not in hours and {2, 3, 5, 6} <= hours


@pytest.mark.parametrize("missing, first", [(0, 60), (40000, 60), (100000, 28)])
def test_nor_is_a_sum_without_many_small_utilities(eia, missing, first):
    """For three weeks in early 2026 about 13 GW were missing, and nothing said so. It is noticed within half a day."""
    rows = run("US48", range(1, 61), 500000) + run("PJM", range(1, 61), 90000) + run("PJM", range(-20, 61), 91000, "DF")
    rows += [demand("US48", h, 500000 - missing * (h <= 40), "DF") for h in range(-20, 61)]
    client = eia(rows)
    client._california = its_own
    hours = set(ago(client.load("us48", hours=60).query("type != 'Demand'")["datetime"]))
    gone = set(range(-20, 61)) - hours - {60}  # the oldest hour has no reading of the day before beside it
    assert gone == (set() if first == 60 else set(range(-20, first + 1)))


def test_the_national_forecast_ends_at_midnight_in_the_east(eia):
    # After that only the western utilities are in EIA's sum, and it would look like a collapse
    rows = run("US48", range(1, 9), 500000)
    rows += [demand("US48", h, "60000" if h < -3 else "490000", "DF") for h in range(-6, 9)]
    df = eia(rows).load("us48", hours=8)
    expected = df[df["type"] != "Demand"]
    assert expected["datetime"].max() == pd.Timestamp("2026-12-25 05:00") and expected["mw"].min() == 490000
    assert df[df["type"] == "Demand"]["datetime"].max() == pd.Timestamp("2026-12-25 00:00")


def test_pjms_hour_after_midnight_waits_for_the_next_forecast(eia):
    df = eia(run("PJM", range(1, 5), 90000) + run("PJM", range(-3, 5), 85000, "DF")).load("pjm", hours=4)
    # 05:00 UTC is midnight. PJM's own label 04:00 is the hour that ends then, and 05:00 is the leftover
    assert df[df["type"] != "Demand"]["datetime"].max() == pd.Timestamp("2026-12-25 05:00")


def test_after_midnight_the_forecasts_wait_for_the_new_day(eia, clock_at):
    """At 12:26 AM in the East, PJM and most eastern utilities haven't published the day that has just begun."""
    rows = run("US48", range(1, 9), 500000) + run("PJM", range(1, 9), 90000)
    ahead = {0: 516000, -1: 511000, -2: 501000, -3: 500000, -4: 248000, -5: 83000}  # -3 is midnight in the East
    rows += [demand("US48", h, mw, "DF") for h, mw in ahead.items()]
    rows += [demand("PJM", h, mw, "DF") for h, mw in ((0, 90200), (-1, 88000), (-2, 85000), (-3, 93600))]
    client = eia(rows)
    clock_at("2026-12-25 05:26")
    last = lambda key: client.load(key, hours=8).query("type != 'Demand'")["datetime"].max()
    assert last("us48") == last("pjm") == pd.Timestamp("2026-12-25 05:00")


def test_a_number_corrected_between_two_pages_counts_once(eia):
    rows = run("PJM", range(1, 60), 90000) + [demand("PJM", 5, "91234")]
    df = eia(rows).load("pjm", hours=48)
    assert len(df) == 48 and df["datetime"].is_unique


def test_a_long_question_is_read_in_pieces(eia, web, monkeypatch):
    monkeypatch.setattr("gridpulse.eia.MAX_ROWS", 5000)  # 5000 / 36 - 25 - 48 = 65 hours of 18 regions at a time
    rows = [row for r in REGIONS.values() for kind in ("D", "DF") for row in run(r.eia, range(1, 201), 2000, kind)]
    rows = [{**row, "value": row["value"] + (row["type"] == "DF")} for row in rows]
    df = eia(rows).load(start=hour(200))
    assert len(df) == 18 * 200 * 2 and not df.duplicated(["datetime", "iso", "type"]).any()
    assert len({str(r.url.params["start"]) for r in web.asked("region-data")}) == 4


def test_a_question_with_only_an_end_counts_back_from_there(eia):
    client = eia(run("PJM", range(1, 200), 90000))
    assert ago(client.load("pjm", end=hour(100), hours=5)["datetime"]) == [100, 101, 102, 103, 104]
    with pytest.raises(BadQuestion, match="The start has to be before the end"):
        client.load("pjm", start=hour(5), end=hour(50))


def test_a_question_that_is_far_too_wide_is_refused(eia, monkeypatch):
    monkeypatch.setattr("gridpulse.eia.MAX_ROWS", 5000)
    rows = [row for r in REGIONS.values() for row in lively(r.eia, range(1, 121))]
    with pytest.raises(BadQuestion, match="EIA has 6,480 rows for that. Ask for less time or for one region"):
        eia(rows, "fueltype").fuel_mix(hours=100)
