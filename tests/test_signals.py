"""What stands out: every rule at its limit, just below it, and with bad or missing data."""

import pandas as pd
import pytest

from gridpulse import intelligence as rules
from gridpulse import prices
from gridpulse.regions import REGIONS
from tests.grid import NOW, generation

HOUR = pd.Timestamp("2026-12-25 01:00")


@pytest.fixture(autouse=True)
def now(clock_at):
    clock_at(NOW)


def load(iso, share, forecast_share=None):
    """Demand and the operator's forecast for the newest hour, each as a share of the region's record."""
    record = REGIONS[iso].record_mw
    rows = [{"datetime": HOUR, "iso": iso, "type": "Demand", "mw": record * share}]
    if forecast_share:
        rows.append({"datetime": HOUR, "iso": iso, "type": "Day-ahead demand forecast", "mw": record * forecast_share})
    return pd.DataFrame(rows)


def headlines(signals):
    return [s["headline"] for s in signals]


# ── Demand ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("share, level", [(0.69, None), (0.71, "warning"), (0.86, "alert")])
def test_demand_close_to_the_record(share, level):
    signals = rules.from_demand(load("pjm", share))
    assert [s["level"] for s in signals] == ([level] if level else [])


def test_the_text_has_the_time_on_the_regions_clock_and_the_record():
    signal = rules.from_demand(load("ercot", 0.80))[0]
    assert signal["headline"] == "Demand in Texas (ERCOT) is at 80% of its record"
    assert signal["detail"] == "72.9 GW at 7:00 PM CST on Dec 24. The record is 91.1 GW, from July 2026."


def test_demand_the_operator_did_not_expect():
    more, less = rules.from_demand(load("ercot", 0.55, 0.5)), rules.from_demand(load("ercot", 0.5, 0.55))
    assert (
        headlines(more) == ["Demand in Texas (ERCOT) is 10% higher than its operator expected"]
        and more[0]["level"] == "warning"
    )
    assert (
        headlines(less) == ["Demand in Texas (ERCOT) is 9% lower than its operator expected"]
        and less[0]["level"] == "info"
    )
    assert not rules.from_demand(load("ercot", 0.5, 0.51))


def test_forecasts_that_measure_something_else_are_never_compared():
    """At EIA, SPP's forecast is always about 10% above its demand. The first version warned about it every day."""
    assert not rules.from_demand(load("spp", 0.5, 0.56))


def test_a_steady_gap_between_forecast_and_demand_is_no_surprise():
    """At EIA, the Midwest's forecast is 2% above demand in every usual hour."""
    assert not rules.from_demand(load("miso", 0.50, 0.53))  # 5.7% below the forecast, and 3.6% beyond what is usual
    signal = rules.from_demand(load("miso", 0.50, 0.55))[0]
    assert signal["headline"] == "Demand in the Midwest (MISO) is 7% lower than its operator expected"
    assert signal["detail"].endswith("a day-ahead forecast of 66.9 GW, which is usually 2.2% above demand.")
    assert rules.from_demand(load("ercot", 0.5, 0.55))[0]["detail"].endswith("a day-ahead forecast of 50.1 GW.")


def test_small_utilities_do_not_fill_the_list():
    assert not rules.from_demand(load("nwmt", 0.99))


# ── The days ahead ───────────────────────────────────────────────────────────


def test_an_old_reading_is_not_told_as_if_it_were_now():
    """Eight days after a feed had stopped, demand still "is at 86% of its record"."""
    old = load("pjm", 0.86, 0.7).assign(datetime=HOUR - pd.Timedelta(hours=4))
    assert not rules.from_demand(old)


def outlook(iso, percent):
    row = {"iso": iso, "datetime": HOUR + pd.Timedelta(hours=20), "percent_of_record": percent}
    return pd.DataFrame([{**row, "mw": REGIONS[iso].record_mw * percent / 100}])


def test_a_busy_hour_ahead():
    signal = rules.from_outlook(outlook("isone", 88.0), load("isone", 0.6))[0]
    assert (
        signal["level"] == "alert"
        and signal["headline"] == "Demand in New England (ISO-NE) is likely to reach 88% of its record"
    )
    assert "in the hour to 4:00 PM EST on Dec 25" in signal["detail"]


def test_a_region_that_is_always_busy_does_not_hide_a_cold_day_elsewhere():
    ahead = pd.concat([outlook("bpa", 86.0), outlook("pjm", 84.0)], ignore_index=True)
    now = pd.concat([load("bpa", 0.83), load("pjm", 0.55)])
    assert headlines(rules.from_outlook(ahead, now)) == [
        "Demand in the Mid-Atlantic (PJM) is likely to reach 84% of its record"
    ]


def test_no_warning_about_what_is_already_there_or_far_from_a_record():
    assert not rules.from_outlook(outlook("isone", 74.0), load("isone", 0.72))
    assert not rules.from_outlook(outlook("isone", 65.0), load("isone", 0.4))
    assert not rules.from_outlook(outlook("isone", 65.0).iloc[:0], load("isone", 0.4))


# ── Prices ───────────────────────────────────────────────────────────────────


def zones(iso="miso", when="2026-12-25 02:00", congestion=None, **lmp):
    rows = [{"datetime": pd.Timestamp(when), "zone": zone, "lmp": price} for zone, price in lmp.items()]
    if congestion:
        rows = [{**row, "congestion": part} for row, part in zip(rows, congestion, strict=True)]
    return prices.table(rows, iso, "real-time, 5-min")


@pytest.mark.parametrize("price, level", [(74, None), (76, "warning"), (201, "alert")])
def test_a_high_average_price(price, level):
    signals = rules.from_prices(zones(A=price, B=price))
    assert [s["level"] for s in signals] == ([level] if level else [])


def test_negative_prices_and_split_markets():
    negative = rules.from_prices(zones(Minnesota=-7.5, Louisiana=30.0))
    assert (
        headlines(negative) == ["Negative price in the Midwest (MISO): Minnesota"]
        and "−$7.50/MWh" in negative[0]["detail"]
    )
    split = rules.from_prices(zones(Minnesota=10.0, Louisiana=36.0))
    assert headlines(split) == ["Full power lines split the Midwest (MISO)"]
    assert split[0]["detail"] == "Louisiana pays $36.00/MWh, and Minnesota only $10.00, at 8:00 PM CST on Dec 24."


def test_full_lines_are_not_blamed_for_what_has_another_reason():
    """All of Texas was below zero, and the page said that the lines out of the Panhandle were full."""
    signal = rules.from_prices(zones("ercot", Panhandle=-12.78, Houston=-5.24))[0]
    assert signal["headline"] == "Prices below zero in all of Texas (ERCOT)"
    assert signal["detail"] == (
        "From −$12.78/MWh in Panhandle to −$5.24 in Houston, at 8:00 PM CST on Dec 24. "
        "There is more power than the whole market needs."
    )
    # New York in June 2025: $1,127 on Long Island and $976 in the north, all of it because of losses on the way
    far_apart = {"Island": 60.0, "North": 30.0}
    assert not rules.from_prices(zones("nyiso", congestion=[-0.01, 0.0], **far_apart))
    assert headlines(rules.from_prices(zones("nyiso", congestion=[-28.0, 0.0], **far_apart))) == [
        "Full power lines split New York (NYISO)"
    ]
    assert not rules.from_prices(zones(Minnesota=-0.01, Louisiana=0.0))  # a cent below zero is no news


def test_old_prices_are_not_news():
    assert not rules.from_prices(zones(when="2026-12-24 02:00", A=900.0))
    assert not rules.from_prices(zones(when="2026-12-25 00:30", A=900.0))  # the page calls these old


# ── Generation, gas and weather ──────────────────────────────────────────────


def test_mostly_renewable_now():
    windy = generation("spp", "2026-12-25 01:55", "SPP", WND=20000, SUN=100, NG=10000)
    assert headlines(rules.from_generation(windy)) == ["67% renewable power in the Great Plains (SPP)"]
    hydro = generation("bpa", "2026-12-25 01:55", "BPA", WAT=9000, NG=500)  # always so, and no news
    day_old = generation("spp", "2026-12-24 01:55", "EIA hourly", WND=20000, NG=10000)
    assert not rules.from_generation(pd.concat([hydro, day_old]))
    details = lambda **mix: rules.from_generation(generation("caiso", "2026-12-25 01:55", "CAISO", **mix))[0]["detail"]
    assert details(SUN=9000, WND=3000, NG=5000).startswith("Mostly solar, 9.0 of 17.0 GW")
    assert details(LHY=3100, WND=3000, GEO=3000, NG=5000).startswith("Led by large hydro, 3.1 of 14.1 GW")


def test_gas_that_moved_and_storage_that_is_low():
    dates = pd.to_datetime([f"2026-12-{day}" for day in (11, 14, 15, 16, 17, 22)])  # without trading on some days
    gas = pd.DataFrame({"date": dates, "price_mmbtu": [2.0, 2.5, 3.0, 3.2, 3.3, 3.45]})
    storage = {"difference_percent": -8.2, "bcf": 3012, "week_ending": "2026-12-18"}
    up, low = rules.from_gas(gas, storage)
    # Five trading days before was December 11, and that isn't a week
    assert up["headline"] == "Natural gas is 15% dearer than a week before"
    assert "from $3.00 on December 15" in up["detail"]
    assert low["headline"] == "Gas in storage is 8% below the five-year average" and low["level"] == "warning"
    assert not rules.from_gas(gas.tail(3), {"difference_percent": 2.0}) and not rules.from_gas(gas.tail(3), {})


def warnings(*rows):
    return pd.DataFrame(rows, columns=["state", "event", "why"])


def test_one_statement_for_each_kind_of_warning():
    found = rules.from_alerts(
        warnings(
            ("FL", "Hurricane Warning", "wind brings down lines"),  # no main region serves Florida
            ("WI", "Winter Storm Warning", "ice and snow bring down lines"),
            ("MI", "Winter Storm Warning", "ice and snow bring down lines"),
            ("AK", "Blizzard Warning", "ice and snow bring down lines"),
            ("TX", "Freeze Watch", "cold"),
        )
    )
    assert headlines(found) == ["Hurricane Warning in FL", "Winter Storm Warning in MI, WI"]
    assert [signal["detail"] for signal in found] == [
        "In Florida. Why it matters: wind brings down lines.",
        "Widest in Wisconsin. Why it matters: ice and snow bring down lines.",
    ]
    assert not rules.from_alerts(pd.DataFrame())


# ── The list ─────────────────────────────────────────────────────────────────


def test_the_most_serious_first_and_no_topic_fills_the_list():
    signal = lambda level, kind, i: {"level": level, "category": kind, "headline": f"{kind} {i}"}
    many = [signal("info", "gas", 0), *(signal("warning", "price", i) for i in range(6)), signal("alert", "demand", 0)]
    ranked = rules.rank(many)
    assert [s["headline"] for s in ranked] == ["demand 0", "price 0", "price 1", "price 2", "gas 0"]
    assert len(rules.rank([signal("info", str(i), 0) for i in range(20)])) == 8
