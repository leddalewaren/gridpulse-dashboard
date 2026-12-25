"""The grid operators' own feeds: prices and generation, minutes old, and the day-ahead prices.

The samples in tests/data are real answers from December 24 and 25, 2026, cut down to a few rows. The
right numbers were added up by hand from those files, or they come from another page of the same operator. PJM
and New England need an account, so their answers are written by hand after their public documentation:
PJM's "Data Miner 2 API guide" and https://webservices.iso-ne.com/docs/v1.1/.
"""

import datetime as dt
import io
import json
import threading
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import httpx
import pandas as pd
import pytest

from gridpulse import day_ahead, fuels, prices
from gridpulse._cache import Cache
from gridpulse._http import SourceError
from gridpulse.bpa import BPAClient
from gridpulse.caiso import CAISOClient
from gridpulse.ercot import ERCOTClient
from gridpulse.isone import ISONEClient, ISONEPrices
from gridpulse.miso import MISOClient
from gridpulse.nyiso import NYISOClient
from gridpulse.pjm import PJMClient
from gridpulse.regions import REGIONS
from gridpulse.spp import SPPClient

DATA = Path(__file__).parent / "data"
T = pd.Timestamp
PAGE = (
    b"<!doctype html>\n<html><head><title>Maintenance</title></head>\n<body>We are down, sorry, come back soon</body>"
)


def sample(name):
    return (DATA / name).read_bytes()


def zipped(content, name="20261224_PRC_INTVL_LMP_RTM_v3.csv"):
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr(name, content)
    return file.getvalue()


def pjm(*days, zones=("PSEG", "COMED"), versions=(0,)):
    """PJM's hourly prices for some days, by hand. A zone costs $30 at midnight and one dollar more every hour.

    `versions` are corrections in dollars. The guide says: "LMP data is versioned. Set parameter
    'row_is_current' to 'true' to retrieve latest version data only."
    """

    def answer(request):
        asked = dict(request.url.params)
        day, newest_only = asked["datetime_beginning_ept"], asked.get("row_is_current", "").lower() == "true"
        rows = [
            {
                "datetime_beginning_ept": f"{day}T{hour:02}:00:00",
                "pnode_name": zone,
                "type": "ZONE",
                "system_energy_price_rt": 28.0 + hour,
                "total_lmp_rt": 30.0 + hour + correction,
                "congestion_price_rt": 1.5 + correction,
                "marginal_loss_price_rt": 0.5,
                "row_is_current": number == len(versions),
                "version_nbr": number,
            }
            for hour in range(24)
            for zone in zones
            for number, correction in enumerate(versions, 1)
            if day in days and (number == len(versions) or not newest_only)
        ]
        return {"links": [], "items": rows, "searchSpecification": {}, "totalRows": len(rows)}

    return answer


def new_england(*places):
    """New England's five-minute prices, by hand: (place, price, energy, congestion, loss)."""
    rows = [
        {
            "BeginDate": "2026-12-24T21:00:00.000-05:00",
            "Location": {"@LocId": str(4000 + i), "@LocType": "LOAD ZONE", "$": place},
            "LmpTotal": price,
            "EnergyComponent": energy,
            "CongestionComponent": congestion,
            "LossComponent": loss,
        }
        for i, (place, price, energy, congestion, loss) in enumerate(places)
    ]
    return {"FiveMinLmps": {"FiveMinLmp": rows if len(rows) > 1 else rows[0]}}


NEW_ENGLAND = new_england(
    (".H.INTERNAL_HUB", 32.25, 32.1, 0, 0.15),
    (".Z.MAINE", -4.55, 32.1, -35.1, -1.55),
    (".Z.NEWHAMPSHIRE", 31.9, 32.1, 0, -0.2),
    (".Z.VERMONT", 31.7, 32.1, 0, -0.4),
    (".Z.CONNECTICUT", 32.0, 32.1, 0, -0.1),
    (".Z.RHODEISLAND", 32.2, 32.1, 0, 0.1),
    (".Z.SEMASS", 32.3, 32.1, 0, 0.2),
    (".Z.WCMASS", 32.4, 32.1, 0, 0.3),
    (".Z.NEMASSBOST", 32.5, 32.1, 0, 0.4),
    (".I.SALBRYNB345 1", 29.8, 32.1, 0, -2.3),
)


class Feed(NamedTuple):
    client: Callable
    ask: str
    host: str  # a part of the address that no other feed has
    answer: Any
    now: str  # when the answer was saved, in UTC


FEEDS = {
    "caiso prices": Feed(
        CAISOClient, "prices", "oasis.caiso.com", zipped(sample("caiso_prices.csv")), "2026-12-25 02:20:27"
    ),
    "caiso generation": Feed(CAISOClient, "generation", "fuelsource.csv", sample("caiso_fuel.csv"), "2026-12-25 02:03"),
    "nyiso prices": Feed(NYISOClient, "prices", "realtime_zone_lbmp", sample("nyiso_prices.csv"), "2026-12-25 02:03"),
    "nyiso generation": Feed(NYISOClient, "generation", "rtfuelmix", sample("nyiso_fuel.csv"), "2026-12-25 02:03"),
    "ercot prices": Feed(ERCOTClient, "prices", "system-wide-prices", sample("ercot_prices.json"), "2026-12-25 01:52"),
    "ercot generation": Feed(ERCOTClient, "generation", "fuel-mix", sample("ercot_fuel.json"), "2026-12-25 01:52"),
    "miso prices": Feed(MISOClient, "prices", "GetLmpConsolidated", sample("miso_prices.json"), "2026-12-25 01:52"),
    "miso generation": Feed(MISOClient, "generation", "api/FuelMix", sample("miso_fuel.json"), "2026-12-25 02:03"),
    "spp prices": Feed(SPPClient, "prices", "rtbm-lmp", sample("spp_prices.csv"), "2026-12-25 02:19:38"),
    "spp generation": Feed(SPPClient, "generation", "gen-mix", sample("spp_fuel.csv"), "2026-12-25 02:03"),
    "bpa generation": Feed(BPAClient, "generation", "baltwg3", sample("bpa.txt"), "2026-12-25 01:52"),
    "isone generation": Feed(ISONEClient, "generation", "genfuelmix", sample("isone_fuel.json"), "2026-12-25 12:09"),
    "pjm prices": Feed(lambda: PJMClient("a-key"), "prices", "api.pjm.com", pjm("2026-12-23"), "2026-12-25 02:00"),
    "isone prices": Feed(
        lambda: ISONEPrices("a-name", "a-word"), "prices", "webservices.iso-ne.com", NEW_ENGLAND, "2026-12-25 02:06"
    ),
}
PRICES = [name for name in FEEDS if name.endswith("prices")]


@pytest.fixture
def read(web, clock_at):
    """Asks one feed and returns its table. It gets the saved answer, unless the test brings another one."""

    def ask(name, answer=None, now=None):
        feed = FEEDS[name]
        clock_at(now or feed.now)
        web.on(feed.host, feed.answer if answer is None else answer)
        Cache.clear_all()
        return getattr(feed.client(), feed.ask)()

    return ask


def ask_again(name):
    return getattr(FEEDS[name].client(), FEEDS[name].ask)()


def wait(monkeypatch, hours):
    """Makes the memory of all feeds believe that hours have gone by."""
    for cache in list(Cache._all):
        then = cache._now() + hours * 3600
        monkeypatch.setattr(cache, "_now", lambda then=then: then)


# ── Prices ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", PRICES)
def test_every_price_table_has_the_same_shape(read, name):
    df = read(name)
    assert list(df.columns) == prices.COLUMNS and set(df["iso"]) == {name.split()[0]}
    assert df["zone"].is_unique and df["lmp"].is_monotonic_decreasing and df["lmp"].notna().all()
    assert df["datetime"].nunique() == 1 and df["datetime"].dt.tz is None


@pytest.mark.parametrize(
    "name, carbon", [(name, 5.9 if "caiso" in name else 0) for name in PRICES if "ercot" not in name]
)
def test_a_price_is_the_sum_of_its_parts(read, name, carbon):
    df = read(name)
    # California's price also holds its carbon market. The file gives $5.90 for it, the same at every hub
    rest = df["lmp"] - df["energy"] - df["congestion"] - df["loss"]
    assert rest.tolist() == pytest.approx([carbon] * len(df), abs=0.02)


def test_california_prices_are_from_the_newest_interval_that_is_over(read):
    df = read("caiso prices")  # the file goes on to 02:25, an interval that is still running
    assert df.set_index("zone")["lmp"].to_dict() == {
        "NP15 (Northern California)": 38.76,
        "ZP26 (Central California)": 36.54,
        "SP15 (Southern California)": 34.65,
    }
    assert set(df["datetime"]) == {T("2026-12-25 02:20")}


def test_a_note_instead_of_prices_from_california_is_a_failure(read):
    with pytest.raises(SourceError, match="CAISO sent no prices"):
        read("caiso prices", zipped("<OASISReport>No data returned</OASISReport>", "INVALID_REQUEST.xml"))


def test_the_last_line_of_a_day_is_the_next_midnight(web, clock_at):
    """The time 00:00 is there twice, and only the first one belongs to the day. It ends the hour before."""
    clock_at("2026-12-25 05:28")
    lines = sample("caiso_net_demand.csv").decode().splitlines()
    assert lines[1].startswith("00:00,") and lines[-1].startswith("00:00,") and lines[1] != lines[-1]
    both = dict.fromkeys(("d20261222", "d20261223"), "\n".join(lines))
    hours = california(web, "2026-12-23 07:30", "2026-12-23 09:00", **both)
    average = lambda rows: pytest.approx(sum(float(row.split(",")[2]) for row in rows) / 12)
    assert hours.tolist() == [average([*lines[-12:-1], lines[1]]), average(lines[2:14])]


def test_new_york_writes_congestion_the_other_way_round(read):
    df = read("nyiso prices").set_index("zone")
    assert len(df) == 11 and set(df["datetime"]) == {T("2026-12-25 02:05")}
    # The file says -15.53 for Long Island. Its price is the highest, so full power lines make it dearer
    assert df.loc["Long Island", ["lmp", "congestion", "loss"]].tolist() == [41.02, 15.53, 2.71]
    # Energy costs the same in every zone, and only the right sign shows that
    assert set(df["energy"]) == {22.78}


def test_prices_below_zero_stay_below_zero(read):
    df = read("nyiso prices", sample("nyiso_night_prices.csv"), "2026-12-24 06:04").set_index("zone")
    assert df["lmp"].iloc[-1] == df.loc["North (Plattsburgh)", "lmp"] == -3.52
    assert df["energy"].tolist() == pytest.approx([-3.56] * 11, abs=0.015)


def test_texas_has_thirteen_places_and_not_their_averages(read):
    lmp = read("ercot prices").set_index("zone")["lmp"]
    assert len(lmp) == 13 and lmp["West Load Zone"] == 27.07 and lmp["Panhandle Hub"] == 20.78
    assert not {25.51, 25.65} & set(lmp)  # hbBusAvg and hbHubAvg


def test_miso_prices_are_the_five_minute_ones(read):
    df = read("miso prices").set_index("zone")
    assert len(df) == 8 and set(df["datetime"]) == {T("2026-12-25 01:45")}
    assert df["lmp"]["Illinois Hub"] == 21.26  # the hourly price was 22.51 and the day-ahead price 24.63
    # MISO's front page gave a "Marginal Energy Cost" of $21.71 for the same five minutes
    assert df["energy"].tolist() == pytest.approx([21.71] * 8)


def test_the_plains_have_three_hubs_among_a_thousand_places(read):
    df = read("spp prices").set_index("zone")
    west = "West Hub (Rockies)"
    assert df["lmp"].to_dict() == {west: 19.37, "South Hub": 16.17, "North Hub": 13.92}
    assert df["congestion"].to_dict() == {west: 0, "South Hub": -3.78, "North Hub": -5.9}


def test_the_rocky_mountains_are_a_market_of_their_own(read):
    df = read("spp prices")
    assert prices.comparable(df)["zone"].tolist() == ["South Hub", "North Hub"]
    assert len(prices.comparable(read("ercot prices"))) == len(read("ercot prices"))


# ── Day-ahead prices ─────────────────────────────────────────────────────────


class Auction(NamedTuple):
    client: Callable
    host: str
    answer: Any
    not_yet: Any  # what the operator answers for a day that isn't out yet


AUCTIONS = {
    "caiso": Auction(
        CAISOClient,
        "oasis.caiso.com",
        zipped(sample("caiso_day_ahead.csv")),
        zipped("<m:ERR_DESC>No data returned for the specified selection</m:ERR_DESC>", "PRC_LMP_DAM_v12.xml"),
    ),
    "ercot": Auction(
        ERCOTClient,
        "dam_spp.html",
        sample("ercot_day_ahead.html"),
        "<br>The Day-Ahead Market for the current operating day has not completed.<br>",
    ),
    "miso": Auction(MISOClient, "da_expost_lmp", sample("miso_day_ahead.csv"), 404),
    "nyiso": Auction(NYISOClient, "damlbmp_zone", sample("nyiso_day_ahead.csv"), 404),
    "isone": Auction(ISONEClient, "WW_DALMP", sample("isone_day_ahead.csv"), "No data exists for this period."),
    "spp": Auction(SPPClient, "da-lmp-by-settlement-location", sample("spp_day_ahead.csv"), 404),
}
CHRISTMAS = dt.date(2026, 12, 25)
# Real days as well. Texas's autumn day is from 2024, because its pages for that day in 2025 and 2026 stayed empty
CLOCK_CHANGES = json.loads(sample("day_ahead_clock_changes.json"))


@pytest.fixture
def settled(web):
    """Asks one market for the prices of a day. It gets the saved answer, unless the test brings another one."""

    def ask(iso, answer=None, day=CHRISTMAS):
        web.on(AUCTIONS[iso].host, AUCTIONS[iso].answer if answer is None else answer)
        return AUCTIONS[iso].client().day_ahead(day)

    return ask


@pytest.mark.parametrize("iso", AUCTIONS)
def test_every_market_settles_24_hours_in_the_shape_of_the_newest_prices(settled, iso):
    df = settled(iso)
    assert list(df.columns) == prices.COLUMNS and set(df["iso"]) == {iso} and set(df["market"]) == {"day-ahead, hourly"}
    assert df["datetime"].is_monotonic_increasing and df["datetime"].dt.tz is None and df["lmp"].notna().all()
    assert set(df.groupby("zone")["datetime"].nunique()) == {24}


@pytest.mark.parametrize(
    "iso, zone, hour_ending, price",
    [
        # The operator's web page has it under "17:00 EST", which is when the hour begins
        ("nyiso", "New York City", "2026-12-25 23:00", 36.10),
        # The dashboard's own file: "hourEnding": 18, "timestamp": "2026-12-25 18:00:00-0600"
        ("ercot", "Houston Hub", "2026-12-26 00:00", 10.86),
        # At 7:25 AM Eastern the table of live prices gave it as the day-ahead price of the running hour, "HE 8"
        ("miso", "Minnesota Hub", "2026-12-25 13:00", 17.54),
        # The layer "Hubs" of the operator's price map, with this time in GMT
        ("spp", "South Hub", "2026-12-26 05:00", -1.13),
        # At 4:22 AM Pacific the price map showed "hour 5", and what the operator's files have for this time
        ("caiso", "NP15 (Northern California)", "2026-12-25 13:00", 42.57),
    ],
)
def test_a_settled_price_belongs_to_the_hour_that_ends_then(settled, iso, zone, hour_ending, price):
    df = settled(iso)
    assert df[(df["zone"] == zone) & (df["datetime"] == T(hour_ending))]["lmp"].tolist() == [price]


@pytest.mark.parametrize("iso", [iso for iso in AUCTIONS if iso != "ercot"])
def test_a_settled_price_is_the_sum_of_its_parts(settled, iso):
    df = prices.comparable(settled(iso))
    rest = (df["lmp"] - df["energy"] - df["congestion"] - df["loss"]).groupby(df["datetime"])
    if iso == "caiso":  # in the first hour the file has $5.86 for the carbon market, and nothing at noon
        assert rest.mean()[[T("2026-12-25 09:00"), T("2026-12-25 20:00")]].tolist() == pytest.approx(
            [5.86, 0], abs=0.02
        )
    else:
        assert rest.mean().tolist() == pytest.approx([0] * 24, abs=0.02)
    # Energy costs the same everywhere, which it only does with the right sign for New York's congestion
    energy = df.groupby("datetime")["energy"]
    assert (energy.max() - energy.min()).max() < 0.025


@pytest.mark.parametrize(
    "name, hours, first, right",
    [
        ("nyiso 2026-11-01", 25, "05:00", [35.17, 33.59, 32.90, 31.06]),  # 00:00, 01:00, 01:00 and 02:00 in the file
        ("ercot 2024-11-03", 25, "06:00", [14.42, 11.60, 14.11, 9.54]),  # 1, 2, 2* and 3
        ("isone 2026-11-01", 25, "05:00", [38.99, 35.56, 37.99, 37.57]),  # 01, 02, 02X and 03
        ("caiso 2026-11-01", 25, "08:00", [49.47, 49.64, 50.20, 48.42]),  # 1, 2, 25 and 3
        ("spp 2026-11-01", 25, "06:00", [22.21, 21.70, 22.93, 23.52]),
        ("miso 2026-11-01", 24, "06:00", [28.77, 27.89, 27.47, 27.22]),  # the Midwest's market keeps its clock
        ("nyiso 2026-03-08", 23, "06:00", [40.67, 37.45, 36.30, 31.85]),  # 00:00, 01:00, 03:00 and 04:00
        ("ercot 2026-03-08", 23, "07:00", [41.38, 35.34, 33.03, 31.17]),  # 1, 2, 4 and 5
        ("isone 2026-03-08", 23, "06:00", [32.35, 27.04, 23.78, 27.75]),
        ("caiso 2026-03-08", 23, "09:00", [27.98, 27.22, 25.63, 22.68]),
        ("spp 2026-03-08", 23, "07:00", [14.99, 13.33, 12.87, 12.32]),
        ("miso 2026-03-08", 24, "06:00", [32.80, 30.70, 28.85, 25.44]),
    ],
)
def test_the_hours_stay_in_order_when_the_clocks_change(settled, name, hours, first, right):
    iso, day = name.split()
    answer = zipped(CLOCK_CHANGES[name]) if iso == "caiso" else CLOCK_CHANGES[name]
    df = settled(iso, answer, dt.date.fromisoformat(day)).pivot(index="datetime", columns="zone", values="lmp")
    assert df.index.equals(pd.date_range(f"{day} {first}", periods=hours, freq="h")) and df.notna().all(axis=None)
    assert df[{"nyiso": "New York City", "ercot": "Houston Hub"}.get(iso, df.columns[0])].head(4).tolist() == right


@pytest.mark.parametrize("iso", AUCTIONS)
def test_a_day_that_is_not_out_yet_is_asked_for_again_soon_and_then_kept(settled, web, monkeypatch, iso):
    began, market = time.time(), AUCTIONS[iso]

    def after(minutes, answer):
        for cache in Cache._all:
            monkeypatch.setattr(cache, "_now", lambda: began + 60 * minutes)
        return len(settled(iso, answer)["datetime"].unique()), len(web.asked(market.host))

    assert after(0, market.not_yet) == (0, 1)
    assert after(1, market.answer) == (0, 1)
    assert after(3, market.answer) == (24, 2)
    assert after(600, 503) == (24, 2)  # a published day doesn't change


@pytest.mark.parametrize("iso", AUCTIONS)
@pytest.mark.parametrize(
    "answer", [503, PAGE, b"", b'["busy"]'], ids=["down", "a web page", "nothing", "something else"]
)
def test_trouble_is_not_taken_for_a_day_that_is_not_out_yet(settled, iso, answer):
    with pytest.raises(SourceError, match=REGIONS[iso].label):
        settled(iso, answer)


@pytest.mark.parametrize(
    "iso, old, new",
    [
        ("nyiso", b"12/25/2026 05:00", b"12/25/2026 04:00"),  # an hour that is there twice, and one that is missing
        ("spp", b"12/25/2026 13:00:00,SPP", b"12/25/2026 14:00:00,SPP"),
        ("isone", b'"05"', b'"25"'),
        ("miso", b"HE 24", b"HE 25"),
        ("ercot", b"> 5<", b"> 4<"),
        ("nyiso", b"12/25/2026", b"12/26/2026"),  # the file of another day
        ("spp", b"12/25/2026", b"12/24/2026"),
    ],
)
def test_prices_that_do_not_fit_the_hours_of_the_day_are_refused(settled, iso, old, new):
    """A price in the wrong hour would look as good as a right one."""
    assert old in AUCTIONS[iso].answer
    with pytest.raises(SourceError, match="don't fit the hours of 2026-12-25|can't be read"):
        settled(iso, AUCTIONS[iso].answer.replace(old, new))


def test_the_day_of_a_market_is_the_one_on_its_own_clock(clock_at):
    clock_at("2026-12-25 05:30")  # 12:30 AM in New York, and 11:30 PM on the 24th in Chicago
    assert day_ahead.days("nyiso") == (dt.date(2026, 12, 25), dt.date(2026, 12, 26))
    assert day_ahead.days("spp")[0] == dt.date(2026, 12, 24)
    assert day_ahead.days("miso")[0] == dt.date(2026, 12, 25)  # it runs on Eastern Standard Time, and in summer too
    assert day_ahead.hours("miso", dt.date(2026, 7, 15))[0] == T("2026-07-15 06:00")


def test_californias_price_server_gets_its_five_quiet_seconds(web, clock_at, monkeypatch):
    clock_at("2026-12-25 02:20:27")
    web.on("PRC_INTVL_LMP", zipped(sample("caiso_prices.csv")))
    web.on("PRC_LMP", AUCTIONS["caiso"].answer)
    slept, client = [], CAISOClient()
    monkeypatch.setattr("gridpulse.caiso.time.monotonic", lambda: 1000.0)
    monkeypatch.setattr("gridpulse.caiso.time.sleep", slept.append)
    assert len(client.prices()) == 3 and len(client.day_ahead(CHRISTMAS)) == 48
    assert slept == [0, 5]


# ── California hour by hour ──────────────────────────────────────────────────


def california(web, first, last, **days):
    """Its demand between two UTC times, with the files of some days. All others are missing."""
    web.on("caiso.com/outlook/history", 404)
    for day, content in days.items():
        web.on(f"history/{day[1:]}/netdemand.csv", content)
    return CAISOClient().demand(T(first), T(last))


@pytest.fixture
def past(web, clock_at):
    """California's generation on December 23, 2026, from noon to 6 PM. The file has the hours from 1 and from 5 PM."""

    def ask(fuel=None, demand=None):
        clock_at("2026-12-25 05:28")
        web.on("caiso.com/outlook/history", 404)
        web.on("history/20261223/fuelsource.csv", sample("caiso_fuel_day.csv") if fuel is None else fuel)
        web.on("history/20261223/netdemand.csv", sample("caiso_net_demand.csv") if demand is None else demand)
        Cache.clear_all()
        return CAISOClient().generation_history(T("2026-12-23 20:00"), T("2026-12-24 02:00"))

    return ask


def test_californias_generation_by_hour_is_the_operators_own(past):
    df = past()
    assert list(df.columns) == fuels.COLUMNS and set(df["source"]) == {"CAISO, hourly averages"}
    mw = df.pivot(index="datetime", columns="fuel_code", values="mwh").round()
    assert mw.index.tolist() == [T("2026-12-23 22:00"), T("2026-12-24 02:00")]  # the end of each hour
    # EIA had 16,534 MW of solar and 1,989 of wind in the first hour, and 6,305 MW out of batteries in the second.
    # The operator's page about batteries, which is another file, has these -12,304 and 7,154
    assert mw["SUN"].iloc[0] == 18557 and mw["WND"].tolist() == [2756, 3469] and mw["BAT"].tolist() == [-12304, 7154]
    assert mw[["SHY", "LHY"]].iloc[0].tolist() == [128, 603]
    first = df[df["datetime"] == T("2026-12-23 22:00")]
    # The operator's net demand. Demand minus the wind and solar above would be -1,900
    assert first[fuels.BESIDE].round().drop_duplicates().values.tolist() == [[19413, -221, 941]]


def test_the_first_years_wrote_the_names_of_fuels_differently(past):
    old = sample("caiso_fuel_day.csv").replace(b"Natural Gas", b"Natural gas").replace(b"Large Hydro", b"Large hydro")
    pd.testing.assert_frame_equal(past(old), past())


def test_californias_hours_need_no_demand_and_no_imports(past):
    lines = [line.split(b",") for line in sample("caiso_fuel_day.csv").splitlines()]
    without_imports = b"\n".join(b",".join(line[:12]) for line in lines)
    df = past(without_imports, demand=503)
    assert df["mwh"].notna().all() and df[fuels.BESIDE].isna().all(axis=None)
    cut = b"\n".join(sample("caiso_fuel_day.csv").splitlines()[:23])  # 8 of the 12 readings of the second hour
    assert past(cut)["datetime"].unique().tolist() == [T("2026-12-23 22:00")]
    with pytest.raises(SourceError, match="CAISO answered with error 503"):
        past(503)


def test_californias_demand_leaves_out_what_the_batteries_take(web, clock_at):
    clock_at("2026-12-25 05:28")
    hours = california(web, "2026-12-23 09:00", "2026-12-24 08:00", d20261223=sample("caiso_net_demand.csv"))
    assert len(hours) == 24 and hours.index.is_monotonic_increasing
    # EIA had 22,881 MW from 3 to 4 AM, nearly the same, and 29,590 from noon to 1 PM, with 10,700 MW of charging
    assert round(hours[T("2026-12-23 12:00")]) == 22700 and round(hours[T("2026-12-23 21:00")]) == 18881


def test_an_hour_counts_once_it_is_over(web, clock_at):
    clock_at("2026-12-23 14:20")  # 6:20 AM there
    until_six_twenty = b"\n".join(sample("caiso_net_demand.csv").splitlines()[: 1 + 6 * 12 + 4])
    hours = california(web, "2026-12-23 09:00", "2026-12-23 14:20", d20261223=until_six_twenty)
    assert len(hours) == 6 and hours.index[-1] == T("2026-12-23 14:00")


def test_a_missing_day_costs_only_that_day(web, clock_at):
    clock_at("2026-12-25 05:28")
    hours = california(web, "2026-12-22 09:00", "2026-12-25 05:00", d20261223=sample("caiso_net_demand.csv"))
    assert len(hours) == 24
    Cache.clear_all()
    with pytest.raises(SourceError, match="CAISO answered with error 404"):
        california(web, "2026-12-22 09:00", "2026-12-25 05:00")


@pytest.mark.parametrize("day, hours, missing", [("20261101", 24, "2026-11-01 10:00"), ("20260308", 23, None)])
def test_californias_demand_on_the_days_the_clocks_change(web, clock_at, day, hours, missing):
    """The file always has 24 hours. In fall it lacks the second hour from 1 to 2 AM, and in spring one is empty."""
    clock_at("2026-12-25 05:28")
    lines = sample("caiso_net_demand.csv").decode().splitlines()
    if hours == 23:
        lines = [line if not line.startswith("02:") else line[:5] + ",,,,," for line in lines]
    found = california(web, f"{day} 00:00", f"{T(day) + pd.Timedelta(hours=33)}", **{f"d{day}": "\n".join(lines)})
    assert len(found) == hours and found.index.is_unique
    assert missing is None or T(missing) not in found.index


# ── The other operators hour by hour ─────────────────────────────────────────


def in_parts(file):
    """A server that sends the part of a file that is asked for."""

    def answer(request):
        first, last = request.headers["range"].removeprefix("bytes=").split("-")
        return httpx.Response(206, content=file[int(first) : int(last) + 1] if first else file[-int(last) :])

    return answer


def long_file():
    """The Great Plains' file of a year. Here it goes back six days, and an hour of its old lines is all zeros."""
    titles, *lines = sample("spp_fuel_year.csv").splitlines()
    older = pd.date_range(end="2026-12-25 09:55", periods=6 * 288, freq="5min").strftime("%Y-%m-%dT%H:%M:%SZ")
    return b"\n".join([titles, *(time.encode() + lines[0][20:] for time in older), *lines])


class Past(NamedTuple):
    client: Callable
    files: dict[str, Any]
    hour: str  # the end of the only hour that is complete in the samples
    mw: dict[str, int]
    beside: list[int | None]  # demand, net load and net imports


# Real answers from December 23 to 25, 2026. The averages were worked out from these files without GridPulse
PAST = {
    # EIA had nearly the same for this hour, 3,362 MW of hydro for example, and another 146 of solar
    "nyiso": Past(
        NYISOClient,
        {"20261223rtfuelmix": sample("nyiso_fuel_day.csv")},
        "2026-12-23 18:00",
        {"NG": 6168, "NUC": 3343, "OIL": 0, "REN": 251, "WAT": 3355, "WND": 2348},
        [None, None, None],
    ),
    # EIA had 8,822 MW of hydro, 1,155 of nuclear, 242 of wind and solar, and 1,175 of the rest
    "bpa": Past(
        BPAClient,
        {"baltwg3": sample("bpa_day.txt")},
        "2026-12-23 18:00",
        {"FOS": 1197, "NUC": 1155, "VER": 244, "WAT": 8754},
        [9835, 9592, -1555],
    ),
    "ercot": Past(
        ERCOTClient,
        {"fuel-mix": sample("ercot_fuel_day.json"), "loadForecastVsActual": sample("ercot_load.json")},
        "2026-12-24 18:00",
        {"BAT": -1304, "COL": 4969, "NG": 14783, "NUC": 5114, "OTH": 0, "SUN": 26393, "WAT": 16, "WND": 7887},
        [58012, 23732, None],
    ),
    # Seven readings are from the long file, and five from the one that goes on where it ends
    "spp": Past(
        SPPClient,
        {"gen-mix/": sample("spp_fuel_two_hours.csv"), "gen-mix-365": in_parts(long_file())},
        "2026-12-25 11:00",
        {
            **{"BAT": 30, "BIO": 8, "COL": 7473, "NG": 6606, "NUC": 2038},
            **{"OIL": 0, "OTH": 29, "SUN": 14, "WAT": 205, "WND": 19879},
        },
        [35216, 15323, None],
    ),
    "isone": Past(
        ISONEClient,
        {"genfuelmix": sample("isone_fuel.json"), "systemload": sample("isone_load.json")},
        "2026-12-25 12:00",
        # Oil, coal and "Other" aren't named in this answer, which means that none of them ran
        {
            **{"BAT": 6, "BIO": 626, "COL": 0, "NG": 1814, "NUC": 3352},
            **{"OIL": 0, "OTH": 0, "SUN": 0, "WAT": 711, "WND": 1875},
        },
        [10605, 8729, 2205],
    ),
}


@pytest.fixture
def before(web, clock_at):
    """The hours of one operator that have ended by five minutes past the hour of its sample."""

    def ask(name, **other):
        now = T(PAST[name].hour) + pd.Timedelta(minutes=5)
        clock_at(str(now))
        for part, answer in {**PAST[name].files, **other}.items():
            web.on(part, answer)
        Cache.clear_all()
        return PAST[name].client().generation_history(now - pd.Timedelta(minutes=50), now)

    return ask


@pytest.mark.parametrize("name", PAST)
def test_an_hour_is_the_average_of_its_readings(before, name):
    df, right = before(name), PAST[name]
    assert list(df.columns) == fuels.COLUMNS and set(df["iso"]) == {name}
    assert set(df["datetime"]) == {T(right.hour)}  # its end. The next hour has begun, and isn't there yet
    assert df.set_index("fuel_code")["mwh"].round().to_dict() == right.mw
    assert df["source"].str.contains("hourly averages").all()
    sums = fuels.shares(df).iloc[0]
    assert [None if pd.isna(sums[x]) else round(sums[x]) for x in fuels.BESIDE] == right.beside


@pytest.mark.parametrize("lost, there", [(2, True), (3, False)])
def test_an_hour_needs_ten_of_its_twelve_readings(before, lost, there):
    lines = sample("bpa_day.txt").splitlines()
    at = next(n for n, line in enumerate(lines) if line.startswith(b"12/23/2026 09:15"))
    cut = {"baltwg3": b"\r\n".join(lines[:at] + lines[at + lost :])}
    if there:
        assert len(before("bpa", **cut)) == 4
    else:
        with pytest.raises(SourceError, match="BPA sent no generation data"):
            before("bpa", **cut)


def test_an_hour_does_without_the_demand_of_another_file(before):
    for name, file in (("ercot", "loadForecastVsActual"), ("isone", "systemload")):
        for trouble in (503, {"new": "layout"}):
            df = before(name, **{file: trouble})
            assert df.set_index("fuel_code")["mwh"].round().to_dict() == PAST[name].mw and df["demand_mw"].isna().all()


def test_only_the_end_of_the_long_file_is_asked_for(before, web):
    before("spp")
    assert [r.headers["range"] for r in web.asked("gen-mix-365")] == ["bytes=0-999", "bytes=-57600"]  # a day
    whole = before("spp", **{"gen-mix-365": long_file()})  # a server that sends all of it changes nothing
    assert whole.set_index("fuel_code")["mwh"].round().to_dict() == PAST["spp"].mw


def test_the_long_file_is_enough_for_all_but_the_newest_hours(web, clock_at):
    clock_at("2026-12-25 11:05")
    web.on("gen-mix-365", in_parts(long_file()))
    web.on("gen-mix/", 503)
    df = SPPClient().generation_history(T("2026-12-25 05:05"), T("2026-12-25 11:05"))
    assert df["datetime"].nunique() == 5 and df["datetime"].max() == T("2026-12-25 10:00")


def test_new_englands_readings_hold_until_the_next_one(before):
    """They are 1 to 12 minutes apart, so counting them would give the busy minutes more weight."""
    readings = json.loads(sample("isone_fuel.json"))[0]["data"]
    assert sum("T06:" in r["BeginDate"] for r in readings) == 9
    rare = [r for r in readings if not "T06:10" < r["BeginDate"][10:16] < "T06:40"]
    with pytest.raises(SourceError, match="ISO-NE sent no generation data"):  # nobody knows what ran in between
        before("isone", genfuelmix=[{"data": rare}])


def test_new_england_does_without_its_imports(read):
    answer = json.loads(sample("isone_fuel.json"))
    for reading in answer[0]["data"]:
        reading.pop("NetImports", None)
    df = read("isone generation", answer)
    assert df["net_imports_mw"].isna().all() and fuels.shares(df).iloc[0]["total_mwh"] == 8874


def test_new_englands_password_is_for_the_prices_only(web, clock_at):
    clock_at("2026-12-25 12:09")
    web.on("genfuelmix", sample("isone_fuel.json"))
    web.on("WW_DALMP", sample("isone_day_ahead.csv"))
    client = ISONEPrices("a-name", "a-word")
    client.generation()
    client.day_ahead(CHRISTMAS)
    assert web.asked("WW_DALMP") and all("authorization" not in r.headers for r in web.requests)


def test_a_zone_without_a_price_is_left_out_and_never_zero(read):
    texas = json.loads(sample("ercot_prices.json"))
    texas["rtSppData"][-1]["lzWest"] = None
    del texas["rtSppData"][-1]["hbPan"]
    lmp = read("ercot prices", texas).set_index("zone")["lmp"]
    assert len(lmp) == 11 and lmp.min() == 25.21 and "West Load Zone" not in lmp

    lmp = read("nyiso prices", sample("nyiso_prices.csv").replace(b"41.02", b"")).set_index("zone")["lmp"]
    assert len(lmp) == 10 and lmp.min() == 20.66 and "Long Island" not in lmp


# ── Generation ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "name, made, renewable, nuclear, stored, clock",
    [
        # Not made in California: 2,158 MW of imports and 6,698 MW out of batteries. Solar is -66 at night, so 0
        ("caiso generation", 17846, 7189, 2228, 6698, "01:50"),
        ("nyiso generation", 13065, 5123, 3352, 0, "01:45"),
        ("ercot generation", 52865.5, 10249.2, 5113.7, 5270.2, "01:45"),
        # MISO says 82,886 in total. That holds 3,888 of imports and 95 out of batteries
        ("miso generation", 82886 - 3888 - 95, 24198, 10980, 95, "01:55"),
        ("spp generation", 37709.7, 19166.2, 2040.5, 304.8, "02:00"),
        ("bpa generation", 11009, 8798, 1150, 0, "01:45"),
        ("isone generation", 8874, 3180, 3354, 13, "12:07:29"),
    ],
)
def test_what_runs_now(read, name, made, renewable, nuclear, stored, clock):
    df = read(name)
    sums = fuels.shares(df).iloc[0]
    assert [sums["total_mwh"], sums["renewable_mwh"], sums["nuclear_mwh"]] == [made, renewable, nuclear]
    assert df.loc[df["fuel_code"] == "BAT", "mwh"].sum() == pytest.approx(stored, abs=0.1)
    assert set(df["datetime"]) == {T(f"2026-12-25 {clock}")} and set(df["iso"]) == {name.split()[0]}


def test_generation_fits_the_demand_the_operator_gives_for_the_same_minute(read):
    # California's demand page said 26,532 MW, which is what it makes, plus batteries, plus 2,158 of imports
    assert read("caiso generation")["mwh"].sum() + 2158 == pytest.approx(26532, rel=0.01)
    northwest = read("bpa generation")  # the file says 2,203 for what flows out to the neighbors
    now = northwest.iloc[0]
    assert (now["demand_mw"], now["net_imports_mw"]) == (8847, -2203)
    assert northwest["mwh"].sum() == pytest.approx(8847 + 2203, rel=0.01)


TEXAS = {"2026-12-25 04:40:00-0600": {"Natural Gas": {"gen": 26365.7}, "Wind": {"gen": 21862.0}, "Solar": {"gen": 0.7}}}
MIDWEST = [{"CATEGORY": name, "ACT": mw} for name, mw in (("Coal", "17650"), ("Wind", "17908"), ("Imports", "4945"))]


@pytest.mark.parametrize(
    "name, answer, now, demand, right",
    [
        (
            "caiso generation",
            None,
            None,
            # The later lines are empty until their time comes. 26,528 minus 4,370 of wind would be 22,158
            b"Time,Current demand,Net demand\n17:45,26592,22304\n17:50,26528,22238\n17:55,26473,22201\n18:05,,",
            [26528, 22238, 2158],
        ),
        (
            "ercot generation",
            {"data": {"2026-12-25": TEXAS}},
            "2026-12-25 10:43",
            {
                "data": [
                    {"timestamp": "2026-12-25 04:35:00-0600", "demand": 59898, "forecast": 0},
                    {"timestamp": "2026-12-25 04:40:00-0600", "demand": 60018, "forecast": 0},
                    {"timestamp": "2026-12-25 04:45:00-0600", "demand": 60093, "forecast": 1},
                ]
            },
            [60018, 38155.3, None],
        ),
        (
            "miso generation",
            {"RefId": "25-Dec-2026 - Interval 06:00 EST", "Fuel": {"Type": MIDWEST}},
            "2026-12-25 11:01",
            {
                "LoadInfo": {
                    "RefId": "25-Dec-2026 - Interval 06:00 EST",
                    "FiveMinTotalLoad": [
                        {"Load": {"Time": "05:55", "Value": "78358"}},
                        {"Load": {"Time": "06:00", "Value": "78379"}},
                    ],
                }
            },
            [78379, 60471, 4945],
        ),
        ("spp generation", None, None, None, [37588.5, 19494.6, None]),  # its demand is in the same line
        ("bpa generation", None, None, None, [8847, 7093, -2203]),  # and so are Bonneville's exports
        ("nyiso generation", None, None, None, [None, None, None]),
        # The imports of New England's newest reading come later. These are from the one before
        ("isone generation", None, None, sample("isone_load.json"), [11057.2, 9188.2, 2256]),
    ],
)
def test_demand_and_imports_are_from_the_minute_of_the_generation(read, web, name, answer, now, demand, right):
    files = {
        "caiso": "current/netdemand",
        "ercot": "supply-demand",
        "miso": "RealTimeTotalLoad",
        "isone": "systemload",
    }
    if demand:
        web.on(files[name.split()[0]], demand)
    sums = fuels.shares(read(name, answer, now)).iloc[0]
    assert [None if pd.isna(sums[x]) else round(sums[x], 1) for x in fuels.BESIDE] == right


def test_without_a_reading_from_the_same_minute_there_is_no_demand(read, web):
    midnight = b"\n".join(sample("caiso_fuel.csv").splitlines()[:2])  # today's file, with its first line only
    yesterdays = b"Time,Current demand,Net demand\n00:00,24673,21162\n23:45,1,1\n23:50,1,1\n23:55,1,1\n00:00,,"
    web.on("current/netdemand", yesterdays)
    assert read("caiso generation", midnight, "2026-12-25 08:04")["demand_mw"].isna().all()
    # MISO's demand can come out five minutes after its generation, which is from 20:55 here
    late = {
        "RefId": "24-Dec-2026 - Interval 20:50 EST",
        "FiveMinTotalLoad": [{"Load": {"Time": "20:50", "Value": "1"}}],
    }
    web.on("RealTimeTotalLoad", {"LoadInfo": late})
    assert read("miso generation")["demand_mw"].isna().all()


@pytest.mark.parametrize("trouble", [503, b"<html>We are down</html>", b'{"new": "layout"}'])
def test_generation_does_without_a_demand_file_that_fails(read, web, trouble):
    for part in ("current/netdemand", "supply-demand", "RealTimeTotalLoad", "systemload"):
        web.on(part, trouble)
    for name in ("caiso generation", "ercot generation", "miso generation", "isone generation"):
        df = read(name)
        assert df["mwh"].notna().all() and df["demand_mw"].isna().all()


def test_a_battery_that_charges_is_not_less_generation(read):
    lines = sample("caiso_fuel.csv").splitlines()  # at 15:45 the batteries took 558 MW
    df = read("caiso generation", b"\n".join(lines[:4]), "2026-12-24 23:50")
    sums = fuels.shares(df).iloc[0]
    assert df.set_index("fuel")["mwh"]["Battery"] == -558
    assert [sums["total_mwh"], sums["renewable_pct"]] == [22390, 54.9]


def test_the_new_western_half_of_spp_is_not_mixed_in(read):
    west = sample("spp_fuel.csv").splitlines()[-1].replace(b",SPP,", b",SWPW,").replace(b"18067.80", b"99.00")
    assert fuels.shares(read("spp generation", sample("spp_fuel.csv") + west)).iloc[0]["renewable_mwh"] == 19166.2


def upside_down(answer, heading=1):
    lines = answer.splitlines()
    return b"\n".join(lines[:heading] + lines[:heading:-1] + lines[heading : heading + 1])


@pytest.mark.parametrize(
    "name, heading, newest",
    [
        ("nyiso generation", 1, "01:45"),
        ("caiso generation", 1, "01:50"),
        ("spp generation", 1, "02:00"),
        ("bpa generation", 12, "01:45"),
    ],
)
def test_the_newest_time_counts_wherever_it_stands_in_the_file(read, name, heading, newest):
    df = read(name, upside_down(FEEDS[name].answer, heading))
    assert set(df["datetime"]) == {T(f"2026-12-25 {newest}")}


# The newest line of each file with a hole in it, as if the operator were still writing
HOLES = {
    "caiso generation": (b",8427,1626,6698,2158,0", b",8427", 40.3),
    "nyiso generation": (b"12/24/2026 20:45:00,EST,Hydro,3631.0", b"", 39.2),
    "spp generation": (b",8.30,18067.80,0.00,304.80,44.40,37588.510", b",8.30", 50.8),
    "bpa generation": (b"\t8847\t1754\t", b"\t8847\t\t", 79.9),
}


@pytest.mark.parametrize("name", HOLES)
def test_a_hole_in_the_newest_line_does_not_bend_the_shares(read, name):
    whole, cut, renewable = HOLES[name]
    assert whole in FEEDS[name].answer
    try:
        shares = fuels.shares(read(name, FEEDS[name].answer.replace(whole, cut)))
    except SourceError:
        return  # no reading is better than a wrong one
    assert shares.iloc[0]["renewable_pct"] == pytest.approx(renewable, abs=1)  # five minutes earlier is close enough


@pytest.mark.parametrize(
    "name, old, new, made",
    [
        ("nyiso generation", b"Dual Fuel", b"Gas or Oil", 13065),
        ("miso generation", b'"CATEGORY":"Coal"', b'"CATEGORY":"Steam"', 78903),
        ("caiso generation", b"Large Hydro", b"Big Hydro", 17846),
        ("spp generation", b"Natural Gas", b"Gas", 37709.7),
        ("ercot generation", b"Coal and Lignite", b"Coal", 52865.5),
        ("bpa generation", b"Fossil/Biomass", b"Thermal", 11009),
    ],
)
def test_a_fuel_with_a_new_name_is_not_lost(read, name, old, new, made):
    try:
        shares = fuels.shares(read(name, FEEDS[name].answer.replace(old, new)))
    except SourceError:
        return
    assert shares.iloc[0]["total_mwh"] == made


# ── When a source misbehaves ─────────────────────────────────────────────────


@pytest.mark.parametrize("answer", [PAGE, b"", b'["busy"]'], ids=["a web page", "nothing", "something else"])
def test_an_answer_that_cannot_be_read_is_the_fault_of_the_source(read, answer):
    wrong = {}
    for name in FEEDS:
        try:
            read(name, answer)
            wrong[name] = "no error at all"
        except SourceError:
            pass
        except Exception as error:
            wrong[name] = type(error).__name__
    assert wrong == {}


@pytest.mark.parametrize("name", FEEDS)
def test_when_a_feed_goes_down_its_last_reading_stays_but_not_for_days(read, web, monkeypatch, name):
    first = read(name)
    web.on(FEEDS[name].host, 503)
    wait(monkeypatch, hours=2)
    pd.testing.assert_frame_equal(ask_again(name), first)  # with its old time, so everyone can see its age
    wait(monkeypatch, hours=48)
    with pytest.raises(SourceError, match="answered with error 503"):
        ask_again(name)


@pytest.mark.parametrize("name", FEEDS)
def test_ten_visitors_at_once_cause_one_request(web, clock_at, name):
    feed, tables = FEEDS[name], []
    clock_at(feed.now)

    def slowly(request):
        threading.Event().wait(0.02)
        return feed.answer(request) if callable(feed.answer) else feed.answer

    web.on(feed.host, slowly)
    visitors = [threading.Thread(target=lambda: tables.append(ask_again(name))) for _ in range(10)]
    [visitor.start() for visitor in visitors]
    [visitor.join() for visitor in visitors]
    assert len(web.asked(feed.host)) == 1 and len(tables) == 10 and all(len(df) == len(tables[0]) for df in tables)


# ── Midnight and the two nights when the clocks change ───────────────────────

# In autumn the hour from 1 to 2 AM happens twice, on November 1, 2026. In spring 2 AM is followed by 3 AM.


@pytest.mark.parametrize(
    "now, line, right",
    [
        ("2026-12-25 08:02", "23:55", "2026-12-25 07:55"),  # after midnight the file is still yesterday's
        ("2026-12-25 08:07", "00:00", "2026-12-25 08:00"),
        ("2026-07-04 07:02", "23:55", "2026-07-04 06:55"),
        ("2026-03-08 10:07", "03:00", "2026-03-08 10:00"),
        ("2026-11-01 09:27", "01:20", "2026-11-01 09:20"),
        ("2026-11-01 08:27", "01:20", "2026-11-01 08:20"),
        ("2026-11-01 07:02", "23:55", "2026-11-01 06:55"),
        ("2026-03-08 08:02", "23:55", "2026-03-08 07:55"),
    ],
)
def test_californias_file_gives_a_clock_time_without_a_day(read, now, line, right):
    lines = sample("caiso_fuel.csv").splitlines()
    df = read("caiso generation", lines[0] + b"\n" + line.encode() + lines[1][5:], now)
    assert set(df["datetime"]) == {T(right)}


@pytest.mark.parametrize(
    "now, stamp, right",
    [
        ("2026-07-04 05:33", "07/04/2026 01:35:00", "2026-07-04 05:35"),
        ("2026-12-25 05:03", "12/25/2026 00:05:00", "2026-12-25 05:05"),
        ("2026-11-01 06:33", "11/01/2026 01:35:00", "2026-11-01 06:35"),
        ("2026-11-01 05:33", "11/01/2026 01:35:00", "2026-11-01 05:35"),
    ],
)
def test_new_york_prices_on_the_clock(read, now, stamp, right):
    answer = sample("nyiso_prices.csv").replace(b"12/24/2026 21:05:00", stamp.encode())
    assert set(read("nyiso prices", answer, now)["datetime"]) == {T(right)}


@pytest.mark.parametrize(
    "now, stamps, right",
    [
        ("2026-07-04 08:32", ["07/04/2026 01:25", "07/04/2026 01:30"], "2026-07-04 08:30"),
        ("2026-03-08 10:32", ["03/08/2026 01:55", "03/08/2026 03:30"], "2026-03-08 10:30"),
        ("2026-11-01 11:32", ["11/01/2026 01:00", "11/01/2026 01:30", "11/01/2026 03:30"], "2026-11-01 11:30"),
        ("2026-11-01 09:32", ["11/01/2026 01:30", "11/01/2026 01:55", "11/01/2026 01:30"], "2026-11-01 09:30"),
        ("2026-11-01 08:32", ["11/01/2026 00:55", "11/01/2026 01:30"], "2026-11-01 08:30"),
    ],
)
def test_bonnevilles_clock(read, now, stamps, right):
    top = sample("bpa.txt").splitlines()[:10]
    rows = [f"{stamp}\t8847\t1754\t7044\t1061\t2203\t1150".encode() for stamp in stamps]
    assert set(read("bpa generation", b"\r\n".join(top + rows), now)["datetime"]) == {T(right)}


def test_miso_stays_on_winter_time_all_year(read):
    summer = sample("miso_prices.json").replace(b"24-Dec-2026 - Interval 20:45", b"15-Jul-2026 - Interval 00:00")
    assert set(read("miso prices", summer, "2026-07-15 05:04")["datetime"]) == {T("2026-07-15 05:00")}


def test_texas_tells_the_two_hours_apart_by_itself(read):
    mix = json.loads(sample("ercot_fuel.json"))["data"]["2026-12-24"]["2026-12-24 19:45:00-0600"]
    night = {"2026-11-01 01:55:00-0500": mix, "2026-11-01 01:05:00-0600": mix}
    df = read("ercot generation", {"data": {"2026-11-01": night}}, "2026-11-01 07:08")
    assert set(df["datetime"]) == {T("2026-11-01 07:05")}


def new_york_mix(*times):
    head, *rows = sample("nyiso_fuel.csv").decode().splitlines()[:8]
    return "\n".join([head, *(row.replace("12/24/2026 00:05:00,EST", time) for time in times for row in rows)])


@pytest.mark.parametrize(
    "now, times, right",
    [
        ("2026-11-01 05:37", ["11/01/2026 01:25:00,EDT", "11/01/2026 01:30:00,EDT"], "2026-11-01 05:30"),
        ("2026-11-01 06:37", ["11/01/2026 01:55:00,EDT", "11/01/2026 01:30:00,EST"], "2026-11-01 06:30"),
    ],
)
def test_new_yorks_generation_file_names_its_clock(read, now, times, right):
    assert set(read("nyiso generation", new_york_mix(*times), now)["datetime"]) == {T(right)}


@pytest.mark.parametrize("todays_file", [404, "Time Stamp,Time Zone,Fuel Category,Gen MW\n"], ids=["missing", "empty"])
def test_after_midnight_new_yorks_newest_reading_is_in_yesterdays_file(read, todays_file):
    # Each file runs from 00:05 to the next midnight
    files = {"20261225": todays_file, "20261224": new_york_mix("12/24/2026 23:55:00,EST", "12/25/2026 00:00:00,EST")}
    df = read("nyiso generation", lambda request: files[request.url.path.split("/")[-1][:8]], "2026-12-25 05:03")
    assert set(df["datetime"]) == {T("2026-12-25 05:00")}


def test_after_midnight_new_england_has_no_reading_yet(read):
    yesterday = sample("isone_fuel.json")
    answer = lambda r: yesterday if r.url.params["_nstmp_startDate"] == "12/25/2026" else [{"data": []}]
    df = read("isone generation", answer, "2026-12-26 05:03")
    assert set(df["datetime"]) == {T("2026-12-25 12:07:29")}


# ── PJM, by hand ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "now, day, right",
    [("2026-12-24 20:00", "2026-12-23", "2026-12-24 05:00"), ("2026-07-15 20:00", "2026-07-14", "2026-07-15 04:00")],
)
def test_pjms_newest_price_is_the_hour_before_midnight(read, now, day, right):
    df = read("pjm prices", pjm(day), now)
    assert set(df["datetime"]) == {T(right)}  # the end of the hour that began at 23:00 Eastern
    assert df["lmp"].tolist() == [53, 53] and set(df["zone"]) == {"Chicago (IL)", "Newark (NJ)"}


def test_pjms_other_price_points_are_left_out(read):
    df = read("pjm prices", pjm("2026-12-23", zones=("PSEG", "PJM-RTO", "MID-ATL/APS")))
    assert df["zone"].tolist() == ["Newark (NJ)"]


# From PJM's own log of what it posted when, https://api.pjm.com/syndication/v1/rt_hrl_lmps/rss
@pytest.mark.parametrize(
    "now, day",
    [
        ("2026-12-21 14:00", "2026-12-17"),  # Monday, 9 AM. Friday's prices came out at 10:38
        (
            "2026-11-30 14:00",  # the Monday after Thanksgiving, 9 AM. Wednesday's prices came out at 10:40
            "2026-11-24",
        ),
    ],
)
def test_pjm_after_a_weekend(read, now, day):
    assert set(read("pjm prices", pjm(day), now)["datetime"]) == {T(day) + pd.Timedelta(hours=29)}


def test_a_price_that_pjm_corrected_is_the_corrected_one(read):
    df = read("pjm prices", pjm("2026-12-23", versions=(0, -7.25)))
    assert df["lmp"].tolist() == [45.75, 45.75]


def test_pjm_without_prices_is_asked_no_more_than_its_limit_allows(read, web):
    with pytest.raises(SourceError, match="PJM has published no prices"):
        read("pjm prices", pjm())
    assert len(web.asked("api.pjm.com")) <= 6  # requests a minute, for an account without a membership


@pytest.mark.parametrize("name, words", [("pjm prices", "PJM_API_KEY"), ("isone prices", "username or password")])
def test_a_wrong_key_is_explained_and_never_shown(read, web, name, words):
    with pytest.raises(SourceError, match=f"refused.*{words}") as error:
        read(name, 401)
    assert "a-key" not in str(error.value) and "a-word" not in str(error.value)
    assert all("a-key" not in str(r.url) and "a-word" not in str(r.url) for r in web.requests)


# ── New England, by hand ─────────────────────────────────────────────────────


def test_new_england_has_eight_zones(read):
    df = read("isone prices").set_index("zone")  # the hub and the line to Canada are not zones
    assert len(df) == 8 and set(df["datetime"]) == {T("2026-12-25 02:05")}  # BeginDate is the start of the interval
    assert df.loc["Maine", ["lmp", "energy", "congestion", "loss"]].tolist() == [-4.55, 32.1, -35.1, -1.55]
    assert df["lmp"].idxmax() == "Northeast Massachusetts and Boston"


def test_a_single_price_from_new_england_comes_without_a_list(read):
    df = read("isone prices", new_england((".Z.VERMONT", 31.7, 32.1, 0, -0.4)))
    assert df[["zone", "lmp"]].to_dict("records") == [{"zone": "Vermont", "lmp": 31.7}]
