"""What a place offers a data center, and the tables that say which grid a state belongs to.

The degree day files here are made up, in NOAA's layout, with the same number every day, so the sums can be
checked in the head. The sums of the real files of December 24, 2026 were checked by hand for all 48 states.
"""

import datetime as dt
import threading

import pandas as pd
import pytest

from gridpulse import sites
from gridpulse._http import SourceError
from gridpulse.client import GridPulse
from gridpulse.regions import MAIN, MARKETS, REGIONS, BadQuestion
from gridpulse.sites import SitesClient
from gridpulse.states import STATE_NAMES, STATE_PRICES, STATE_REGION
from scripts import data_centers as builder
from tests.test_feeds import FEEDS, pjm

T = pd.Timestamp

# ── Heat ─────────────────────────────────────────────────────────────────────


def noaa(first, last, **per_day):
    """One of NOAA's files: three lines about it, a line with the days, and a line for each state."""
    days = pd.date_range(first, last)
    lines = ["Product: Daily Cooling Degree Days", "Regions: CPC::Regions::StatesCONUS", "Weights: Population"]
    lines.append("|".join(["Region", *(f"{day:%Y%m%d}" for day in days)]))
    lines += ["|".join([state, *[str(value)] * len(days)]) for state, value in per_day.items()]
    return "\n".join(lines) + "\n"


@pytest.fixture
def climate(web, clock_at):
    clock_at("2026-12-25 12:00")
    web.on("2025/StatesCONUS.Cooling", noaa("2025-01-01", "2025-12-31", TX=1, ND=0))
    web.on("2025/StatesCONUS.Heating", noaa("2025-01-01", "2025-12-31", TX=5, ND=20))
    web.on("2026/StatesCONUS.Cooling", noaa("2026-01-01", "2026-12-22", TX=10, ND=1))
    web.on("2026/StatesCONUS.Heating", noaa("2026-01-01", "2026-12-22", TX=3, ND=20))
    return SitesClient()


def test_a_year_of_heat_ends_with_the_newest_day(climate):
    # The newest day is December 22, so 356 days are from this year and 9 from the last one
    assert climate.degree_days().to_dict("records") == [
        {
            "state": "TX",
            "state_name": "Texas",
            "cooling": 356 * 10 + 9 * 1,
            "heating": 356 * 3 + 9 * 5,
            "until": T("2026-12-22"),
        },
        {"state": "ND", "state_name": "North Dakota", "cooling": 356, "heating": 365 * 20, "until": T("2026-12-22")},
    ]


@pytest.mark.parametrize(
    "now, new_file, cooling, until",
    [
        ("2027-01-01 02:00", 404, 365 * 10, "2026-12-31"),  # still New Year's Eve in America
        ("2027-01-02 12:00", 404, 365 * 10, "2026-12-31"),
        ("2027-01-03 12:00", noaa("2027-01-01", "2027-01-02", TX=4), 363 * 10 + 2 * 4, "2027-01-02"),
    ],
)
def test_the_first_days_of_january(climate, web, clock_at, now, new_file, cooling, until):
    clock_at(now)
    web.on("2026/", noaa("2026-01-01", "2026-12-31", TX=10))
    web.on("2027/", new_file)
    assert climate.degree_days()[["cooling", "until"]].values.tolist() == [[cooling, T(until)]]


def test_a_leap_year_has_a_day_too_many(climate, web, clock_at):
    clock_at("2029-01-02 12:00")
    web.on("2028/", noaa("2028-01-01", "2028-12-31", TX=10))
    web.on("2029/", 404)
    assert climate.degree_days()["cooling"].tolist() == [3650]


@pytest.mark.parametrize("trouble", [503, "<html>We are down</html>", ""], ids=["down", "a web page", "nothing"])
def test_without_noaa_there_is_no_heat_and_no_guess(climate, web, trouble):
    web.on("2026/StatesCONUS.Heating", trouble)
    with pytest.raises(SourceError, match="NOAA"):
        climate.degree_days()


def test_last_years_file_has_to_be_there(climate, web):
    web.on("2025/", 404)
    with pytest.raises(SourceError, match="NOAA answered with error 404"):
        climate.degree_days()


def test_half_a_file_is_the_fault_of_the_source(climate, web):
    web.on("2026/StatesCONUS.Cooling", noaa("2026-01-01", "2026-12-22", TX=10, ND=1)[:-300])
    with pytest.raises(SourceError):
        climate.degree_days()


def test_old_sums_stay_for_a_month_when_noaa_goes_down(climate, web, monkeypatch):
    first, start = climate.degree_days(), sites._degree_days_cache._now()
    web.on("noaa.gov", 503)
    monkeypatch.setattr(sites._degree_days_cache, "_now", lambda: start + 29 * 86400)
    pd.testing.assert_frame_equal(climate.degree_days(), first)
    monkeypatch.setattr(sites._degree_days_cache, "_now", lambda: start + 31 * 86400)
    with pytest.raises(SourceError):
        climate.degree_days()


def test_five_visitors_at_once_read_each_file_once(climate, web):
    visitors = [threading.Thread(target=climate.degree_days) for _ in range(5)]
    [visitor.start() for visitor in visitors]
    [visitor.join() for visitor in visitors]
    assert len(web.requests) == 4


# ── Data centers ─────────────────────────────────────────────────────────────


def test_the_list_of_data_centers_makes_sense():
    df = SitesClient.data_centers()
    assert not df.duplicated(["state", "county"]).any() and df.notna().all(axis=None)
    assert set(df["state"]) <= set(STATE_NAMES) | {"PR"}
    assert df["data_centers"].min() >= 1 and df["floor_million_sqft"].min() >= 0
    assert df["data_centers"].is_monotonic_decreasing
    assert df.iloc[0][["state", "county"]].tolist() == ["VA", "Loudoun County"]  # the largest cluster in the world
    # On land in the United States, with latitude and longitude the right way round
    assert df["lat"].between(17.9, 49.4).all() and df["lon"].between(-124.8, -65.5).all()
    north_to_south = df.groupby("state")["lat"].mean()
    assert north_to_south["WA"] > north_to_south["OR"] > north_to_south["CA"] > north_to_south["TX"]


@pytest.fixture
def atlas(web, tmp_path, monkeypatch):
    """Runs scripts/data_centers.py on a few sites: (kind, state, county, lat, lon, square feet)."""
    monkeypatch.setattr(builder, "OUT", tmp_path / "data_centers.csv")

    def build(*places):
        features = [
            {
                "properties": {"type": kind, "state_abb": state, "county": county, "sqft": sqft},
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
            }
            for kind, state, county, lat, lon, sqft in places
        ]
        web.on("datacenter-atlas", {"type": "FeatureCollection", "features": features})
        builder.main()
        return pd.read_csv(builder.OUT, comment="#").set_index("county")

    return build


def test_buildings_count_and_the_campus_around_them_does_not(atlas):
    df = atlas(
        ("building", "VA", "Loudoun County", 39.0, -77.4, 300_000),
        ("building", "VA", "Loudoun County", 39.002, -77.402, 200_000),
        ("campus", "VA", "Loudoun County", 39.001, -77.401, 9_000_000),
        ("campus", "MS", "Madison County", 32.6, -90.1, 5_000_000),
        ("point", "DC", "District of Columbia", 38.9, -77.0, None),
    )
    assert df["data_centers"].to_dict() == {"Loudoun County": 2, "District of Columbia": 1, "Madison County": 1}
    assert df["floor_million_sqft"].to_dict() == {
        "Loudoun County": 0.5,
        "District of Columbia": 0,
        "Madison County": 0,  # the area of a campus is land
    }


def test_a_campus_far_from_every_building_counts(atlas):
    df = atlas(
        ("building", "TX", "El Paso County", 31.77, -106.45, 40_000),
        ("campus", "TX", "El Paso County", 31.98, -106.32, 35_000_000),  # Meta's site, 28 km away
    )
    assert df["data_centers"].tolist() == [2]


# ── The tables of states ─────────────────────────────────────────────────────

NOT_PJMS_OWN = {"CPL", "DUKE", "EXTERNAL"}  # neighbours that PJM's guide lists too
PJM_ZONES = (
    "AECO AEP APS ATSI BGE COMED CPL DAY DEOK DOM DPL DUKE DUQ EKPC EXTERNAL JCPL METED OVEC PECO PENELEC PEPCO PPL "
    "PSEG RECO"
).split()


@pytest.fixture
def zones(web, clock_at):
    """The names that the client of each market really makes out of a full answer."""
    names = {}
    for market in MARKETS:
        feed = FEEDS[f"{market} prices"]
        clock_at(feed.now)
        web.on(feed.host, pjm("2026-12-23", zones=PJM_ZONES) if market == "pjm" else feed.answer)
        names[market] = set(feed.client().prices()["zone"])
    return names


def test_every_zone_named_for_a_state_is_one_its_market_has(zones):
    unknown = {
        state: name for state, (market, names) in STATE_PRICES.items() for name in names if name not in zones[market]
    }
    assert unknown == {}
    assert len(zones["pjm"]) == len(PJM_ZONES) - len(NOT_PJMS_OWN) and len(zones["isone"]) == 8


def test_every_market_zone_belongs_to_a_state(zones):
    used = {market: {n for m, names in STATE_PRICES.values() if m == market for n in names} for market in MARKETS}
    whole = {market for market, names in STATE_PRICES.values() if not names}  # states that take all zones
    left = {name for market in MARKETS if market not in whole for name in zones[market] - used[market]}
    # Ohio Valley Electric is two power plants, and Texas has a market of its own
    assert left == {"Ohio Valley Electric", "Texas Hub"} and whole == {"caiso", "ercot", "nyiso"}


def test_every_state_has_a_name_and_a_region_that_exists():
    assert len(STATE_NAMES) == 51 and all(len(code) == 2 and code.isupper() for code in STATE_NAMES)
    assert (STATE_NAMES["DC"], STATE_NAMES["NH"], STATE_NAMES["MI"]) == ("Washington DC", "New Hampshire", "Michigan")
    assert len(set(STATE_NAMES.values())) == 51
    assert set(STATE_REGION.values()) <= set(REGIONS) and {market for market, _ in STATE_PRICES.values()} == set(
        MARKETS
    )
    assert set(STATE_NAMES) - set(STATE_REGION) == {"AK", "HI", "NM"}
    assert set(STATE_PRICES) <= set(STATE_REGION)


def test_the_two_tables_of_regions_agree():
    for key in MAIN:
        for state in REGIONS[key].states:
            assert state in REGIONS[STATE_REGION[state]].states, f"{state} is in {key} and in {STATE_REGION[state]}"


def test_a_state_has_the_prices_of_a_market_that_serves_it():
    joined_in_2026 = {"CO", "UT", "WY"}  # SPP's new market covers parts of them, and other utilities the rest
    wrong = [
        s for s, (market, _) in STATE_PRICES.items() if s not in REGIONS[market].states and s not in joined_in_2026
    ]
    assert wrong == []


def test_prices_for_a_state(web, clock_at):
    feed = FEEDS["miso prices"]
    clock_at(feed.now)
    web.on(feed.host, feed.answer)
    with GridPulse("k" * 40) as grid:
        assert grid.state_prices(" mi ")[["zone", "lmp"]].values.tolist() == [["Michigan Hub", 21.88]]
        for nowhere in ("ZZ", "FL", "", "Michigan"):  # Florida exists, but has no market
            with pytest.raises(BadQuestion, match="No wholesale market"):
                grid.state_prices(nowhere)


def test_the_stored_list_says_when_it_was_read():
    first = sites.DATA_CENTERS.read_text().splitlines()[0]
    assert dt.date.fromisoformat(first.split()[2]) >= dt.date(2026, 12, 24) and "10.57931/17054299" in first
