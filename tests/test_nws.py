"""Weather warnings that can strain a grid.

nws.json holds real warnings of December 24, 2026, without their long texts, and nws_freeze.json some of the next
morning. They were counted by hand. nws_types.json is the National Weather Service's own list of names
(api.weather.gov/alerts/types), read on December 24.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from gridpulse import nws
from gridpulse._http import SourceError
from gridpulse.nws import EVENTS, NWSClient

DATA = Path(__file__).parent / "data"
SAVED = (DATA / "nws.json").read_bytes()
T = pd.Timestamp


@pytest.fixture
def service(web, clock_at):
    clock_at("2026-12-25 01:52")
    web.on("api.weather.gov", SAVED)
    return NWSClient()


def warning(event, areas, ends="2026-12-26T00:00:00-06:00", kind="Alert", expires="2026-12-25T12:00:00-06:00"):
    about = {"event": event, "messageType": kind, "ends": ends, "expires": expires, "geocode": {"UGC": areas}}
    return {"type": "Feature", "properties": about}


@pytest.fixture
def morning(web, clock_at):
    clock_at("2026-12-25 11:04")
    web.on("api.weather.gov", (DATA / "nws_freeze.json").read_bytes())
    return NWSClient()


def wait(monkeypatch, hours):
    then = nws._cache._now() + hours * 3600
    monkeypatch.setattr(nws._cache, "_now", lambda: then)


def test_warnings_by_state(service):
    df = service.by_state().set_index(["state", "event"])
    assert {key: (row.areas, f"{row.until:%m-%d %H:%M}") for key, row in df.iterrows()} == {
        ("ME", "High Wind Warning"): (15, "12-25 12:00"),  # three messages, all until 7 AM Eastern
        ("MA", "High Wind Warning"): (10, "12-25 06:00"),
        ("RI", "High Wind Warning"): (8, "12-25 06:00"),
        ("CA", "High Wind Warning"): (1, "12-26 15:00"),  # one zone in two messages. The later end counts
        ("MI", "Winter Storm Warning"): (3, "12-25 12:00"),
        ("ID", "Winter Storm Warning"): (2, "12-26 00:00"),
        ("WA", "Winter Storm Warning"): (2, "12-26 00:00"),
        ("AK", "Blizzard Warning"): (2, "12-25 12:00"),
    }  # floods and advisories are left out, and the watch in Michigan was replaced by the warning a day before
    assert service.by_state()["event"].unique().tolist() == [
        "Blizzard Warning",
        "High Wind Warning",
        "Winter Storm Warning",
    ]


def test_one_state_has_every_kind_of_alert_each_with_its_own_times(web, clock_at):
    clock_at("2026-12-25 13:30")
    flood = warning("Flood Warning", ["MEC019", "NHC003"], "2026-12-26T07:00:00-05:00")
    flood["properties"] |= {"areaDesc": "Penobscot, ME; Carroll, NH", "onset": "2026-12-26T01:00:00-05:00"}
    storm = warning("High Wind Warning", ["MEZ029"], "2026-12-25T13:00:00-05:00")
    more = warning("High Wind Warning", ["MEZ030"], "2026-12-25T13:00:00-05:00")
    later = warning("High Wind Warning", ["MEZ015"], "2026-12-25T19:00:00-05:00")
    surf = warning("High Surf Advisory", ["MEZ029"], "2026-12-25T19:00:00-05:00")
    gone = warning("Flood Watch", ["MEC001"], "2026-12-25T19:00:00-05:00", "Cancel")
    web.on("api.weather.gov", {"features": [surf, flood, storm, later, more, gone]})
    df = NWSClient().in_state("ME")
    assert web.requests[-1].url.params["area"] == "ME"
    assert [(row.event, row.areas, f"{row.begins:%d %H:%M}", f"{row.until:%d %H:%M}") for row in df.itertuples()] == [
        ("High Wind Warning", ["MEZ029", "MEZ030"], "25 13:30", "25 18:00"),  # one line, because the times are the same
        ("High Wind Warning", ["MEZ015"], "25 13:30", "26 00:00"),
        ("Flood Warning", ["Penobscot"], "26 06:00", "26 12:00"),
        ("High Surf Advisory", ["MEZ029"], "25 13:30", "26 00:00"),
    ]


def test_a_warning_goes_on_when_its_message_has_expired(web, clock_at):
    """On December 25, 2026, a flood warning in Illinois was missing, because the next message about it was late."""
    clock_at("2026-12-25 13:30")

    def message(code, event="Flood Warning", ends="2026-12-26T09:00:00-06:00"):
        about = warning(event, ["ILC025"], ends, expires="2026-12-25T07:00:00-06:00")  # half an hour ago
        about["properties"]["parameters"] = {"VTEC": [f"/O.{code}.KILX.FL.W.0043.261225T0600Z-261226T1500Z/"]}
        return about

    web.on(
        "api.weather.gov",
        {"features": [message("NEW"), message("UPG", "Flood Watch"), message("CAN", "Wind Advisory")]},
    )
    (row,) = NWSClient().in_state("IL").to_dict("records")
    assert (row["event"], row["until"]) == ("Flood Warning", T("2026-12-26 15:00"))

    nws._state_cache.clear()
    web.on("api.weather.gov", {"features": [message("EXT", ends=None)]})  # a river that stays high
    (row,) = NWSClient().in_state("IL").to_dict("records")
    assert pd.isna(row["until"])  # and not the end of the message, which can lie before the beginning


def test_the_areas_of_a_warning_have_their_names(service, web):
    def alert(codes, places):
        ends = {"ends": "2026-12-26T07:00:00-05:00", "expires": "2026-12-26T07:00:00-05:00"}
        return {"properties": {"event": "High Wind Warning", "geocode": {"UGC": codes}, "areaDesc": places, **ends}}

    coast = alert(["MEZ030", "GMZ033", "MEZ029"], "Coastal Washington; The Sea; Coastal Hancock")
    web.on("api.weather.gov", {"features": [coast, alert(["MEZ015", "MEZ016"], "Three; Names; For two")]})
    (row,) = service.by_state().to_dict("records")
    assert row["areas"] == 4 and row["names"] == [
        "Coastal Hancock",
        "Coastal Washington",
    ]  # better none than a wrong one


def test_warnings_by_region(service):
    assert service.alerts().values.tolist() == [
        ["caiso", "High Wind Warning", "CA"],
        ["miso", "Winter Storm Warning", "MI"],
        ["isone", "High Wind Warning", "MA, ME, RI"],
        ["bpa", "Winter Storm Warning", "ID, WA"],
    ]  # Alaska belongs to none of the regions


def test_a_watch_that_was_replaced_or_called_off_is_gone(morning):
    """The service keeps both on its list. Its text says "The Freeze Watch has been replaced"."""
    texas = morning.by_state().query("state == 'TX'")
    assert texas[["event", "areas", "until"]].values.tolist() == [["Freeze Warning", 13, T("2026-12-25 15:00")]]


def test_each_state_has_its_own_times_and_its_own_clock(morning):
    """In one row for the whole Northwest, Washington's storm lasted a day longer, because Oregon's did."""
    storms = morning.by_state().query("event == 'Winter Storm Warning'").set_index("state")
    assert {
        state: (row.areas, f"{row.begins:%d %H:%M}", f"{row.until:%d %H:%M}") for state, row in storms.iterrows()
    } == {
        "WA": (7, "25 03:08", "26 00:00"),
        "OR": (2, "26 09:00", "27 06:00"),
        "CA": (1, "26 12:00", "27 06:00"),
        "NV": (1, "26 12:00", "27 06:00"),
    }
    clocks = morning.by_state().set_index("state")["tz"].to_dict()
    assert clocks["WY"] == "America/Denver" and clocks["NV"] == "America/Los_Angeles"
    assert clocks["TX"] == "America/Chicago" and clocks["FL"] == clocks["NY"] == "America/New_York"


def test_a_warning_without_a_beginning_is_in_force(service, web):
    web.on("api.weather.gov", {"features": [warning("Tornado Warning", ["OKC109"])]})
    assert service.by_state()["begins"].tolist() == [T("2026-12-25 01:52")]


def test_a_state_with_two_grids_warns_both(service, web):
    web.on("api.weather.gov", {"features": [warning("Extreme Cold Warning", ["ILZ014", "INZ001", "OHZ049", "NDZ001"])]})
    df = service.alerts().set_index("iso")
    assert df["states"].to_dict() == {"pjm": "IL, IN, OH", "miso": "IL, IN, ND", "spp": "ND"}


def test_a_cancelled_warning_is_gone_and_one_without_an_end_lasts_until_its_message_does(service, web):
    messages = [
        warning("Ice Storm Warning", ["TXZ001"], kind="Cancel"),
        warning("Ice Storm Warning", ["OKZ001"], ends=None),
        warning("Ice Storm Warning", ["KSZ001"], ends=None, expires=None),
    ]
    web.on("api.weather.gov", {"features": messages})
    assert service.by_state()[["state", "until"]].values.tolist() == [["OK", T("2026-12-25 18:00")]]


def test_the_service_knows_every_warning_we_ask_for(service, web):
    names = json.loads((DATA / "nws_types.json").read_text())
    assert set(EVENTS) <= set(names)  # it has renamed several in the last years
    assert {event.rsplit(" ", 1)[1] for event in EVENTS} == {"Warning", "Watch"}  # the page tells them apart by that
    service.by_state()
    asked = dict(web.requests[0].url.params)
    # The service refuses questions with a word it doesn't know, such as "limit"
    assert set(asked) == {"status", "event"} and asked["event"].split(",") == list(EVENTS)


def test_a_quiet_day_is_an_answer_and_is_remembered(service, web):
    web.on("api.weather.gov", {"type": "FeatureCollection", "features": []})
    assert service.by_state().empty and service.alerts().empty and "states" in service.alerts().columns
    assert len(web.requests) == 1


def test_when_the_service_is_down_the_last_warnings_stay_for_an_hour(service, web, monkeypatch):
    first = service.by_state()
    web.on("api.weather.gov", 503)
    wait(monkeypatch, 0.9)
    assert set(service.by_state()["state"]) == set(first["state"])
    wait(monkeypatch, 0.2)
    with pytest.raises(SourceError, match="The National Weather Service answered with error 503"):
        service.by_state()


def test_a_warning_that_has_ended_is_not_active(service, web, monkeypatch, clock_at):
    clock_at("2026-12-25 05:30")
    assert {"MA", "RI", "ME"} <= set(service.by_state()["state"])
    web.on("api.weather.gov", 503)
    wait(monkeypatch, 0.6)
    clock_at("2026-12-25 06:06")  # the wind in Massachusetts was expected to end at 06:00
    assert not {"MA", "RI"} & set(service.by_state()["state"]) and "ME" in set(service.by_state()["state"])


@pytest.mark.parametrize("answer", [{"title": "Unexpected Problem"}, "<html>We are down</html>"], ids=["note", "page"])
def test_no_answer_is_not_the_same_as_no_warnings(service, web, answer):
    web.on("api.weather.gov", answer)
    with pytest.raises(SourceError):
        service.by_state()


def test_the_sea_is_not_a_state(service, web):
    web.on("api.weather.gov", {"features": [warning("Hurricane Warning", ["FLZ172", "GMZ033", "GMZ034"])]})
    assert service.by_state()["state"].tolist() == ["FL"]
