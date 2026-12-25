"""Weather warnings that can strain a grid.

nws.json holds real warnings of December 24, 2026, without their long texts. They were counted by hand.
nws_types.json is the National Weather Service's own list of names (api.weather.gov/alerts/types), read that day.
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
        ("MI", "Winter Storm Watch"): (10, "12-25 09:00"),
        ("MI", "Winter Storm Warning"): (3, "12-25 12:00"),
        ("ID", "Winter Storm Warning"): (2, "12-26 00:00"),
        ("WA", "Winter Storm Warning"): (2, "12-26 00:00"),
        ("AK", "Blizzard Warning"): (2, "12-25 12:00"),
    }  # the flood warning and the winter weather advisory in the file are no threat to a grid


def test_warnings_by_region_with_the_widest_first(service):
    df = service.alerts()
    assert [(r.iso, r.event, r.states, r.areas, r.until) for r in df.itertuples()] == [
        ("isone", "High Wind Warning", "MA, ME, RI", 33, T("2026-12-25 12:00")),
        ("miso", "Winter Storm Watch", "MI", 10, T("2026-12-25 09:00")),
        ("bpa", "Winter Storm Warning", "ID, WA", 4, T("2026-12-26 00:00")),
        ("miso", "Winter Storm Warning", "MI", 3, T("2026-12-25 12:00")),
        ("caiso", "High Wind Warning", "CA", 1, T("2026-12-26 15:00")),
    ]  # Alaska belongs to none of the regions
    assert df["why"].str.len().min() > 10


def test_a_state_with_two_grids_warns_both(service, web):
    web.on("api.weather.gov", {"features": [warning("Extreme Cold Warning", ["ILZ014", "INZ001", "OHZ049", "NDZ001"])]})
    df = service.alerts().set_index("iso")
    assert df["states"].to_dict() == {"pjm": "IL, IN, OH", "miso": "IL, IN, ND", "spp": "ND"}
    assert df["areas"].to_dict() == {"pjm": 3, "miso": 3, "spp": 1}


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
    service.by_state()
    asked = dict(web.requests[0].url.params)
    # The service refuses questions with a word it doesn't know, such as "limit"
    assert set(asked) == {"status", "event"} and asked["event"].split(",") == list(EVENTS)


def test_a_quiet_day_is_an_answer_and_is_remembered(service, web):
    web.on("api.weather.gov", {"type": "FeatureCollection", "features": []})
    assert service.by_state().empty and service.alerts().empty and "areas" in service.alerts().columns
    assert len(web.requests) == 1


def test_when_the_service_is_down_the_last_warnings_stay_for_some_hours(service, web, monkeypatch):
    first = service.by_state()
    web.on("api.weather.gov", 503)
    wait(monkeypatch, 1)
    assert set(service.by_state()["state"]) == set(first["state"])
    wait(monkeypatch, 6)
    with pytest.raises(SourceError, match="The National Weather Service answered with error 503"):
        service.by_state()


def test_a_warning_that_has_ended_is_not_active(service, web, monkeypatch, clock_at):
    service.by_state()
    web.on("api.weather.gov", 503)
    wait(monkeypatch, 5)
    clock_at("2026-12-25 07:00")  # the wind in Massachusetts was expected to end at 06:00
    assert not {"MA", "RI"} & set(service.by_state()["state"])


@pytest.mark.parametrize("answer", [{"title": "Unexpected Problem"}, "<html>We are down</html>"], ids=["note", "page"])
def test_no_answer_is_not_the_same_as_no_warnings(service, web, answer):
    web.on("api.weather.gov", answer)
    with pytest.raises(SourceError):
        service.by_state()


def test_the_sea_is_not_a_state(service, web):
    web.on("api.weather.gov", {"features": [warning("Hurricane Warning", ["FLZ172", "GMZ033", "GMZ034"])]})
    assert service.by_state()["state"].tolist() == ["FL"]
