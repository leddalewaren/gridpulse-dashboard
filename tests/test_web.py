"""The page's server, with a made-up grid behind it."""

import json
import socket
import threading
from functools import partial

import pytest
from fastapi.testclient import TestClient

from gridpulse import query_engine
from gridpulse._http import SourceError
from gridpulse.client import NeedsKey
from gridpulse.regions import BadQuestion
from tests.grid import NOW, Grid
from web.app import AGENT_OFF, MOST_QUESTIONS, NEWS, ROOT, create_app, run

ADDRESSES = [
    "/api/regions",
    "/api/now",
    "/api/signals",
    "/api/demand",
    "/api/demand?iso=pjm&days=2",
    "/api/generation?iso=caiso",
    "/api/prices?iso=nyiso",
    "/api/prices?state=NY",
    "/api/outlook",
    "/api/queue",
    "/api/queue?tech=solar",
    "/api/gas",
    *(
        f"/api/map/{name}"
        for name in ("demand", "prices", "warnings", "power-cost", "cooling", "data-centers", "plants")
    ),
]


@pytest.fixture
def page(clock_at):
    clock_at(NOW)
    return lambda gp=None: TestClient(create_app(gp or Grid(), warm_up=False), raise_server_exceptions=False)


@pytest.mark.parametrize("address", ADDRESSES)
def test_every_address_answers_in_strict_json(page, address):
    answer = page().get(address)
    assert answer.status_code == 200, answer.text
    # Browsers refuse NaN, and a time without a zone would be read as the reader's own
    json.loads(answer.text, parse_constant=lambda name: pytest.fail(f"{name} in {address}"))
    times = [part.split('"')[0] for part in answer.text.split('"datetime":"')[1:]]
    assert all(time.endswith("Z") for time in times)


def test_the_page_itself_and_its_files_load_without_other_websites(page):
    html = page().get("/").text
    loaded = [
        part.split('"')[0] for tag in ("src=", 'stylesheet" href=', 'icon" href=') for part in html.split(f'{tag}"')[1:]
    ]
    assert loaded and all(address.startswith("/static/") for address in loaded)
    for address in loaded:
        assert page().get(address).status_code == 200


def test_browsers_always_ask_for_the_newest_files(page):
    assert page().get("/static/app.js").headers["cache-control"] == "no-cache"


def test_text_from_outside_never_becomes_html():
    for file in (ROOT / "static").glob("*.js"):
        code = file.read_text()
        assert "innerHTML" not in code and "insertAdjacentHTML" not in code and "document.write" not in code, file.name


# ── The cards ────────────────────────────────────────────────────────────────


def test_the_history_of_generation_says_whose_it_is(page):
    assert page().get("/api/generation?iso=caiso").json()["history_source"] == "EIA hourly"


def test_a_card_says_why_it_has_no_price(page):
    cards = {card["iso"]: card for card in page().get("/api/now").json()["regions"]}
    assert len(cards) == 8 and cards["nyiso"]["price"]["average"] == 24.07
    assert cards["bpa"]["price_note"] == "No own market" and cards["pjm"]["price_note"] == "Needs a free key"
    assert cards["caiso"]["price_note"] == "No answer"  # it has a client, but no price came


def test_one_broken_source_costs_only_its_own_numbers(page):
    class Broken(Grid):
        def lmp(self, iso="all"):
            raise SourceError("Every market", "is closed")

    now = page(Broken()).get("/api/now").json()
    assert now["problems"]["prices"] == "Every market is closed" and now["average_price"] is None
    assert now["total"]["mw"] == 511076 and now["renewable_percent"] > 0


def test_a_region_whose_source_is_silent_is_named(page):
    # The made-up grid has demand in Texas and PJM only
    problems = page().get("/api/now").json()["problems"]
    assert problems == {"demand": "No demand from CAISO, MISO, NYISO, ISO-NE, SPP, BPA"}
    answer = page().get("/api/demand?iso=caiso")
    assert answer.status_code == 503 and answer.json()["error"].startswith("Demand data for CAISO is missing")


def test_the_forecast_starts_where_demand_ends_and_misleading_ones_are_left_out(page):
    spp = page().get("/api/demand?iso=spp").json()
    assert spp["operator"] == [] and "10% apart" in spp["operator_note"]
    texas, atlantic = (page().get(f"/api/demand?iso={iso}").json() for iso in ("ercot", "pjm"))
    assert texas["operator"] and texas["operator_note"] is None
    assert atlantic["operator"] and "below this demand" in atlantic["operator_note"]  # a steady gap is no miss


def test_the_page_says_why_the_operators_sum_ends_early(page):
    """It isn't complete between midnight and the morning, and it lacked 13 GW for three weeks in early 2026."""

    class Incomplete(Grid):
        def load(self, iso="all", hours=48):
            df = super().load(iso, hours)
            newest = df.loc[df["type"] == "Demand", "datetime"].max()
            return df[(df["type"] == "Demand") | (df["datetime"] < newest)]

    whole, incomplete = (page(grid).get("/api/demand?iso=us48").json() for grid in (Grid(), Incomplete()))
    assert whole["operator"] and whole["operator_note"] is None
    assert "all operators' forecasts" in incomplete["operator_note"]


# ── Trouble ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "trouble, status, words",
    [
        (SourceError("EIA", "did not answer in time"), 503, "EIA did not answer in time"),
        (NeedsKey("PJM", ["Make an account."]), 503, "need a free key"),
        (BadQuestion("Unknown region 'Ohio'"), 400, "Unknown region"),
        (KeyError("/Users/someone/secret"), 500, "A fault in GridPulse"),
    ],
)
def test_trouble_has_the_right_status_and_safe_words(page, trouble, status, words):
    class Broken(Grid):
        def lmp(self, iso="all"):
            raise trouble

    answer = page(Broken()).get("/api/prices?iso=pjm")
    assert answer.status_code == status and words in answer.json()["error"] and "secret" not in answer.text


def test_a_market_that_does_not_answer_says_so_on_the_map(page):
    """Texas was grey, as if it had no market."""
    states = page().get("/api/map/prices").json()["states"]
    assert states["TX"]["note"] == "No answer right now" and states["PA"]["note"] == "Needs a free key"


def test_an_unknown_region_or_layer_is_explained(page):
    assert "Choose one region" in page().get("/api/generation?iso=all").json()["error"]
    assert "Unknown map layer" in page().get("/api/map/unicorns").json()["error"]


def test_another_website_cannot_reach_it_under_a_made_up_name(page):
    assert page().get("/api/now", headers={"host": "evil.example.com"}).status_code == 400


# ── Files and news ───────────────────────────────────────────────────────────


def test_the_csv_opens_safely_in_a_spreadsheet(page):
    answer = page().get("/api/queue.csv?tech=solar")
    assert answer.headers["content-disposition"] == 'attachment; filename="gridpulse-queue-solar.csv"'
    assert ",'=J1," in answer.text and "2025-10-08" in answer.text


class Silent(Grid):
    """Texas doesn't answer."""

    def coverage(self):
        problem = {"projects": 0, "as_of": None, "problem": "ERCOT's queue did not answer in time"}
        return [{**row, **problem} if row["iso"] == "ercot" else row for row in Grid.coverage(self)]


def test_the_name_of_the_csv_says_which_list_is_missing(page):
    name = lambda address: page(Silent()).get(address).headers["content-disposition"]
    assert name("/api/queue.csv") == 'attachment; filename="gridpulse-queue-without-ercot.csv"'
    assert name("/api/queue.csv?iso=miso") == 'attachment; filename="gridpulse-queue-miso.csv"'


def test_projects_that_do_not_say_what_they_are_are_counted_apart(page):
    """ "Solar" had 1,731 projects, and nothing said that 389 more might belong there."""
    data = page().get("/api/queue?tech=solar").json()
    assert data["total_projects"] == 2 and data["unclear"] == {"projects": 1, "total_mw": 90}
    assert page().get("/api/queue").json()["unclear"] == {"projects": 0, "total_mw": 0}


def test_a_plant_in_steps_is_one_point_on_the_map(page):
    class Steps(Grid):
        def planned(self, **asked):
            return Grid.planned(self).assign(plant=1, plant_mw=65.0, project="Big Sun")

    (point,) = page(Steps()).get("/api/map/plants").json()["points"]
    assert (point["capacity_mw"], point["planned_year"], point["last_year"]) == (65, 2027, 2028)
    assert point["status"] == "Planned. A part is being built"


def test_news_has_titles_and_safe_links_only(page, web):
    item = "<item><title>{}</title><link>{}</link><pubDate>Wed, 23 Dec 2026 10:00:00 GMT</pubDate></item>"
    good, bad = item.format("A &lt;b&gt;title", "https://a.example/1"), item.format("Trap", "javascript:alert(1)")
    for number, address in enumerate(NEWS.values()):
        web.on(address.split("/")[2], 500 if number == 0 else f"<rss><channel>{good}{bad}</channel></rss>")
    rows = page().get("/api/news").json()
    assert [row["title"] for row in rows] == ["A <b>title"] * 2 and rows[0]["day"] == "2026-12-23"


# ── The agent ────────────────────────────────────────────────────────────────


def test_a_question_reaches_the_agent_with_the_conversation(page, monkeypatch):
    seen = {}

    def answer(question, gp, history):
        seen.update(question=question, history=history)
        return {"answer": "58 GW", "tool_calls": [], "check": None, "error": None}

    monkeypatch.setattr(query_engine, "answer", answer)
    history = [
        {"role": "assistant", "content": "leftover"},
        {"role": "user", "content": "a"},
        {"role": "system", "content": "x"},
    ]
    assert page().post("/api/query", json={"question": " Hi? ", "history": history}).json()["answer"] == "58 GW"
    assert seen == {"question": "Hi?", "history": [{"role": "user", "content": "a"}]}


def test_only_a_few_questions_are_answered_at_the_same_time(page, monkeypatch):
    inside, release = threading.Barrier(MOST_QUESTIONS + 1), threading.Event()

    def slow(question, gp, history):
        inside.wait(5)
        release.wait(5)
        return {"answer": "58 GW", "tool_calls": [], "check": None, "error": None}

    monkeypatch.setattr(query_engine, "answer", slow)
    client, answers = page(), []
    ask = lambda: answers.append(client.post("/api/query", json={"question": "Hi?"}).status_code)
    threads = [threading.Thread(target=ask) for _ in range(MOST_QUESTIONS)]
    [thread.start() for thread in threads]
    inside.wait(5)
    refused = client.post("/api/query", json={"question": "Hi?"})
    assert refused.status_code == 429 and "Try again in a minute" in refused.json()["error"]
    release.set()
    [thread.join() for thread in threads]
    assert answers == [200] * MOST_QUESTIONS


def test_another_website_cannot_ask_at_the_owners_cost(page, monkeypatch):
    """A page in the same browser may send text without asking first. Some versions of FastAPI read it as JSON."""
    monkeypatch.setattr(query_engine, "answer", lambda *given: pytest.fail("the agent was asked"))
    for headers in ({}, {"content-type": "text/plain"}, {"content-type": "application/x-www-form-urlencoded"}):
        assert page().post("/api/query", content=b'{"question": "Hi?"}', headers=headers).status_code in (400, 422)


def test_questions_that_are_empty_or_too_long_are_refused(page):
    assert page().post("/api/query", json={"question": " ", "history": 5}).status_code == 400
    assert page().post("/api/query", json={"question": "x" * 501}).status_code == 400


def test_without_a_key_the_agent_says_what_to_do(page):
    assert "ANTHROPIC_API_KEY" in page().post("/api/query", json={"question": "Hi"}).json()["error"]


# ── Starting it ──────────────────────────────────────────────────────────────


def test_starting_twice_says_so_and_names_a_way_out():
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        with pytest.raises(SystemExit) as stop:
            run(Grid(), port=other.getsockname()[1])
    assert "is taken" in str(stop.value) and "--port" in str(stop.value)


@pytest.mark.parametrize(
    "host, names", [("127.0.0.1", {"localhost": 200, "evil.example": 400}), ("0.0.0.0", {"my-mac.local": 200})]
)
def test_the_page_is_open_to_the_network_only_if_asked(monkeypatch, host, names):
    served = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **options: served.update(app=app, **options))
    monkeypatch.setattr("web.app.create_app", partial(create_app, warm_up=False))
    run(Grid(), host, 1)
    assert served["host"] == host
    for name, status in names.items():
        assert TestClient(served["app"]).get("/api/regions", headers={"host": name}).status_code == status


@pytest.mark.parametrize(
    "host, setting, on", [("127.0.0.1", "", True), ("0.0.0.0", "", False), ("0.0.0.0", "yes", True)]
)
def test_strangers_cannot_run_up_a_bill(monkeypatch, capsys, host, setting, on):
    served = {}
    monkeypatch.setenv("GRIDPULSE_PUBLIC_AGENT", setting)
    monkeypatch.setattr("uvicorn.run", lambda app, **options: served.update(app=app))
    monkeypatch.setattr("web.app.create_app", partial(create_app, warm_up=False))
    monkeypatch.setattr(query_engine, "answer", lambda *asked: {"answer": "58 GW", "error": None})
    run(Grid(), host, 1)
    reply = TestClient(served["app"]).post("/api/query", json={"question": "Hi?"}).json()
    assert (reply["answer"] == "58 GW") is on and (AGENT_OFF == reply["error"]) is not on
    assert ("The agent is off" in capsys.readouterr().out) is not on
