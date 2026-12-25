"""Projects that wait for a connection, from seven lists that all look different, and EIA's list of planned plants.

The samples in tests/data hold a few real projects of each list, as published on December 24, 2026. The four
workbooks are stored as text in queue_workbooks.json and built again here, with their odd parts: headings far
below the top, line breaks in column names, and notes under the table. What each project should become was
written down by reading the lists.
"""

import datetime as dt
import io
import json
import re
import threading
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from gridpulse import queue as module
from gridpulse._http import SourceError
from gridpulse.queue import QueueClient, technology
from gridpulse.regions import BadQuestion

DATA = Path(__file__).parent / "data"
BOOKS = json.loads((DATA / "queue_workbooks.json").read_text())


def workbook(name, **renamed):
    """One of the four workbooks. A time is stored as "@2026-12-24 08:00". `renamed` changes the text of a cell."""
    book = openpyxl.Workbook()
    book.remove(book.active)
    for title, rows in BOOKS[name].items():
        sheet = book.create_sheet(title)
        for i, row in enumerate(rows, 1):
            for j, cell in enumerate(row, 1):
                if isinstance(cell, str) and cell.startswith("@"):
                    cell = dt.datetime.fromisoformat(cell[1:])
                if cell is not None:
                    sheet.cell(i, j, renamed.get("new") if cell == renamed.get("old") else cell)
    file = io.BytesIO()
    book.save(file)
    return file.getvalue()


# A part of each list's address, and what is there
LISTS = {
    "miso": ("giqueue/getprojects", (DATA / "miso_queue.json").read_bytes()),
    "caiso": ("PublicQueueReport", workbook("caiso")),
    "ercot": ("doclookupId=1305373207", workbook("ercot")),
    "spp": ("GenerateActiveCSV", (DATA / "spp_queue.csv").read_bytes()),
    "nyiso": ("NYISO-Interconnection-Queue", workbook("nyiso")),
    "isone": ("irtt.iso-ne.com", (DATA / "isone_queue.html").read_bytes()),
    "pjm": ("PlanningQueues.xml", (DATA / "pjm_queue.xml").read_bytes()),
}
PJM_CYCLES = ("GenerateXMLTransitionProjectsAll", (DATA / "pjm_cycles.xml").read_bytes())
PAGE = b"<!doctype html><html><body>We are down, sorry, come back soon</body></html>"


@pytest.fixture
def client(web, clock_at):
    clock_at("2026-12-25 02:30")
    # Texas first sends a list of files. The newest one is about something else, and the first one is a month old
    web.on("IceDocListJsonWS", (DATA / "ercot_queue_files.json").read_bytes())
    for part, answer in (*LISTS.values(), PJM_CYCLES):
        web.on(part, answer)
    return QueueClient()


# ── Each list, read by a person ──────────────────────────────────────────────

# project | technology | MW | state | status | asked to connect | wants to run
RIGHT = {
    "miso": """
    J3461 at SUB 56 - SUB 89 161.0kV | Solar | 156 | IA | Waiting or in study | 2024-04-17 | 2028-05-01
    R1048 at Dow Meter Point | Not stated | 1231.73 | LA | Waiting or in study | 2024-05-13 | 2025-05-13
    J3815 at Waterford 3 SWYD | Nuclear | 153.1 | LA | Waiting or in study | 2024-06-29 | 2026-10-22
    J3485 at RAPSON | Battery | 100 | MI | Waiting or in study | 2024-04-16 | 2028-09-15
    J4424 | Not stated | 1378 | - | Waiting or in study | 2026-09-30 | 2031-06-30
    S1068 at Cronk Road | Not stated | 150 | MI | Waiting or in study | - | 2027-01-01
    J2100 at ARGENTA - PALISADES 345.0kV | Battery | 250 | MI | Agreement signed | 2021-08-13 | 2029-07-12
    J1040 at Wishek Junction 230 kV Substation | Wind | 250 | ND | Agreement signed, under construction \
    | 2018-03-12 | 2023-05-14
    J1299 at Miner - Kelso 161kV Line | Solar | 149 | MO | Agreement signed, under construction \
    | 2019-04-29 | 2025-04-30""",
    "caiso": """
    MONTEZUMA (HIGH WINDS III) | Wind + Battery | 38 | CA | Agreement signed | 2003-11-18 | 2024-04-01
    BLUEWATER RENEWABLE ENERGY STORAGE | Hydro | 500 | CA | Agreement signed | 2005-06-21 | 2028-12-31
    ARES NEVADA | Other storage | 44 | NV | Agreement signed | 2014-04-30 | 2027-01-08
    POTENTIA-VIRIDI | Solar + Wind + Battery | 400 | CA | Agreement signed | 2020-04-15 | 2028-05-11
    VULCAN | Solar + Battery | 250 | AZ | Study done, no agreement yet | 2018-04-16 | 2027-12-31
    AIR STATION 1 | Solar + Battery | 40 | CA | Study done, no agreement yet | 2019-04-15 | 2021-12-31""",
    "ercot": """
    Harald (BearKat Wind B) | Wind | 162.1 | TX | Agreement signed, partly running | 2013-11-27 | 2026-12-03
    Nazareth Solar | Solar | 203 | TX | Agreement signed | 2014-06-19 | 2027-08-31
    Tucana BESS | Battery | 201.3 | TX | Study done, no agreement yet | 2021-06-03 | 2028-03-01
    Tokio Solar | Solar | 170.45 | TX | Agreement signed | 2021-08-12 | 2027-08-25
    Southeast Oklahoma Pumped Storage | Hydro | 1232 | TX | Waiting or in study | 2022-08-05 | 2030-01-01
    Blue Energy Center - Phase 3 – Steam Stage 2 | Nuclear | 1320 | TX | Waiting or in study \
    | 2026-09-10 | 2033-06-15""",
    "spp": """
    GI-TC-2024-31 at Lincoln - Midway 230 Line | Solar + Battery | 398 | CO | Agreement signed | 2024-05-29 | 2028-12-31
    GI-TC-2024-29 at Landsman Creek-Windtalker 230Line | Wind | 170 | CO | Waiting or in study | 2024-05-29 | 2028-10-01
    GEN-2026-GR1 at Clifton | Thermal, fuel not stated | 97.844 | KS | Waiting or in study | 2026-09-09 | 2028-06-01
    ASGI-2024-024 at Alabama St 161 kV Substation | Battery | 79 | MO | Not stated | 2025-03-01 | 2027-12-31
    2017-G2 at Roundtop - Stegall 115- | Wind | 130 | NE | Study done, no agreement yet | 2017-01-17 | -
    GI-DISIS-2022-41 at Bonny Creek 115 Substation | Wind | 49.6 | CO | Agreement signed, on hold | 2022-05-31 | -
    ASGI-2024-004 at Redfield Transmission Substation | Not stated | 8.5 | SD | Not stated | 2024-11-21 | 2024-12-31""",
    "nyiso": """
    Homer Solar Energy Center | Solar | 90 | NY | Agreement signed | 2008-01-30 | 2028-06-01
    NYC Energy | Battery | 79.9 | NY | Agreement signed, under construction | 2015-12-16 | 2027-06-01
    South Ripley Solar and BESS | Solar + Battery | 270 | NY | Agreement signed | 2018-12-07 | 2027-12-01
    Empire Wind 1 | Offshore Wind | 816 | NY | Agreement signed, under construction | 2018-06-12 | 2027-09-01
    SunEast Skyline Solar LLC | Solar | 20 | NY | Agreement signed | 2017-09-21 | 2028-04-01
    Vineyard Mid-Atlantic West | Offshore Wind | 1321 | NY | Study done, no agreement yet | 2024-08-01 | 2031-08-01
    BECII Unit A | Gas | 1239 | NY | Waiting or in study | 2026-08-28 | 2031-12-01
    BECII Unit B | Other | 800 | NY | Waiting or in study | 2026-08-28 | 2031-12-01""",
    "isone": """
    SouthCoast Wind 1 (no. 1116) | Wind | 1200 | MA | Agreement signed | 2021-04-13 | 2031-12-31
    Battery addition (no. 1149) | Hydro + Battery | 6.7 | MA | Agreement signed | 2021-08-06 | 2027-03-19
    Lite Brite Battery Storage (no. 1148) | Battery | 300 | MA | Agreement signed | 2021-07-13 | 2028-05-26
    Shaftsbury Solar (no. 674) | Solar | 20 | VT | Agreement signed | 2017-07-28 | 2029-01-01""",
    "pjm": """
    Maryland Offshore Wind Energy Project (MOWEP) (AB1-056) | Offshore Wind | 247.8 | DE | Agreement signed, on hold \
    | 2015-08-31 | 2027-12-31
    Edgecome Solar Energy Center (AC1-034) | Solar | 75 | NC | Agreement signed | 2016-08-11 | 2027-12-31
    AE2-289 at Frostburg 138 kV | Wind | 80 | MD | Waiting or in study | 2019-03-29 | 2021-12-31
    Scioto Solar (AF1-285) | Solar + Battery | 100 | OH | Agreement signed, partly running | 2019-10-02 | 2026-12-31
    Black Diamond Solar (AG1-460) | Battery | 30 | IL | Agreement signed | 2020-09-30 | 2030-12-15
    AG2-014 at Meadow Lake 345 kV | Battery | 50 | IN | Waiting or in study | 2020-10-19 | 2029-04-01
    Juliet Energy (AF2-126) | Solar | 12 | OH | Agreement signed, partly running | 2020-02-28 | 2028-06-01
    C01-1390 at Joshua Falls 765 kV | Nuclear | 2300 | VA | Waiting or in study | 2026-04-23 | 2033-06-01
    C01-2089 at Carson - Rawlings 500kV | Solar + Battery | 436.1 | VA | Waiting or in study \
    | 2026-04-27 | 2031-10-01""",
}

# Withdrawn, running already, a power line, no size, or a note below the table. R5064 is done, but MISO doesn't say
# whether it runs
NOT_WAITING = {
    "miso": ["J4182", "J4176", "J3502", "J1055", "R5064"],
    "caiso": ["OTAY MESA", "Legend", "Study Process"],
    "ercot": ["Silver Star repower", "Woodward I repower"],  # -7.2 and 0 MW, because a repowering counts the change
    "spp": ["TI-18-0827"],
    "nyiso": ["Scriba-Volney", "Queensboro", "East Setauket", "Torne Valley", "NOTES"],
    # The last one is in New York, and in New York's list
    "isone": ["Park City", "Somerset Wind Link", "Lake Road", "no. 1238", "Willard Storage"],
    # Running, about to end, withdrawn, 0 MW, two lines, and the old entry of a project that has moved to the new list
    "pjm": ["Ironwood", "Circleville", "Aurora", "Steward Creek", "PJM-TVA", "Erie West", "moved to"],
}


def as_lines(df):
    day = lambda value: "-" if pd.isna(value) else f"{value:%Y-%m-%d}"
    cells = df[["project", "technology", "capacity_mw", "state", "status", "queue_date", "online_date"]].itertuples()
    lines = [
        f"{r.project} | {r.technology} | {r.capacity_mw:g} | {r.state or '-'} | {r.status} | "
        f"{day(r.queue_date)} | {day(r.online_date)}"
        for r in cells
    ]
    return [" ".join(line.split()) for line in lines]


@pytest.mark.parametrize("iso", RIGHT)
def test_every_list_says_the_same_as_the_original(client, iso):
    lines = as_lines(client.summary(iso))
    right = [" ".join(row.split()) for row in RIGHT[iso].strip().splitlines()]
    assert [line for line in right if line not in lines] == []
    assert [name for name in NOT_WAITING[iso] if any(name in line for line in lines)] == []


def test_the_lists_have_as_many_projects_as_a_person_counts(client):
    counts = {row["iso"]: row["projects"] for row in client.coverage()}
    assert {iso: counts[iso] for iso in counts if iso != "miso"} == {
        "caiso": 6,
        "ercot": 7,
        "spp": 12,
        "nyiso": 8,
        "isone": 4,
        "pjm": 9,
    }


def test_each_list_carries_its_own_date(client):
    rows = {row["iso"]: row for row in client.coverage()}
    assert {iso: row["as_of"] for iso, row in rows.items()} == {
        "miso": "2026-12-24",  # made fresh for every visitor, and it is still December 24 there
        "caiso": "2026-12-24",
        "ercot": "2026-12-01",
        "spp": "2026-12-23",
        "nyiso": "2026-11-30",
        "isone": "2026-12-24",
        "pjm": "2026-12-24",
    }
    assert set(rows) == set(LISTS) and all(row["problem"] is None for row in rows.values())


def test_a_project_without_a_size_is_left_out_and_a_long_name_stays_whole(client, web):
    name = "Interconnecting into the Ranch Road 345kV substation by tapping a gen tie line, phase two" * 4
    answer = LISTS["spp"][1].replace(b"Clifton", name.encode()).replace(b'"49.6"', b'"to be decided"', 1)
    web.on(LISTS["spp"][0], answer)
    names = client.summary("spp")["project"].tolist()
    assert len(names) == 11 and not any("GI-DISIS-2022-41" in project for project in names)
    assert f"GEN-2026-GR1 at {name}" in names


def test_a_project_that_is_listed_twice_counts_once(client):
    assert client.summary("miso")["project"].str.startswith("J2656").sum() == 1


def test_misos_newest_size_counts(client):
    df = client.summary("miso").set_index("project")
    assert df["capacity_mw"]["J2921 at Other_"] == 225


# ── How far a project is, and where ─────────────────────────────────────────


def test_a_status_means_the_same_in_every_list_and_the_lists_own_word_stays(client):
    df = client.summary()
    assert set(df["status"]) <= set(module.STATUSES)
    own = df.set_index("project")["operator_status"]
    assert own["J1040 at Wishek Junction 230 kV Substation"] == "Done, Under Construction"
    assert (own["AIR STATION 1"], own["VULCAN"], own["Tokio Solar"]) == (
        "In Progress",
        "",  # California says nothing about an agreement
        "SS Completed, FIS Started, IA",
    )
    assert own["GI-DISIS-2022-41 at Bonny Creek 115 Substation"] == "IA FULLY EXECUTED/ON SUSPENSION"
    # New York gives numbers. The words are from the notes below its two tables, and a 7 means something else in each
    assert (own["Homer Solar Energy Center"], own["Vineyard Mid-Atlantic West"]) == (
        "IA Completed",
        "Final Decision Period",
    )


def test_an_agreement_on_hold_in_california(client, web, monkeypatch):
    book = json.loads(json.dumps(BOOKS["caiso"]))
    rows = book["Grid GenerationQueue"]
    rows[7][rows[3].index("Suspension Status")] = "Suspended"  # POTENTIA-VIRIDI
    monkeypatch.setitem(BOOKS, "caiso", book)
    web.on(LISTS["caiso"][0], workbook("caiso"))
    row = client.summary("caiso").set_index("project").loc["POTENTIA-VIRIDI"]
    assert (row["status"], row["operator_status"]) == ("Agreement signed, on hold", "Executed, Suspended")


@pytest.mark.parametrize(
    "icon, studied, status, own",
    [
        ("In Progress", "Y", "Study done, no agreement yet", "In Progress"),
        ("", "Y", "Study done, no agreement yet", "Active"),
        ("", "N", "Waiting or in study", "Active"),
    ],
)
def test_new_england_shows_the_agreement_as_an_icon(client, web, icon, studied, status, own):
    page = LISTS["isone"][1].decode()
    start = page.index("<td>1116</td>")
    row = page[start : page.index("</tr>", start)]
    other = row.replace("title='Executed'", f"title='{icon}'")
    other = other.replace("<td>NR</td> \n<td>Y</td>", f"<td>NR</td> \n<td>{studied}</td>")
    web.on(LISTS["isone"][0], page.replace(row, other))
    found = client.summary("isone").set_index("project").loc["SouthCoast Wind 1 (no. 1116)"]
    assert (found["status"], found["operator_status"]) == (status, own)


def test_a_missing_state_is_the_one_of_the_same_owners_other_projects(client):
    state = client.summary("miso").set_index("project")["state"]
    assert state["J2100 at ARGENTA - PALISADES 345.0kV"] == state["J2921 at Other_"] == "MI"  # as J3502, of METC
    assert state["J3443 at Big Stone South - Alexandira 345kV"] == ""  # no other project of Otter Tail to go by


def test_a_missing_state_stays_missing_when_the_owner_works_in_several():
    rows = [("North", "Polk", "IA")] * 9 + [("North", "Polk County", "MN")] + [("South", "Lake", "MI")] * 19
    rows += [("South", "Bay", "AR"), ("North", "polk", ""), ("South", "Huron", ""), ("", "Lake", ""), ("West", "", "")]
    rows += [("South", "Polk", "")]  # nearly all of South's projects are in Michigan, but Polk is in Iowa or Minnesota
    df = pd.DataFrame(rows, columns=["transmissionOwner", "county", "state"])
    assert module._states(df).tolist()[-5:] == ["", "MI", "", "", ""]  # 90% isn't enough, and 95% is


# MISO stores times in UTC. Its midnights, 04:00 in summer and 05:00 in winter, show that its days are Eastern
def test_a_request_made_in_the_evening_keeps_its_day(client):
    day = client.summary("miso").set_index("project")["queue_date"]
    assert f"{day['J3461 at SUB 56 - SUB 89 161.0kV']:%Y-%m-%d}" == "2024-04-17"  # 04:00 UTC, so midnight
    assert f"{day['J4299']:%Y-%m-%d}" == "2026-09-08"  # 01:50 UTC on September 9, which was 9:50 PM


def test_solar_with_a_battery_is_found_in_misos_list_too(client):
    assert any("J3764" in project for project in client.summary("miso", tech="solar")["project"])


def test_a_county_that_is_written_well_stays_as_it_is(client):
    df = client.summary().set_index("project")["county"]
    assert df["MONTEZUMA (HIGH WINDS III)"] == "Solano"  # SOLANO in the list
    assert df["Tokio Solar"] == "McLennan"


def test_a_name_is_one_line(client):
    assert not client.summary()["project"].str.contains("\n").any()


# ── Technology ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "words, label",
    [
        # EIA
        (["Natural Gas Fired Combined Cycle"], "Gas"),
        (["Solar Thermal without Energy Storage"], "Solar"),
        (["Hydroelectric Pumped Storage"], "Hydro"),
        (["Landfill Gas"], "Biomass"),
        (["Municipal Solid Waste"], "Biomass"),
        (["Wood/Wood Waste Biomass"], "Biomass"),
        (["Petroleum Liquids"], "Oil"),
        (["All Other"], "Other"),
        # Texas: fuel and technology
        (["OTH", "BA"], "Battery"),
        (["SOL", "PV"], "Solar"),
        (["WIN", "WT"], "Wind"),
        (["GAS", "ST"], "Gas"),
        (["NUC", "ST"], "Nuclear"),
        (["WAT", "OT"], "Hydro"),
        (["OTH", "OT"], "Other"),
        # The plains
        (["Hybrid", "Solar/Wind/Storage"], "Solar + Wind + Battery"),
        (["Thermal", "CT/ST"], "Gas"),
        (["Thermal", "Diesel/Gas"], "Gas"),
        (["Thermal", ""], "Thermal, fuel not stated"),
        (["Battery/Storage", ""], "Battery"),
        # New York, New England and MISO
        (["OSW"], "Offshore Wind"),
        (["Offshore Wind Turbine"], "Offshore Wind"),
        (["Onshore Wind Turbine"], "Wind"),
        (["CS"], "Gas"),
        (["SUN BAT"], "Solar + Battery"),
        (["DFO KER NG"], "Gas"),
        (["Compressed Air Storage"], "Other storage"),
        (["Waste Heat Recovery"], "Other"),
        # Nothing
        ([""], "Not stated"),
        ([None, float("nan")], "Not stated"),
    ],
)
def test_words_and_codes_become_one_label(words, label):
    assert technology(*words) == label


@pytest.mark.parametrize("words", [["HYD", "OT"], ["Hydrogen"], ["Natural Gas/Hydrogen"]])
def test_hydrogen_is_not_hydropower(words):  # "HYD = Hydrogen" stands on the page "Acronyms" of the Texas workbook
    assert "Hydro" not in technology(*words).split(" + ")


def test_a_thermal_plant_with_a_battery_is_not_a_battery(client):
    df = client.summary("spp").set_index("project")
    assert df["technology"]["GEN-2024-255 at Spring Creek 345 kV Substation"] != "Battery"


# None of these is in today's lists of waiting projects, but each list explains them
@pytest.mark.parametrize(
    "words, label",
    [
        (["COA", "ST"], "Coal"),  # Texas
        (["GEO", "ST"], "Geothermal"),
        (["BIO", "ST"], "Biomass"),
        (["SW"], "Biomass"),  # New York: solid waste, wood, dual fuel
        (["Wo"], "Biomass"),
        (["D"], "Gas"),
        (["LFG"], "Biomass"),  # New England uses EIA's codes: landfill gas, wood, oil, coal
        (["WDS"], "Biomass"),
        (["DFO"], "Oil"),
        (["BIT"], "Coal"),
    ],
)
def test_codes_that_the_lists_explain(words, label):
    assert technology(*words) == label


# ── Questions ────────────────────────────────────────────────────────────────


def test_a_question_about_one_technology_finds_combinations_too(client):
    find = lambda tech: set(client.summary("caiso", tech=tech)["project"])
    assert find("solar") == {"POTENTIA-VIRIDI", "VULCAN", "AIR STATION 1"} == find(" Solar ")
    assert find("wind") == {"MONTEZUMA (HIGH WINDS III)", "POTENTIA-VIRIDI"}
    assert find("hydropower") == {"BLUEWATER RENEWABLE ENERGY STORAGE"}  # pumped storage is no battery
    assert find("battery") == find("BESS") == find("energy storage") == find("hybrid") and len(find("battery")) == 4
    assert find("nuclear") == set() and len(find("")) == len(find(None)) == 6


def test_size_and_status_narrow_the_list_and_the_largest_comes_first(client):
    df = client.summary(min_mw=400)
    assert df["capacity_mw"].min() == 400 and df["capacity_mw"].is_monotonic_decreasing
    assert set(df["iso"]) == {"miso", "caiso", "ercot", "nyiso", "isone", "pjm"}
    df = client.summary("nyiso", tech="wind", min_mw=800, status="under CONSTRUCTION")
    assert df["project"].tolist() == ["Empire Wind 1"]
    assert client.summary(min_mw=99999).empty


def test_a_state_goes_by_its_name_or_its_letters(client):
    assert client.summary(state="Nevada")["project"].tolist() == ["ARES NEVADA"]
    assert client.summary(state=" nv ")["project"].tolist() == ["ARES NEVADA"]
    assert len(client.summary(state="Ohio")) == 2 and client.summary(state="Utah").empty


def test_a_county_goes_by_its_name(client):
    """A reporter in Garden City, Kansas asked about Finney County, and the agent had no counties."""
    for name in ("Dinwiddie", "dinwiddie county"):
        assert client.summary(state="VA", county=name)["project"].tolist() == ["C01-2089 at Carson - Rawlings 500kV"]
    assert client.summary(county="Dinwiddie", state="Ohio").empty
    unnamed = client.summary("miso", county="Dinwiddie", unclear=True)
    assert len(unnamed) and set(unnamed["county"]) == {""}


def test_a_signed_agreement_includes_what_is_on_hold_or_under_construction(client):
    signed = client.summary(status="agreement signed")
    assert {"Empire Wind 1", "J2100 at ARGENTA - PALISADES 345.0kV"} <= set(signed["project"])
    assert set(client.summary(status="on hold")["iso"]) == {"spp", "pjm"}
    assert set(client.summary(status="Under Construction")["iso"]) == {"miso", "nyiso"}


def test_offshore_wind_is_found_where_it_is_marked(client):
    maryland = "Maryland Offshore Wind Energy Project (MOWEP) (AB1-056)"
    marked = {"Empire Wind 1", "Vineyard Mid-Atlantic West", maryland}
    assert set(client.summary(tech="offshore wind")["project"]) == marked
    assert marked < set(client.summary(tech="wind")["project"])


def test_projects_that_may_belong_to_an_answer_are_not_lost(client):
    unclear = lambda **question: set(client.summary(**question, unclear=True)["project"].str.split(" ").str[0])
    assert unclear(state="MI") == {"J4424", "J4299", "J3443"}  # MISO doesn't say where they are, and it has Michigan
    assert unclear(state="NV") == set()  # it names no project in Nevada, so none of the three is there
    assert unclear(state="MI", tech="solar") == {"J4424", "J4299", "S1068"}  # J3443 is wind with a battery
    assert unclear(iso="spp", status="signed") == {"ASGI-2024-024", "ASGI-2024-004"}
    assert unclear(iso="spp", tech="gas") >= {"GEN-2026-GR1", "ASGI-2024-004"}  # "Thermal", and nothing at all
    assert unclear() == set()


def test_questions_about_things_that_do_not_exist_get_a_helpful_answer(client):
    with pytest.raises(BadQuestion, match="Unknown technology 'fusion'. Choose one of: solar, wind"):
        client.summary(tech="fusion")
    with pytest.raises(BadQuestion, match="Unknown state 'Ontario'"):
        client.summary(state="Ontario")
    with pytest.raises(BadQuestion, match="Unknown status 'finished'. Choose one of: Waiting or in study; Study done"):
        client.summary(status="finished")
    with pytest.raises(BadQuestion, match="Unknown region 'Ohio'"):
        client.summary("Ohio")
    for iso, words in (("bpa", "not included"), ("tva", "Tennessee")):
        with pytest.raises(BadQuestion, match=words):
            client.summary(iso)


def test_a_question_about_the_whole_country_gets_an_answer(client):
    with pytest.raises(BadQuestion):
        client.summary("US")


def test_sums_by_technology_region_and_state(client):
    stats = client.stats(client.summary("caiso"))
    assert (stats["total_mw"], stats["total_projects"]) == (1272, 6)
    assert stats["by_technology"][:3] == [
        {"technology": "Hydro", "total_mw": 500, "projects": 1},
        {"technology": "Solar + Wind + Battery", "total_mw": 400, "projects": 1},
        {"technology": "Solar + Battery", "total_mw": 290, "projects": 2},
    ]
    assert stats["by_state"] == [
        {"state": "CA", "total_mw": 978, "projects": 4},
        {"state": "AZ", "total_mw": 250, "projects": 1},
        {"state": "NV", "total_mw": 44, "projects": 1},
    ]
    assert stats["by_iso"] == [{"iso": "caiso", "total_mw": 1272, "projects": 6}]


def test_projects_without_a_state_have_a_line_of_their_own(client):
    rows = {row["state"]: row for row in client.stats(client.summary("miso"))["by_state"]}
    assert {"IA", "LA", "MI", "MS", "not stated"} <= set(rows)
    assert rows["not stated"] == {"state": "not stated", "total_mw": 2398, "projects": 3}


def test_sums_by_status_and_by_planned_year(client):
    stats = client.stats(client.summary("spp"))
    assert {row["status"]: row["projects"] for row in stats["by_status"]} == {
        "Waiting or in study": 5,
        "Study done, no agreement yet": 2,
        "Agreement signed": 2,
        "Agreement signed, on hold": 1,
        "Not stated": 2,
    }
    years = lambda iso: [(row["year"], row["projects"]) for row in client.stats(client.summary(iso))["by_year"]]
    assert years("spp") == [("already past", 1), ("2027", 2), ("2028", 4), ("2029", 2), ("not stated", 3)]
    # Harald wanted to run on December 3, and it is December 25. Some lists give only the month, so it isn't past yet
    assert years("ercot")[0] == ("2026", 1)


def test_an_empty_list_has_sums_of_zero(client):
    stats = client.stats(client.summary(min_mw=99999))
    assert stats["total_mw"] == stats["total_projects"] == 0 and stats["by_state"] == []


# ── When a list misbehaves ───────────────────────────────────────────────────


# What the column with the size is called
SIZE = {
    "miso": "summerNetMW",
    "caiso": "Net MWs to Grid",
    "ercot": "Capacity (MW)",
    "spp": ",Capacity,",
    "nyiso": "SP (MW)",
    "isone": "<th>Net MW</th>",
    "pjm": "MWEnergy",
}


def with_a_renamed_column(iso):
    old, new = SIZE[iso], re.sub("MW|Capacity", "Size", SIZE[iso])
    return workbook(iso, old=old, new=new) if iso in BOOKS else LISTS[iso][1].replace(old.encode(), new.encode())


@pytest.mark.parametrize("iso", LISTS)
@pytest.mark.parametrize("trouble", ["down", "a web page", "nothing", "a renamed column"])
def test_a_list_that_fails_is_named_and_the_others_stay(client, web, iso, trouble):
    answers = {"down": 503, "a web page": PAGE, "nothing": b"", "a renamed column": with_a_renamed_column(iso)}
    web.on(LISTS[iso][0], answers[trouble])
    with pytest.raises(SourceError, match="queue (answered with error 503|has a new layout that can't be read)"):
        client.summary(iso)
    assert set(client.summary()["iso"]) == set(LISTS) - {iso}
    row = next(row for row in client.coverage() if row["iso"] == iso)
    assert row["projects"] == 0 and row["as_of"] is None and "queue" in row["problem"]


def test_when_no_list_can_be_read_that_is_a_failure_and_not_an_empty_queue(client, web):
    web.on("http", 503)
    with pytest.raises(SourceError, match="could not be read"):
        client.summary()


def test_a_list_that_was_read_before_stays_for_three_days(client, web, monkeypatch):
    first, start = client.summary("spp"), module._lists_cache._now()
    web.on(LISTS["spp"][0], 503)
    for days, here in ((1, True), (2.9, True), (3.1, False)):
        monkeypatch.setattr(module._lists_cache, "_now", lambda days=days: start + days * 86400)
        if here:
            pd.testing.assert_frame_equal(client.summary("spp"), first)
        else:
            with pytest.raises(SourceError):
                client.summary("spp")


def test_pjm_needs_both_of_its_lists(client, web):
    """With one of them, hundreds of projects would be missing without a word."""
    for answer in (503, PJM_CYCLES[1].replace(b"Stage", b"Phase")):
        web.on(PJM_CYCLES[0], answer)
        with pytest.raises(SourceError, match="PJM's queue"):
            client.summary("pjm")
    asked = web.asked(PJM_CYCLES[0])[0]
    assert asked.method == "POST" and web.asked("PlanningQueues")[0].headers["accept-encoding"] == "identity"


def test_two_visitors_at_once_read_each_list_once(client, web):
    seen = []
    visitors = [
        threading.Thread(target=lambda ask=ask: seen.append(ask())) for ask in (client.summary, client.coverage)
    ]
    [visitor.start() for visitor in visitors]
    [visitor.join() for visitor in visitors]
    assert len(seen) == 2 and [len(web.asked(part)) for part, _ in LISTS.values()] == [1] * 7


# ── EIA's planned power plants ───────────────────────────────────────────────

# project | technology | MW | state | region | year
PLANNED = """
    Coastal Virginia Offshore Wind (CVOW) Commercial Project | Offshore Wind | 2640 | VA | pjm | 2027
    Intermountain Pumped Storage Project | Hydro | 250 | UT | other | 2028
    La Paz Solar Tower | Solar | 200 | AZ | other | 2030
    Sunnyside Solar Energy Center | Battery | 40 | WI | miso | 2026
    Sunnyside Solar Energy Center | Solar | 20 | WI | miso | 2026
    Riverton | Gas | 13.5 | KS | spp | 2026
    AES Mountain View Solar | Battery | 7 | HI | other | 2026
    Scholl Canyon | Biomass | 3 | CA | other | 2027"""


@pytest.fixture
def eia(client, web):
    # The page names December before EIA has published it, and that address leads to an ordinary web page
    links = [f'<a href="/electricity/data/eia860m/xls/{m}_generator2026.xlsx">' for m in ("december", "november")]
    links.append('<a href="/electricity/data/eia860m/archive/xls/october_generator2026.xlsx">')
    web.on("eia.gov/electricity/data/eia860m/", "\n".join(links))
    web.on("december_generator2026", PAGE)
    web.on("november_generator2026", workbook("planned"))
    return client


def test_planned_plants_say_the_same_as_the_original(eia):
    df = eia.planned()
    lines = [
        f"{r.project} | {r.technology} | {r.capacity_mw:g} | {r.state} | {r.iso} | {r.planned_year:g}"
        for r in df.itertuples()
    ]
    assert [line for line in (row.strip() for row in PLANNED.strip().splitlines()) if line not in lines] == []
    assert not df["project"].str.contains("NOTES").any() and df["capacity_mw"].is_monotonic_decreasing
    assert set(df["source"]) == {"EIA Form 860M, November 2026"}
    df = df.drop_duplicates("project").set_index("project")
    assert df.loc["La Paz Solar Tower", ["lat", "lon"]].tolist() == [33.917222, -114.2675]
    assert df.loc["Riverton", ["company", "county"]].tolist() == ["Empire District Electric Co", "Cherokee"]
    assert df["status"][["Riverton", "Scholl Canyon", "La Paz Solar Tower"]].tolist() == [
        "Built, not running yet",  # (TS) Construction complete, but not yet in commercial operation
        "Under construction, more than half done",  # (V)
        "Planned, approvals not started",  # (P) Planned for installation, but regulatory approvals not initiated
    ]


def test_planned_plants_of_one_place_and_kind_with_their_month(eia):
    df = eia.planned(state="Wisconsin", tech="battery")
    assert df[["project", "capacity_mw"]].to_numpy().tolist() == [["Sunnyside Solar Energy Center", 40]]
    assert f"{df['online_date'][0]:%Y-%m-%d}" == "2026-11-01"
    assert set(eia.planned("spp")["project"]) >= {"Riverton"} and "Riverton" not in set(eia.planned("pjm")["project"])
    assert eia.planned(min_mw=1000)["project"].str.contains("Coastal Virginia").all()
    assert eia.planned(state="KS", county="Cherokee County")["project"].tolist() == ["Riverton"]


def test_a_plant_has_a_row_for_each_step_and_counts_once(eia):
    df = eia.planned()
    size = df.set_index("project")["capacity_mw"]
    assert size.loc[["Horizon"]].tolist() == [2 * 48]  # two units, and so it belongs on a map of 50 MW and more
    # All of Matador was in the year and at the stage of its largest unit, and 8.8 GW were two years too early
    steps = df[df["project"].str.contains("Matador")]
    assert steps[["capacity_mw", "planned_year"]].to_numpy().tolist() == [[3 * 57, 2030], [50, 2027]]
    assert steps["status"].tolist() == ["Planned, approvals not started", "Under construction, up to half done"]
    assert set(steps["plant_mw"]) == {221} and len(eia.planned(min_mw=200, state="TX")) == 2
    totals = eia.stats(df)  # Matador has two steps, and Sunnyside has panels and a battery
    assert totals["total_projects"] == df["plant"].nunique() == len(df) - 2
    assert sum(row["projects"] for row in totals["by_technology"]) == len(df) - 1
    assert sum(row["total_mw"] for row in totals["by_year"]) == totals["total_mw"]


def test_a_hybrid_is_a_plant_with_two_technologies(eia):
    """EIA has a line for the panels and one for the battery, so nothing was found."""
    df = eia.planned(tech="hybrid")
    assert set(df["project"]) == {"Sunnyside Solar Energy Center"} and sorted(df["capacity_mw"]) == [20, 40]


def test_a_new_layout_of_eias_workbook_is_a_failure_of_the_source(eia, web):
    web.on("november_generator2026", workbook("planned", old="Plant State", new="State of the plant"))
    with pytest.raises(SourceError, match="can't be read"):
        eia.planned()


def test_without_a_workbook_the_planned_plants_are_a_failure(eia, web):
    web.on("generator2026", PAGE)
    with pytest.raises(SourceError, match="EIA has no Form 860M file to read"):
        eia.planned()


def test_when_the_newest_workbook_is_missing_the_one_before_is_used(eia, web):
    web.on("december_generator2026", 404)
    assert set(eia.planned()["source"]) == {"EIA Form 860M, November 2026"}
