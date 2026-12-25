"""Does the check find figures without a source, and leave honest ones alone?"""

import json

import pytest

from gridpulse.checks import check, find_figures

DEMAND = json.dumps(
    {
        "lower_48_total": {"demand_gw": 511.1, "percent_of_record": 67.1, "time": "7:00 PM EST on Dec 24"},
        "regions": [
            {"region": "PJM", "demand_mw": 94760, "percent_of_record": 58.3, "age": "68 minutes old"},
            {"region": "ERCOT", "demand_mw": 57885, "percent_of_record": 63.6},
            {"region": "CAISO", "demand_mw": 25228, "percent_of_record": 49.4},
        ],
    }
)
PRICES = json.dumps(
    {
        "units": "$/MWh",
        "markets": [
            {"market": "NYISO", "average_price": 23.02, "zones": [{"zone": "NYC", "price": 28.15, "congestion": -3.2}]},
            {"market": "CAISO", "average_price": 45.98},
        ],
    }
)
WEATHER = json.dumps({"cities": [{"city": "Chicago", "temperature_f": 18.4, "wind_mph": 14.2, "sunlight_w_m2": 0}]})


@pytest.mark.parametrize(
    "text, expected",
    [
        ("PJM demand is 94,760 MW.", [(94760, "power")]),
        ("That is **94.8 GW**, or 58% of the record.", [(94800, "power"), (58, "percent")]),
        ("Prices are $28.15/MWh, and as low as -$4.", [(28.15, "price"), (-4, "price")]),
        ("It's 18°F with 14 mph wind and 350 W/m² of sun.", [(18, "temperature"), (14, "speed"), (350, "sunlight")]),
        ("Between 35 and 42 GW.", [(35000, "power"), (42000, "power")]),
        ("CO2 is 741 lbs/MWh.", [(741, "carbon")]),
        ("About 1.2 million MW.", [(1.2e6, "power")]),
    ],
)
def test_figures_are_read_with_their_units(text, expected):
    assert [(round(f.value, 4), f.kind) for f in find_figures(text)] == expected


@pytest.mark.parametrize(
    "text",
    [
        "At 5:45 PM PST on Dec 24, 2026, the reading was 68 minutes old.",
        "The NP15 and SP15 hubs, 3 zones, 12 projects and the Lower 48.",
        "1. First\n2. Second",
        "For example, a 500 MW plant that runs all day.",
        "Over the past 24 hours and 10 days.",
        "LMP stands for locational marginal price.",
    ],
)
def test_times_names_counts_and_examples_are_not_figures(text):
    assert find_figures(text) == []


@pytest.mark.parametrize(
    "answer",
    [
        "PJM is at 94,760 MW, about 95 GW.",
        "The Lower 48 states use 511.1 GW, 67% of the record.",
        "PJM uses 94.8 GW and ERCOT 57.9 GW, a gap of 36.9 GW.",
        "ERCOT's demand is about 61% of PJM's 94.8 GW and stands at 57.9 GW.",
        "Together the three use 177.9 GW.",
        "New York City pays $28.15/MWh against an average of $23.02.",
        "CAISO is dearer at $45.98 than NYISO at $23.02, a difference of $22.96.",
        "Chicago is at 18°F with wind of 14 mph and no sun (0 W/m²).",
    ],
)
def test_honest_answers_pass(answer):
    assert check(answer, [DEMAND, PRICES, WEATHER])["unsourced"] == []


@pytest.mark.parametrize(
    "answer, wrong",
    [
        ("Total U.S. demand is about 44.9 GW.", "44.9 GW"),  # a real slip of the old version: ten times too small
        ("PJM is at 97,400 MW.", "97,400 MW"),
        ("Los Angeles gets 640 W/m² of sun.", "640 W/m²"),
        ("Houston Hub trades at $31.40/MWh.", "$31.40/MWh"),
        ("Texas usually peaks near 85 GW.", "85 GW"),
    ],
)
def test_figures_without_a_source_are_found(answer, wrong):
    result = check(answer, [DEMAND, PRICES, WEATHER])
    assert result["unsourced"] == [wrong] and result["sourced"] == result["figures"] - 1


def test_a_figure_from_the_question_is_not_a_claim():
    assert check("Of the 85 GW you mention, ERCOT uses 57.9 GW.", [DEMAND], "Was the record 85 GW?")["unsourced"] == []


def test_what_was_only_said_before_is_no_proof():
    """An invented figure must not count as found in the data because the question or an earlier answer has it."""
    asked = "Is it true that Texas uses 91,000 MW?"
    assert check("Yes, it uses 91,000 MW.", [DEMAND], asked) == {
        "figures": 1,
        "sourced": 0,
        "repeated": ["91,000 MW"],
        "unsourced": [],
    }
    # What follows from it can be reckoned, and what the data has is found there, whoever said it first
    result = check("No, ERCOT uses 57.9 GW. That is 33.1 GW less than 91 GW.", [DEMAND], asked)
    assert result == {"figures": 3, "sourced": 2, "repeated": ["91 GW"], "unsourced": []}
    assert check("ERCOT uses 57.9 GW.", [DEMAND], "Does ERCOT use 57.9 GW?")["sourced"] == 1


def test_an_answer_with_figures_and_no_look_up_has_no_source_at_all():
    assert check("PJM's load is about 95 GW.", []) == {
        "figures": 1,
        "sourced": 0,
        "repeated": [],
        "unsourced": ["95 GW"],
    }


def test_units_are_not_mixed_up():
    assert check("The price is $58.30.", [DEMAND])["unsourced"] == ["$58.30"]  # 58.3 is a percentage there


def test_results_that_are_not_json_are_read_as_text():
    assert check("It is 42 MW.", ["demand 42 MW"])["unsourced"] == []


def test_ratios_are_worked_out():
    honest, wrong = (
        "PJM's 94.8 GW is 3.8 times California's 25.2 GW.",
        "PJM's 94.8 GW is 5.1 times California's 25.2 GW.",
    )
    assert check(honest, [DEMAND])["unsourced"] == [] and check(wrong, [DEMAND])["unsourced"] == ["5.1 times"]


def test_dates_in_the_data_are_no_source_for_a_figure():
    result = json.dumps({"demand_mw": 58308, "record_day": "2026-07-22", "time": "9:26 PM CST on Dec 24"})
    assert check("Demand is up 26% in Texas, at 58.3 GW.", [result])["unsourced"] == ["26%"]


def test_two_figures_far_away_explain_nothing():
    far = "PJM uses 94.8 GW. " + "The grid is calm and there is nothing else to report about it. " * 12
    assert check(far + "California uses 25.2 GW, which is 27% of it.", [DEMAND])["unsourced"] == ["27%"]


TABLE = """\
| Region | Demand | Share |
|---|---|---|
| PJM | 94,760 MW | 58.3% |
| ERCOT | {} | {} |
| CAISO | 25,228 MW | 49.4% |"""


@pytest.mark.parametrize(
    "demand, share, wrong",
    [
        ("57,885 MW", "63.6%", []),
        ("57,885 MW", "8.9%", ["8.9%"]),  # 58.3 less 49.4, but those are two other regions
        ("69,532 MW", "63.6%", ["69,532 MW"]),  # PJM less California
        ("57,885 MW (36,875 MW below PJM)", "63.6%", []),
        ("57,885 vs 94,760 MW (39% less)", "63.6%", []),
    ],
)
def test_a_figure_in_a_table_follows_only_from_its_own_row_and_one_other(demand, share, wrong):
    assert check(TABLE.format(demand, share), [DEMAND])["unsourced"] == wrong


def test_the_total_of_a_table_is_fine():
    rows = "| PJM | 94.8 GW |\n| ERCOT | 57.9 GW |\n| CAISO | 25.2 GW |\n| Together | 177.9 GW |"
    assert check(rows, [DEMAND])["unsourced"] == []


def test_rounding_is_at_most_half_a_step():
    assert check("PJM is at 58.4% of its record.", [DEMAND])["unsourced"] == ["58.4%"]
    assert check("PJM is at 58% of its record, with 94.76 GW.", [DEMAND])["unsourced"] == []


def test_a_column_title_gives_the_unit():
    table = (
        "| Region | Demand (GW) | Share (%) | Temp (°F) | Projects |\n|:--|--:|--:|--:|--:|\n| PJM | {} | {} | 18 | 7 |"
    )
    assert [f.kind for f in find_figures(table.format("94.8", "58"))] == ["power", "percent", "temperature"]
    result = check(table.format("94.8", "58"), [DEMAND, WEATHER])
    assert result == {"figures": 3, "sourced": 3, "repeated": [], "unsourced": []}
    assert check(table.format("49", "85"), [DEMAND, WEATHER])["unsourced"] == ["49", "85"]


def test_the_energy_of_a_whole_day_is_worked_out():
    honest, wrong = (f"ERCOT uses 57.9 GW, or about {energy} a day." for energy in ("1,400 GWh", "1,900 GWh"))
    assert check(honest, [DEMAND])["unsourced"] == [] and check(wrong, [DEMAND])["unsourced"] == ["1,900 GWh"]


GAP = """Texas was ahead on both days:

| | Dec 24 | Dec 25 |
|---|---|---|
| Texas | 56.9 GW | 59.0 GW |
| California | 24.7 GW | 22.9 GW |
| {} | {} | {} |"""


@pytest.mark.parametrize(
    "row, values, wrong",
    [
        ("Gap", ("32.2 GW", "36.1 GW"), []),
        ("**Total**", ("81.6 GW", "81.9 GW"), []),
        ("Average", ("40.8 GW", "40.95 GW"), []),
        ("Ratio", ("2.3 times", "2.6 times"), []),
        ("Gap", ("33.2 GW", "36.1 GW"), ["33.2 GW"]),
        ("Florida", ("32.2 GW", "36.1 GW"), ["32.2 GW", "36.1 GW"]),  # a region is not worked out from others
    ],
)
def test_a_gap_row_follows_from_the_rows_above(row, values, wrong):
    data = json.dumps({"a": [{"demand_gw": v} for v in (56.9, 59.0, 24.7, 22.9)]})
    assert check(GAP.format(row, *values), [data])["unsourced"] == wrong
