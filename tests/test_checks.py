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


def test_a_total_counts_the_whole_table_however_long():
    demand = {f"Region number {n}, with a long name to fill the line": 10.0 + n for n in range(12)}
    rows = "\n".join(f"| {name} | {gw:.1f} |" for name, gw in demand.items())
    answer = "| Region | Demand (GW) |\n|---|---|\n" + rows + "\n| **Total** | {} |"
    data = json.dumps({"regions": [{"region": n, "demand_mw": gw * 1000} for n, gw in demand.items()][:11]})
    more = json.dumps({"demand_mw": 21000})  # the last region came from another call, so no list adds up to the total
    assert not check(answer.format("186.0"), [data, more])["unsourced"]
    assert check(answer.format("187.5"), [data, more])["unsourced"] == ["187.5"]


GRID = json.dumps(
    {
        "demand_mw": 22188,
        "total_generation_mw": 17311,
        "batteries_mw": 1383,
        "price": 39.46,
        "gas_price": 2.7,
        "markets": [{"price": 17.7, "congestion": 11.28}, {"price": 7.2, "congestion": 1.82}],
        "regions": [
            {"coal_mw": 10859, "total_mw": 93398, "co2_lbs_per_mwh": 905},
            {"coal_mw": 17469, "total_mw": 72827, "co2_lbs_per_mwh": 655},
            {"coal_mw": 7506, "total_mw": 36222, "co2_lbs_per_mwh": 669},
        ],
        "by_fuel": [{"percent": 37.7}, {"percent": 33.9}, {"percent": 12.0}, {"percent": 11.6}],
        "state": {"state": "Oregon", "cents_per_kwh": 16.37},
        "most_expensive_cents_per_kwh": {"Hawaii": 49.68},
        "last_hours": [{"demand_mw": 92539}, {"demand_mw": 90893}, {"demand_mw": 89910}, {"demand_mw": 93435}],
    }
)
HEATER = "What does a 1,500-watt heater cost me in 8 hours?"
COAL = """Coal makes {} of the three regions' power, {}.

| Region | Coal (MW) | Total generation (MW) |
|---|---|---|
| PJM | 10,859 | 93,398 |
| MISO | 17,469 | 72,827 |
| SPP | 7,506 | 36,222 |"""


@pytest.mark.parametrize(
    "answer, wrong",
    [
        # a calculation that is written out, in any units, and what is said about its result elsewhere
        ("Imports are about 3.5 GW, by this sum: 22,188 − 17,311 − 1,383 = 3,494 MW.", []),
        ("Imports are about 3.9 GW, by this sum: 22,188 − 17,311 − 1,383 = 3,949 MW.", ["3.9 GW", "3,949 MW"]),
        ("The heat rate is 14.6 MMBtu/MWh ($39.46/MWh ÷ $2.70/MMBtu).", []),
        ("The heat rate is 16.4 MMBtu/MWh ($39.46/MWh ÷ $2.70/MMBtu).", ["16.4"]),
        ("That is 1,500 W × 8 hours = 12 kWh, and 0.012 MWh × $39.46/MWh = $0.47.", []),
        ("That is 1,500 W × 8 hours = 12 kWh, so at $39.46/MWh it costs about 47 cents.", []),
        ("That is 1,500 W × 8 hours = 12 kWh, so at $39.46/MWh it costs about 74 cents.", ["74 cents"]),
        # other units, and what only looks like a figure
        ("CO2 is 411 kg/MWh, at 1 lb = 0.4536 kg.", []),
        ("CO2 is 441 kg/MWh, at 1 lb = 0.4536 kg.", ["441 kg/MWh"]),
        ("A gigawatt is 1,000 MW. This is version 0.2, I run on Claude Sonnet 5.6, and the data is 1.8 h old.", []),
        ("Homes in Oregon pay 16.37 cents per kWh, and in Hawaii 49.68 cents.", []),
        ("Homes in Oregon pay 17.63 cents per kWh.", ["17.63 cents per kWh"]),
        # two numbers of one list that the answer doesn't name
        ("The steepest drop was 1,646 MW.", []),
        ("The steepest drop was 1,746 MW.", ["1,746 MW"]),
        # the totals of a table, and a share of them
        (COAL.format("17.7%", "35,834 of 202,447 MW"), []),
        (COAL.format("19.7%", "35,834 of 202,447 MW"), ["19.7%"]),
        (COAL.format("17.7%", "38,534 of 202,447 MW"), ["17.7%", "38,534"]),
    ],
)
def test_calculations_are_followed(answer, wrong):
    assert check(answer, [GRID], HEATER)["unsourced"] == wrong


@pytest.mark.parametrize(
    "rows, right, off",
    [
        (
            ["$/MWh | Price | Congestion", "J | 17.70 | 11.28", "A | 7.20 | 1.82", "J minus A | 10.50 | {}"],
            "9.46",
            "9.64",
        ),
        (["Fuel | %", "Gas | 37.7", "Nuclear | 33.9", "Wind | 12.0", "Coal | 11.6", "Other | {}"], "4.8", "8.4"),
        (["Demand | Made here | Batteries | Net imports", "22,188 | 17,311 | 1,383 | {}"], "3,494", "3,949"),
        (["What | MW", "Demand (hourly average) | 22,188", "Made here | 17,311", "Gap | {}"], "4,877", "4,787"),
    ],
)
def test_the_last_row_or_column_of_a_table_follows_from_the_others(rows, right, off):
    titles, *others = (f"| {row} |" for row in rows)
    table = "\n".join([titles, "|---" * titles.count(" | ") + "|---|", *others])
    assert check(table.format(right), [GRID])["unsourced"] == []
    assert check(table.format(off), [GRID])["unsourced"] == [off]


def test_an_easier_version_of_an_answer_may_round():
    before = "ERCOT is at 59,043 MW, 64.8% of its record, and the average price is $22.23/MWh."
    easier = check("Texas uses about 59 gigawatts, and a megawatt-hour costs about $22.", [], before)
    assert easier["unsourced"] == [] and easier["repeated"] == ["59 gigawatts", "$22"]
    assert check("Texas uses 59.4 gigawatts.", [], before)["unsourced"] == ["59.4 gigawatts"]


def test_a_temperature_has_to_be_the_one_of_the_city_it_stands_next_to():
    cities = [
        {"city": "Houston, TX", "temperature_f": 33.9, "tonight": "29 to 36°F, gusts to 17 mph"},
        {"city": "Miami, FL", "temperature_f": 57.7},
    ]
    data = [json.dumps({"cities": cities})]
    right = "Houston has 33.9°F, and 29 to 36°F tonight. Miami is at 57.7°F, 23.8 degrees warmer than Houston."
    assert check(right, data)["unsourced"] == []
    assert check("In Houston it's 57.7°F.", data)["unsourced"] == ["57.7°F"]
    assert check("The warmest of the cities has 57.7°F.", data)["unsourced"] == []


PRICED = "| Market | {} |\n|---|---|\n| New York | {} |"


@pytest.mark.parametrize(
    "right, wrong",
    [
        ("2.31 cents per kWh", "23.1 cents per kWh"),  # a small model was off by a factor of ten
        ("2.3¢/kWh", "0.23¢/kWh"),
        ("$0.0231 per kWh", "$0.231 per kWh"),
        ("0.0231 dollars a kilowatt-hour", "0.231 dollars a kilowatt-hour"),
        ("$23,100 per GWh", "$2,310 per GWh"),
        (PRICED.format("cents/kWh", "2.31"), PRICED.format("cents/kWh", "23.1")),
        (PRICED.format("$/kWh", "0.0231"), PRICED.format("$/kWh", "0.231")),
    ],
)
def test_a_price_in_another_unit_has_to_be_converted(right, wrong):
    data = [json.dumps({"average_price": 23.1})]
    assert check(right, data)["unsourced"] == [] and len(check(wrong, data)["unsourced"]) == 1


def test_an_age_keeps_its_unit():
    data = [json.dumps({"regions": [{"age": "68 minutes old"}, {"age": "30.7 hours old"}]})]
    assert check("PJM's reading is 68 hours old.", data)["unsourced"] == ["68 hours old"]
    assert check("One is 68 minutes old, the other about 31 hours old, and gas 3 days old.", data)["unsourced"] == []


def test_a_long_table_with_one_line_of_titles_is_understood():
    rows = [["4:00 PM", 3100, 40.1], ["5:00 PM", 1087, 38.0], ["6:00 PM", 0, 35.5]]
    data = [json.dumps({"hourly_history_mw": {"columns": ["hour", "Solar", "renewable_percent"], "rows": rows}})]
    assert check("Solar made 3,100 MW, then 1.1 GW, 4,187 MWh in all, and 38% was renewable.", data)["unsourced"] == []
    assert check("Solar made 38 MW, and 3,100% was renewable.", data)["unsourced"] == ["38 MW", "3,100%"]


SUMS = """MISO puts out 899 vs. 127 lbs per MWh, about {} as much, and in ten hours 25,917 × 10 = 259,170 MWh.

| Region | Coal (MW) |
|---|---|
| MISO | 17,963 |
| SPP | 7,954 |
| MISO + SPP | {} |
| PJM | 10,859 |
| Other | 100 |
| All of them | {} |"""


def test_sums_of_sums_and_figures_without_a_unit():
    coal = [{"region": r, "coal_mw": mw} for r, mw in (("MISO", 17963), ("SPP", 7954), ("PJM", 10859), ("Other", 100))]
    data = [json.dumps({"co2_lbs_per_mwh": {"MISO": 899, "BPA": 127}}), *(json.dumps(row) for row in coal)]
    assert check(SUMS.format("7 times", "25,917", "36,876"), data)["unsourced"] == []
    wrong = check(SUMS.format("9 times", "25,971", "38,676"), data)["unsourced"]
    assert wrong == ["9 times", "25,971", "38,676"]


def test_a_number_can_come_back_without_its_unit():
    data = [json.dumps({"cents_per_kwh": 16.17})]
    assert check("At 16.17 ¢/kWh, 12 kWh cost 12 × 16.17 = 194 cents.", data, "What do 12 kWh cost?")["unsourced"] == []


def test_a_count_is_no_source_for_a_figure_with_a_unit():
    data = [json.dumps({"projects_found": 22, "why": "right for 99 of 100 projects", "gusts": "gusts to 41 mph"})]
    wrong = "The price is $22, the share 99%, and it has 41°F."
    assert check(wrong, data)["unsourced"] == ["$22", "99%", "41°F"]


def test_the_unit_can_stand_over_the_names_of_the_rows():
    data = [
        json.dumps(
            {"zones": [{"zone": "New York City", "price": 8.47, "energy": 7.76, "loss": 0.71}, {"projects": 5.5}]}
        )
    ]
    table = "| $/MWh | Price | Energy | Losses |\n|---|---|---|---|\n| New York City | 8.47 | 7.76 | {} |"
    assert check(table.format("0.71"), data)["unsourced"] == []
    assert check(table.format("5.50"), data)["unsourced"] == ["5.50"]


def test_a_rounded_sum_has_to_be_called_one():
    """Among a dozen figures, some two add up to almost any rounded number."""
    data = [json.dumps({"by_fuel": [{"mw": 8400}, {"mw": 4113}, {"mw": 1019}]})]
    parts = "Gas makes 8,400 MW and wind 4,113 MW."
    assert check(f"{parts} Together that is 12.5 GW.", data)["unsourced"] == []
    assert check(f"{parts} Together that is 12,513 MW.", data)["unsourced"] == []
    assert check(f"{parts} Solar makes 12.5 GW.", data)["unsourced"] == ["12.5 GW"]


def test_names_with_numbers_are_not_figures():
    assert [f.text for f in find_figures("The largest is GEN-2021-070, 504 MW, at the 345 kV line.")] == ["504 MW"]
    data = [
        json.dumps(
            {
                "cities": [
                    {"city": "New York City, NY", "temperature_f": 59.7},
                    {"city": "Boston, MA", "temperature_f": 61.6},
                ]
            }
        )
    ]
    assert check("It was 61.6°F in Boston and 59.7°F in New York.", data)["unsourced"] == []


LAST_YEAR = """| Region | 2026 GWh | 2025 GWh | Change |
|---|---|---|---|
| Texas | 1,399.7 | 1,176.6 | {} (+19.0%) |"""


def test_a_year_in_a_title_is_no_figure_and_a_change_has_the_unit_of_its_columns():
    data = [json.dumps({"gwh": 1399.7}), json.dumps({"gwh": 1176.6})]
    assert check(LAST_YEAR.format("+223.1"), data)["unsourced"] == []
    assert check(LAST_YEAR.format("+232.1"), data)["unsourced"] == ["232.1"]


IOWA = """Coal's share fell in 2025 to 25.6%, or from 44.2 TWh × 77.6% = {} in 2005 to 75.2 TWh × 27.9% = 21 TWh now.

| Share of generation | 2005 | 2025 |
|---|---|---|
| Coal | 77.6% | 25.6 |
| **Total generation (TWh)** | **44.2** | **{}** |"""


def test_a_row_can_have_a_unit_of_its_own_and_a_share_can_be_taken_of_a_total():
    rows = [[2005, 44.2, 77.6], [2025, 74.5, 25.6]]
    years = {"columns": ["year", "twh", "coal_percent"], "rows": rows}
    data = [json.dumps({"by_year": years, "twh": 75.2, "coal_percent": 27.9})]
    assert check(IOWA.format("34 TWh", "74.5"), data)["unsourced"] == []
    assert check(IOWA.format("43 TWh", "75.4"), data)["unsourced"] == ["43 TWh", "75.4"]


def test_brackets_in_a_calculation_are_understood():
    data = [json.dumps({"zones": [{"price": 40.27, "energy": 28.15, "congestion": 0.35, "loss": -0.41}]})]
    text = "Carbon is ${}/MWh, because $40.27 − ($28.15 + $0.35 − $0.41) = ${}."
    assert check(text.format("12.18", "12.18"), data)["unsourced"] == []
    assert check(text.format("11.28", "11.28"), data)["unsourced"] == ["$11.28/MWh", "$11.28"]


def test_a_price_in_cents_keeps_its_meaning_in_the_same_sentence():
    data = [json.dumps({"cents_per_kwh": 19.77, "a_year_before_cents_per_kwh": 17.77})]
    assert check("Power costs 19.77 cents per kWh, up from 17.77 a year earlier.", data)["unsourced"] == []
    assert check("Power costs 19.77 cents per kWh, up from 16.77 a year earlier.", data)["unsourced"] == ["16.77"]


def test_the_others_are_the_rest_of_a_total_in_the_text():
    data = [json.dumps({"by_stage": [{"stage": "Under construction", "gw": 4.2}], "plant_mw": 2640})]
    text = "Of 4.2 GW, one is most.\n\n| Plant | GW |\n|---|---|\n| Offshore | 2.6 |\n| All others | {} |"
    assert check(text.format("1.6"), data)["unsourced"] == []
    assert check(text.format("1.9"), data)["unsourced"] == ["1.9"]


THURSDAY = json.dumps(
    {
        "gwh": 2180.3,
        "demand_mw": 94760,
        "a_day_before_mw": 94720,
        "price": 38.91,
        "california_mw": 25200,
        "due_in_2027_gw": 21.8,
        "demand_was_above_it_by_mw_on_average": 868,
        "cities": [{"city": "Albany, NY", "temperature_f": 18.8}],
        "price_cents_per_kwh": 32.78,
    }
)


@pytest.mark.parametrize(
    "right, wrong, found",
    [
        # what stands after a "=" is the result of all that stands before it
        ("94,760 − 25,200 = 69,560 MW", "94,760 − 25,200 − 868 = 69,560 MW", ["69,560 MW"]),
        # energy is no power
        ("PJM used 2,180 GWh on Thursday.", "PJM used 2,180 GW on Thursday.", ["2,180 GW"]),
        ("In that hour, 94,760 MW are 94,760 MWh.", "Demand was 868 MWh above the forecast.", ["868 MWh"]),
        # two rounded numbers can't explain a small one
        (
            "PJM uses 94,760 MW (94.8 GW), 40 MW more than the 94,720 MW before.",
            "PJM uses 94,760 MW (94.8 GW), 12 MW more than the 94,720 MW before.",
            ["12 MW"],
        ),
        # words that look like a month
        ("Demand declined.", "Demand declined 45%.", ["45%"]),
        ("$38.91 may look high.", "$39.81 may look high.", ["$39.81"]),
        # a share is no change
        (
            "California uses 25.2 GW, 27% of PJM's 94.8 GW and 73% less.",
            "California uses 25.2 GW, 27% less than PJM's 94.8 GW.",
            ["27%"],
        ),
        # a minus can be dropped, as in "it fell by 18.8", but not added
        ("Albany has 18.8°F.", "Albany has −18.8°F.", ["−18.8°F"]),
        # names of fields, years, and units that are rarely seen
        ("Demand was 868 MW above the forecast.", "Demand was 886 MW above the forecast.", ["886 MW"]),
        ("In 2027, 21.8 GW is due.", "In 2027, 28.1 GW is due.", ["28.1 GW"]),
        ("That is 3,891 cents per MWh.", "That is 3.9 cents per MWh.", ["3.9 cents per MWh"]),
        (
            "| City | Temp (°C) |\n|---|---|\n| Albany | -7.3 |",
            "| City | Temp (°C) |\n|---|---|\n| Albany | 18.8 |",
            ["18.8"],
        ),
        (
            "Cincuenta kWh cuestan 50 × $0.3278 = $16.39, hace 1.5 horas.",
            "50 × $0.3728 = $18.64",
            ["$0.3728"],
        ),
    ],
)
def test_what_a_second_reader_found(right, wrong, found):
    question = "What do 50 kWh cost?"
    assert check(right, [THURSDAY], question)["unsourced"] == []
    assert check(wrong, [THURSDAY], question)["unsourced"] == found


BILL = """The gap between the two states is {}¢/kWh, and power for a month of 30 days is 12 MW × 720 hours = {} MWh.

| Ohio price | California | Ohio |
|---|---|---|
| October 2026 (newest) | 32.78¢ | 10.41¢ |
| October 2025 | 31.77¢ | 9.02¢ |"""


def test_a_gap_can_be_between_any_two_rows_above_it():
    data = [json.dumps({"price": 38.77, "energy": 27.97, "greenhouse_gas": 11.32}), json.dumps({"price": 41.79})]
    rows = ("| $/MWh | SP15 |", "|---|---|", "| Real time | 38.77 |", "| Energy | 27.97 |", "| Carbon | 11.32 |")
    table = "\n".join([*rows, "| Day-ahead | 41.79 |"])
    assert check(f"{table}\n| Real time minus day-ahead | -3.02 |", data)["unsourced"] == []
    assert check(f"{table}\n| Real time minus day-ahead | -3.20 |", data)["unsourced"] == ["-3.20"]


def test_two_columns_have_a_gap_and_a_year_in_a_name_is_no_figure():
    data = [json.dumps({"cents_per_kwh": [32.78, 10.41, 31.77, 9.02]})]
    assert check(BILL.format("22.37", "8,640"), data, "We use 12 MW.")["unsourced"] == []
    wrong = check(BILL.format("23.27", "8,460"), data, "We use 12 MW.")["unsourced"]
    assert wrong == ["23.27¢/kWh", "8,460 MWh"]
