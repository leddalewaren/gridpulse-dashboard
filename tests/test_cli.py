"""The command line, with made-up data. Each command has to work as a table and as CSV."""

import io

import pandas as pd
import pytest
from click.testing import CliRunner

import gridpulse.client
from gridpulse import cli
from gridpulse._http import SourceError
from tests.grid import NOW, Grid


class Client(Grid):
    def __enter__(self):
        return self

    def __exit__(self, *problem):
        self.closed = True


@pytest.fixture
def run(monkeypatch, clock_at):
    clock_at(NOW)
    monkeypatch.setattr(cli.console, "_width", 160)

    def go(*words, client=Client):
        monkeypatch.setattr(gridpulse.client, "GridPulse", client)
        return CliRunner().invoke(cli.main, words)

    return go


@pytest.mark.parametrize(
    "words, expected",
    [
        (["fuel-mix"], ["CAISO: 18 minutes old", "PJM: 22.1 hours old", "Battery"]),
        (["fuel-mix", "--iso", "caiso", "--hours", "24"], ["Natural Gas", "9,000"]),
        (["load"], ["PJM", "94,760", "93,600", "58%", "68 minutes old"]),
        (["renewable"], ["CAISO", "Carbon-free"]),
        (["prices", "--iso", "nyiso"], ["New York City", "28.15", "8 minutes old"]),
        (["queue", "--tech", "solar"], ["MISO", "Solar", "200", "2025-10-08"]),
        (["queue", "--stats"], ["projects", "By technology", "By region"]),
    ],
)
def test_tables(run, words, expected):
    result = run(*words)
    assert result.exit_code == 0, result.output
    shown = " ".join(result.output.split())  # long lines are wrapped to fit the table
    for text in expected:
        assert text in shown


@pytest.mark.parametrize("command", ["fuel-mix", "load", "renewable", "prices", "queue"])
def test_csv_is_nothing_but_csv(run, command):
    df = pd.read_csv(io.StringIO(run(command, "--csv").stdout))
    assert "iso" in df.columns and len(df)


def test_nothing_found_is_said_with_the_lists_that_were_searched(run):
    shown = " ".join(run("queue", "--tech", "nuclear").output.split())
    assert "Nothing found" in shown and "From the lists of MISO, CAISO, ERCOT" in shown and "PJM" in shown


def test_a_list_that_fails_is_named_and_does_not_get_into_the_csv(run):
    """Without the Texas list there were 101 projects in Texas instead of 1,768, and not a word about it."""

    class Silent(Client):
        def coverage(self):
            problem = {"projects": 0, "as_of": None, "problem": "ERCOT's queue did not answer in time"}
            return [{**row, **problem} if row["iso"] == "ercot" else row for row in Client.coverage(self)]

    for words in (["queue"], ["queue", "--stats"], ["queue", "--csv"]):
        result = run(*words, client=Silent)
        assert "ERCOT's queue did not answer in time, so its projects are missing here" in result.stderr
        assert "did not answer" not in result.stdout
    assert "From the lists of MISO, CAISO, SPP" in " ".join(run("queue", client=Silent).stdout.split())
    assert "did not answer" not in run("queue", "--iso", "miso", client=Silent).output


def test_long_tables_end_with_the_rest_in_one_line(run):
    """By state, 659 projects were missing below the twelfth line."""

    class Many(Client):
        def queue(self, unclear=False, **asked):
            df = Client.queue(self).head(1)
            states = pd.concat([df.assign(state=code, capacity_mw=100.0) for code in "ABCDEFGHIJKLMNO"])
            return states.iloc[:0] if unclear else states

    lines = [line.split() for line in run("queue", "--stats", client=Many).output.splitlines()]
    assert ["all", "others", "3", "0.3"] in lines and "may belong" not in run("queue", client=Many).output


def test_projects_that_may_belong_to_an_answer_are_mentioned(run):
    for words in (["queue", "--tech", "solar"], ["queue", "--tech", "solar", "--stats"]):
        assert "1 more (0 GW) may belong here too" in " ".join(run(*words).output.split())


@pytest.mark.parametrize("problem", [SourceError("EIA", "did not answer in time"), ValueError("Unknown region 'mars'")])
def test_trouble_is_one_clear_line(run, problem):
    class Broken(Client):
        def load(self, **question):
            raise problem

    result = run("load", client=Broken)
    assert result.exit_code == 1 and str(problem) in result.output and "Traceback" not in result.output


def test_a_missing_key_says_where_to_get_one(run, monkeypatch):
    def no_key():
        raise ValueError("GridPulse needs a free key")

    for command in ("load", "serve"):
        result = run(command, client=no_key)
        assert result.exit_code == 1 and "GridPulse needs a free key" in result.output
