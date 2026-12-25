"""Checks every figure in the agent's answer against what its tools returned.

Telling a model "never guess at a number" is a request. This is the check. It reads the finished answer,
picks out each figure, and looks for it in the tool results, allowing for rounding and changed units. A
figure can also follow from others: by a calculation that is written out, as the total of a table, or as the
difference or the share of two close by. What is left over has no source.

It leans toward missing a problem rather than raising a false alarm, and it can't tell whether the source
itself was right, or whether a true number was used to say something wrong.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from itertools import combinations, zip_longest

# ── Reading figures out of an answer ─────────────────────────────────────────
# Each kind of figure is compared in one unit: MW, $/MWh, percent, °F, mph, W/m², pounds per MWh.

_POWER = {"": 0.000001, "k": 0.001, "m": 1, "g": 1000, "t": 1_000_000}
_UNITS = [
    ("sunlight", 1, r"W\s?/\s?m(?:²|\^?2)|watts?\s+per\s+square\s+met(?:er|re)"),
    ("carbon", 1, r"(?:lbs?|pounds?)(?:\s+(?:of\s+)?CO(?:2|₂))?\s?(?:/|per\s+)\s?(?:MWh|megawatt[- ]?hour)"),
    ("carbon", 2.20462, r"kg(?:\s+(?:of\s+)?CO(?:2|₂))?\s?(?:/|per\s+)\s?(?:MWh|megawatt[- ]?hour)"),
    ("price", 1, r"(?:\$|USD|dollars?)?\s?(?:/|per\s+|an?\s+)\s?(?:MWh|megawatt[- ]?hour)"),
    ("price", 1000, r"(?:\$|USD|dollars?)?\s?(?:/|per\s+|an?\s+)\s?(?:kWh|kilowatt[- ]?hour)"),
    ("price", 0.001, r"(?:\$|USD|dollars?)?\s?(?:/|per\s+|an?\s+)\s?(?:GWh|gigawatt[- ]?hour)"),
    ("price", 10, r"(?:¢|cents?)(?:\s?(?:/|per\s+)\s?(?:kWh|kilowatt[- ]?hour))?"),
    ("price", 1, r"dollars?\b"),
    ("power", None, r"(?P<prefix>[kKMGT]?)Wh?\b|(?P<word>kilo|mega|giga|tera)?[- ]?watt(?:s|[- ]?hours?)?\b"),
    ("percent", 1, r"%|percent\b|percentage\s+points?\b"),
    ("temperature", 1, r"°\s?F\b|degrees?\s+F(?:ahrenheit)?\b|F\b"),
    ("celsius", 1, r"°\s?C\b|degrees?\s+C(?:elsius)?\b"),
    ("temperature", 1, r"°|degrees?\b"),
    ("speed", 1, r"mph\b|miles\s+per\s+hour\b"),
    ("ratio", 1, r"(?:times\b|x\b|×)(?!\s*[\d$(])"),
]
_UNITS = [(kind, factor, re.compile(rf"[\s-]?(?:{unit})", re.IGNORECASE)) for kind, factor, unit in _UNITS]

# In a table the unit is often only in the title of the column, such as "Demand (GW)"
_TITLES = [
    ("price", 10, r"¢|\bcents?\b"),
    ("price", 1000, r"(?:\$|\bdollars?\b).*\bkWh\b"),
    ("price", 1, r"\$|\bprices?\b"),
    ("percent", 1, r"%|\bpercent|\bshare\b"),
    ("carbon", 1, r"\blbs?\b"),
    ("carbon", 2.20462, r"\bkg\b"),
    ("sunlight", 1, r"\bW\s?/\s?m"),
    ("power", 1_000_000, r"\bTWh?\b"),
    ("power", 1000, r"\bGWh?\b"),
    ("power", 1, r"\bMWh?\b"),
    ("temperature", 1, r"°"),
    ("speed", 1, r"\bmph\b"),
]
_TITLES = [(kind, factor, re.compile(pattern, re.IGNORECASE)) for kind, factor, pattern in _TITLES]
_RULE = re.compile(r"^\s*\|?[\s:|-]*-[\s:|-]*$")  # the line of dashes under the titles
_YEAR_IN_A_TITLE = re.compile(r"\b20\d\d\b(?=[^\n]*\|[^\n]*\n\s*\|[\s:|-]*-[\s:|-]*(?:\n|$))")  # "2026 GWh"

_NUMBER = re.compile(
    r"(?<![\w.,/])(?<![A-Za-z]-)"  # not inside a name such as NP15 or GEN-2021, and not the tail of a longer number
    r"(?P<sign>[-−]|negative\s+|minus\s+)?"
    r"(?P<dollar>(?:US)?\$)?\s?(?P<sign2>[-−])?"
    r"(?P<digits>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?P<scale>thousand|million|billion)\b|(?P<letter>[kKMB])(?=[\s/.,;)]|$))?",
    re.IGNORECASE,
)
_SCALES = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "b": 1e9}

# Dates, clock times, ages and list markers are not figures about the grid.
_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"
_NOT_A_FIGURE = re.compile(
    r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?Z?)?"
    r"|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b"
    rf"|\b{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b"
    rf"|\b\d{{1,2}}\s+{_MONTH}(?:\s+\d{{4}})?\b"
    r"|\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[ap]\.?m\.?)?"
    r"|\b\d{1,2}\s?[ap]\.?m\b\.?"
    r"|\b\d+(?:\.\d+)?[\s-](?:seconds?|minutes?|mins?|hours?|hrs?|h|days?|weeks?|months?|years?)\b"
    r"|\b1\s[A-Za-z]+\s?(?:=|≈|is|equals)\s?[\d.,]*\d\s?[A-Za-z]+"  # 1 lb = 0.4536 kg
    r"|\b(?:Claude|Fable|Opus|Sonnet|Haiku|version)\s\d+(?:\.\d+)*"
    r"|^\s*\d{1,2}[.)]\s"
    r"|\bLower 48\b"
    r"|https?://\S+",
    re.IGNORECASE | re.MULTILINE,
)
_COUNTED = re.compile(
    r"\s(?:projects?|plants?|units?|generators?|zones?|hubs?|regions?|markets?|cities|states?|homes?|of\s)",
    re.IGNORECASE,
)
# The name of a row or a column of a table whose figures are worked out from the others
_WORKED_OUT = re.compile(
    r"\b(?:gap|change|difference|spread|ratio|total|sum|average|mean|net|minus|less|versus|vs|combined|both|others?"
    r"|rest|remainder|remaining|all|together)\b|Δ|×|÷|(?-i:[A-Z]{3} \+ [A-Z])",
    re.IGNORECASE,
)
CLOSE_BY = 500  # characters: about this paragraph and the one before
# How a sentence says that a figure is the sum or the difference of others
_RELATES = re.compile(
    r"\b(?:more|less|fewer|higher|lower|above|below|over|under|up|down|gap|differ\w*|spread|apart|than|together|total\w*"
    r"|combined|sum|both|rose|ris\w+|fell|fall\w*|increas\w+|decreas\w+|drop\w*|jump\w*|swing\w*|ramp\w*|climb\w*|net|plus"
    r"|minus|add\w*|leav\w+|left|remain\w*|rest|another|extra|clears?|beats?|chang\w+|grew|warmer|colder|cheaper|dearer"
    r"|wider?|largest|steepest|excluding|without|after|deduct\w*|subtract\w*|import\w*|export\w*|away|short|shy|room|margin|headroom)\b|[+−×÷=Δ]",
    re.IGNORECASE,
)
_JOINS = re.compile(r"^\s*(?:-|–|—|to|and|or|of|vs\.?|versus|against|,|, and|, or)\s*$", re.IGNORECASE)
_EXAMPLE = re.compile(
    r"for example|for instance|\be\.g\.|suppose|imagine|hypothetical|let's say|say a\b", re.IGNORECASE
)


@dataclass(frozen=True)
class Cell:
    """One cell of a table in the answer."""

    start: int
    end: int
    table: int  # the line the table begins on
    row: int  # the line of this cell
    column: int
    unit: tuple[str, float] | None  # the kind and factor that the title of the column names
    energy: bool  # the title says MWh, GWh or TWh
    sum_row: bool  # the row is called "Gap", "Total" or the like
    sum_column: bool  # or the column is


@dataclass(frozen=True)
class Figure:
    text: str  # as written in the answer
    value: float  # in the one unit of its kind
    kind: str  # "power", "price", "percent", "temperature", "speed", "sunlight", "carbon", "ratio" or "any"
    slack: float  # how far off the true value may be and still count as rounding
    place: int = 0  # where it stands in the answer
    cell: Cell | None = None  # its place in a table
    factor: float = 1  # what one of its own units is in the unit of its kind
    energy: bool = False  # MWh and not MW
    sentence: str = ""  # or the row of the table


def _sentence(text: str, start: int, end: int) -> str:
    before = max(text.rfind(mark, 0, start) for mark in (". ", "! ", "? ", "\n"))
    after = [spot for mark in (". ", "! ", "? ", "\n") if (spot := text.find(mark, end)) != -1]
    return text[before + 1 : min(after, default=len(text))]


def _slack(digits: str) -> float:
    """How far the true value can be from a rounded one: 42,000 may stand for 41,300, but 41,873 not for 41,900."""
    decimals = len(digits.partition(".")[2])
    if decimals:
        return 0.51 * 10**-decimals
    plain = digits.replace(",", "")
    zeros = len(plain) - len(plain.rstrip("0")) if int(plain) else 0
    return max(1, min(10**zeros, 0.05 * float(plain))) if zeros else 0.51


def _cells(text: str) -> list[Cell]:
    """The cells of every table, without the titles."""
    cells, titles, units, table, at = [], [], [], 0, 0
    lines = text.split("\n")
    for number, line in enumerate(lines, 1):
        parts = line.split("|")
        if not line.lstrip().startswith("|"):
            titles, units, table = [], [], 0
        elif not _RULE.match(line):
            table = table or number
            if number < len(lines) and _RULE.match(lines[number]):
                titles = parts
                units = [
                    next(((kind, factor) for kind, factor, pattern in _TITLES if pattern.search(title)), None)
                    for title in titles
                ]
                # "$/MWh" over the names of the rows goes for every column that has no unit of its own
                units[2:] = [unit or units[1] for unit in units[2:]]
                # and a column called "Change" is in the unit of those before it, if they agree
                for column, title in enumerate(titles):
                    before = {unit for unit in units[2:column] if unit}
                    if units[column] is None and len(before) == 1 and _WORKED_OUT.search(title):
                        units[column] = before.pop()
            else:
                start, row_name = at, parts[1]
                for column, part in enumerate(parts):
                    title, unit = (titles[column], units[column]) if column < len(titles) else ("", None)
                    energy = bool(re.search(r"[MGT]Wh\b", title))
                    sums = (bool(_WORKED_OUT.search(re.sub(r"\(.*?\)", "", name))) for name in (row_name, title))
                    cells.append(Cell(start, start + len(part), table, number, column, unit, energy, *sums))
                    start += len(part) + 1
        at += len(line) + 1
    return cells


def _plain(answer: str) -> str:
    return answer.replace("**", "").replace("`", "")


def find_figures(answer: str) -> list[Figure]:
    """Every number in the answer that states something about the grid, prices or weather."""
    text = _NOT_A_FIGURE.sub(lambda m: " " * len(m.group()), _plain(answer))
    text = _YEAR_IN_A_TITLE.sub("    ", text)
    found = []
    for match in _NUMBER.finditer(text):
        end, kind, factor = match.end(), None, None
        for name, unit_factor, pattern in _UNITS:
            if unit := pattern.match(text, end):
                kind, factor, end = name, unit_factor, unit.end()
                if kind == "power":
                    factor = _POWER[(unit.group("prefix") or unit.group("word") or "")[:1].lower()]
                break
        if match["dollar"] and kind != "price":
            kind, factor = "price", 1
        found.append({"match": match, "end": end, "kind": kind, "factor": factor})

    # In "between 35 and 42 GW" and in "35 vs. 42 GW" the first number takes the unit of the second.
    for current, following in zip(reversed(found[:-1]), reversed(found[1:]), strict=True):
        between = text[current["end"] : following["match"].start()]
        if current["kind"] is None and following["kind"] and _JOINS.match(between):
            current["kind"], current["factor"] = following["kind"], following["factor"]

    cells = _cells(text)
    figures = []
    for item in found:
        match, kind, factor = item["match"], item["kind"], item["factor"]
        cell = next((cell for cell in cells if cell.start <= match.start() < cell.end), None)
        if kind is None and cell and cell.unit:
            kind, factor = cell.unit
        digits = match["digits"]
        value = float(digits.replace(",", ""))
        if re.match(r"0\d", digits):  # the end of a name such as GEN-2021-070
            continue
        if kind is None:  # a bare number counts only if it looks like a reading
            after = text[match.end() : match.end() + 1]
            a_year = re.fullmatch(r"(?:19|20)\d\d", digits)
            a_reading = "," in digits or "." in digits or value >= 1000
            if after.isalpha() or after == "-" or a_year or not a_reading or match["letter"]:
                continue
            if _COUNTED.match(text, match.end()):
                continue
            kind, factor = "any", 1
        if kind == "power" and digits in ("1", "1,000", "1000"):  # that is how units are explained
            continue
        scale = _SCALES.get((match["scale"] or match["letter"] or "").lower(), 1)
        slack = _slack(digits) * scale * factor
        value *= scale * factor
        if match["sign"] or match["sign2"]:
            value = -value
        if kind == "celsius":
            kind, value, slack = "temperature", value * 9 / 5 + 32, slack * 9 / 5
        sentence = _sentence(text, match.start(), item["end"])
        if _EXAMPLE.search(sentence):
            continue
        written = text[match.start() : item["end"]].strip(" ,")
        energy = written.lower().endswith(("wh", "hour", "hours")) or bool(cell and cell.energy)
        figures.append(Figure(written, value, kind, slack, match.start(), cell, scale * factor, energy, sentence))
    return figures


# ── Figures the tools returned ───────────────────────────────────────────────

_FIELD_KINDS = [  # the first match on the field name wins
    (re.compile(r"percent|pct|share"), "percent", 1),
    (re.compile(r"co2|carbon"), "carbon", 1),
    (re.compile(r"cents_per_kwh"), "price", 10),
    (re.compile(r"mph"), "speed", 1),
    (re.compile(r"w_m2|wm2|sunlight"), "sunlight", 1),
    (re.compile(r"_f$|temp"), "temperature", 1),
    (re.compile(r"(^|_)twh?$"), "power", 1_000_000),
    (re.compile(r"(^|_)gwh?$"), "power", 1000),
    (re.compile(r"(^|_)kwh?$"), "power", 0.001),
    (re.compile(r"(^|_)mwh?$|capacity"), "power", 1),
    (re.compile(r"price|lmp|congestion|spread|usd|greenhouse|^energy$|^loss$|average$|highest$|lowest$"), "price", 1),
]


def _kind_of(field: str) -> tuple[str, float]:
    for pattern, kind, factor in _FIELD_KINDS:
        if pattern.search(field.lower()):
            return kind, factor
    return "any", 1


class Facts:
    """Every number in the tool results, by kind."""

    def __init__(self, results: list[str]):
        self.values: dict[str, set[float]] = {}
        self.columns: list[tuple[str, list[float]]] = []
        self.cities: dict[str, set[float]] = {}  # temperatures by city
        for result in results:
            try:
                self._read(json.loads(result), "")
            except ValueError:
                self._read(result, "")

    def _read(self, data, field: str) -> None:
        if isinstance(data, dict) and set(data) == {"columns", "rows"}:  # a long table, with its titles only once
            data = [dict(zip(data["columns"], row, strict=False)) for row in data["rows"]]
        # {"Solar": 120} under "by_fuel_mw" takes its meaning from the outer name
        full = lambda name: name if _kind_of(name)[0] != "any" or not field else f"{name}_{field}"
        if isinstance(data, dict):
            if isinstance(data.get("city"), str):
                name = data["city"].partition(",")[0].replace("New York City", "New York")
                self.cities.setdefault(name, set()).update(_temperatures(data))
            for name, value in data.items():
                self._read(value, full(name))
        elif isinstance(data, list):
            for item in data:
                self._read(item, field)
            for name in {key for row in data if isinstance(row, dict) for key in row}:
                numbers = [row[name] for row in data if isinstance(row, dict) and _is_number(row.get(name))]
                kind, factor = _kind_of(full(name))
                if len(numbers) > 1:
                    self.columns.append((kind, [number * factor for number in numbers]))
        elif _is_number(data):
            kind, factor = _kind_of(field)
            self.values.setdefault(kind, set()).add(data * factor)
        elif isinstance(data, str):
            for figure in find_figures(data):
                self.values.setdefault(figure.kind, set()).add(figure.value)
            rest = _plain(data)
            for figure in find_figures(data):
                rest = rest.replace(figure.text, " ")
            for digits in re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", _NOT_A_FIGURE.sub(" ", rest)):
                self.values.setdefault("any", set()).add(float(digits.rstrip(",").replace(",", "")))

    def hold(self, figure: Figure) -> bool:
        """True if a returned number is this figure, allowing for rounding and a dropped minus sign."""
        here = [found for city, found in self.cities.items() if re.search(rf"\b{re.escape(city)}\b", figure.sentence)]
        if figure.kind == "temperature" and here:  # with 42 cities, some other one has almost any temperature
            candidates, scales = set().union(*here), (1,)
        elif figure.kind == "any":
            candidates = [value for values in self.values.values() for value in values]
            # A table column headed "GW" can hide the unit, and so can "19.77 cents, up from 17.77"
            scales = (1, 1000, 10) if re.search(r"\bcents?\b|¢", figure.sentence) else (1, 1000)
        else:
            candidates = self.values.get(figure.kind, ())
            scales = (1,)
        return any(
            abs(abs(figure.value) * scale - abs(value)) < figure.slack * scale
            for value in candidates
            for scale in scales
        )

    def add_up_to(self, figure: Figure) -> bool:
        """True if the figure is the sum or average of one column of a result."""
        for kind, numbers in self.columns:
            if figure.kind in (kind, "any"):
                total = sum(numbers)
                if min(abs(figure.value - total), abs(figure.value - total / len(numbers))) < figure.slack:
                    return True
        return False

    def differ_by(self, figure: Figure) -> bool:
        """True if two numbers of one column differ by it, unless there are so many that some two would by chance."""
        if figure.cell and not (figure.cell.sum_row or figure.cell.sum_column):
            return False  # the row of a region holds readings
        for kind, numbers in self.columns:
            if figure.kind in (kind, "any") and len(numbers) <= 48:
                gaps = [abs(one - other) for one, other in combinations(numbers, 2)]
                by_chance = 2 * figure.slack * len(gaps) / (max(gaps) or 1)
                if by_chance < 0.02 and any(abs(abs(figure.value) - gap) < figure.slack for gap in gaps):
                    return True
        return False


def _temperatures(data: dict) -> set[float]:
    """Every temperature in the result for one city, such as now and tonight's lowest."""
    found = set()
    for name, value in data.items():
        if isinstance(value, dict):
            found |= _temperatures(value)
        elif isinstance(value, str):  # "43 to 49°F, gusts to 17 mph"
            found |= {figure.value for figure in find_figures(value) if figure.kind == "temperature"}
        elif _is_number(value) and _kind_of(name)[0] == "temperature":
            found.add(value)
    return found


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# ── Figures that follow from others ──────────────────────────────────────────

_STEP = re.compile(  # what stands between two numbers of a calculation: a unit and an operator. "223 (+19%)" is none
    r"[^\d\n|=]{0,24}?(?:\s*(?<!\()(?P<sure>[−+×÷*])\s*|\s(?P<maybe>[-–x/])\s)\(?(?:US)?\$?"
)
_DO = {"−": "-", "–": "-", "×": "*", "x": "*", "÷": "/"}
# 40 − (28 + 3 − 1) is worked out as 40 − 28 − 3 + 1
_AFTER_A_MINUS = re.compile(r"(?<=[−–-])\s*\([^()|\n=]*\)")
_OTHER_SIGN = str.maketrans({"+": "−", "−": "+", "–": "+"})


def _alike(*figures: Figure) -> bool:
    """True if these can be of one kind. A figure without a unit fits any other."""
    return len({figure.kind for figure in figures} - {"any"}) < 2


def _is(figure: Figure, value: float, slack: float = 0.0) -> bool:
    return abs(abs(figure.value) - abs(value)) <= figure.slack + slack


def _same(figure: Figure, other: Figure) -> bool:
    """
    True if it is the other one, maybe with fewer digits. Without a unit it can also be the other one's bare number, as
    in 12 × 16.17 after 16.17 ¢/kWh, or a thousandth of it: 7,000 Btu/kWh are 7.0 MMBtu/MWh.
    """
    bare = figure.kind == "any" and (_is(figure, other.value / other.factor) or _is(figure, other.value / 1000))
    return _is(figure, other.value) or bare


def _calculate(numbers: list[float], steps: list[str], in_order: bool) -> float:
    """Work out 5 + 2 * 3, either in order, as for (5 + 2) * 3, or multiplying first."""
    terms = [numbers[0]]
    for step, number in zip(steps, numbers[1:], strict=True):
        if step in "+-" and not in_order:
            terms.append(number if step == "+" else -number)
        elif step in "+-":
            terms[-1] += number if step == "+" else -number
        else:
            terms[-1] = terms[-1] * number if step == "*" else terms[-1] / number if number else math.inf
    return sum(terms)


def _written_out(answer: str, figures: list[Figure]) -> list[tuple[bool, float, float]]:
    """
    The results of the calculations an answer shows, such as 22,188 − 17,311 − 1,383. Each comes with how far it can
    be off because its parts are rounded, and twice: in the units as written, and in the one unit of each kind.
    """
    text, results = _AFTER_A_MINUS.sub(lambda m: m.group().translate(_OTHER_SIGN), _plain(answer)), []
    numbers = list(re.finditer(r"\d[\d,]*(?:\.\d+)?", text))
    chain, steps = numbers[:1], []
    for number, following in zip_longest(numbers, numbers[1:]):
        step = following and _STEP.fullmatch(text, number.end(), following.start())
        if step:
            chain.append(following)
            steps.append(_DO.get(step["sure"] or step["maybe"], step["sure"] or step["maybe"]))
            continue
        if steps:
            parts = [part.group().rstrip(",") for part in chain]
            written = [float(part.replace(",", "")) for part in parts]
            slacks = [0 if part.isdigit() else _slack(part) for part in parts]  # 24 hours are 24 hours
            figure_at = [
                next((f for f in figures if f.place <= p.start() < f.place + len(f.text)), None) for p in chain
            ]
            factors = [figure.factor if figure else 1 for figure in figure_at]
            for in_units, scale in ((False, [1] * len(parts)), (True, factors)):
                values = [value * factor for value, factor in zip(written, scale, strict=True)]
                for in_order in (True, False):
                    result = _calculate(values, steps, in_order)
                    off = 0.0
                    for at, slack in enumerate(slacks):
                        moved = [*values[:at], values[at] + slack * scale[at], *values[at + 1 :]]
                        off += abs(_calculate(moved, steps, in_order) - result)
                    results.append((in_units, result, off))
        chain, steps = [following] if following else [], []
    return results


def _is_result(figure: Figure, results: list[tuple[bool, float, float]]) -> bool:
    """True if a calculation in the answer gives this figure."""
    hundred = 100 if figure.kind == "percent" or re.search(r"cent|¢", figure.text) else 1
    for in_units, result, off in results:
        value, slack = figure.value, figure.slack
        if not in_units:
            value, slack = value / figure.factor, slack / figure.factor
        for times in {1, hundred}:
            if abs(abs(value) - abs(result) * times) <= slack + min(off * times, slack):
                return True
    return False


def _is_from_two(figure: Figure, first: Figure, second: Figure) -> bool:
    """True if these two give it: as a sum, a difference, a share, a change or a ratio, or as energy times price."""
    exact = figure.slack <= abs(figure.value) / 1000  # 24,975 is no accident, but 25 can be
    if _alike(figure, first, second) and (exact or figure.cell or _RELATES.search(figure.sentence)):
        slack = first.slack + second.slack
        if _is(figure, first.value + second.value, slack) or _is(figure, first.value - second.value, slack):
            return True
    shares = "percent" not in (first.kind, second.kind)  # a share of two shares says nothing
    if figure.kind in ("percent", "ratio") and shares and _alike(first, second) and first.value and second.value:
        share = abs(first.value / second.value) * (100 if figure.kind == "percent" else 1)
        off = share * (first.slack / abs(first.value) + second.slack / abs(second.value))
        change = abs(share - 100) if figure.kind == "percent" else share
        if any(_is(figure, value, min(off, figure.slack)) for value in (share, change)):
            return True
    if figure.kind == "price" and first.energy and second.kind == "price":
        cost = figure.value / 1000 if re.search(r"cent|¢", figure.text) else figure.value
        return abs(cost - first.value * second.value) <= abs(cost) * figure.slack / abs(figure.value or 1)
    return False


def _is_from_pair(figure: Figure, first: Figure, second: Figure) -> bool:
    return _is_from_two(figure, first, second) or _is_from_two(figure, second, first)


def _adds_up(figure: Figure, line: list[Figure]) -> bool:
    """True if it is the total or the average of these, what they leave of 100%, or the first without the others."""
    line = [other for other in line if _alike(figure, other)]
    if len(line) < 2:
        return False
    total, slack = sum(other.value for other in line), sum(other.slack for other in line)
    return (
        _is(figure, total, slack)
        or _is(figure, total / len(line), slack / len(line))
        or _is(figure, 2 * line[0].value - total, slack)
        or (figure.kind == "percent" and _is(figure, 100 - total, slack))
    )


def _is_from_a_table(figure: Figure, known: list[Figure]) -> bool:
    """
    True if a table in the answer gives it. In a row called "Gap", "Total" or the like, a figure follows from the
    rows above it, and in such a column from the ones before it. Outside of the table it can be a column's total.
    """
    here, above, before, columns, outside = figure.cell, [], [], {}, []
    for other in sorted(known, key=lambda other: other.place):
        there = other.cell
        if not there:
            outside.append(other)
        elif not here or here.table != there.table:
            columns.setdefault((there.table, there.column), []).append(other)
        elif here.sum_row and there.column == here.column and there.row < here.row:
            above.append(other)
        elif here.sum_column and there.row == here.row and there.column < here.column:
            before.append(other)
    # A row called "Other" can be a reading or a remainder, so each line is tried with such rows and without them
    lines = [above, before, *columns.values()]
    lines += [[o for o in line if not (o.cell.sum_column if line is before else o.cell.sum_row)] for line in lines]
    if any(
        len(line) == 2 and here and here.table == line[0].cell.table and _is_from_pair(figure, *line) for line in lines
    ):
        return True
    rest, slack = sum(other.value for other in above), sum(other.slack for other in above)
    if above and any(_alike(figure, whole, *above) and _is(figure, whole.value - rest, slack) for whole in outside):
        return True  # "All others", when the total is only in the text
    return any(_adds_up(figure, line) for line in lines)


def _follows_from(figure: Figure, known: list[Figure]) -> bool:
    """
    True if figures that have a source give this one. Among all the figures of a long answer, some pair would explain
    almost anything. So two of them have to be close by, and for a figure in a table, one has to be in the same row.
    """
    if any(_alike(figure, other) and _same(figure, other) for other in known) or _is_from_a_table(figure, known):
        return True
    others = [other for other in known if abs(other.place - figure.place) < CLOSE_BY]
    if figure.energy:  # 53.6 GW all day long are about 1,300 GWh, and 100 MW all year 876,000 MWh
        power = [other for other in others if other.kind == "power" and not other.energy]
        if any(_is(figure, hours * o.value, hours * o.slack) for o in power for hours in (24, 8760)):
            return True
    for first in others:
        for second in others:
            if first is second:
                continue
            if figure.cell and not any(one.cell and one.cell.row == figure.cell.row for one in (first, second)):
                continue
            if _is_from_two(figure, first, second):
                return True
    alike = [other for other in others if _alike(figure, other)]
    return len(alike) > 2 and _is(figure, sum(o.value for o in alike), sum(o.slack for o in alike))


_AGE = re.compile(r"\b(\d+(?:\.\d+)?)[\s-](minute|hour|day)s?[\s-]old\b", re.IGNORECASE)


def _ages_in_another_unit(answer: str, results: list[str]) -> list[str]:
    """ "68 hours old" for a reading that is 68 minutes old. Other ages are left alone, because many are reckoned."""
    told = {(number, unit.lower()) for number, unit in _AGE.findall(" ".join(results))}
    numbers = {number for number, _ in told}
    return [m.group() for m in _AGE.finditer(_plain(answer)) if m[1] in numbers and (m[1], m[2].lower()) not in told]


def check(answer: str, results: list[str], said_before: str = "") -> dict:
    """
    Compare an answer with the tool results behind it.

    Returns {"figures": how many it states, "sourced": how many are in the results or follow from them,
    "repeated": ["91 GW", ...], "unsourced": ["44.9 GW", ...]}
    A figure is repeated if only the question or an earlier answer has it (`said_before`). Repeating isn't claiming,
    but it is no proof either, so the reader is told.
    """
    figures = find_figures(answer)
    facts, asked = Facts(results), find_figures(said_before)
    sourced, repeated, open_ = [], [], []
    for figure in figures:
        said = any(_alike(figure, other) and _same(figure, other) for other in asked)
        looked_up = facts.hold(figure) or facts.add_up_to(figure)
        (sourced if looked_up else repeated if said else open_).append(figure)
    shown = _written_out(answer, figures)
    known = sourced + repeated + [figure for figure in open_ if facts.differ_by(figure)]
    open_ = [figure for figure in open_ if figure not in known]
    while found := [figure for figure in open_ if _is_result(figure, shown) or _follows_from(figure, known)]:
        known += found  # a share can follow from a total that was only just found to be right
        open_ = [figure for figure in open_ if figure not in found]
    once = lambda some: list(dict.fromkeys(figure.text for figure in some))
    ages = _ages_in_another_unit(answer, results)
    return {
        "figures": len(figures) + len(ages),
        "sourced": len(figures) - len(repeated) - len(open_),
        "repeated": once(repeated),
        "unsourced": once(open_) + ages,
    }
