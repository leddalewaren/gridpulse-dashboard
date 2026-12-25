"""Checks every figure in the agent's answer against what its tools returned.

Telling a model "never guess at a number" is a request. This is the check. It reads the finished answer,
picks out each figure, and looks for it in the tool results, allowing for rounding and changed units. A
figure can also be plain arithmetic on two others. What is left over has no source.

It leans toward missing a problem rather than raising a false alarm, and it can't tell whether the source
itself was right, or whether a true number was used to say something wrong.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

# ── Reading figures out of an answer ─────────────────────────────────────────
# Each kind of figure is compared in one unit: MW, $/MWh, percent, °F, mph, W/m², pounds per MWh.

_POWER = {"k": 0.001, "m": 1, "g": 1000, "t": 1_000_000}
_UNITS = [
    ("sunlight", 1, r"W\s?/\s?m(?:²|\^?2)|watts?\s+per\s+square\s+met(?:er|re)"),
    ("carbon", 1, r"(?:lbs?|pounds?)(?:\s+(?:of\s+)?CO(?:2|₂))?\s?(?:/|per\s+)\s?(?:MWh|megawatt[- ]?hour)"),
    ("price", 1, r"(?:\$|USD|dollars?)?\s?(?:/|per\s+)\s?(?:MWh|megawatt[- ]?hour)"),
    ("price", 10, r"(?:¢|cents?)(?:\s?(?:/|per\s+)\s?(?:kWh|kilowatt[- ]?hour))?"),
    ("price", 1, r"dollars?\b"),
    ("power", None, r"(?P<prefix>[kKMGT])Wh?\b|(?P<word>kilo|mega|giga|tera)watt(?:s|[- ]?hours?)?\b"),
    ("percent", 1, r"%|percent\b|percentage\s+points?\b"),
    ("temperature", 1, r"°\s?F\b|degrees?\s+F(?:ahrenheit)?\b|F\b"),
    ("celsius", 1, r"°\s?C\b|degrees?\s+C(?:elsius)?\b"),
    ("temperature", 1, r"°|degrees?\b"),
    ("speed", 1, r"mph\b|miles\s+per\s+hour\b"),
    ("ratio", 1, r"(?:times|x)\b|×"),
]
_UNITS = [(kind, factor, re.compile(rf"[\s-]?(?:{unit})", re.IGNORECASE)) for kind, factor, unit in _UNITS]

# In a table the unit is often only in the title of the column, such as "Demand (GW)"
_TITLES = [
    ("price", 1, r"\$|\bprices?\b"),
    ("percent", 1, r"%|\bpercent|\bshare\b"),
    ("carbon", 1, r"\blbs?\b"),
    ("sunlight", 1, r"\bW\s?/\s?m"),
    ("power", 1000, r"\bGWh?\b"),
    ("power", 1, r"\bMWh?\b"),
    ("temperature", 1, r"°"),
    ("speed", 1, r"\bmph\b"),
]
_TITLES = [(kind, factor, re.compile(pattern, re.IGNORECASE)) for kind, factor, pattern in _TITLES]
_RULE = re.compile(r"^\s*\|?[\s:|-]*-[\s:|-]*$")  # the line of dashes under the titles

_NUMBER = re.compile(
    r"(?<![\w.,/])"  # not inside a name such as NP15, and not the tail of a longer number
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
    r"|\b\d+(?:\.\d+)?[\s-](?:seconds?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?)\b"
    r"|^\s*\d{1,2}[.)]\s"
    r"|\bLower 48\b"
    r"|https?://\S+",
    re.IGNORECASE | re.MULTILINE,
)
_COUNTED = re.compile(
    r"\s(?:projects?|plants?|units?|generators?|zones?|hubs?|regions?|markets?|cities|states?|homes?|of\s)",
    re.IGNORECASE,
)
# The first cell of a table row whose numbers are worked out from the rows above
_WORKED_OUT = re.compile(r"\b(?:gap|change|difference|spread|ratio|total|sum|average|mean)\b|Δ", re.IGNORECASE)
CLOSE_BY = 500  # characters: about this paragraph and the one before
_JOINS_RANGE = re.compile(r"^\s*(?:-|–|—|to|and|or|,|, and|, or)\s*$", re.IGNORECASE)
_EXAMPLE = re.compile(
    r"for example|for instance|\be\.g\.|suppose|imagine|hypothetical|let's say|say a\b", re.IGNORECASE
)


@dataclass(frozen=True)
class Figure:
    text: str  # as written in the answer
    value: float  # in the one unit of its kind
    kind: str  # "power", "price", "percent", "temperature", "speed", "sunlight", "carbon", "ratio" or "any"
    slack: float  # how far off the true value may be and still count as rounding
    place: int = 0  # where it stands in the answer
    row: int = 0  # the line it stands on if that is a row of a table, otherwise 0
    column: int = 0  # and the cell in that row
    worked_out: bool = False  # the row says that it is a gap, a total or the like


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


def _columns(text: str) -> list[tuple[int, int, str, float]]:
    """The cells of every table whose column has a unit in its title: start, end, kind and factor."""
    cells, titles, at = [], [], 0
    lines = text.split("\n")
    for number, line in enumerate(lines):
        if not line.lstrip().startswith("|"):
            titles = []
        elif number + 1 < len(lines) and _RULE.match(lines[number + 1]) and not _RULE.match(line):
            titles = [
                next(((kind, factor) for kind, factor, pattern in _TITLES if pattern.search(title)), None)
                for title in line.split("|")
            ]
        elif titles and not _RULE.match(line):
            start = at
            for column, cell in enumerate(line.split("|")):
                if column < len(titles) and titles[column]:
                    cells.append((start, start + len(cell), *titles[column]))
                start += len(cell) + 1
        at += len(line) + 1
    return cells


def find_figures(answer: str) -> list[Figure]:
    """Every number in the answer that states something about the grid, prices or weather."""
    text = _NOT_A_FIGURE.sub(lambda m: " " * len(m.group()), answer.replace("**", "").replace("`", ""))
    found = []
    for match in _NUMBER.finditer(text):
        end, kind, factor = match.end(), None, None
        for name, unit_factor, pattern in _UNITS:
            if unit := pattern.match(text, end):
                kind, factor, end = name, unit_factor, unit.end()
                if kind == "power":
                    factor = _POWER[(unit.group("prefix") or unit.group("word"))[0].lower()]
                break
        if match["dollar"] and kind != "price":
            kind, factor = "price", 1
        if match["dollar"] and re.match(r"\s?(?:/|per\s+)\s?(?:kWh|kilowatt)", text[match.end() :], re.IGNORECASE):
            factor = 1000
        found.append({"match": match, "end": end, "kind": kind, "factor": factor})

    # In "between 35 and 42 GW" the first number takes the unit of the second.
    for current, following in zip(reversed(found[:-1]), reversed(found[1:]), strict=True):
        between = text[current["end"] : following["match"].start()]
        if current["kind"] is None and following["kind"] and _JOINS_RANGE.match(between):
            current["kind"], current["factor"] = following["kind"], following["factor"]

    columns = _columns(text)
    figures = []
    for item in found:
        match, kind, factor = item["match"], item["kind"], item["factor"]
        if kind is None:
            of_column = (column[2:] for column in columns if column[0] <= match.start() < column[1])
            kind, factor = next(of_column, (None, None))
        digits = match["digits"]
        value = float(digits.replace(",", ""))
        if kind is None:  # a bare number counts only if it looks like a reading
            after = text[match.end() : match.end() + 1]
            a_year = re.fullmatch(r"(?:19|20)\d\d", digits)
            a_reading = "," in digits or "." in digits or value >= 1000
            if after.isalpha() or after == "-" or a_year or not a_reading or match["letter"]:
                continue
            if _COUNTED.match(text, match.end()):
                continue
            kind, factor = "any", 1
        scale = _SCALES.get((match["scale"] or match["letter"] or "").lower(), 1)
        slack = _slack(digits) * scale * factor
        value *= scale * factor
        if match["sign"] or match["sign2"]:
            value = -value
        if kind == "celsius":
            kind, value, slack = "temperature", value * 9 / 5 + 32, slack * 9 / 5
        if _EXAMPLE.search(_sentence(text, match.start(), item["end"])):
            continue
        start = match.start()
        line = text[text.rfind("\n", 0, start) + 1 : start].lstrip()
        where = {}
        if line.startswith("|"):
            worked_out = bool(_WORKED_OUT.search(line.split("|")[1]))
            where = {"row": text.count("\n", 0, start) + 1, "column": line.count("|"), "worked_out": worked_out}
        figures.append(Figure(text[start : item["end"]].strip(" ,"), value, kind, slack, start, **where))
    return figures


# ── Figures the tools returned ───────────────────────────────────────────────

_FIELD_KINDS = [  # the first match on the field name wins
    (re.compile(r"percent|pct|share"), "percent", 1),
    (re.compile(r"co2|carbon"), "carbon", 1),
    (re.compile(r"mph"), "speed", 1),
    (re.compile(r"w_m2|wm2|sunlight"), "sunlight", 1),
    (re.compile(r"_f$|temp"), "temperature", 1),
    (re.compile(r"(^|_)gwh?$"), "power", 1000),
    (re.compile(r"(^|_)mwh?$|capacity"), "power", 1),
    (re.compile(r"price|lmp|congestion|spread|average$|highest$|lowest$"), "price", 1),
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
        for result in results:
            try:
                self._read(json.loads(result), "")
            except ValueError:
                self._read(result, "")

    def _read(self, data, field: str) -> None:
        if isinstance(data, dict):
            for name, value in data.items():
                # {"Solar": 120} under "by_fuel_mw" takes its meaning from the outer name
                self._read(value, name if _kind_of(name)[0] != "any" or not field else f"{name}_{field}")
        elif isinstance(data, list):
            for item in data:
                self._read(item, field)
            for name in {key for row in data if isinstance(row, dict) for key in row}:
                numbers = [row[name] for row in data if isinstance(row, dict) and _is_number(row.get(name))]
                kind, factor = _kind_of(name)
                if len(numbers) > 1:
                    self.columns.append((kind, [number * factor for number in numbers]))
        elif _is_number(data):
            kind, factor = _kind_of(field)
            self.values.setdefault(kind, set()).add(data * factor)
        elif isinstance(data, str):
            for figure in find_figures(data):
                self.values.setdefault(figure.kind, set()).add(figure.value)
            for digits in re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", _NOT_A_FIGURE.sub(" ", data)):
                self.values.setdefault("any", set()).add(float(digits.rstrip(",").replace(",", "")))

    def hold(self, figure: Figure) -> bool:
        """True if a returned number is this figure, allowing for rounding and a dropped minus sign."""
        if figure.kind == "any":
            candidates = [value for values in self.values.values() for value in values]
            scales = (1, 1000)  # a table column headed "GW" can hide the unit
        else:
            candidates = [*self.values.get(figure.kind, ()), *self.values.get("any", ())]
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


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _follows_from(figure: Figure, sourced: list[Figure]) -> bool:
    """
    True if two sourced figures close by give this one as a sum, a difference, a percentage or a ratio. Among all
    the figures of a long answer, some pair would explain almost anything. So for a figure in a table, one of the
    two has to be in the same row. A row called "Gap" or "Total" can also be worked out from the rows above it.
    """
    others = [other for other in sourced if abs(other.place - figure.place) < CLOSE_BY]
    if figure.worked_out and _from_above(figure, [o for o in others if o.row and o.column == figure.column]):
        return True
    if figure.text.lower().endswith("wh"):  # 53.6 GW all day long are about 1,300 GWh
        for other in others:
            if other.kind == "power" and abs(figure.value - 24 * other.value) <= figure.slack + 24 * other.slack:
                return True
    for first in others:
        for second in others:
            if first is second or (first.kind != second.kind and "any" not in (first.kind, second.kind)):
                continue
            if figure.row and figure.row not in (first.row, second.row):
                continue
            slack = figure.slack + first.slack + second.slack
            if figure.kind in (first.kind, "any"):
                if (
                    min(
                        abs(figure.value - first.value - second.value),
                        abs(abs(figure.value) - abs(first.value - second.value)),
                    )
                    <= slack
                ):
                    return True
            if figure.kind in ("percent", "ratio") and second.value:
                share = abs(first.value / second.value) * (100 if figure.kind == "percent" else 1)
                change = abs(share - 100) if figure.kind == "percent" else share
                if min(abs(abs(figure.value) - share), abs(abs(figure.value) - change)) <= figure.slack:
                    return True
    alike = [other for other in others if figure.kind in (other.kind, "any")]
    return len(alike) > 2 and abs(figure.value - sum(o.value for o in alike)) <= figure.slack + sum(
        o.slack for o in alike
    )


def _from_above(figure: Figure, column: list[Figure]) -> bool:
    """True if the other rows of this column give it: the difference or ratio of two, or the sum or average of all."""
    above = [other for other in column if other.row < figure.row and not other.worked_out]
    if len(above) < 2:
        return False
    total, slack = sum(other.value for other in above), figure.slack + sum(other.slack for other in above)
    if min(abs(figure.value - total), abs(figure.value - total / len(above))) <= slack:
        return True
    if len(above) > 2:  # among many rows some pair would fit by chance
        return False
    first, second = above
    if figure.kind == "ratio":
        low, high = sorted((abs(first.value), abs(second.value)))
        return low > 0 and abs(figure.value - high / low) <= figure.slack
    return abs(abs(figure.value) - abs(first.value - second.value)) <= slack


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
        said = any(
            abs(figure.value - other.value) <= max(figure.slack, other.slack) * 1e-6
            for other in asked
            if "any" in (figure.kind, other.kind) or figure.kind == other.kind
        )
        looked_up = facts.hold(figure) or facts.add_up_to(figure)
        (sourced if looked_up else repeated if said else open_).append(figure)
    unsourced = [figure for figure in open_ if not _follows_from(figure, sourced + repeated)]
    once = lambda some: list(dict.fromkeys(figure.text for figure in some))
    return {
        "figures": len(figures),
        "sourced": len(figures) - len(repeated) - len(unsourced),
        "repeated": once(repeated),
        "unsourced": once(unsourced),
    }
