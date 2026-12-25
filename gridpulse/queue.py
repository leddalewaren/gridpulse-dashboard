"""Projects that have asked to connect to the grid, and power plants that are planned.

`summary` reads the public interconnection queues of all seven grid markets. Each one uses its own columns and
codes, so every list has a small reader below that turns it into the same table. Most projects in a queue
are withdrawn before they are built.

`planned` reads EIA's monthly Form 860M, a list of power plants that companies have told the government
they will build, with how far each one is. It covers every state, and it has coordinates for the map.
A plant can be in both, so the two are never added up.
"""

from __future__ import annotations

import html
import io
import logging
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import openpyxl  # noqa: F401  pandas loads it on first use, which breaks when two threads do that at once
import pandas as pd

from ._cache import Cache
from ._http import RetryClient, SourceError, readable
from ._time import to_local, utc_now
from .regions import EVERYWHERE, REGIONS, BadQuestion, region_key
from .states import STATE_NAMES

log = logging.getLogger("gridpulse.queue")

COLUMNS = [
    "iso",
    "project",
    "technology",
    "capacity_mw",
    "state",
    "county",
    "status",
    "operator_status",
    "queue_date",
    "online_date",
    "source",
]

URLS = {
    "miso": "https://www.misoenergy.org/api/giqueue/getprojects",
    "caiso": "https://www.caiso.com/PublishedDocuments/PublicQueueReport.xlsx",
    "ercot": "https://www.ercot.com/misapp/servlets/IceDocListJsonWS?reportTypeId=15933",
    "spp": "https://opsportal.spp.org/Studies/GenerateActiveCSV",
    "nyiso": "https://www.nyiso.com/documents/20142/1407078/NYISO-Interconnection-Queue.xlsx",
    "isone": "https://irtt.iso-ne.com/reports/external",
    "pjm": "https://www.pjm.com/pjmfiles/media/planning/queues-data/PlanningQueues.xml",
}
# What the button "Full Export" does on pjm.com/planning/m/cycle-service-request-status
PJM_CYCLES = "https://www.pjm.com/m/ProjectTransition/GenerateXMLTransitionProjectsAll"
ERCOT_FILE = "https://www.ercot.com/misdownload/servlets/mirDownload"
EIA_PAGE = "https://www.eia.gov/electricity/data/eia860m/"

# How far a project has come, in words that mean the same in every list. `operator_status` has the list's own word
STATUSES = (
    "Waiting or in study",
    "Study done, no agreement yet",
    "Agreement signed",
    "Agreement signed, on hold",
    "Agreement signed, under construction",
    "Agreement signed, partly running",
    "Not stated",
)

NO_LIST = {"bpa": "Bonneville's queue is not included"}

_lists_cache = Cache(ttl=6 * 3600, keep=3 * 86400, retry=300)
_planned_cache = Cache(ttl=24 * 3600, keep=30 * 86400, retry=300)

# ── Technology ───────────────────────────────────────────────────────────────

# Words and codes from all the lists. The order is the order in a label such as "Solar + Battery".
_KINDS = (
    ("Solar", r"solar|photovoltaic|\b(s|sun|sol|pv)\b"),
    ("Wind", r"(?<!offshore )wind|\b(w|wnd|win|wt)\b"),
    ("Offshore Wind", r"offshore wind|\bosw\b"),  # only New York, PJM and EIA mark it
    ("Hydro", r"hydro(?!gen)|water|\b(h|ps|wat)\b"),
    ("Nuclear", r"nuclear|\b(nu|nuc)\b"),
    ("Gas", r"gas|combined cycle|combustion|\b(ng|cc|cs|ct|ctg|rice|d)\b"),
    ("Coal", r"coal|\b(coa|bit|sub)\b"),
    ("Oil", r"diesel|petroleum|\b(o|oil|dfo|rfo|ker)\b"),
    ("Geothermal", r"geothermal|\bgeo\b"),
    ("Biomass", r"biomass|biofuel|wood|solid waste|landfill|methane|\b(bio|lfg|wds|msw|sw|wo|m)\b"),
    ("Battery", r"batter|storage|\b(es|bat|ba)\b"),
)
_ASKED = {
    "batteries": "battery",
    "bess": "battery",
    "storage": "battery",
    "energy storage": "battery",
    "natural gas": "gas",
    "hydropower": "hydro",
}


def technology(*words) -> str:
    """One label from whatever words or codes a list uses: "Solar", "Solar + Battery", "Gas"."""
    text = " ".join(str(word) for word in words if isinstance(word, str)).lower()
    text = re.sub(r"pumped.storage( hydro)?", "hydro", text).replace("without energy storage", "")
    if "landfill" in text:  # "landfill gas" is not natural gas
        return "Biomass"
    if "compressed air" in text or "gravity" in text:
        return "Other storage"
    kinds = [name for name, pattern in _KINDS if re.search(pattern, text)]
    if len(kinds) > 1 and "Oil" in kinds and "Gas" in kinds:
        kinds.remove("Oil")  # plants that can burn both run on gas
    if kinds == ["Battery"] and "thermal" in text:
        return "Thermal + Battery"
    if kinds:
        return " + ".join(kinds)
    if "hybrid" in text:
        return "Hybrid"
    if "thermal" in text or "steam" in text:
        return "Thermal, fuel not stated"
    return "Other" if text.strip() else "Not stated"


def _matches(labels: pd.Series, tech: str) -> pd.arrays.BooleanArray:
    """
    Which labels answer a question about one technology: true, false, or missing where the label doesn't tell.
    "solar" also finds "Solar + Battery", and "wind" finds "Offshore Wind".
    """
    word = _ASKED.get(tech.strip().lower(), tech.strip().lower())
    names = [name.lower() for name, _ in _KINDS]
    if word not in (*names, "hybrid"):
        raise BadQuestion(f"Unknown technology '{tech}'. Choose one of: {', '.join(names)}, hybrid")
    vague = {"hybrid": {"not stated"}, "offshore wind": set()}.get(word, {"not stated", "hybrid"})
    if word in ("gas", "coal", "oil", "nuclear", "biomass"):
        vague = {*vague, "thermal", "thermal, fuel not stated"}

    def fits(label: str) -> bool | None:
        kinds = label.lower().split(" + ")
        if word in kinds or (word == "hybrid" and len(kinds) > 1) or (word == "wind" and "offshore wind" in kinds):
            return True
        return None if vague.intersection(kinds) else False

    return pd.array([fits(label) for label in labels], dtype="boolean")


def state_code(text: str) -> str:
    """ "Nevada" or "nv" as NV."""
    word = text.strip()
    code = {name.lower(): code for code, name in STATE_NAMES.items()}.get(word.lower(), word.upper())
    if code not in STATE_NAMES:
        raise BadQuestion(f"Unknown state '{text}'. Use its name or its two letters, such as NV")
    return code


def _fits(
    df: pd.DataFrame,
    tech: str | None = None,
    min_mw: float = 0,
    status: str | None = None,
    state: str | None = None,
    county: str | None = None,
) -> pd.Series:
    """Which rows answer a question: true, false, or missing where the list doesn't say enough to tell."""
    fits = pd.Series(True, index=df.index, dtype="boolean")
    if tech:
        fits &= _matches(df["technology"], tech)
    if min_mw:
        fits &= df["capacity_mw"] >= float(min_mw)
    if status:
        word = status.strip().lower()
        if not any(word in name.lower() for name in STATUSES[:-1]):
            raise BadQuestion(f"Unknown status '{status}'. Choose one of: {'; '.join(STATUSES[:-1])}")
        right = df["status"].str.contains(word, case=False, regex=False).astype("boolean")
        fits &= right.mask(df["status"] == "Not stated")
    if state:
        here = df["state"] == state_code(state)
        possible = df["iso"].isin(df["iso"][here])  # a list that names no project in Nevada doesn't hide one either
        fits &= here.astype("boolean").mask((df["state"] == "") & possible)
    if county:
        name = re.sub(r"\s+(county|parish)$", "", county.strip(), flags=re.IGNORECASE)
        fits &= df["county"].str.contains(name, case=False, regex=False).astype("boolean").mask(df["county"] == "")
    return fits


# ── Small helpers for messy tables ───────────────────────────────────────────


def _one_line(df: pd.DataFrame) -> pd.DataFrame:
    """Column names in these workbooks contain line breaks and double spaces."""
    return df.set_axis([" ".join(str(column).split()) for column in df.columns], axis=1)


def _date(values) -> pd.Series:
    dates = pd.to_datetime(pd.Series(values), errors="coerce", utc=True)
    return dates.dt.tz_localize(None).dt.normalize()


def _month(year: pd.Series, month: pd.Series) -> pd.Series:
    """The first day of that month."""
    parts = pd.DataFrame({"year": year, "month": month, "day": 1})
    return pd.to_datetime(parts.apply(pd.to_numeric, errors="coerce"), errors="coerce")


def _words(values, title: bool = False) -> pd.Series:
    """Text without stray spaces. A missing value becomes an empty text."""
    text = pd.Series(values).astype(object).fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    text = text.replace({"nan": "", "N/A": "", "NA": ""})
    return text.where(text != text.str.upper(), text.str.title()) if title else text


def _today(key: str):
    """The date there, for lists that are made fresh for every visitor."""
    return to_local(utc_now(), REGIONS[key].tz).replace(tzinfo=None)


def _join(first: pd.Series, second: pd.Series, by: str) -> list[str]:
    """Two texts as one, or the one that is there."""
    return [by.join(filter(None, words)) for words in zip(first, second, strict=True)]


def _states(df: pd.DataFrame) -> pd.Series:
    """
    The states in MISO's list, which leaves out two in three. A missing one is where at least 95% of the same line
    owner's projects in that county are, or else 95% of all of them. If the list has that county in other states only,
    it stays open. Tried on the projects that do name their state, it is right for 99 in 100 of those it tells.
    """

    def usual(states: pd.Series) -> str | None:
        share = states.value_counts(normalize=True)
        return share.index[0] if len(share) and share.iloc[0] >= 0.95 else None

    named, owner, county = (
        _words(df[name]).mask(lambda text: text == "") for name in ("state", "transmissionOwner", "county")
    )
    county = county.str.lower().str.replace(r" (county|parish)$", "", regex=True)
    near, anywhere = (named.groupby(place).transform(usual) for place in ([owner, county], [owner]))
    known = named.groupby(county).agg(lambda states: set(states.dropna())).to_dict()
    fits = [not known.get(place) or state in known[place] for place, state in zip(county, anywhere, strict=True)]
    return named.fillna(near).fillna(anywhere.where(fits)).fillna("")


def no_list(key: str) -> str | None:
    """Why a region has no list here, or None if it has one."""
    return None if key in URLS else NO_LIST.get(key, f"{EVERYWHERE[key].name} has no public queue list in GridPulse")


# ── The client ───────────────────────────────────────────────────────────────


class QueueClient:
    def __init__(self):
        self._http = {key: RetryClient(40, source=f"{REGIONS[key].label}'s queue") for key in URLS}
        self._http["eia"] = RetryClient(40, source="EIA")
        self._readers = {
            "miso": self._miso,
            "caiso": self._caiso,
            "ercot": self._ercot,
            "spp": self._spp,
            "nyiso": self._nyiso,
            "isone": self._isone,
            "pjm": self._pjm,
        }

    def _get(self, key: str, url: str | None = None, **kwargs):
        return self._http[key].get(url or URLS[key], **kwargs)

    # Each reader returns the rows and the date the operator puts on the list

    def _miso(self):
        df = pd.DataFrame(self._get("miso").json())
        df["state"] = _states(df)  # first, because the projects that are left out below help to tell it
        # "Pending" is a project whose new equipment or new owner waits for approval. It keeps its place in line.
        # "Done" is one with a signed agreement, and most of them are not built yet: 87 GW, MISO said in June 2026.
        # Some requests to replace a plant or to share its connection are done without a word on that. They are left out
        signed = {"Not Started": "Agreement signed", "Under Construction": "Agreement signed, under construction"}
        done = df["applicationStatus"] == "Done"
        status = df["postGIAStatus"].map(signed).where(done)
        df["status"] = status.mask(df["applicationStatus"].str.match("Active|Pending", na=False), "Waiting or in study")
        df["stage"] = df["studyPhase"].mask(done, df["postGIAStatus"])
        df = df.dropna(subset=["status"]).drop_duplicates("projectNumber", keep="last")
        # The first columns keep the size of the request. At two decision points a project can go on with less
        size, first, second = (
            df[columns].max(axis=1)
            for columns in (["summerNetMW"], ["dp1ErisMw", "dp1NrisMw"], ["dp2ErisMw", "dp2NrisMw"])
        )
        decided = second.where(second > 0, first)
        size = size.where(size > 0, df["winterNetMW"]).where(lambda asked: asked > 0, decided)
        size = size.mask((decided > 0) & (decided < size), decided)
        both = (df["fuelType"] == "Hybrid") & df["facilityType"].str.contains("/")  # "Solar/Battery"
        fuel = df["fuelType"].where(~both, df["facilityType"])
        # The date in a signed agreement counts. It is nearly always later than the one asked for
        start = df["negInService"].where(df["applicationStatus"] == "Done").fillna(df["inService"])
        return pd.DataFrame(
            {
                "project": _join(_words(df["projectNumber"]), _words(df["poiName"]), " at "),
                "technology": fuel.map(technology),
                "capacity_mw": size,
                "state": df["state"],
                "county": df["county"],
                "status": df["status"],
                "operator_status": _join(_words(df["applicationStatus"]), _words(df["stage"]), ", "),
                "queue_date": _date(
                    pd.to_datetime(df["queueDate"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
                ),
                "online_date": _date(start),
            }
        ), _today("miso")

    def _caiso(self):
        book = pd.ExcelFile(io.BytesIO(self._get("caiso").content))
        top = pd.read_excel(book, "Grid GenerationQueue", header=None, nrows=1)
        run = re.search(r"Report Run Date: (\S+)", " ".join(str(cell) for cell in top.iloc[0]))
        df = _one_line(pd.read_excel(book, "Grid GenerationQueue", header=3))
        df = df[df["Application Status"] == "ACTIVE"]  # the notes below the table have no status
        agreement, held = _words(df["Interconnection Agreement Status"]), _words(df["Suspension Status"])
        studied = _words(df["Facilities Study (FAS) or Phase II Cluster Study"]) == "Complete"  # the last study
        status = studied.map({True: "Study done, no agreement yet", False: "Waiting or in study"})
        status = status.mask(agreement == "Executed", "Agreement signed")
        status = status.mask((agreement == "Executed") & (held == "Suspended"), "Agreement signed, on hold")
        return pd.DataFrame(
            {
                "project": _words(df["Project Name"]),
                "technology": [technology(*fuels) for fuels in df[["Fuel-1", "Fuel-2", "Fuel-3"]].to_numpy()],
                "capacity_mw": df["Net MWs to Grid"],
                "state": df["State"],
                "county": df["County"],
                "status": status,
                "operator_status": _join(agreement, held, ", "),
                "queue_date": _date(df["Queue Date"]),
                "online_date": _date(df["Current On-line Date"]),
            }
        ), pd.to_datetime(run[1]) if run else _today("caiso")

    def _ercot(self):
        documents = self._get("ercot").json()["ListDocsByRptTypeRes"]["DocumentList"]
        reports = [d["Document"] for d in documents if d["Document"]["FriendlyName"].startswith("GIS_Report")]
        newest = max(reports, key=lambda report: report["PublishDate"])
        content = self._get("ercot", ERCOT_FILE, params={"doclookupId": newest["DocID"]}).content
        # Large means 10 MW and more. The table starts below a page of notes.
        raw = pd.read_excel(io.BytesIO(content), "Project Details - Large Gen", header=None)
        head = next(i for i, first in enumerate(raw[0]) if str(first).strip() == "INR")
        df = _one_line(raw.iloc[head + 1 :].set_axis(raw.iloc[head], axis=1).dropna(subset=["INR"]))

        def status(phase: str) -> str:
            if not phase.endswith("No IA"):
                return "Agreement signed"
            return "Study done, no agreement yet" if "FIS Completed" in phase else "Waiting or in study"

        # From this day on a plant may feed the grid, first for tests. It leaves the list when all of it is approved,
        # and that can take years
        phase, feeds = _words(df["GIM Study Phase"]), _date(df["Approved for Synchronization"]).set_axis(df.index)
        since = feeds.dt.strftime("approved for synchronization %Y-%m-%d").fillna("")
        return pd.DataFrame(
            {
                "project": _words(df["Project Name"]),
                "technology": [technology(*codes) for codes in df[["Fuel", "Technology"]].to_numpy()],
                "capacity_mw": df["Capacity (MW)"],
                "state": "TX",
                "county": df["County"],
                "status": phase.map(status).mask(feeds.notna(), "Agreement signed, partly running"),
                "operator_status": _join(phase, since, ", "),
                "queue_date": _date(df["Screening Study Started"]),
                "online_date": _date(df["Projected COD"]),
            }
        ), pd.to_datetime(newest["PublishDate"][:10])

    def _spp(self):
        text = self._get("spp").text
        first, table = text.split("\n", 1)  # "Last Updated On",12/23/2026,
        df = _one_line(pd.read_csv(io.StringIO(table)))
        df = df[~_words(df["Status"]).str.contains("COMMERCIAL OPERATION")]  # these run already
        plain = {
            "IA FULLY EXECUTED/ON SCHEDULE": "Agreement signed",
            "IA FULLY EXECUTED/ON SUSPENSION": "Agreement signed, on hold",
            "IA PENDING": "Study done, no agreement yet",
            "": "Not stated",
        }
        day = re.search(r"\d+/\d+/\d{4}", first)
        return pd.DataFrame(
            {
                "project": _join(
                    _words(df["Generation Interconnection Number"]), _words(df["Substation or Line"]), " at "
                ),
                "technology": [technology(*words) for words in df[["Generation Type", "Fuel Type"]].to_numpy()],
                "capacity_mw": df["Capacity"],
                "state": df["State"],
                "county": df["Nearest Town or County"],
                "status": _words(df["Status"]).map(lambda text: plain.get(text, "Waiting or in study")),
                "operator_status": _words(df["Status"]),
                "queue_date": _date(df["Request Received"]),
                "online_date": _date(df["Commercial Operation Date"]),
            }
        ), pd.to_datetime(day[0], format="%m/%d/%Y") if day else _today("spp")

    def _nyiso(self):
        book = pd.ExcelFile(io.BytesIO(self._get("nyiso").content))
        sheets = [name for name in book.sheet_names if name.strip() in ("Interconnection Queue", "Cluster Projects")]
        tables = []
        for name in sheets:
            table = _one_line(pd.read_excel(book, name))
            # Each sheet explains its numbers below the table: "10=Accepted Cost Allocation/IA in Progress, 11=IA ..."
            notes = " ".join(text for text in table.iloc[:, 1] if isinstance(text, str) and "=" in text)
            meaning = dict(re.findall(r"\b(\d+)C?\s*=\s*([^,=]+?)\s*(?:,|$)", notes))
            stage = pd.to_numeric(table["Project Status #"], errors="coerce")
            table["meaning"] = [meaning.get(f"{number:g}", f"Status {number:g}") for number in stage]
            tables.append(table.assign(stage=stage, cluster=name.strip() == "Cluster Projects"))
        df = pd.concat(tables, ignore_index=True)
        code = _words(df["Type/ Fuel"])
        # AC and DC are power lines. 14 means the project runs already. Notes below the table have no code
        keep = (code != "") & ~code.isin(["AC", "DC", "L"]) & (df["stage"] != 14)
        df, code = df[keep], code[keep]
        both = {"CR": "Solar Storage", "CW": "Wind Storage"}  # New York's codes for a plant with a battery
        stages = {
            10: "Study done, no agreement yet",
            11: "Agreement signed",
            12: "Agreement signed, under construction",
            13: "Agreement signed, partly running",
            15: "Agreement signed, partly running",
        }
        # In a cluster 7 is the time to decide after the last study. In the older queue it is the wait for that study
        decides = df["cluster"] & (df["stage"] == 7)
        status = df["stage"].map(stages).mask(decides, "Study done, no agreement yet").fillna("Waiting or in study")
        return pd.DataFrame(
            {
                "project": _words(df["Project Name"]),
                "technology": code.map(lambda text: technology(both.get(text, text))),
                "capacity_mw": df["SP (MW)"],
                "state": df["State"],
                "county": df["County"],
                "status": status,
                "operator_status": df["meaning"],
                "queue_date": _date(df["Date of IR"]),
                "online_date": pd.to_datetime(
                    _words(df["Proposed COD"]).str.replace("/", "-"), format="%m-%Y", errors="coerce"
                ),
            }
        ), pd.to_datetime(df["Last Updated Date"], errors="coerce").max()

    def _isone(self):
        page = self._get("isone").text
        page = page[page.find('id="publicqueue"') :]
        # An icon says how far the agreement is, and its title says it in words
        in_words = lambda cell: re.sub(r"<img[^>]*title='([^']*)'[^>]*>", r"\1", cell)
        plain = lambda cell: html.unescape(re.sub(r"<[^>]+>", "", in_words(cell))).strip()
        cells = lambda row, tag: [plain(c) for c in re.findall(rf"<{tag}[^>]*>(.*?)</{tag}>", row, re.S)]
        names = cells(page[: page.find("</thead>")], "th")
        rows = [cells(row, "td") for row in re.findall(r"<tr>(.*?)</tr>", page, re.S)]
        df = pd.DataFrame([row for row in rows if len(row) == len(names)], columns=names)
        df = df.loc[:, ~df.columns.duplicated()]  # the first "SIS" says if that study is done, the second links to it
        df = df[(df["Status"] == "A") & (df["Type"] == "G")]  # active, and a generator, not a power line
        df = df[df["ST"] != "NY"]  # New England studies these too, and New York's own list has them
        status = df["SIS"].map({"Y": "Study done, no agreement yet"}).fillna("Waiting or in study")
        return pd.DataFrame(
            {
                "project": [f"{name} (no. {n})" for name, n in zip(df["Alternative Name"], df["QP"], strict=True)],
                "technology": df["Fuel Type"].map(technology),
                "capacity_mw": df["Net MW"],  # 0 for an existing plant that asks for a capacity right only
                "state": df["ST"],
                "county": df["County"],
                "status": status.mask(df["IA"] == "Executed", "Agreement signed"),
                "operator_status": df["IA"].where(df["IA"] != "", "Active"),
                "queue_date": _date(df["Requested"]),
                "online_date": _date(df["Op Date"]),
            }
        ), _today("isone")

    def _pjm(self):
        """
        PJM has two lists, that of its old process and that of the cycles which have replaced it since 2023. A project
        that moved to a cycle is in both, and only the second one is kept up to date.
        """
        text = lambda cell: (cell.text or "").strip() or None  # an empty field has a line break in it
        # The site takes 19 seconds to compress the 23 MB of the first list, and one to send them as they are
        answers = (
            self._get("pjm", headers={"Accept-Encoding": "identity"}),
            self._http["pjm"].post(PJM_CYCLES, data={"jsonModel": "{}"}),
        )
        old, new = (
            pd.DataFrame([{cell.tag: text(cell) for cell in project} for project in ET.fromstring(answer.content)])
            for answer in answers
        )
        both = "ProjectNumber Name CommercialName State County Status MWEnergy ProjectType Fuel SubmittedDate".split()
        both.append("CommercialOperationMilestone")
        old = old[[*both, "ProjectedInServiceDate"]].rename(columns={"ProjectedInServiceDate": "asked"})
        new = new[[*both, "RequestedInServiceDate", "Stage"]].rename(columns={"RequestedInServiceDate": "asked"})
        moved = old["ProjectNumber"].str.contains("moved to", na=False) | old["ProjectNumber"].isin(
            new["ProjectNumber"]
        )
        df = pd.concat([old[~moved], new], ignore_index=True)
        df = df[df["ProjectType"] == "Generation Interconnection"]  # and not a power line or a right to use one
        in_words = {
            "EP": "Engineering and Procurement",
            "UC": "Under Construction",
            "UC-ISP": "Partially in Service - Under Construction",
        }
        own = _words(df["Status"]).replace(in_words)
        # The others run already, have given up, or are about to ("Pending Termination")
        status = own.map(
            {
                "Active": "Waiting or in study",
                "Engineering and Procurement": "Agreement signed",
                "Suspended": "Agreement signed, on hold",
                "Under Construction": "Agreement signed, under construction",
                "Partially in Service - Under Construction": "Agreement signed, partly running",
            }
        )
        stage = _words(df["Stage"], title=True)
        status = status.mask((own == "Active") & (stage == "Final Agreement"), "Study done, no agreement yet")
        name, number = _words(df["CommercialName"]), _words(df["ProjectNumber"])
        given = lambda column: _words(df[column]).replace("Not Specified", "")
        out = pd.DataFrame(
            {
                "project": (name + " (" + number + ")").where(name != "", _join(number, _words(df["Name"]), " at ")),
                "technology": given("Fuel").map(technology),
                "capacity_mw": df["MWEnergy"],  # 0 for a plant that asks for a capacity right only
                "state": df["State"],
                "county": given("County"),
                "status": status,
                "operator_status": _join(own, stage, ", "),
                "queue_date": _date(df["SubmittedDate"]),
                "online_date": _date(df["CommercialOperationMilestone"].fillna(df["asked"])),  # agreed on, or asked for
            }
        )
        return out.dropna(subset=["status"]), _today("pjm")

    def _read(self, key: str) -> tuple[pd.DataFrame, pd.Timestamp]:
        """One operator's list in the shared shape. Projects without a published size are left out."""

        def fetch():
            try:
                df, as_of = self._readers[key]()
            except SourceError:
                raise
            except Exception:  # a column that was renamed or a file that is not what it was
                log.exception("The queue list of %s could not be read", key)
                raise SourceError(f"{REGIONS[key].label}'s queue", "has a new layout that can't be read") from None
            df["iso"], df["source"] = key, f"{REGIONS[key].label} interconnection queue"
            df["capacity_mw"] = pd.to_numeric(df["capacity_mw"], errors="coerce")
            df["state"] = _words(df["state"]).str.upper()
            df["county"], df["operator_status"] = _words(df["county"], title=True), _words(df["operator_status"])
            df = df[df["capacity_mw"] > 0][COLUMNS].reset_index(drop=True)
            if df.empty:
                raise SourceError(f"{REGIONS[key].label}'s queue", "came back empty")
            return df, pd.Timestamp(as_of).normalize()

        return _lists_cache.get(key, fetch)

    def _read_all(self, keys) -> dict:
        """Several lists at once. A list that fails is returned as its error."""

        def read(key):
            try:
                return self._read(key)
            except SourceError as error:
                return error

        with ThreadPoolExecutor(max_workers=len(URLS)) as pool:
            return dict(zip(keys, pool.map(read, keys), strict=True))

    # ── Questions ─────────────────────────────────────────────────────────

    def summary(
        self,
        iso: str | None = "all",
        tech: str | None = None,
        min_mw: float = 0,
        status: str | None = None,
        state: str | None = None,
        unclear: bool = False,
        county: str | None = None,
    ) -> pd.DataFrame:
        """Projects in the queues, largest first. Columns: see COLUMNS.

        `tech`: solar, wind, battery, gas, nuclear, hydro, ... "solar" also finds solar with batteries, and
        "hybrid" finds every project that combines two kinds.
        `status`: a part of one of the STATUSES. "agreement signed" also finds what is on hold or under construction.
        `state`: a name or two letters. `county`: a part of its name. Some lists name the nearest town instead.
        `unclear`: instead the projects of which the list doesn't say enough to tell whether they belong here.
        """
        key = region_key(iso)
        if key == "all":
            tables = [result[0] for result in self._read_all(URLS).values() if not isinstance(result, SourceError)]
            if not tables:
                raise SourceError("The grid operators' queue lists", "could not be read")
            df = pd.concat(tables, ignore_index=True)
        elif reason := no_list(key):
            raise BadQuestion(reason)
        else:
            df = self._read(key)[0]
        fits = _fits(df, tech, min_mw, status, state, county)
        df = df[fits.isna() if unclear else fits.fillna(False)]
        return df.sort_values(["capacity_mw", "project"], ascending=[False, True]).reset_index(drop=True)

    def coverage(self) -> list[dict]:
        """Which lists were read, how many projects each one has, and its date: iso, projects, as_of, problem."""
        out = []
        for key, result in self._read_all(URLS).items():
            if isinstance(result, SourceError):
                out.append({"iso": key, "projects": 0, "as_of": None, "problem": str(result)})
            else:
                out.append({"iso": key, "projects": len(result[0]), "as_of": f"{result[1]:%Y-%m-%d}", "problem": None})
        return out

    @staticmethod
    def stats(df: pd.DataFrame) -> dict:
        """
        Totals of a table with technology, iso, state, status, online_date and capacity_mw, largest first, and by year
        in order. A date from before this month is "already past": the project still waits, and nobody changed the date.
        A planned plant that comes in several steps counts once.
        """
        project = df["plant"] if "plant" in df else pd.Series(df.index, index=df.index)
        year = df["online_date"].dt.year.astype("Int64").astype(str).mask(df["online_date"].isna(), "not stated")
        year = year.mask(df["online_date"] < pd.Timestamp(utc_now()).normalize().replace(day=1), "already past")
        state = df["state"].where(df["state"] != "", "not stated")

        def by(column: str, values: pd.Series | None = None) -> list[dict]:
            place = df[column] if values is None else values
            mw, projects = df["capacity_mw"].groupby(place).sum(), project.groupby(place).nunique()
            return [
                {column: name, "total_mw": round(float(total)), "projects": int(projects[name])}
                for name, total in mw.sort_values(ascending=False).items()
            ]

        return {
            "total_mw": round(float(df["capacity_mw"].sum())),
            "total_projects": project.nunique(),
            "by_technology": by("technology"),
            "by_iso": by("iso"),
            "by_state": by("state", state),
            "by_status": by("status"),
            "by_year": sorted(by("year", year), key=lambda row: (row["year"] != "already past", row["year"])),
            "sources": sorted(df["source"].unique()),
        }

    # ── EIA's list of planned power plants ────────────────────────────────

    def planned(
        self,
        iso: str | None = "all",
        tech: str | None = None,
        min_mw: float = 0,
        state: str | None = None,
        county: str | None = None,
    ) -> pd.DataFrame:
        """
        Power plants of 1 MW and more that are planned or being built, from EIA Form 860M, largest first. A plant has a
        row for each technology, and also for each year and stage, if it comes in steps.

        Columns: iso, plant, project, company, technology, capacity_mw, plant_mw, county, state, status, planned_year,
        online_date, lat, lon, source. `plant` is EIA's number, and `plant_mw` is the size of all steps of the same
        technology, to which `min_mw` applies. `online_date` is the first day of the planned month. `iso` is "other" for
        utilities that GridPulse doesn't know. `tech="hybrid"` finds plants with more than one technology.
        """
        df, key = _planned_cache.get("860m", readable("EIA's list of planned plants", self._planned)), region_key(iso)
        if (tech or "").strip().lower() == "hybrid":
            df, tech = df[df.groupby("plant")["technology"].transform("nunique") > 1], None
        fits = _fits(df.assign(capacity_mw=df["plant_mw"]), tech, min_mw, state=state, county=county)
        df = df[fits.fillna(False)]
        return (df if key == "all" else df[df["iso"] == key]).reset_index(drop=True)

    def _planned(self) -> pd.DataFrame:
        page = self._get("eia", EIA_PAGE).text
        links = dict.fromkeys(re.findall(r"/electricity/data/eia860m/(?:archive/)?xls/[^\"']+\.xlsx", page, re.I))
        for link in list(links)[:4]:
            try:
                content = self._get("eia", f"https://www.eia.gov{link}").content
            except SourceError:
                continue
            if content[:2] == b"PK":  # the newest link sometimes answers with a web page instead of a workbook
                break
        else:
            raise SourceError("EIA", "has no Form 860M file to read")
        df = _one_line(pd.read_excel(io.BytesIO(content), "Planned", header=2))
        month = re.search(r"/([a-z]+)_generator(\d{4})", link, re.I)
        stages = {
            "P": "Planned, approvals not started",
            "L": "Waiting for approvals",
            "T": "Approved, building not started",
            "U": "Under construction, up to half done",
            "V": "Under construction, more than half done",
            "TS": "Built, not running yet",
        }
        key_of = {region.eia: key for key, region in REGIONS.items()}
        out = pd.DataFrame(
            {
                "iso": df["Balancing Authority Code"].map(key_of).fillna("other"),
                "project": _words(df["Plant Name"]),
                "company": _words(df["Entity Name"]),
                "technology": df["Technology"].map(technology),
                "capacity_mw": pd.to_numeric(df["Nameplate Capacity (MW)"], errors="coerce"),
                "county": _words(df["County"]),
                "state": _words(df["Plant State"]),
                "status": _words(df["Status"]).str.extract(r"^\((\w+)\)")[0].map(stages).fillna("Planned"),
                "planned_year": pd.to_numeric(df["Planned Operation Year"], errors="coerce"),
                "online_date": _month(df["Planned Operation Year"], df["Planned Operation Month"]),
                "lat": pd.to_numeric(df["Latitude"], errors="coerce"),
                "lon": pd.to_numeric(df["Longitude"], errors="coerce"),
                "source": f"EIA Form 860M, {month[1].title()} {month[2]}" if month else "EIA Form 860M",
            }
        ).dropna(subset=["capacity_mw"])  # the notes below the table have no size
        # The list has a row for every generating unit. Project Matador in Texas has units for 2027, 2028 and 2030, and
        # some of them are being built. So units are put together only if they share the year and the stage
        out.insert(1, "plant", df.loc[out.index, "Plant ID"].astype(int))
        step = ["plant", "technology", "status", "planned_year"]
        out = out.sort_values("online_date")  # the first month of a step counts
        out["capacity_mw"] = out.groupby(step, dropna=False)["capacity_mw"].transform("sum")
        out = out.drop_duplicates(step)
        size = out.groupby(["plant", "technology"])["capacity_mw"].transform("sum")
        out.insert(out.columns.get_loc("capacity_mw") + 1, "plant_mw", size)
        return out.sort_values(["capacity_mw", "project"], ascending=[False, True]).reset_index(drop=True)

    def close(self):
        for client in self._http.values():
            client.close()
