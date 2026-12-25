"""Projects that have asked to connect to the grid, and power plants that are planned.

`summary` reads the public interconnection queues of six grid operators. Each one uses its own columns and
codes, so every list has a small reader below that turns it into the same table. Most projects in a queue
are withdrawn before they are built.

`planned` reads EIA's monthly Form 860M, a list of power plants that companies have told the government
they will build. It has coordinates, so the map uses it.
"""

from __future__ import annotations

import html
import io
import logging
import re
from concurrent.futures import ThreadPoolExecutor

import openpyxl  # noqa: F401  pandas loads it on first use, which breaks when two threads do that at once
import pandas as pd

from ._cache import Cache
from ._http import RetryClient, SourceError
from ._time import to_local, utc_now
from .regions import EVERYWHERE, REGIONS, BadQuestion, region_key

log = logging.getLogger("gridpulse.queue")

COLUMNS = [
    "iso",
    "project",
    "technology",
    "capacity_mw",
    "state",
    "county",
    "status",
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
}
ERCOT_FILE = "https://www.ercot.com/misdownload/servlets/mirDownload"
EIA_PAGE = "https://www.eia.gov/electricity/data/eia860m/"

NO_LIST = {
    "pjm": "PJM shows its queue on pjm.com but offers no file that a program can download, so it is not included",
    "bpa": "Bonneville's queue is not included",
}

_lists_cache = Cache(ttl=6 * 3600, keep=3 * 86400, retry=300)
_planned_cache = Cache(ttl=24 * 3600, keep=30 * 86400, retry=300)

# ── Technology ───────────────────────────────────────────────────────────────

# Words and codes from all the lists. The order is the order in a label such as "Solar + Battery".
_KINDS = (
    ("Solar", r"solar|photovoltaic|\b(s|sun|sol|pv)\b"),
    ("Wind", r"wind|\b(w|osw|wnd|win|wt)\b"),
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
    "offshore wind": "wind",
    "onshore wind": "wind",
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


def _matches(labels: pd.Series, tech: str) -> pd.Series:
    """Which labels answer a question about one technology. "solar" also finds "Solar + Battery"."""
    word = _ASKED.get(tech.strip().lower(), tech.strip().lower())
    if word == "hybrid":
        return labels.str.contains(" + ", regex=False) | (labels == "Hybrid")
    names = [name.lower() for name, _ in _KINDS]
    if word not in names:
        raise BadQuestion(f"Unknown technology '{tech}'. Choose one of: {', '.join(names)}, hybrid")
    return labels.map(lambda label: word in label.lower().split(" + "))


# ── Small helpers for messy tables ───────────────────────────────────────────


def _one_line(df: pd.DataFrame) -> pd.DataFrame:
    """Column names in these workbooks contain line breaks and double spaces."""
    return df.set_axis([" ".join(str(column).split()) for column in df.columns], axis=1)


def _date(values) -> pd.Series:
    dates = pd.to_datetime(pd.Series(values), errors="coerce", utc=True)
    return dates.dt.tz_localize(None).dt.normalize()


def _words(values, title: bool = False) -> pd.Series:
    """Text without stray spaces. A missing value becomes an empty text."""
    text = pd.Series(values).fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    text = text.replace({"nan": "", "N/A": "", "NA": ""})
    return text.where(text != text.str.upper(), text.str.title()) if title else text


def _today(key: str):
    """The date there, for lists that are made fresh for every visitor."""
    return to_local(utc_now(), REGIONS[key].tz).replace(tzinfo=None)


def _join(name: pd.Series, place: pd.Series) -> list[str]:
    return [f"{a} at {b}" if b else a for a, b in zip(name, place, strict=True)]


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
        }

    def _get(self, key: str, url: str | None = None, **kwargs):
        return self._http[key].get(url or URLS[key], **kwargs)

    # Each reader returns the rows and the date the operator puts on the list

    def _miso(self):
        df = pd.DataFrame(self._get("miso").json())
        # "Pending" is a project whose new equipment or new owner waits for approval. It keeps its place in line
        df = df[df["applicationStatus"].str.match("Active|Pending", na=False)]
        df = df.drop_duplicates("projectNumber", keep="last")
        # The size is in the summer column, or for projects still in study in the columns of the last decision point
        size = df["summerNetMW"]
        for columns in (["winterNetMW"], ["dp2ErisMw", "dp2NrisMw"], ["dp1ErisMw", "dp1NrisMw"]):
            size = size.where(size > 0, df[columns].max(axis=1))
        both = (df["fuelType"] == "Hybrid") & df["facilityType"].str.contains("/")  # "Solar/Battery"
        fuel = df["fuelType"].where(~both, df["facilityType"])
        phase = _words(df["studyPhase"])
        return pd.DataFrame(
            {
                "project": _join(_words(df["projectNumber"]), _words(df["poiName"])),
                "technology": fuel.map(technology),
                "capacity_mw": size,
                "state": df["state"],
                "county": df["county"],
                "status": phase.map(lambda text: f"In study, {text.lower()}" if text else "Active"),
                "queue_date": _date(
                    pd.to_datetime(df["queueDate"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
                ),
                "online_date": _date(df["inService"]),
            }
        ), _today("miso")

    def _caiso(self):
        book = pd.ExcelFile(io.BytesIO(self._get("caiso").content))
        top = pd.read_excel(book, "Grid GenerationQueue", header=None, nrows=1)
        run = re.search(r"Report Run Date: (\S+)", " ".join(str(cell) for cell in top.iloc[0]))
        df = _one_line(pd.read_excel(book, "Grid GenerationQueue", header=3))
        df = df[df["Application Status"] == "ACTIVE"]  # the notes below the table have no status
        signed = _words(df["Interconnection Agreement Status"]) == "Executed"
        return pd.DataFrame(
            {
                "project": _words(df["Project Name"]),
                "technology": [technology(*fuels) for fuels in df[["Fuel-1", "Fuel-2", "Fuel-3"]].to_numpy()],
                "capacity_mw": df["Net MWs to Grid"],
                "state": df["State"],
                "county": df["County"],
                "status": signed.map({True: "Agreement signed", False: "In study"}),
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
            return "Study done, no agreement yet" if "FIS Completed" in phase else "In study"

        return pd.DataFrame(
            {
                "project": _words(df["Project Name"]),
                "technology": [technology(*codes) for codes in df[["Fuel", "Technology"]].to_numpy()],
                "capacity_mw": df["Capacity (MW)"],
                "state": "TX",
                "county": df["County"],
                "status": _words(df["GIM Study Phase"]).map(status),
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
                "project": _join(_words(df["Generation Interconnection Number"]), _words(df["Substation or Line"])),
                "technology": [technology(*words) for words in df[["Generation Type", "Fuel Type"]].to_numpy()],
                "capacity_mw": df["Capacity"],
                "state": df["State"],
                "county": df["Nearest Town or County"],
                "status": _words(df["Status"]).map(lambda text: plain.get(text, "In study")),
                "queue_date": _date(df["Request Received"]),
                "online_date": _date(df["Commercial Operation Date"]),
            }
        ), pd.to_datetime(day[0], format="%m/%d/%Y") if day else _today("spp")

    def _nyiso(self):
        book = pd.ExcelFile(io.BytesIO(self._get("nyiso").content))
        sheets = [name for name in book.sheet_names if name.strip() in ("Interconnection Queue", "Cluster Projects")]
        df = pd.concat([_one_line(pd.read_excel(book, name)) for name in sheets], ignore_index=True)
        code = _words(df["Type/ Fuel"])
        stage = pd.to_numeric(df["Project Status #"], errors="coerce")
        # AC and DC are power lines. 14 means the project runs already. Notes below the table have no code
        keep = (code != "") & ~code.isin(["AC", "DC", "L"]) & (stage != 14)
        df, code, stage = df[keep], code[keep], stage[keep]
        both = {"CR": "Solar Storage", "CW": "Wind Storage"}  # New York's codes for a plant with a battery

        def status(number: float) -> str:
            return {10: "Agreement in progress", 11: "Agreement signed", 12: "Under construction"}.get(
                number, "Partly in service" if number in (13, 15) else "In study"
            )

        return pd.DataFrame(
            {
                "project": _words(df["Project Name"]),
                "technology": code.map(lambda text: technology(both.get(text, text))),
                "capacity_mw": df["SP (MW)"],
                "state": df["State"],
                "county": df["County"],
                "status": stage.map(status),
                "queue_date": _date(df["Date of IR"]),
                "online_date": pd.to_datetime(
                    _words(df["Proposed COD"]).str.replace("/", "-"), format="%m-%Y", errors="coerce"
                ),
            }
        ), pd.to_datetime(df["Last Updated Date"], errors="coerce").max()

    def _isone(self):
        page = self._get("isone").text
        page = page[page.find('id="publicqueue"') :]
        plain = lambda cell: html.unescape(re.sub(r"<[^>]+>", "", cell)).strip()
        cells = lambda row, tag: [plain(c) for c in re.findall(rf"<{tag}[^>]*>(.*?)</{tag}>", row, re.S)]
        names = cells(page[: page.find("</thead>")], "th")
        rows = [cells(row, "td") for row in re.findall(r"<tr>(.*?)</tr>", page, re.S)]
        df = pd.DataFrame([row for row in rows if len(row) == len(names)], columns=names)
        df = df[(df["Status"] == "A") & (df["Type"] == "G")]  # active, and a generator, not a power line
        return pd.DataFrame(
            {
                "project": [f"{name} (no. {n})" for name, n in zip(df["Alternative Name"], df["QP"], strict=True)],
                "technology": df["Fuel Type"].map(technology),
                "capacity_mw": df["Net MW"],  # 0 for an existing plant that asks for a capacity right only
                "state": df["ST"],
                "county": df["County"],
                "status": "Active",
                "queue_date": _date(df["Requested"]),
                "online_date": _date(df["Op Date"]),
            }
        ), _today("isone")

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
            df["county"] = _words(df["county"], title=True)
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
        self, iso: str | None = "all", tech: str | None = None, min_mw: float = 0, status: str | None = None
    ) -> pd.DataFrame:
        """Projects in the queues, largest first. Columns: see COLUMNS.

        `tech`: solar, wind, battery, gas, nuclear, hydro, ... "solar" also finds solar with batteries, and
        "hybrid" finds every project that combines two kinds.
        """
        key = region_key(iso)
        if key == "all":
            tables = [result[0] for result in self._read_all(URLS).values() if not isinstance(result, SourceError)]
            if not tables:
                raise SourceError("The grid operators' queue lists", "could not be read")
            df = pd.concat(tables, ignore_index=True)
        elif key in URLS:
            df = self._read(key)[0]
        else:
            raise BadQuestion(NO_LIST.get(key, f"{EVERYWHERE[key].name} has no public queue list in GridPulse"))
        if tech:
            df = df[_matches(df["technology"], tech)]
        if min_mw:
            df = df[df["capacity_mw"] >= float(min_mw)]
        if status:
            df = df[df["status"].str.contains(status.strip(), case=False, regex=False)]
        return df.sort_values(["capacity_mw", "project"], ascending=[False, True]).reset_index(drop=True)

    def coverage(self) -> list[dict]:
        """Which lists were read, how many projects each one has, and its date: iso, projects, as_of, problem."""
        out = []
        for key, result in self._read_all(URLS).items():
            if isinstance(result, SourceError):
                out.append({"iso": key, "projects": 0, "as_of": None, "problem": str(result)})
            else:
                out.append({"iso": key, "projects": len(result[0]), "as_of": f"{result[1]:%Y-%m-%d}", "problem": None})
        return out + [{"iso": "pjm", "projects": 0, "as_of": None, "problem": NO_LIST["pjm"]}]

    @staticmethod
    def stats(df: pd.DataFrame) -> dict:
        """Totals of a table with technology, iso, state and capacity_mw."""
        if df.empty:
            return {
                "total_mw": 0,
                "total_projects": 0,
                "by_technology": [],
                "by_iso": [],
                "by_state": [],
                "sources": [],
            }

        def by(column: str, rows: pd.DataFrame = df) -> list[dict]:
            groups = rows.groupby(column)["capacity_mw"].agg(["sum", "count"]).sort_values("sum", ascending=False)
            return [
                {column: name, "total_mw": round(float(g["sum"])), "projects": int(g["count"])}
                for name, g in groups.iterrows()
            ]

        return {
            "total_mw": round(float(df["capacity_mw"].sum())),
            "total_projects": len(df),
            "by_technology": by("technology"),
            "by_iso": by("iso"),
            "by_state": by("state", df[df["state"].str.len() == 2])[:10],
            "sources": sorted(df["source"].unique()),
        }

    # ── EIA's list of planned power plants ────────────────────────────────

    def planned(self) -> pd.DataFrame:
        """
        Power plants of 1 MW and more that are planned or being built, from EIA Form 860M, largest first.

        Columns: iso, project, technology, capacity_mw, state, status, planned_year, lat, lon, source
        """
        return _planned_cache.get("860m", self._planned)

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
                "technology": df["Technology"].map(technology),
                "capacity_mw": pd.to_numeric(df["Nameplate Capacity (MW)"], errors="coerce"),
                "state": _words(df["Plant State"]),
                "status": _words(df["Status"]).str.extract(r"^\((\w+)\)")[0].map(stages).fillna("Planned"),
                "planned_year": pd.to_numeric(df["Planned Operation Year"], errors="coerce"),
                "lat": pd.to_numeric(df["Latitude"], errors="coerce"),
                "lon": pd.to_numeric(df["Longitude"], errors="coerce"),
                "source": f"EIA Form 860M, {month[1].title()} {month[2]}" if month else "EIA Form 860M",
            }
        ).dropna(subset=["capacity_mw"])  # the notes below the table have no size
        # The list has a row for every generating unit. A plant is one project, and as far along as its largest unit
        out = out.assign(plant=df["Plant ID"]).sort_values("capacity_mw", ascending=False)
        sums = out.groupby(["plant", "technology"])["capacity_mw"].transform("sum")
        out = out.assign(capacity_mw=sums).drop_duplicates(["plant", "technology"]).drop(columns="plant")
        return out.sort_values(["capacity_mw", "project"], ascending=[False, True]).reset_index(drop=True)

    def close(self):
        for client in self._http.values():
            client.close()
