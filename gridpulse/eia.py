"""EIA Open Data API v2 client: hourly demand, generation and exchange for every region, and state prices.

Five habits of this source shape the code:
- It never returns more than 5,000 rows at once, so long questions are read page by page.
- It runs late, and by a different amount for each region and table. Demand is usually 1 to 3 hours old,
  generation by fuel about a day. So "the last 48 hours" means the last 48 hours a region has published.
- Where a reading is missing, it fills in something else, and doesn't say so. See `_stand_ins` and `_filler`.
- In California it counts what batteries take in as demand. See `EIAClient._corrected`.
- In the Midwest today's numbers are on another scale than those of the days before. See `FIRST_COUNT`.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import fuels
from ._cache import Cache
from ._http import Source, SourceError, readable
from ._time import to_local, utc_now
from ._together import together
from .regions import EVERYWHERE, LOWER_48, REGIONS, BadQuestion, demand_level, region_key

EIA_BASE = "https://api.eia.gov/v2"
PAGE = 5000  # EIA's limit for one answer
MAX_ROWS = 60_000  # for one question. Two months of demand in all regions fit in
MAX_HOURS = 24 * 62
RECENT = 72  # hours of demand that are always fetched for all regions at once
IMPOSSIBLE = 1.3  # demand above 1.3 times the region's record is a bad reading, not a peak

# PJM labels the hours of its forecast by their start, and everyone else by their end. EIA passes this on as
# it is. Compared over the year to December 2026, PJM's forecast is 3.4% off as published and 2.5% off one hour
# later, and later was better in each of the 13 months. No other region that can be compared shows this.
LABELLED_BY_START = ("pjm",)

# Until the next morning, EIA shows the Midwest's demand as its operator counts it. Then come the final numbers, which
# are lower: by 2.2% on average over the 39 days to December 24, 2026, and by 1.5 to 3.1% on each of them, compared with
# the operator's daily reports. Without this, every day would look busier than the one before.
FIRST_COUNT = {"miso": 1.022}

# The fuels in EIA's numbers by state, and GridPulse's codes for them
STATE_FUELS = {"COW": "COL", "NG": "NG", "NUC": "NUC", "HYC": "WAT", "WND": "WND", "SUN": "SUN", "GEO": "GEO"}
STATE_FUELS |= {"BIO": "BIO", "PET": "OIL"}

# What EIA calls "Other" is something definite in two regions. In California it is batteries: 6,305 MW in the hour
# to 6 PM on December 23, 2026, when CAISO had 7,154 MW of batteries and no other. In New England it is wood, waste
# and landfill gas, by comparison with EIA's survey of power plants from June to October 2026.
OTHER_IS = {"caiso": "BAT", "isone": "BIO"}

# Demand as a share of the operator's forecast where the two are far apart, because they don't cover the same area.
# The median of the year to December 2026.
SHARE_OF_FORECAST = {"fpc": 1.31, "psco": 1.27, "spp": 0.91}

# The small utilities outside the 18 regions use an eighth of the country's power. What the sum of the operators'
# forecasts holds for them is usually 89 to 101% of that. From January 22 to February 11, 2026, it was only 71 to 82%,
# because about 13 GW were missing. That made the operators look worse than they are, and only as good as GridPulse.
LEAST_FOR_THE_REST = 0.85

ISO_CODES: dict[str, str] = {key: region.eia for key, region in EVERYWHERE.items()}
_LIMIT_MW = {key: region.record_mw * IMPOSSIBLE for key, region in EVERYWHERE.items()}
DEMAND, FORECAST = "Demand", "Day-ahead demand forecast"  # what EIA calls them
HOUR = pd.Timedelta(hours=1)
_KEY_OF = {code: key for key, code in ISO_CODES.items()}

_fuel_mix_cache = Cache(ttl=300)
_load_cache = Cache(ttl=300)
_interchange_cache = Cache(ttl=300)
_history_cache = Cache(ttl=1800, keep=12 * 3600)
_retail_cache = Cache(ttl=6 * 3600, keep=7 * 86400)  # a monthly table
log = logging.getLogger("gridpulse")


def _three_in_a_row(values: pd.DataFrame) -> pd.DataFrame:
    """Where a column has the same value for three hours or more."""
    return values.apply(lambda v: v.groupby((v != v.shift()).cumsum()).transform("size") >= 3)


def _alone(mw: pd.DataFrame) -> pd.DataFrame:
    """
    Single hours a third above or below the hours beside them. The Tennessee Valley once "jumped" from 17,594 to
    44,377 MW and back.
    """
    before, after = mw.shift(1), mw.shift(-1)
    return (mw > 1.35 * np.fmax(before, after)) | (mw < np.fmin(before, after) / 1.35)


def _possible(mw: pd.DataFrame) -> pd.DataFrame:
    """
    Without zeros, numbers far above any record, and less than half of what is usual in that region in those days.
    Arizona Public Service once "fell" from 4,818 to 1,705 MW within an hour. No region's demand halves on its own.
    """
    mw = mw.where((mw > 0) & (mw <= [_LIMIT_MW[key] for key in mw]))
    return mw.where(mw >= mw.rolling(168, 1, center=True).median() / 2)


def _stand_ins(mw: pd.DataFrame, forecast: pd.DataFrame) -> pd.DataFrame:
    """
    Hours in which EIA shows something else as demand until the reading arrives, 15 minutes to two hours later:

    - The operator's forecast. The Great Plains once "fell" from 45,435 to 37,534 MW that way.
    - In the hours after midnight, when the new forecast isn't out: the hour before, or the same hour of the day
      before. On Christmas 2026 the Midwest had 80,518 MW twice and then 73,748, and used 79,030 and 77,648.

    A reading can also hit the forecast by chance, in Montana every third day. It counts as one if it isn't among
    the newest six, if the hours beside it are different from their forecasts, and if it fits them within 3%.
    """
    before, after = mw.shift(1), mw.shift(-1)
    newest = mw.notna()[::-1].cumsum()[::-1] <= 6
    fits = (mw / ((before + after) / 2) - 1).abs() <= 0.03
    by_chance = fits & ~newest & ~before.eq(forecast.shift(1)) & ~after.eq(forecast.shift(-1))
    return (mw.eq(forecast) & ~by_chance) | (newest & (mw.eq(before) | mw.eq(mw.shift(24))))


def _filler(mw: pd.DataFrame) -> pd.DataFrame:
    """
    Which hours of demand EIA has made up:

    - Three hours or more with the same number. In March 2026 the Great Plains stood at 32,864 MW for eleven days.
    - Three hours or more on a straight line between two readings.
    - Three hours or more that repeat the day before.
    - Single hours that are far from the ones beside them.
    """
    line = (mw.shift(1) - 2 * mw + mw.shift(-1)).abs() <= 1
    copied = mw.eq(mw.shift(24))
    return _three_in_a_row(mw) | (line & _three_in_a_row(line)) | (copied & _three_in_a_row(copied)) | _alone(mw)


def _best_guess(mw: pd.DataFrame, forecast: pd.DataFrame) -> pd.DataFrame:
    """
    Demand where a reading is missing, for the total of the Lower 48. The first of these that is there:

    - The middle between the hours beside it.
    - The operator's forecast, put right by how far it was off in the last hours, or by how far it usually is off.
    - The same hour of the last day that has a reading, put right in the same way.
    """
    guess = (mw.shift(1) + mw.shift(-1)) / 2
    last_day = mw.groupby(mw.index.hour).ffill().shift(24)
    for pattern, usual in ((forecast, SHARE_OF_FORECAST), (last_day, {})):
        share = mw / pattern
        share = share.ffill(limit=6).fillna(share.median()).fillna(usual).fillna(1)
        guess = guess.fillna(pattern * share)
    return guess


def _midwests_midnight() -> pd.Timestamp:
    """When the day began in the Midwest, whose operator keeps Eastern Standard Time all year."""
    return (pd.Timestamp(utc_now()) - 5 * HOUR).normalize() + 5 * HOUR


def _real_generation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generation without the hours that aren't readings:

    - Every fuel repeats the hour before, or the same hour of the day before. EIA fills missing hours and days in
      that way. From June 2 to 8, 2026, PJM had the numbers of June 1 every day.
    - All fuels together are nothing, or far from the hours beside. New England once "fell" from 13,695 MW to 0.
    """
    kept = []
    for _, rows in df.groupby("iso"):
        mw = rows.pivot(index="datetime", columns="fueltype", values="value").asfreq("h")
        total = mw.sum(axis=1, min_count=1)
        as_before, as_yesterday = (
            total.notna() & (mw.eq(past) | (mw.isna() & past.isna())).all(axis=1)
            for past in (mw.shift(1), mw.shift(24))
        )
        mix = (~as_before).cumsum()  # one number for all hours in a row that have the same mix
        frozen = mix.groupby(mix).transform("size") >= 3  # in a longer run the first hour isn't a reading either
        made_up = as_before | as_yesterday | frozen | (total <= 0) | _alone(total.to_frame())[0]
        kept.append(rows[~rows["datetime"].isin(mw.index[made_up])])
    return pd.concat(kept) if kept else df


def _by_fuel(raw: pd.DataFrame, by: str) -> pd.DataFrame:
    """EIA's generation in thousands of MWh as columns `by`, fuel_code and mwh, with "Other" for what is left."""
    rows = raw.assign(mwh=pd.to_numeric(raw["generation"], errors="coerce") * 1000)
    wide = rows.pivot_table(index=by, columns="fueltypeid", values="mwh", aggfunc="sum").fillna(0)
    known = wide.reindex(columns=list(STATE_FUELS), fill_value=0).rename(columns=STATE_FUELS)
    # What EIA doesn't publish by fuel ends up here, and what is pumped uphill can make it negative
    known["OTH"] = (wide["ALL"] - known.sum(axis=1)).clip(lower=0)
    # Without the total of a month, a sum over the year would be wrong. In 2026 that was so for Washington, D.C.
    totals = rows[(rows["fueltypeid"] == "ALL") & rows["mwh"].notna()].groupby(by)["period"].nunique()
    known = known[totals.reindex(known.index) == (rows["period"].nunique() if by == "location" else 1)]
    return known.melt(ignore_index=False, var_name="fuel_code", value_name="mwh").reset_index()


class EIAClient(Source):
    """Wraps the EIA v2 electricity endpoints."""

    name = "EIA"

    def __init__(self, api_key: str, california: Callable[[dt.datetime, dt.datetime], pd.Series] | None = None):
        """
        `california` gives that state's hourly demand between two times: `CAISOClient().demand`. Without it, demand
        in California and in the Lower 48 is what EIA says.
        """
        # The key travels as a header. In the address it would show up in logs and error messages.
        super().__init__(timeout=20, headers={"X-Api-Key": api_key}, follow_redirects=False)
        self._california = california

    # ── Asking ────────────────────────────────────────────────────────────

    def _get(self, endpoint: str, params: dict) -> dict:
        try:
            return readable(self.name, lambda: self._http.get(f"{EIA_BASE}{endpoint}", params=params).json())()
        except SourceError as error:
            if error.status == 403:
                raise SourceError("EIA", "refused the request. Check EIA_API_KEY in .env", 403) from None
            raise

    def _rows(self, endpoint: str, params: dict) -> pd.DataFrame:
        """Every row of a question, page by page."""

        def page(offset: int) -> dict:
            return self._get(endpoint, {**params, "length": PAGE, "offset": offset}).get("response", {})

        first = page(0)
        rows, total = list(first.get("data", [])), int(first.get("total") or 0)
        if total > MAX_ROWS:
            raise BadQuestion(f"EIA has {total:,} rows for that. Ask for less time or for one region")
        offsets = range(PAGE, total, PAGE)
        if offsets:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for more in pool.map(page, offsets):
                    rows += more.get("data", [])
        return pd.DataFrame(rows).drop_duplicates() if rows else pd.DataFrame()

    def _hourly(
        self, endpoint: str, regions: list[str], facet: str, start: str, end: str | None, extra: dict | None = None
    ) -> pd.DataFrame:
        """Rows with datetime, iso, value and `facet`. Missing readings are left out, never turned into 0."""
        params = {
            "frequency": "hourly",
            "data[0]": "value",
            "start": start,
            **({"end": end} if end else {}),
            **{f"facets[respondent][{i}]": ISO_CODES[key] for i, key in enumerate(regions)},
            # A full sort order, so that no row is skipped or repeated between two pages
            "sort[0][column]": "period",
            "sort[0][direction]": "desc",
            "sort[1][column]": "respondent",
            "sort[1][direction]": "asc",
            "sort[2][column]": facet,
            "sort[2][direction]": "asc",
            **(extra or {}),
        }
        raw = self._rows(endpoint, params)
        if raw.empty:  # with the right types, or joining it to another table would turn its numbers into objects
            types = {"datetime": "datetime64[ns]", "iso": str, "value": float, facet: str}
            return pd.DataFrame({name: pd.Series(dtype=kind) for name, kind in types.items()})
        out = pd.DataFrame(
            {
                "datetime": pd.to_datetime(raw["period"]),
                "iso": raw["respondent"].map(_KEY_OF),
                "value": pd.to_numeric(raw["value"], errors="coerce").astype(float),
                facet: raw["type-name" if facet == "type" else facet],
            }
        )
        # A number that is corrected while the pages are read can come twice
        return out.dropna().drop_duplicates(["datetime", "iso", facet]).reset_index(drop=True)

    def _latest(
        self,
        fetch,
        regions: list[str],
        hours: int,
        start: str | None,
        end: str | None,
        usual_lag: int,
        counts,
        never_late: tuple[str, ...] = (),
    ) -> pd.DataFrame:
        """The last `hours` hours each region has published up to `end`, or everything from `start` if that is given.

        `counts` says which rows are readings, because demand tables also hold forecasts for later hours.
        """
        last = pd.Timestamp(end or utc_now())
        if start:
            if pd.Timestamp(start) > last:
                raise BadQuestion("The start has to be before the end, and not in the future")
            return fetch(regions, start, end)
        ask = lambda which, lag: fetch(which, f"{last - dt.timedelta(hours=hours + lag):%Y-%m-%dT%H}", end)
        df = ask(regions, usual_lag)
        late = [key for key in regions if key not in {*df.loc[counts(df), "iso"], *never_late}]
        if late:  # some regions fall days behind now and then
            df = pd.concat([df[~df["iso"].isin(late)], ask(late, 240)], ignore_index=True)
        return df if df.empty else self._last_hours(df, counts(df), hours)

    @staticmethod
    def _last_hours(df: pd.DataFrame, readings: pd.Series, hours: int) -> pd.DataFrame:
        newest = df["datetime"].where(readings).groupby(df["iso"]).transform("max")
        return df[df["datetime"] > newest - pd.Timedelta(hours=hours)]

    # ── Demand ────────────────────────────────────────────────────────────

    def load(self, iso: str = "all", start: str | None = None, end: str | None = None, hours: int = 48) -> pd.DataFrame:
        """
        Hourly demand, and each operator's own day-ahead forecast of it. `iso` is a region, "all" for the
        18 regions, or "us48" for EIA's total of the Lower 48 states.

        Columns: datetime, iso, type ('Demand' or 'Day-ahead demand forecast'), mw. Newest first.
        Each time is the end of its hour. Forecast rows run on past the newest demand.
        """
        key, hours = region_key(iso), max(1, min(int(hours), MAX_HOURS))
        regions = list(REGIONS) if key == "all" else [key]
        if start or end or hours > RECENT:
            return _load_cache.get((key, hours, start, end), lambda: self._demand(regions, hours, start, end))
        # EIA corrects its newest hours all the time. With one copy for every short question, the cards, the charts
        # and the agent always say the same.
        df = _load_cache.get("recent", lambda: self._demand(list(EVERYWHERE), RECENT))
        df = df[df["iso"].isin(regions)]
        return self._last_hours(df, df["type"] == DEMAND, hours).reset_index(drop=True)

    def _demand(self, regions: list[str], hours: int, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        # California's operator is minutes behind and never days. If it has nothing, its site is down
        never_late = ("caiso",) if self._california else ()
        df = self._latest(self._in_pieces, regions, hours, start, end, 6, lambda d: d["type"] == DEMAND, never_late)
        df = df.rename(columns={"value": "mw"})[["datetime", "iso", "type", "mw"]]
        return df.sort_values(["datetime", "iso", "type"], ascending=[False, True, True]).reset_index(drop=True)

    def _in_pieces(self, regions: list[str], since: str, until: str | None) -> pd.DataFrame:
        """
        `_corrected`, for no more hours at a time than fit into `MAX_ROWS`, with two rows for each. Every piece begins
        a day early, to see which hours only repeat the day before.
        """
        day, ahead = 25, 48  # hours. Forecasts run on past the newest demand
        most = MAX_ROWS // (2 * len(EVERYWHERE if "us48" in regions else regions)) - day - ahead
        starts = pd.date_range(pd.Timestamp(since), pd.Timestamp(until or utc_now()), freq=f"{most}h")
        pieces = []
        for first, following in zip(starts, [*starts[1:], pd.Timestamp.max], strict=True):
            last = until if first == starts[-1] else f"{following - HOUR:%Y-%m-%dT%H}"
            df = self._corrected(regions, f"{first - day * HOUR:%Y-%m-%dT%H}", last)
            pieces.append(df[(df["datetime"] >= first) & (df["datetime"] < following)])
        return pd.concat(pieces, ignore_index=True)

    def _corrected(self, regions: list[str], since: str, until: str | None) -> pd.DataFrame:
        """
        Demand and the operators' forecasts of it, without what isn't a reading, and with four things put right:

        - Demand in California comes from its own grid operator. EIA's includes what batteries take in there.
        - PJM's forecast moves to the hour it is for. See `LABELLED_BY_START`.
        - The Midwest's newest readings are put on the scale of its final ones. See `FIRST_COUNT`.
        - The total of the Lower 48 fits the regions. EIA adds up all utilities, so what is wrong in one of them is
          wrong in the total too, and is taken out by the same amount. For what belongs there instead, see
          `_best_guess`. An hour in which a region has not even that is left out. So is the sum of the forecasts
          where some of them are missing.
        """
        nation = bool(self._california) and "us48" in regions
        read = list(EVERYWHERE) if nation else regions
        # One file each morning brings the Midwest's final numbers for yesterday and the operator's forecast for today.
        # So the first hour of today shows whether yesterday is final. A question that ends before it looks there, too
        midnight, asked = _midwests_midnight(), until
        if until and midnight - 24 * HOUR < pd.Timestamp(until) <= midnight and FIRST_COUNT.keys() & set(read):
            until = f"{midnight + HOUR:%Y-%m-%dT%H}"
        raw = self._hourly(
            "/electricity/rto/region-data/data/",
            read,
            "type",
            since,
            until,
            {"facets[type][0]": "D", "facets[type][1]": "DF"},
        )
        if raw.empty:
            return raw
        own = self._californias(since, until) if "caiso" in set(raw["iso"]) else None
        times = raw["datetime"] if own is None or own.empty else pd.concat([raw["datetime"], own.index.to_series()])
        every = pd.date_range(times.min(), times.max() + HOUR, freq="h", name="datetime")
        wide = lambda kind: raw[raw["type"] == kind].pivot(index="datetime", columns="iso", values="value")
        at_eia, planned = (wide(kind).reindex(index=every, columns=raw["iso"].unique()) for kind in (DEMAND, FORECAST))

        mw = _possible(at_eia).mask(_stand_ins(at_eia, planned))
        mw = mw.mask(_filler(mw))
        with_charging = mw.get("caiso")
        if own is not None:
            mw["caiso"] = own.reindex(every)
        forecast = _possible(planned)
        for key in forecast.columns.intersection(LABELLED_BY_START):
            forecast[key] = forecast[key].shift(1)
        for key in mw.columns.intersection(FIRST_COUNT):
            final = midnight if forecast.loc[forecast.index > midnight, key].notna().any() else midnight - 24 * HOUR
            mw[key] = mw[key].where(mw.index <= final, mw[key] / FIRST_COUNT[key])
        if nation and "us48" in mw:
            parts = mw.columns.drop("us48")
            right = mw[parts].fillna(_best_guess(mw[parts], forecast[parts]))
            if own is not None:
                right["caiso"] = right["caiso"].fillna(with_charging)  # rather 2% too much than no total
            mw["us48"] -= (at_eia[parts].fillna(0) - right).sum(axis=1, skipna=False)
            forecast["us48"] += (forecast[parts] - planned[parts]).sum(axis=1)
            # In every fifth hour of 2026 one of the forecasts was missing, and the sum was 6% too low on average
            forecast["us48"] = forecast["us48"].where(forecast[parts].notna().all(axis=1))
        self._wait_for_the_rest(mw, forecast, planned)
        if nation and "us48" in mw:
            rest = lambda table: table["us48"] - table[parts].sum(axis=1, skipna=False)
            reached = (rest(forecast) / rest(mw)).rolling(24, min_periods=6).median().ffill()
            forecast["us48"] = forecast["us48"].mask(reached < LEAST_FOR_THE_REST)

        rows = [
            table[table.columns.intersection(regions)]
            .melt(ignore_index=False, var_name="iso", value_name="value")
            .assign(type=kind)
            for kind, table in ((DEMAND, mw), (FORECAST, forecast))
        ]
        found = pd.concat(rows).dropna().reset_index()
        return found if asked == until else found[found["datetime"] <= pd.Timestamp(asked)]

    def _californias(self, since: str, until: str | None) -> pd.Series | None:
        """
        Demand in California from its own grid operator. None if nobody asks it, and empty if it doesn't answer in
        time, because all other regions wait for it.
        """
        if not self._california:
            return None
        first, last = pd.Timestamp(since), pd.Timestamp(until or utc_now())
        found, failed = together({"it": lambda: self._california(first, last)}, 5 + (last - first).days / 2)
        if failed:
            log.warning("California's demand is left out: %s", failed["it"])
        return found.get("it", pd.Series(dtype=float, index=pd.DatetimeIndex([])))

    @staticmethod
    def _wait_for_the_rest(mw: pd.DataFrame, forecast: pd.DataFrame, planned: pd.DataFrame) -> None:
        """
        Takes out what EIA shows although it isn't complete yet:

        - Demand of the Lower 48 in the last two hours. Some utilities report late.
        - The forecast of the Lower 48 from the hour on at which it collapses. The eastern utilities publish theirs
          one day at a time, in the hours after midnight, and until then the sum holds only the others.
        - PJM's forecast for the first hour of a day whose other hours aren't out yet. EIA shows an old number there.
        """
        now = pd.Timestamp(utc_now())
        if "us48" in mw:
            mw.loc[mw.index > now - 2 * HOUR, "us48"] = np.nan
            falls = (planned["us48"] < 0.8 * planned["us48"].shift()) & (mw.index > now - 6 * HOUR)
            forecast.loc[falls.cummax(), "us48"] = np.nan
        for key in forecast.columns.intersection(LABELLED_BY_START):
            last = forecast[key].last_valid_index()
            # The hour from midnight to 1 AM, and not one that someone asks about later
            if last is not None and last > now - 6 * HOUR and to_local(last, LOWER_48.tz).hour == 1:
                forecast.loc[last, key] = np.nan

    def demand_history(self, days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Hourly demand in MW over the last `days` days, and the operators' own forecasts of it, for GridPulse's forecast.
        Two tables with one row per hour, one column per region and one ("us48") for the Lower 48 states. Missing and
        impossible readings are empty.
        """

        def fetch():
            df = self._demand(list(EVERYWHERE), 24 * days, f"{utc_now() - dt.timedelta(days=days):%Y-%m-%dT%H}")
            wide = lambda kind: df[df["type"] == kind].pivot(index="datetime", columns="iso", values="mw")
            return wide(DEMAND), wide(FORECAST)

        return _history_cache.get(days, fetch)

    # ── Generation ────────────────────────────────────────────────────────

    def fuel_mix(
        self, iso: str = "all", start: str | None = None, end: str | None = None, hours: int = 48
    ) -> pd.DataFrame:
        """
        Hourly generation by fuel. Usually about a day behind, so use `GridPulse.generation_now` for "now".

        Columns: datetime, iso, fuel, fuel_code, mwh, is_renewable, source. Newest first.
        """
        key, hours = region_key(iso), max(1, min(int(hours), MAX_HOURS))
        regions = list(REGIONS) if key == "all" else [key]

        def fetch(regions, since, until):
            df = self._hourly("/electricity/rto/fuel-type-data/data/", regions, "fueltype", since, until)
            df = _real_generation(df[df["value"].abs() <= df["iso"].map(_LIMIT_MW)])
            other = df["fueltype"].isin(["OTH", "UNK"])
            return df.assign(fueltype=df["iso"].map(OTHER_IS).where(other).fillna(df["fueltype"]))

        def build():
            counts = lambda d: d["value"].notna()
            # A day more than asked for, to see which hours only repeat the day before
            df = self._latest(fetch, regions, hours if start else hours + 25, start, end, 48, counts)
            if df.empty:
                return pd.DataFrame(columns=fuels.COLUMNS)
            df = df if start else self._last_hours(df, counts(df), hours)
            df = fuels.table(df.rename(columns={"value": "mwh", "fueltype": "fuel_code"}), "EIA hourly")
            return df.sort_values(["datetime", "iso", "fuel"], ascending=[False, True, True]).reset_index(drop=True)

        return _fuel_mix_cache.get((key, hours, start, end), build)

    # ── Exchange between regions ──────────────────────────────────────────

    def interchange(self, iso: str = "all", hours: int = 24) -> pd.DataFrame:
        """Hourly flow from one balancing authority to another. Columns: datetime, from_iso, to_iso, mw."""
        key = region_key(iso)

        def build():
            params = {
                "frequency": "hourly",
                "data[0]": "value",
                "start": f"{utc_now() - dt.timedelta(hours=min(int(hours), 168) + 48):%Y-%m-%dT%H}",
                "sort[0][column]": "period",
                "sort[0][direction]": "desc",
                "sort[1][column]": "fromba",
                "sort[1][direction]": "asc",
                "sort[2][column]": "toba",
                "sort[2][direction]": "asc",
                **{
                    f"facets[fromba][{i}]": code
                    for i, code in enumerate([r.eia for r in REGIONS.values()] if key == "all" else [ISO_CODES[key]])
                },
            }
            raw = self._rows("/electricity/rto/interchange-data/data/", params)
            if raw.empty:
                return raw
            df = pd.DataFrame(
                {
                    "datetime": pd.to_datetime(raw["period"]),
                    "from_iso": raw["fromba"].map(_KEY_OF).fillna(raw["fromba"].str.lower()),
                    "to_iso": raw["toba"].map(_KEY_OF).fillna(raw["toba"].str.lower()),
                    "mw": pd.to_numeric(raw["value"], errors="coerce"),
                }
            ).dropna()
            df = df[df["datetime"] > df["datetime"].max() - pd.Timedelta(hours=hours)]
            return df.sort_values(["datetime", "from_iso", "to_iso"], ascending=[False, True, True]).reset_index(
                drop=True
            )

        return _interchange_cache.get((key, hours), build)

    # ── Demand against the record ─────────────────────────────────────────

    def total_demand(self) -> dict:
        """Demand of the Lower 48 states in the newest complete hour: datetime, mw, percent_of_record."""
        df = self.load(iso="us48", hours=6)
        demand = df[df["type"] == DEMAND]
        if demand.empty:
            return {}
        row = demand.iloc[0]
        return {
            "datetime": row["datetime"],
            "mw": float(row["mw"]),
            "percent_of_record": round(float(row["mw"]) / EVERYWHERE["us48"].record_mw * 100, 1),
        }

    def grid_stress(self) -> pd.DataFrame:
        """
        The newest demand of each region as a share of its record.

        Columns: iso, datetime, current_mw, peak_mw, stress_pct, stress_level. Highest share first.
        """
        df = self.load(hours=6)
        demand = df[df["type"] == DEMAND]
        if demand.empty:
            return pd.DataFrame()
        now = demand.sort_values("datetime").groupby("iso").tail(1)
        out = pd.DataFrame({"iso": now["iso"], "datetime": now["datetime"], "current_mw": now["mw"]})
        out["peak_mw"] = out["iso"].map({key: region.record_mw for key, region in EVERYWHERE.items()})
        out["stress_pct"] = (out["current_mw"] / out["peak_mw"] * 100).round(1)
        out["stress_level"] = out["stress_pct"].map(demand_level)
        return out.sort_values("stress_pct", ascending=False).reset_index(drop=True)

    # ── State prices ──────────────────────────────────────────────────────

    def state_retail_prices(self, sector: str = "industrial") -> pd.DataFrame:
        """
        What customers paid for electricity in each state, by month, about two months behind.

        `sector`: 'industrial', 'commercial', 'residential' or 'all sectors'.
        Columns: state, state_name, price_cents_kwh, period, avg_12m_cents_kwh, delta_pct, year_before_cents_kwh,
        bill_usd_month, use_kwh_month
        where delta_pct compares the newest month with the 12 months before it, and the last two are what an average
        customer paid and used in a month, over the newest 12. A low price doesn't mean a low bill: homes in Oklahoma
        pay less per kWh than in Colorado, use much more, and end up with the higher bill. "US" is the whole country.
        """
        sector_id = {"industrial": "IND", "commercial": "COM", "residential": "RES", "all sectors": "ALL"}.get(
            sector.strip().lower()
        )
        if not sector_id:
            raise BadQuestion(f"Unknown sector '{sector}'. Choose industrial, commercial, residential or all sectors")

        def build():
            raw = self._rows(
                "/electricity/retail-sales/data/",
                {
                    "frequency": "monthly",
                    "data[0]": "price",
                    "data[1]": "customers",
                    "data[2]": "sales",
                    "data[3]": "revenue",
                    "facets[sectorid][0]": sector_id,
                    "start": f"{utc_now() - dt.timedelta(days=30 * 18):%Y-%m}",
                    "sort[0][column]": "period",
                    "sort[0][direction]": "desc",
                    "sort[1][column]": "stateid",
                    "sort[1][direction]": "asc",
                },
            )
            if raw.empty:
                return raw
            for name in ("price", "customers", "sales", "revenue"):
                raw[name] = pd.to_numeric(raw.get(name), errors="coerce")
            raw["bill"], raw["use"] = (raw[name] * 1e6 / raw["customers"] for name in ("revenue", "sales"))  # millions
            states = raw[raw["stateid"].str.fullmatch(r"[A-Z]{2}")].dropna(subset=["price"])
            out = []
            for state, months in states.groupby("stateid"):
                months = months.sort_values("period", ascending=False)
                newest, before = months.iloc[0], months.iloc[1:13]["price"]
                average = float(before.mean()) if len(before) >= 6 else None
                year, last = months.set_index("period")["price"], f"{pd.Period(newest['period']) - 12}"
                out.append(
                    {
                        "state": state,
                        "state_name": "United States" if state == "US" else newest["stateDescription"],
                        "price_cents_kwh": round(float(newest["price"]), 2),
                        "period": newest["period"],
                        "avg_12m_cents_kwh": round(average, 3) if average else None,
                        "delta_pct": round((float(newest["price"]) / average - 1) * 100, 1) if average else None,
                        "year_before_cents_kwh": round(float(year[last]), 2) if last in year else None,
                        "bill_usd_month": round(months.iloc[:12]["bill"].mean(), 2),
                        "use_kwh_month": round(months.iloc[:12]["use"].mean()) if months["use"].notna().any() else None,
                    }
                )
            return pd.DataFrame(out)

        return _retail_cache.get(sector_id, build)

    def demand_by_year(self, iso: str) -> pd.DataFrame:
        """
        How much power one region used in every year since 2019, from EIA's daily totals. A year that isn't over is
        compared with the same days of the year before.

        Columns: year, last_day, twh, change_pct
        """
        key = region_key(iso)

        def build():
            raw = self._rows(
                "/electricity/rto/daily-region-data/data/",
                {
                    "frequency": "daily",
                    "data[0]": "value",
                    "facets[type][0]": "D",
                    "facets[respondent][0]": ISO_CODES[key],
                    "facets[timezone][0]": "Eastern",
                    "start": "2019-01-01",
                    "sort[0][column]": "period",
                    "sort[0][direction]": "desc",
                },
            )
            if raw.empty:
                return raw
            twh = pd.to_numeric(raw["value"], errors="coerce") / 1e6
            twh = twh.set_axis(pd.to_datetime(raw["period"])).dropna().sort_index()
            twh = twh[twh.index.date < to_local(utc_now(), "America/New_York").date()]  # today isn't over
            rows = []
            for year, days in twh.groupby(twh.index.year):
                last = days.index[-1]
                before = twh[(twh.index.year == year - 1) & (twh.index <= last - pd.DateOffset(years=1))].sum()
                change = round((days.sum() / before - 1) * 100, 1) if before else None
                rows.append({"year": year, "last_day": last, "twh": round(days.sum(), 1), "change_pct": change})
            return pd.DataFrame(rows)

        return _retail_cache.get(f"demand by year {key}", build)

    def state_generation(self) -> pd.DataFrame:
        """
        What the power plants in each state ran on over the newest 12 months, about two months behind. Panels on roofs
        are left out, because EIA only estimates them.

        The columns of every generation table, see `fuels.table`, with the state in `iso`, the last month in `datetime`
        and the energy of all 12 months in `mwh`. "US" is the whole country.
        """

        def build():
            start = f"{utc_now() - dt.timedelta(days=30 * 16):%Y-%m}"
            raw = self._power_plants(frequency="monthly", start=start)
            if raw.empty:
                return raw
            rows = raw[raw["location"].str.fullmatch(r"[A-Z]{2}") & (raw["location"] != "PR")]
            newest = sorted(rows["period"].unique())[-12:]
            made = _by_fuel(rows[rows["period"].isin(newest)], "location").assign(datetime=pd.Timestamp(newest[-1]))
            return fuels.table(made.rename(columns={"location": "iso"}), "EIA, 12 months")

        return _retail_cache.get("generation", build)

    def generation_by_year(self, state: str) -> pd.DataFrame:
        """
        What the power plants in one state ran on in every full year since 2001, or in the whole country for "US". The
        columns of `state_generation`, with the last day of the year in `datetime`.
        """

        def build():
            raw = self._power_plants(frequency="annual", start="2001", **{"facets[location][0]": state})
            if raw.empty:
                return raw
            made = _by_fuel(raw, "period")
            return fuels.table(
                made.assign(iso=state, datetime=pd.to_datetime(made["period"] + "-12-31")), "EIA, a year"
            )

        return _retail_cache.get(f"by year {state}", build)

    def _power_plants(self, **asked) -> pd.DataFrame:
        """EIA's generation by state and fuel, for months or for years."""
        return self._rows(
            "/electricity/electric-power-operational-data/data/",
            {
                "data[0]": "generation",
                "facets[sectorid][0]": "99",  # all sectors
                **{f"facets[fueltypeid][{n}]": code for n, code in enumerate(("ALL", *STATE_FUELS))},
                "sort[0][column]": "period",
                "sort[0][direction]": "desc",
                "sort[1][column]": "location",
                "sort[1][direction]": "asc",
                "sort[2][column]": "fueltypeid",
                "sort[2][direction]": "asc",
                **asked,
            },
        )
