"""FastAPI web app for the GridPulse dashboard."""

import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

ROOT = Path(__file__).parent

# ── News feed cache (1-hour TTL) ─────────────────────────────────────────────
_news_cache: dict = {"data": [], "ts": 0.0}

# ── PJM endpoint cache (15s TTL) — non-member rate limit: 6 req/min ──────────
_pjm_lmp_cache: dict = {"data": None, "ts": 0.0}
_PJM_CACHE_TTL = 15  # seconds

# ── Live-ops response cache (60s TTL) ────────────────────────────────────────
# Caches the full /api/live-ops JSON so page reloads within 60s are instant.
_live_ops_cache: dict = {"data": None, "ts": 0.0}
_LIVE_OPS_CACHE_TTL = 60  # seconds

# ── Congestion forecast response cache (5-min TTL) ───────────────────────────
# Congestion forecast makes 7 weather API calls + 1 EIA call — expensive.
# Cache the result so cold-start only blocks the first requester.
_congestion_cache: dict = {}          # key: hours → {"data": [...], "ts": float}
_CONGESTION_CACHE_TTL = 300           # 5 minutes

# Grid/power news + energy-markets news feeds (primary + fallback)
_NEWS_FEEDS = {
    "grid": [
        ("https://www.utilitydive.com/feeds/news/", "Utility Dive"),
        ("https://www.powermag.com/feed/", "Power Magazine"),
    ],
    "markets": [
        ("https://www.eia.gov/rss/todayinenergy.xml", "EIA Today in Energy"),
        ("https://feeds.reuters.com/reuters/USenergyNews", "Reuters Energy"),
    ],
}


def create_app(gp=None):
    app = FastAPI(title="GridPulse", version="0.1.0")
    app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")
    templates = Jinja2Templates(directory=str(ROOT / "templates"))

    if gp is None:
        sys.path.insert(0, str(ROOT.parent))
        from gridpulse.client import GridPulse
        gp = GridPulse()

    # ── Startup cache warm-up ─────────────────────────────────────────────────
    # Fire all heavy EIA+LMP calls in background threads immediately on start.
    # By the time the first browser request arrives, caches are already warm.
    import threading as _threading
    def _warm_all_caches():
        import concurrent.futures as _cf2
        jobs = [
            # EIA — heavy, ~60s each, MUST be cached before first user load
            gp._eia.grid_stress,
            gp.renewable_summary,
            lambda: gp.fuel_mix(hours=2),    # live-ops CO2 intensity
            lambda: gp.fuel_mix(hours=4),    # renewable-summary chart
            lambda: gp.fuel_mix(hours=48),   # /api/fuel-mix main chart
            lambda: gp.load(hours=168),      # /api/load demand chart
            # Direct ISO APIs — fast (1-5s), but warm their caches too
            lambda: gp.lmp(iso="nyiso"),
            lambda: gp.lmp(iso="caiso"),
            gp._miso.lmp_hubs,
            gp._spp.lmp_hubs,
            gp._bpa.current,
            # Market data
            lambda: gp._market.henry_hub(days=45),
            gp._market.henry_hub_live,
            gp._market.weather,
            # Forecast engine — must be warm before first page load
            gp._forecast.weather_forecast,
            gp._forecast.gas_storage_signal,
            gp._forecast._nws.iso_scores,
            lambda: gp._forecast.congestion_risk_forecast(hours=48),
        ]
        if gp._ercot:
            jobs.append(gp._ercot.lmp)
        if gp._isone:
            jobs.append(gp._isone.lmp)
        if gp._pjm:
            jobs.append(gp._pjm.lmp_zones)
        with _cf2.ThreadPoolExecutor(max_workers=len(jobs)) as _wp:
            futs = [_wp.submit(j) for j in jobs]
            _cf2.wait(futs, timeout=120)
        # Pre-populate the 60s live-ops response cache while all data is warm.
        # First user request will hit cache (0.2s) instead of recomputing (35s).
        try:
            import httpx as _hx
            _hx.get("http://127.0.0.1:8000/api/live-ops", timeout=30)
        except Exception:
            pass
    _threading.Thread(target=_warm_all_caches, daemon=True).start()

    @app.get("/")
    def index(request: Request):
        return templates.TemplateResponse(request, "index.html")

    @app.get("/api/fuel-mix")
    def fuel_mix(iso: str = "all", hours: int = 48):
        try:
            df = gp.fuel_mix(iso=iso, hours=hours)
            if df.empty:
                return JSONResponse([])
            df["datetime"] = df["datetime"].dt.strftime("%Y-%m-%dT%H:%M:%S")
            return JSONResponse(df.to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/load")
    def load(iso: str = "all", hours: int = 48):
        try:
            df = gp.load(iso=iso, hours=hours)
            if df.empty:
                return JSONResponse([])
            df["datetime"] = df["datetime"].dt.strftime("%Y-%m-%dT%H:%M:%S")
            return JSONResponse(df.to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/load/extended-forecast")
    def load_extended_forecast():
        """
        AI demand forecast from last actual data point through 36 h ahead.

        Model: seasonal_trend_temp_v1
          - Day-of-week × hour-of-day profile (7 days EIA actual, age-weighted)
          - 3-day trend ratio vs same window last week (clamped ±15 %)
          - Population-weighted CDD/HDD temperature scaling:
              primary   — congestion forecast temps (24 h, per-ISO local time)
              secondary — Open-Meteo 72-h forecast (fills hours 25-36)

        Predictions start from (last EIA actual hour + 1 h), so the AI line
        connects directly to the actual demand line with no gap.

        Returns list of {datetime, gw, model, trend, temp_f, temp_scale}.
        """
        try:
            import pandas as pd
            from gridpulse.demand_model import predict as _demand_predict

            # 7 days of EIA actual + forecast for profile building
            df = gp.load(iso="all", hours=168)
            if df.empty:
                return JSONResponse([])

            if not pd.api.types.is_datetime64_any_dtype(df["datetime"]):
                df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

            # Temperature source 1: congestion forecast (24 h, local time per ISO)
            cdf = pd.DataFrame()
            try:
                raw = gp._forecast.congestion_risk_forecast(hours=24)
                if raw is not None and not raw.empty:
                    cdf = raw.copy()
                    if "time" in cdf.columns and not pd.api.types.is_datetime64_any_dtype(cdf["time"]):
                        cdf["time"] = pd.to_datetime(cdf["time"], errors="coerce")
            except Exception:
                pass

            # Temperature source 2: Open-Meteo 72-h forecast — covers hours 25-36
            # and fills the EIA reporting-lag window between actual end and now.
            wdf = pd.DataFrame()
            try:
                raw_wx = gp._forecast.weather_forecast(72)
                if raw_wx is not None and not raw_wx.empty:
                    wdf = raw_wx.copy()
                    if "time" in wdf.columns and not pd.api.types.is_datetime64_any_dtype(wdf["time"]):
                        wdf["time"] = pd.to_datetime(wdf["time"], errors="coerce")
            except Exception:
                pass

            results = _demand_predict(df, cdf, wdf, extend_hours=36)
            return JSONResponse(results)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/renewable-summary")
    def renewable_summary(iso: str = "all"):
        try:
            df = gp.renewable_summary(iso=iso)
            return JSONResponse(df.to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/interchange")
    def interchange(iso: str = "all", hours: int = 24):
        try:
            df = gp.interchange(iso=iso, hours=hours)
            df["datetime"] = df["datetime"].dt.strftime("%Y-%m-%dT%H:%M:%S")
            return JSONResponse(df.to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/queue/stats")
    def queue_stats(tech: str = "", min_mw: float = 0):
        try:
            kwargs = {}
            if tech:
                kwargs["tech"] = tech
            if min_mw > 0:
                kwargs["min_mw"] = min_mw
            stats = gp.queue_stats(**kwargs)
            return JSONResponse(stats)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/lmp")
    def lmp(iso: str = "nyiso"):
        try:
            df = gp.lmp(iso=iso)
            if "datetime" in df.columns:
                df["datetime"] = df["datetime"].dt.strftime("%Y-%m-%dT%H:%M:%S")
            return JSONResponse(df.head(200).to_dict(orient="records"))
        except NotImplementedError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/grid-stress")
    def grid_stress():
        """Current load as % of peak for each ISO — key trading/siting signal."""
        try:
            df = gp._eia.grid_stress()
            # Overlay real ERCOT load/capacity when available (replaces EIA estimate for TX)
            if gp._ercot:
                try:
                    ercot_load = gp._ercot.system_load()
                    if ercot_load and ercot_load.get("load_mw") and ercot_load.get("capacity_mw"):
                        # Replace or augment the EIA ERCOT row with real data
                        idx = df.index[df["iso"] == "ercot"].tolist()
                        real_load = ercot_load["load_mw"]
                        real_cap  = ercot_load["capacity_mw"]
                        stress    = round(real_load / real_cap * 100, 1)
                        level = ("critical" if stress > 90 else
                                 "high"     if stress > 80 else
                                 "moderate" if stress > 70 else "normal")
                        if idx:
                            df.loc[idx[0], "current_mw"] = real_load
                            df.loc[idx[0], "peak_mw"]    = real_cap
                            df.loc[idx[0], "stress_pct"] = stress
                            df.loc[idx[0], "stress_level"] = level
                        else:
                            import pandas as _pd
                            new_row = _pd.DataFrame([{
                                "iso": "ercot", "current_mw": real_load,
                                "peak_mw": real_cap, "stress_pct": stress,
                                "stress_level": level,
                            }])
                            df = _pd.concat([df, new_row], ignore_index=True)
                except Exception:
                    pass
            return JSONResponse(df.to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    # ── Live Grid Operations — unified ISO snapshot ───────────────────────────
    @app.get("/api/live-ops")
    def live_ops():
        """
        Unified live operational snapshot for all ISOs.
        Combines grid stress, renewable %, spot LMP, CO2 intensity, and BPA live data.
        One object per ISO — single call for the Live Grid Operations section.
        """
        global _live_ops_cache
        # Serve cached response if fresh — avoids re-running all EIA+LMP calls
        if (_live_ops_cache["data"] is not None
                and (time.time() - _live_ops_cache["ts"]) < _LIVE_OPS_CACHE_TTL):
            return JSONResponse(_live_ops_cache["data"])

        import logging as _log
        import pandas as _pd
        from concurrent.futures import ThreadPoolExecutor
        _logger = _log.getLogger("gridpulse.live-ops")

        # EPA eGRID emission factors (lbs CO2 / MWh)
        _CO2 = {
            "COL": 2100, "NG": 820, "OIL": 1900, "NUC": 0,
            "WAT": 0, "SUN": 0, "WND": 0, "GEO": 110, "BIO": 200,
            "OTH": 600, "UNK": 600,
        }
        _TOP_NAMES = {"NG":"Natural Gas","COL":"Coal","NUC":"Nuclear",
                      "WAT":"Hydro","SUN":"Solar","WND":"Wind",
                      "GEO":"Geothermal","BIO":"Biomass","OIL":"Oil","OTH":"Other"}

        # Pre-populate result with all known ISOs so LMP data can be added
        # even if grid_stress() hasn't finished (EIA cold-start takes ~60s).
        # grid_stress() fills in current_mw / stress_pct when it completes.
        _ISO_LIST = ["nyiso","caiso","ercot","pjm","miso","isone","spp"]
        result: dict[str, dict] = {
            iso: {
                "iso": iso,
                "current_mw": None, "peak_mw": None,
                "stress_pct": None, "stress_level": "normal",
                "renewable_pct": None, "carbon_free_pct": None,
                "co2_intensity": None, "top_fuel": None,
                "lmp_avg": None, "lmp_source": None,
            }
            for iso in _ISO_LIST
        }

        # ── 1–4. Run ALL external calls concurrently ─────────────────────────
        # EIA grid_stress / renewable_summary / fuel_mix are independent of each
        # other and of the ISO LMP fetches — fire them all at once.
        lmp_jobs = [("nyiso", lambda: gp.lmp(iso="nyiso"), "NYISO day-ahead"),
                    ("caiso", lambda: gp.lmp(iso="caiso"), "CAISO real-time"),
                    ("miso",  lambda: gp._miso.lmp_hubs(), "MISO 5-min"),
                    ("spp",   lambda: gp._spp.lmp_hubs(),  "SPP RTBM 5-min")]
        if gp._ercot:
            lmp_jobs.append(("ercot", lambda: gp._ercot.lmp(), "ERCOT real-time"))
        if gp._isone:
            lmp_jobs.append(("isone", lambda: gp._isone.lmp(), "ISO-NE hourly"))
        if gp._pjm:
            lmp_jobs.append(("pjm", lambda: gp._pjm.lmp_zones(), "PJM real-time"))

        n_workers = len(lmp_jobs) + 5  # +3 EIA calls + BPA + ERCOT system_load
        # Submit all tasks, then wait AT MOST 35s for everything together.
        # Slow EIA threads continue in background and warm the 5-min cache.
        # Never call .result() in a sequential loop — each timeout stacks.
        import concurrent.futures as _cf
        _pool = ThreadPoolExecutor(max_workers=n_workers)
        try:
            f_stress  = _pool.submit(gp._eia.grid_stress)
            f_renew   = _pool.submit(gp.renewable_summary)
            f_fuel    = _pool.submit(lambda: gp.fuel_mix(hours=2))
            f_bpa     = _pool.submit(gp._bpa.current)
            # ERCOT system_load must be concurrent — never called synchronously.
            # When ERCOT times out it retries (15s × 3) = 50s block if called inline.
            f_ercot_load = _pool.submit(gp._ercot.system_load) if gp._ercot else None
            f_lmp     = {iso: _pool.submit(fn) for iso, fn, _ in lmp_jobs}
            lmp_src   = {iso: src for iso, _, src in lmp_jobs}

            all_futures = [f_stress, f_renew, f_fuel, f_bpa] + list(f_lmp.values())
            if f_ercot_load:
                all_futures.append(f_ercot_load)
            # 5s shared deadline — LMPs and BPA complete in <5s when caches are warm.
            # EIA calls (60s) won't finish here; they run in background and populate cache.
            _cf.wait(all_futures, timeout=5)
            # After wait(), call .result(timeout=0) — if the future is not done
            # it raises CancelledError/TimeoutError immediately (no extra waiting).

            def _get(fut, label=""):
                if fut.done():
                    try:
                        return fut.result()
                    except Exception as _e:
                        _logger.warning("%s failed: %s", label, _e)
                else:
                    _logger.debug("%s still running (cache will warm)", label)
                return None

            # Grid stress → build result skeleton
            stress_df = _get(f_stress, "grid_stress")
            if stress_df is not None and not stress_df.empty:
                if f_ercot_load:
                    el = _get(f_ercot_load, "ercot_system_load")
                    if el and el.get("load_mw") and el.get("capacity_mw"):
                        idx = stress_df.index[stress_df["iso"] == "ercot"].tolist()
                        rl, rc = el["load_mw"], el["capacity_mw"]
                        st = round(rl / rc * 100, 1)
                        lv = "critical" if st > 90 else "high" if st > 80 else "moderate" if st > 70 else "normal"
                        if idx:
                            stress_df.loc[idx[0], ["current_mw","peak_mw","stress_pct","stress_level"]] = [rl, rc, st, lv]
                for _, row in stress_df.iterrows():
                    iso = str(row["iso"])
                    result[iso] = {
                        "iso": iso,
                        "current_mw":   round(float(row.get("current_mw", 0) or 0), 0),
                        "peak_mw":      round(float(row.get("peak_mw", 0) or 0), 0),
                        "stress_pct":   float(row.get("stress_pct", 0) or 0),
                        "stress_level": str(row.get("stress_level", "normal")),
                        "renewable_pct":    None,
                        "carbon_free_pct":  None,
                        "co2_intensity":    None,
                        "top_fuel":         None,
                        "lmp_avg":          None,
                        "lmp_source":       None,
                    }

            # Renewable summary
            ren_df = _get(f_renew, "renewable_summary")
            if ren_df is not None and not ren_df.empty:
                for _, row in ren_df.iterrows():
                    iso = str(row["iso"])
                    if iso in result:
                        result[iso]["renewable_pct"]   = round(float(row.get("renewable_pct", 0) or 0), 1)
                        result[iso]["carbon_free_pct"] = round(float(row.get("carbon_free_pct", 0) or 0), 1)

            # CO2 intensity from fuel mix.
            # Use per-ISO latest timestamp so slow reporters (NYISO, PJM)
            # don't get excluded by a global cutoff set by fast reporters.
            fuel_df = _get(f_fuel, "fuel_mix")
            if fuel_df is not None and not fuel_df.empty and "fuel_code" in fuel_df.columns:
                for iso, grp in fuel_df.groupby("iso"):
                    if iso not in result:
                        continue
                    # Use each ISO's own most recent 4h window
                    iso_latest = grp["datetime"].max()
                    grp = grp[grp["datetime"] >= iso_latest - _pd.Timedelta(hours=4)]
                    gen_mwh = grp.groupby("fuel_code")["mwh"].sum()
                    total = gen_mwh.sum()
                    if total > 0:
                        co2 = sum(_CO2.get(fc, 600) * mwh for fc, mwh in gen_mwh.items())
                        result[iso]["co2_intensity"] = round(co2 / total, 0)
                        top = gen_mwh.idxmax() if not gen_mwh.empty else None
                        result[iso]["top_fuel"] = _TOP_NAMES.get(top, top)

            # Spot LMP
            for iso, fut in f_lmp.items():
                df = _get(fut, f"LMP/{iso}")
                if df is not None and not df.empty:
                    lmp_col = "lmp" if "lmp" in df.columns else "price_mwh" if "price_mwh" in df.columns else None
                    if lmp_col and iso in result:
                        result[iso]["lmp_avg"]    = round(float(df[lmp_col].mean()), 2)
                        result[iso]["lmp_source"] = lmp_src[iso]

            # BPA
            bpa = _get(f_bpa, "bpa")
            if bpa:
                hydro_mw = bpa.get("hydro_mw") or 0
                ver_mw   = bpa.get("ver_mw")   or 0
                load_mw  = bpa.get("load_mw")  or 0
                result["bpa"] = {
                    "iso": "bpa",
                    "current_mw":      round(float(load_mw), 0),
                    "peak_mw":         None,
                    "stress_pct":      None,
                    "stress_level":    "normal",
                    "renewable_pct":   round(float(bpa.get("renewable_pct") or 0), 1),
                    "carbon_free_pct": round(float(bpa.get("renewable_pct") or 0), 1),
                    "co2_intensity":   None,
                    "top_fuel":        "Hydro",
                    "lmp_avg":         None,
                    "lmp_source":      "Federal utility — no market LMP",
                    "hydro_mw":        round(float(hydro_mw), 0),
                    "hydro_pct":       round(float(bpa.get("hydro_pct") or 0), 1),
                    "ver_mw":          round(float(ver_mw), 0),
                    "interchange_mw":  round(float(bpa.get("interchange_mw") or 0), 0),
                    "data_lag":        "~5h SCADA lag",
                }

        finally:
            # Don't block on running EIA threads — they'll cache results in background.
            _pool.shutdown(wait=False)

        # Return only the 8 primary market ISOs in display order.
        # Southeast/WECC utilities (fpl, soco, tva, etc.) are excluded —
        # they're regulated, have no LMP, and clutter the Live Ops panel.
        import datetime as _dt
        fetched_utc = _dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        ISO_ORDER = ["nyiso","caiso","ercot","pjm","miso","isone","spp","bpa"]
        ordered = [result[k] for k in ISO_ORDER if k in result]
        # Stamp each row with server fetch time so frontend can show data age
        for row in ordered:
            row["fetched_utc"] = fetched_utc
        # Store in 60s response cache — page reloads are instant
        if ordered:
            _live_ops_cache["data"] = ordered
            _live_ops_cache["ts"] = time.time()
        return JSONResponse(ordered)

    @app.get("/api/intelligence")
    def intelligence():
        """Multi-source grid intelligence: renewables, price, load, weather, gas."""
        try:
            from gridpulse.intelligence import generate

            fuel_df = gp.fuel_mix(iso="all", hours=48)
            load_df  = gp.load(iso="all", hours=48)

            base_insights = [i.to_dict() for i in generate(fuel_df, load_df)]
            extra: list[dict] = []

            # ── Gas price trend ──────────────────────────────────────────────
            try:
                gas_df = gp._market.henry_hub(days=10)
                if not gas_df.empty and len(gas_df) >= 2:
                    latest  = float(gas_df["price_mmbtu"].iloc[-1])
                    prev    = float(gas_df["price_mmbtu"].iloc[-2])
                    chg     = latest - prev
                    chg_pct = chg / prev * 100 if prev else 0
                    lmp_impact = abs(chg) * 6.8
                    direction  = "risen" if chg > 0 else "fallen"
                    level = "warning" if latest > 4.5 else "alert" if latest > 6 else "info"
                    extra.append({
                        "level": level, "category": "price", "iso": None,
                        "headline": f"Henry Hub gas {direction} to ${latest:.2f}/MMBtu",
                        "detail": (
                            f"Day-over-day: {'+' if chg>=0 else ''}{chg:.3f} ({'+' if chg_pct>=0 else ''}{chg_pct:.1f}%). "
                            f"Estimated LMP impact: ${lmp_impact:.2f}/MWh at 6.8 MMBtu/MWh CC heat rate. "
                            f"Gas powers ~40% of US generation — benchmark for marginal pricing."
                        ),
                    })
            except Exception:
                pass

            # ── NYISO LMP congestion signal ──────────────────────────────────
            try:
                lmp_df = gp.lmp(iso="nyiso")
                if not lmp_df.empty:
                    latest_lmp = lmp_df[lmp_df["datetime"] == lmp_df["datetime"].max()]
                    avg = float(latest_lmp["lmp"].mean())
                    max_row = latest_lmp.loc[latest_lmp["lmp"].idxmax()]
                    min_row = latest_lmp.loc[latest_lmp["lmp"].idxmin()]
                    spread  = float(max_row["lmp"]) - float(min_row["lmp"])
                    max_zone, min_zone = str(max_row.get("zone", "?")), str(min_row.get("zone", "?"))
                    if avg > 80:
                        extra.append({"level": "alert", "category": "price", "iso": "nyiso",
                            "headline": f"NYISO elevated: avg ${avg:.0f}/MWh day-ahead",
                            "detail": f"High zone {max_zone}: ${float(max_row['lmp']):.0f} · Low zone {min_zone}: ${float(min_row['lmp']):.0f} · ${spread:.0f}/MWh spread. Gas-fired generation likely setting marginal price."})
                    elif spread > 12:
                        level = "warning" if spread > 20 else "info"
                        extra.append({"level": level, "category": "price", "iso": "nyiso",
                            "headline": f"NYISO zone congestion: ${spread:.0f}/MWh spread",
                            "detail": f"{max_zone} ${float(max_row['lmp']):.0f} vs {min_zone} ${float(min_row['lmp']):.0f} · Avg ${avg:.0f}/MWh. Transmission constraint between zones — siting signal for generation near load centers."})
            except Exception:
                pass

            # ── Grid stress alerts across all BAs ────────────────────────────
            try:
                stress_df = gp._eia.grid_stress()
                for _, row in stress_df[stress_df["stress_pct"] >= 75].iterrows():
                    extra.append({
                        "level": "alert" if row["stress_pct"] >= 85 else "warning",
                        "category": "load", "iso": row["iso"],
                        "headline": f"{row['iso'].upper()} at {row['stress_pct']}% of peak — {row['stress_level'].upper()}",
                        "detail": (
                            f"Load {row['current_mw']/1000:.1f} GW vs {row['peak_mw']/1000:.0f} GW reference peak. "
                            f"Reserve margin compressing. Monitor for emergency ops, demand response, or imports."
                        ),
                    })
            except Exception:
                pass

            # ── Weather-driven load events ───────────────────────────────────
            try:
                wx = gp._market.weather()
                if not wx.empty:
                    hot  = wx[wx["temp_f"] > 88].sort_values("temp_f", ascending=False)
                    cold = wx[wx["temp_f"] < 25].sort_values("temp_f")
                    if not hot.empty:
                        r = hot.iloc[0]
                        extra.append({"level": "warning", "category": "load", "iso": r["iso"],
                            "headline": f"Heat event: {r['city']} at {r['temp_f']:.0f}°F — AC load spike likely",
                            "detail": f"Feels like {r['feels_like_f']:.0f}°F · {r['humidity_pct']:.0f}% humidity · {r['wind_mph']:.0f} mph wind. Each +1°F above 65°F adds ~0.5–1% to regional load. {r['iso'].upper()} cooling demand elevated."})
                    elif not cold.empty:
                        r = cold.iloc[0]
                        extra.append({"level": "info", "category": "load", "iso": r["iso"],
                            "headline": f"Cold snap: {r['city']} at {r['temp_f']:.0f}°F — heating demand elevated",
                            "detail": f"Feels like {r['feels_like_f']:.0f}°F · {r['wind_mph']:.0f} mph wind. Residential/commercial heating load up in {r['iso'].upper()} territory. Natural gas consumption elevated."})
            except Exception:
                pass

            # ── Merge, deduplicate, prioritize ───────────────────────────────
            # extra events (gas/LMP/stress/weather) are higher-value signals —
            # place them first, then fill remaining slots from base_insights.
            # Enforce: max 2 events per category so no single topic dominates.
            PRIORITY = {"alert": 0, "warning": 1, "info": 2}
            MAX_PER_CAT = 2
            MAX_TOTAL = 6

            def _pick(pool: list, cat_counts: dict, limit: int) -> list:
                out = []
                for ev in sorted(pool, key=lambda x: PRIORITY.get(x.get("level", "info"), 2)):
                    cat = ev.get("category", "other")
                    if cat_counts.get(cat, 0) < MAX_PER_CAT:
                        out.append(ev)
                        cat_counts[cat] = cat_counts.get(cat, 0) + 1
                    if len(out) >= limit:
                        break
                return out

            cat_counts: dict = {}
            # Priority 1: curated extra signals (gas, LMP, stress, weather)
            chosen = _pick(extra, cat_counts, MAX_TOTAL)
            # Priority 2: fill remaining slots with base insights
            remaining = MAX_TOTAL - len(chosen)
            if remaining > 0:
                chosen += _pick(base_insights, cat_counts, remaining)

            return JSONResponse(chosen)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/lmp/caiso-zones")
    def lmp_caiso_zones():
        """CAISO LMP aggregated to NP15 / SP15 / ZP26 pricing zones."""
        try:
            df = gp.lmp(iso="caiso")
            if df.empty:
                return JSONResponse([])
            latest = df[df["datetime"] == df["datetime"].max()].copy()
            def _zone(node: str) -> str:
                n = str(node).upper()
                if "NP15" in n or n.startswith("PGAE") or "PG&E" in n: return "NP15 (North CA)"
                if "SP15" in n or n.startswith("SCE") or n.startswith("SDGE"): return "SP15 (South CA)"
                if "ZP26" in n: return "ZP26 (Central CA)"
                return None
            latest["zone"] = latest["node"].apply(_zone)
            zones = (latest.dropna(subset=["zone"])
                     .groupby("zone")["lmp"].mean().round(2).reset_index())
            zones.columns = ["zone", "lmp"]
            zones["iso"] = "caiso"
            return JSONResponse(zones.to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/lmp/ercot")
    def lmp_ercot():
        """ERCOT hub + load-zone prices from ercot.com public dashboard."""
        if not gp._ercot:
            return JSONResponse([])
        try:
            df = gp._ercot.lmp()
            if df.empty:
                return JSONResponse([])
            # Expose hubs only for the zone-price card view (cleaner than all LZs)
            hubs = df[df["settlement_point"].str.startswith("HB_", na=False)].copy()
            if hubs.empty:
                hubs = df.copy()
            hubs = hubs.rename(columns={"settlement_point": "zone", "price_mwh": "lmp"})
            return JSONResponse(hubs[["zone", "lmp", "iso"]].to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/lmp/nyiso")
    def lmp_nyiso():
        try:
            df = gp.lmp(iso="nyiso")
            latest = df[df["datetime"] == df["datetime"].max()]
            latest = latest.groupby("zone")["lmp"].mean().reset_index()
            latest["lmp"] = latest["lmp"].round(2)
            return JSONResponse(latest.to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/lmp/isone")
    def lmp_isone(state: str = ""):
        """ISO-NE zone LMPs — 8 New England load zones. Requires ISONE credentials in .env."""
        if not gp._isone:
            return JSONResponse({
                "error": "ISO-NE credentials not configured",
                "setup": {
                    "step1": "Register free account at https://webservices.iso-ne.com/",
                    "step2": "Add to .env: ISONE_USERNAME=your_email  ISONE_PASSWORD=your_password",
                    "step3": "Restart the server"
                }
            }, status_code=503)
        try:
            if state:
                df = gp._isone.lmp_for_state(state.upper())
            else:
                df = gp._isone.lmp()
            if df.empty:
                return JSONResponse([])
            # Prefer zone_name over zone to avoid duplicate column on rename
            has_zn = "zone_name" in df.columns
            cols = [c for c in ["zone", "zone_name", "lmp", "energy", "congestion", "loss", "iso"]
                    if c in df.columns and not (c == "zone" and has_zn)]
            result = df[cols].copy()
            if "zone_name" in result.columns:
                result = result.rename(columns={"zone_name": "zone"})
            return JSONResponse(result.to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/lmp/spp")
    def lmp_spp(state: str = ""):
        """
        SPP RTBM 5-minute LMPs — hub aggregate pricing nodes.
        No auth required — public SPP Marketplace file server.
        Covers KS, OK, NE, WY, MT, NM + western expansion AZ, CO, UT (April 2026).
        """
        import datetime as _dt
        try:
            if state:
                df = gp._spp.lmp_for_state(state.upper())
            else:
                df = gp._spp.lmp_hubs()
            if df.empty:
                return JSONResponse([])
            # Prefer zone_name over zone to avoid duplicate column on rename
            has_zn = "zone_name" in df.columns
            cols = [c for c in ["zone", "zone_name", "lmp", "energy", "congestion", "loss", "iso"]
                    if c in df.columns and not (c == "zone" and has_zn)]
            result = df[cols].copy()
            if "zone_name" in result.columns:
                result = result.rename(columns={"zone_name": "zone"})
            rows = result.to_dict(orient="records")
            # Extract interval time from cached file path (RTBM-LMP-SL-YYYYMMDDHHMM.csv)
            from gridpulse import spp as _spp_mod
            fp = _spp_mod._path_cache.get("path") or ""
            interval_str = None
            if fp:
                import re as _re
                m = _re.search(r"(\d{12})\.csv", fp, _re.IGNORECASE)
                if m:
                    ts = m.group(1)
                    interval_str = f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]}T{ts[8:10]}:{ts[10:12]} CPT"
            fetched_utc = _dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
            for r in rows:
                r["interval"] = interval_str or fetched_utc
            return JSONResponse(rows)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/lmp/miso")
    def lmp_miso(state: str = ""):
        """
        MISO hub LMPs — 8 aggregate hub pricing nodes across the MISO footprint.
        No auth required — uses MISO public dashboard API.
        Refreshed every 5 minutes by MISO.
        """
        import datetime as _dt
        try:
            if state:
                df = gp._miso.lmp_for_state(state.upper())
            else:
                df = gp._miso.lmp_hubs()
            if df.empty:
                return JSONResponse([])
            # Prefer zone_name over zone to avoid duplicate column on rename
            has_zn = "zone_name" in df.columns
            cols = [c for c in ["zone", "zone_name", "lmp", "energy", "congestion", "loss", "iso"]
                    if c in df.columns and not (c == "zone" and has_zn)]
            result = df[cols].copy()
            if "zone_name" in result.columns:
                result = result.rename(columns={"zone_name": "zone"})
            rows = result.to_dict(orient="records")
            fetched_utc = _dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
            for r in rows:
                r["interval"] = fetched_utc
            return JSONResponse(rows)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/miso/snapshot")
    def miso_snapshot():
        """MISO system demand and marginal energy cost."""
        try:
            return JSONResponse(gp._miso.snapshot())
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/lmp/pjm")
    def lmp_pjm(state: str = ""):
        """
        PJM zone LMPs — utility-level aggregate pricing areas.
        Requires PJM_API_KEY in .env (Data Miner 2 free subscription).
        Responses cached 15s — PJM non-member rate limit is 6 req/min.
        """
        global _pjm_lmp_cache
        if not gp._pjm:
            return JSONResponse({
                "error": "PJM API key not configured",
                "setup": {
                    "step1": "Create free account at https://dataminer2.pjm.com/",
                    "step2": "Go to Profile → API Subscriptions → Subscribe to Data Miner 2 (free)",
                    "step3": "Copy your Subscription Key",
                    "step4": "Add to .env: PJM_API_KEY=your_key",
                    "step5": "Restart the server"
                }
            }, status_code=503)
        # Serve from cache if fresh (state-specific calls bypass cache)
        if not state and _pjm_lmp_cache["data"] is not None and \
                time.time() - _pjm_lmp_cache["ts"] < _PJM_CACHE_TTL:
            return JSONResponse(_pjm_lmp_cache["data"])
        try:
            if state:
                df = gp._pjm.lmp_for_state(state.upper())
            else:
                df = gp._pjm.lmp_zones()
            if df.empty:
                return JSONResponse([])
            cols = [c for c in ["zone", "lmp", "energy", "congestion", "loss", "iso",
                                 "data_date", "hour_ept"] if c in df.columns]
            result = df[cols].to_dict(orient="records")
            if not state:
                _pjm_lmp_cache["data"] = result
                _pjm_lmp_cache["ts"] = time.time()
            return JSONResponse(result)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/market/gas")
    def market_gas(days: int = 45):
        """
        Henry Hub Natural Gas Spot Price.
        Current price: NYMEX NG=F via Yahoo Finance (~15-min delayed, live).
        History sparkline: EIA daily series (authoritative, ~1-week lag).
        Blends both so the chart is historical EIA + today's live price.
        """
        try:
            import datetime as _dt
            # Fetch EIA history + live NYMEX price concurrently (best effort)
            df = gp._market.henry_hub(days=days)
            live_price = gp._market.henry_hub_live()

            today_str = _dt.date.today().isoformat()

            if df.empty and live_price is None:
                return JSONResponse({"error": "Gas price data unavailable"}, status_code=200)

            if not df.empty:
                df["date"] = df["date"].dt.strftime("%Y-%m-%d")
                df["price_mmbtu"] = df["price_mmbtu"].round(3)
                rows = df.to_dict(orient="records")
            else:
                rows = []

            # Prepend or replace today's row with live NYMEX price
            if live_price is not None:
                # Remove any existing today row from EIA data (usually absent due to lag)
                rows = [r for r in rows if r["date"] != today_str]
                rows.append({"date": today_str, "price_mmbtu": live_price, "source": "nymex_live"})
                rows.sort(key=lambda r: r["date"])

            return JSONResponse(rows)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/market/weather")
    def market_weather():
        """Current temperature + wind for major hub city in each ISO."""
        try:
            df = gp._market.weather()
            if df.empty:
                return JSONResponse([])
            return JSONResponse(df.to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/map/pipeline")
    def map_pipeline():
        """Planned generator lat/lon for scatter-geo map (EIA Form 860M)."""
        try:
            df = gp._queue.eia_pipeline()
            if df.empty:
                return JSONResponse([])
            if "lat" in df.columns and "lon" in df.columns:
                df = df.dropna(subset=["lat", "lon"])
                df = df[df["lat"].between(-90, 90) & df["lon"].between(-180, 180)]
            cols = [c for c in ["technology", "capacity_mw", "state", "iso", "lat", "lon", "planned_year"]
                    if c in df.columns]
            result = df[cols].copy()
            result["capacity_mw"] = result["capacity_mw"].round(1)
            if "planned_year" in result.columns:
                result["planned_year"] = result["planned_year"].astype(object).where(result["planned_year"].notna(), None)
            return JSONResponse(result.to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    # ── ERCOT real-time data ──────────────────────────────────────────────
    @app.get("/api/ercot/lmp")
    def ercot_lmp():
        """ERCOT settlement point prices — hub prices by geographic zone."""
        if not gp._ercot:
            return JSONResponse({"error": "ERCOT_API_KEY not configured"}, status_code=503)
        try:
            df = gp._ercot.lmp()
            if df.empty:
                return JSONResponse([])
            return JSONResponse(df.head(100).to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/ercot/congestion")
    def ercot_congestion():
        """ERCOT hub price spread — transmission congestion signal."""
        try:
            client = gp._ercot or __import__("gridpulse.ercot", fromlist=["ERCOTClient"]).ERCOTClient("")
            return JSONResponse(client.congestion_spread())
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/ercot/load")
    def ercot_load():
        """ERCOT actual system load and capacity."""
        try:
            client = gp._ercot or __import__("gridpulse.ercot", fromlist=["ERCOTClient"]).ERCOTClient("")
            return JSONResponse(client.system_load())
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/ercot/hub-map")
    def ercot_hub_map():
        """ERCOT hub prices with lat/lon for map scatter overlay."""
        try:
            from gridpulse.ercot import ERCOTClient, HUB_COORDS
            client = gp._ercot or ERCOTClient("")
            prices = client.hub_prices()
            if not prices:
                return JSONResponse([])
            rows = []
            for hub, price in prices.items():
                if hub in HUB_COORDS:
                    lat, lon = HUB_COORDS[hub]
                    rows.append({"hub": hub, "price_mwh": price, "lat": lat, "lon": lon, "iso": "ercot"})
            return JSONResponse(rows)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    # ── Congestion map (multi-ISO LMP spread) ─────────────────────────────
    @app.get("/api/map/congestion")
    def map_congestion():
        """LMP price spread by ISO — proxy for transmission congestion."""
        try:
            result = []
            # NYISO zones
            try:
                lmp_df = gp.lmp(iso="nyiso")
                if not lmp_df.empty:
                    latest = lmp_df[lmp_df["datetime"] == lmp_df["datetime"].max()]
                    avg = float(latest["lmp"].mean())
                    spread = float(latest["lmp"].max() - latest["lmp"].min())
                    result.append({
                        "iso": "nyiso",
                        "spread_mwh": round(spread, 2),
                        "avg_price_mwh": round(avg, 2),
                        "spread_pct": round(spread / abs(avg) * 100, 1) if avg != 0 else 0,
                        "zone_count": int(len(latest)),
                        "max_zone": str(latest.loc[latest["lmp"].idxmax(), "zone"]) if "zone" in latest.columns else "",
                        "min_zone": str(latest.loc[latest["lmp"].idxmin(), "zone"]) if "zone" in latest.columns else "",
                    })
            except Exception:
                pass
            # CAISO nodal spread
            try:
                caiso_df = gp.lmp(iso="caiso")
                if not caiso_df.empty:
                    latest = caiso_df[caiso_df["datetime"] == caiso_df["datetime"].max()]
                    avg = float(latest["lmp"].mean())
                    spread = float(latest["lmp"].quantile(0.95) - latest["lmp"].quantile(0.05))
                    result.append({
                        "iso": "caiso",
                        "spread_mwh": round(spread, 2),
                        "avg_price_mwh": round(avg, 2),
                        "spread_pct": round(spread / abs(avg) * 100, 1) if avg != 0 else 0,
                        "zone_count": int(len(latest)),
                    })
            except Exception:
                pass
            # ERCOT hubs — always available via public dashboard API
            try:
                ercot_client = gp._ercot
                if ercot_client is None:
                    from gridpulse.ercot import ERCOTClient
                    ercot_client = ERCOTClient("")
                ercot = ercot_client.congestion_spread()
                if ercot:
                    result.append(ercot)
            except Exception:
                pass
            return JSONResponse(result)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    # ── Reserve margins ───────────────────────────────────────────────────
    @app.get("/api/map/reserves")
    def map_reserves():
        """Operating reserve margins by ISO — curtailment / capacity risk."""
        try:
            df = gp._eia.reserve_margins()
            if df.empty:
                return JSONResponse([])
            return JSONResponse(df.to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    # ── Broadband / fiber ─────────────────────────────────────────────────
    @app.get("/api/map/broadband")
    def map_broadband():
        """State fiber coverage + provider count (FCC Form 477 / NBM)."""
        try:
            df = gp._broadband.state_fiber_coverage()
            if df.empty:
                return JSONResponse([])
            df["fiber_pct"] = df["fiber_pct"].round(1)
            return JSONResponse(df.to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/map/fiber-pops")
    def map_fiber_pops():
        """Known major fiber carrier PoP locations."""
        try:
            return JSONResponse(gp._broadband.fiber_pop_locations())
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    # ── Climate / NOAA normals ────────────────────────────────────────────
    @app.get("/api/map/climate")
    def map_climate():
        """NOAA 1991-2020 climate normals: CDD, HDD, PUE estimate by state."""
        try:
            from gridpulse.climate import climate_stats
            df = climate_stats()
            return JSONResponse(df.to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/map/retail-prices")
    def map_retail_prices(sector: str = "industrial"):
        """State industrial (or commercial/residential) electricity prices from EIA."""
        try:
            df = gp._eia.state_retail_prices(sector=sector)
            if df.empty:
                return JSONResponse([])
            df["price_cents_kwh"] = df["price_cents_kwh"].round(2)
            return JSONResponse(df.to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/map/state-pipeline")
    def map_state_pipeline():
        """Planned capacity by state for choropleth map (EIA Form 860M)."""
        try:
            df = gp._queue.eia_pipeline()
            if df.empty:
                return JSONResponse([])
            mask = df["state"].str.len() == 2
            by_state = (df[mask]
                        .groupby("state")["capacity_mw"]
                        .agg(["sum", "count"])
                        .reset_index())
            by_state.columns = ["state", "total_mw", "projects"]
            by_state["total_mw"] = by_state["total_mw"].round(0)
            return JSONResponse(by_state.to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    # ── Predictive Intelligence ───────────────────────────────────────────────

    @app.get("/api/forecast/congestion")
    def forecast_congestion(hours: int = 24):
        """
        Per-ISO hourly congestion risk scores for the next N hours (max 72).
        Combines weather forecast, gas storage signal, and live LMP spreads.
        Returns list of {iso, time, hour, risk_score, risk_level, load_pressure,
                         tod_score, renewable_gap, gas_signal, spread_signal, temp_f, ...}
        """
        global _congestion_cache
        hours = min(max(1, hours), 72)
        _ck = hours
        _cc = _congestion_cache.get(_ck)
        if _cc is not None and (time.time() - _cc["ts"]) < _CONGESTION_CACHE_TTL:
            return JSONResponse(_cc["data"])
        try:
            # Collect live LMP spreads as baseline signal
            lmp_spreads: dict = {}
            try:
                lmp_df = gp.lmp(iso="nyiso")
                if not lmp_df.empty:
                    latest = lmp_df[lmp_df["datetime"] == lmp_df["datetime"].max()]
                    avg = float(latest["lmp"].mean())
                    spread = float(latest["lmp"].max() - latest["lmp"].min())
                    lmp_spreads["nyiso"] = round(min(10, spread / abs(avg) * 10) if avg != 0 else 5, 1)
            except Exception:
                pass
            try:
                caiso_df = gp.lmp(iso="caiso")
                if not caiso_df.empty:
                    latest = caiso_df[caiso_df["datetime"] == caiso_df["datetime"].max()]
                    avg = float(latest["lmp"].mean())
                    spread = float(latest["lmp"].quantile(0.95) - latest["lmp"].quantile(0.05))
                    lmp_spreads["caiso"] = round(min(10, spread / abs(avg) * 10) if avg != 0 else 5, 1)
            except Exception:
                pass
            try:
                miso_df = gp._miso.lmp_hubs()
                if not miso_df.empty:
                    avg = float(miso_df["lmp"].mean())
                    spread = float(miso_df["lmp"].max() - miso_df["lmp"].min())
                    lmp_spreads["miso"] = round(min(10, spread / abs(avg) * 10) if avg != 0 else 5, 1)
            except Exception:
                pass

            df = gp._forecast.congestion_risk_forecast(hours=hours, lmp_spreads=lmp_spreads)
            if df.empty:
                return JSONResponse([])
            # pandas converts None → NaN in float columns; NaN is not JSON-legal.
            # Replace NaN/inf with None before serializing.
            import math as _math
            raw = df.to_dict(orient="records")
            payload = [
                {k: (None if isinstance(v, float) and not _math.isfinite(v) else v)
                 for k, v in rec.items()}
                for rec in raw
            ]
            _congestion_cache[_ck] = {"data": payload, "ts": time.time()}
            return JSONResponse(payload)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/forecast/weather")
    def forecast_weather(hours: int = 72):
        """72h hourly weather forecast for all ISO hub cities (Open-Meteo, free)."""
        try:
            hours = min(max(1, hours), 72)
            df = gp._forecast.weather_forecast(hours=hours)
            if df.empty:
                return JSONResponse([])
            return JSONResponse(df.to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/forecast/gas-storage")
    def forecast_gas_storage():
        """EIA weekly natural gas storage vs historical average — supply tightness signal."""
        try:
            return JSONResponse(gp._forecast.gas_storage_signal())
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/forecast/ercot-load")
    def forecast_ercot_load():
        """ERCOT 7-day hourly load forecast vs available capacity (public dashboard, no auth)."""
        try:
            df = gp._forecast.ercot_load_forecast()
            if df.empty:
                return JSONResponse([])
            return JSONResponse(df.to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/forecast/nws-alerts")
    def forecast_nws_alerts():
        """
        Active NWS severe weather alerts mapped to ISO territories.
        Returns {iso: {score, events}} — score 0–10 congestion bonus.
        Free, no key required. https://api.weather.gov/
        """
        try:
            return JSONResponse(gp._forecast._nws.iso_scores())
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/forecast/curtailment")
    def forecast_curtailment(hours: int = 24):
        """Renewable curtailment risk proxy — high gen + low demand windows."""
        try:
            hours = min(max(1, hours), 72)
            df = gp._forecast.curtailment_risk(hours=hours)
            if df.empty:
                return JSONResponse([])
            return JSONResponse(df.to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    # ── BPA (Bonneville Power Administration) ────────────────────────────────

    @app.get("/api/bpa/live")
    def bpa_live():
        """
        Current BPA system snapshot: load, hydro, VER (wind+solar), fossil, nuclear,
        net interchange, and renewable %.  5-min data, ~5-6h lag.
        """
        try:
            snap = gp._bpa.current()
            if snap is None:
                return JSONResponse({"error": "No BPA data available"})
            return JSONResponse(snap)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/bpa/fuel-mix")
    def bpa_fuel_mix(hours: int = 24):
        """
        BPA 5-minute fuel mix time series (last N hours of available data).
        Returns rows with: datetime, load_mw, ver_mw, hydro_mw, fossil_mw,
                           nuclear_mw, interchange_mw, iso
        """
        try:
            df = gp._bpa.fuel_mix(hours=hours)
            if df.empty:
                return JSONResponse([])
            df["datetime"] = df["datetime"].dt.strftime("%Y-%m-%dT%H:%M")
            return JSONResponse(df.to_dict(orient="records"))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    # ── News feed ─────────────────────────────────────────────────────────────
    @app.get("/api/news")
    def news_feed():
        """
        Top energy news: 1 grid story + 1 energy-markets story, cached 1 hour.
        Tries primary RSS feed, falls back to secondary on error.
        """
        global _news_cache
        # Use full 60-min TTL if we have all categories; 5-min retry if partial
        _expected = len(_NEWS_FEEDS)
        _cached_count = len(_news_cache["data"]) if _news_cache["data"] else 0
        _ttl = 3600 if _cached_count >= _expected else 300
        if time.time() - _news_cache["ts"] < _ttl and _news_cache["data"]:
            return JSONResponse(_news_cache["data"])

        results = []
        for cat, feeds in _NEWS_FEEDS.items():
            item_data = None
            for url, source in feeds:
                try:
                    r = httpx.get(url, timeout=10, follow_redirects=True,
                                  headers={"User-Agent": "GridPulse/0.1",
                                           "Accept": "application/rss+xml, application/xml, text/xml"})
                    r.raise_for_status()
                    root = ET.fromstring(r.text)
                    # RSS 2.0: items under channel
                    items = root.findall(".//item")
                    # Atom: entries
                    if not items:
                        ns = "http://www.w3.org/2005/Atom"
                        items = root.findall(f".//{{{ns}}}entry")
                    if not items:
                        continue
                    it = items[0]
                    def txt(*tags):
                        for t in tags:
                            v = it.findtext(t) or ""
                            if v.strip():
                                return v.strip()
                        return ""
                    title   = txt("title")
                    link    = txt("link", "guid")
                    summary = txt("description", "summary", "content")
                    pub     = txt("pubDate", "published", "updated")
                    # Strip HTML tags + truncate summary
                    summary = re.sub(r"<[^>]+>", " ", summary)
                    summary = re.sub(r"\s+", " ", summary).strip()[:220]
                    if not title:
                        continue
                    item_data = {
                        "category": cat,
                        "title": title,
                        "summary": summary,
                        "link": link,
                        "source": source,
                        "published": pub,
                    }
                    break  # got a good result from this feed
                except Exception:
                    continue
            if item_data:
                results.append(item_data)

        _news_cache = {"data": results, "ts": time.time()}
        return JSONResponse(results)

    # ── Natural-Language Query ─────────────────────────────────────────────
    @app.post("/api/query")
    async def nl_query(body: dict):
        """
        Answer a plain-English grid question using live data + Claude.

        Request:  POST {"question": "Which ISO is under most stress right now?"}
        Response: {"answer": "...", "tool_calls": [...], "error": null}
        """
        question = (body.get("question") or "").strip()
        if not question:
            return JSONResponse({"error": "question is required"}, status_code=400)
        if len(question) > 500:
            return JSONResponse({"error": "question too long (max 500 chars)"}, status_code=400)
        try:
            from gridpulse.query_engine import answer as _answer
            result = _answer(question, gp)
            return JSONResponse(result)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    return app


if __name__ == "__main__":
    import uvicorn
    app = create_app()
    uvicorn.run(app, host="127.0.0.1", port=8000)
