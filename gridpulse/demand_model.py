"""
Extended US grid demand forecast.

Model: Seasonal Naive + Trend + Temperature  (seasonal_trend_temp_v1)
──────────────────────────────────────────────────────────────────────
1. Day-of-week × hour-of-day demand profile from EIA actual data.
   Age-weighted (τ = 7 days) so recent readings dominate stale ones.
   Last 3 hours are dropped (EIA has a 1-2h reporting lag so the
   most-recent operator counts are always incomplete).
   Hours with <25 % of the rolling median are removed to prevent
   partial-coverage hours from poisoning profile bins.

2. 3-day trend ratio vs same window 1 week prior, clamped to ±15 %.
   Captures heatwave ramps, holiday troughs, weather-driven shifts.

3. Population-weighted temperature scaling.  Two sources (in priority):
   a. Congestion forecast (congestion_df) — 24 h ahead per ISO.
   b. 72-h Open-Meteo weather forecast (weather_df) — fills hours 25-36
      and the EIA reporting-lag window between actual data end and now.
   Comfort zone 55–72 °F.  Outside: +0.7 %/°F heating, +1.0 %/°F cooling.

Predictions start from (last clean actual demand hour + 1 h), which covers
the EIA reporting-lag gap AND the full future window.  This lets the chart
connect the AI line directly to the actual demand line with no gap.

"""

import datetime
from typing import Optional

import numpy as np
import pandas as pd

# ── ISO population weights (≈ share of US residential / commercial load) ────
ISO_POP_WEIGHT: dict[str, float] = {
    "nyiso": 0.13,
    "caiso": 0.17,
    "ercot": 0.13,
    "pjm":   0.22,
    "miso":  0.14,
    "isone": 0.07,
    "spp":   0.06,
    "bpa":   0.04,
    "soco":  0.04,
    "tva":   0.03,
    "duk":   0.02,
    "fpl":   0.03,
    "fpc":   0.01,
}

# ── Temperature demand-response parameters ───────────────────────────────────
_COMFORT_LO = 55.0   # °F — heating ramps below this
_COMFORT_HI = 72.0   # °F — cooling ramps above this
_HEAT_RESP  = 0.007  # fractional demand increase per °F below _COMFORT_LO
_COOL_RESP  = 0.010  # fractional demand increase per °F above _COMFORT_HI


def _temp_multiplier(temp_f: float) -> float:
    if temp_f > _COMFORT_HI:
        return 1.0 + (temp_f - _COMFORT_HI) * _COOL_RESP
    if temp_f < _COMFORT_LO:
        return 1.0 + (_COMFORT_LO - temp_f) * _HEAT_RESP
    return 1.0


# ── Profile building ─────────────────────────────────────────────────────────

def _build_profile(hourly: pd.Series) -> tuple[dict, dict, float]:
    """
    Returns (hour_profile, dow_scales, global_avg).

    hour_profile : hour (0-23) → age-weighted mean GW across ALL available days.
                   Each bin has ~7 samples (one per day in the window), giving
                   a stable, smooth baseline — vs the 168-bin (dow × hour) matrix
                   which has only 1 sample per bin and produces a jagged curve.

    dow_scales   : day-of-week (0=Mon) → multiplier relative to weekly mean.
                   Applied on top of hour_profile to capture Mon-vs-Sat patterns
                   without sacrificing smoothness.

    global_avg   : overall mean GW — final fallback.

    Age-weighting: exp(-age_days / 7) — values from 7 days ago carry ~37 % of
    today's weight, preventing stale holiday anomalies from dominating.
    """
    df = hourly.reset_index()
    df.columns = ["dt", "gw"]
    df["dow"]  = df["dt"].dt.dayofweek
    df["hour"] = df["dt"].dt.hour

    latest = df["dt"].max()
    df["age_d"]  = (latest - df["dt"]).dt.total_seconds() / 86400.0
    df["weight"] = np.exp(-df["age_d"] / 7.0)

    # Hour profile: ~7 samples per bin (one per day in the window)
    hour_profile: dict[int, float] = {}
    for hour, grp in df.groupby("hour"):
        w = grp["weight"]
        hour_profile[int(hour)] = float((grp["gw"] * w).sum() / w.sum())

    # Day-of-week scaling: ratio of each dow's mean to the overall mean
    dow_means: dict[int, float] = {}
    for dow, grp in df.groupby("dow"):
        w = grp["weight"]
        dow_means[int(dow)] = float((grp["gw"] * w).sum() / w.sum())

    all_dow_mean = float(np.mean(list(dow_means.values()))) if dow_means else 1.0
    dow_scales = {d: v / all_dow_mean for d, v in dow_means.items()}

    return hour_profile, dow_scales, float(hourly.mean())


# ── Demand series from EIA data ──────────────────────────────────────────────

def _hourly_gw(demand_df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    EIA demand rows → (clean_hourly, raw_hourly) both as GW Series (UTC-indexed).

    clean_hourly : drops last 3 hours (EIA lag) and low-coverage outliers.
                   Used for profile building and trend computation.
    raw_hourly   : all available hours, unfiltered.
                   Used for the state correction anchor — reflects the most
                   recent actual demand the JS will display as the connector.
    """
    actual = demand_df[
        demand_df["type"].str.contains("demand", case=False, na=False)
        & ~demand_df["type"].str.contains("forecast", case=False, na=False)
    ].copy()

    if actual.empty:
        empty = pd.Series(dtype=float)
        return empty, empty

    if not pd.api.types.is_datetime64_any_dtype(actual["datetime"]):
        actual["datetime"] = pd.to_datetime(actual["datetime"], errors="coerce")

    actual["_h"] = actual["datetime"].dt.floor("h")
    raw_hourly = (
        actual.groupby("_h")["mw"].sum() / 1000.0
    ).sort_index()

    # Clean version for profile / trend
    clean = raw_hourly.copy()
    if len(clean) > 3:
        clean = clean.iloc[:-3]
    if len(clean) >= 8:
        rolling_med = clean.rolling(24, min_periods=6, center=True).median()
        clean = clean[clean >= rolling_med * 0.25]

    return clean, raw_hourly


# ── Trend ────────────────────────────────────────────────────────────────────

def _trend_ratio(hourly: pd.Series, now: datetime.datetime) -> float:
    """
    Recent 3-day mean vs same 3-day window one week prior.  Clamped ±15 %.
    """
    t_recent = now - datetime.timedelta(days=3)
    t_prior_s = now - datetime.timedelta(days=10)
    t_prior_e = now - datetime.timedelta(days=7)

    recent = hourly[hourly.index >= t_recent].mean()
    prior  = hourly[(hourly.index >= t_prior_s) & (hourly.index < t_prior_e)].mean()

    if pd.isna(recent) or pd.isna(prior) or prior <= 0:
        return 1.0
    return float(np.clip(recent / prior, 0.85, 1.15))


# ── Temperature lookup ───────────────────────────────────────────────────────

def _build_temp_map(
    congestion_df: Optional[pd.DataFrame],
    weather_df: Optional[pd.DataFrame],
) -> dict[datetime.datetime, float]:
    """
    Build {naive-UTC-hour: population-weighted avg temp_f} from up to two
    temperature data sources.

    congestion_df: columns [iso, time, temp_f] — local-time hours, 24 h ahead
    weather_df:    columns [iso, time, temp_f] — local-time hours, 72 h ahead

    Both use local time for 'time'.  We strip tz info and use the hour value
    as a rough proxy for system hour (averaging across time zones washes out
    the ±3 h spread for a bulk-scaling purpose).
    """
    temp_map: dict[datetime.datetime, float] = {}

    def _ingest(df: Optional[pd.DataFrame]) -> None:
        if df is None or df.empty:
            return
        try:
            df = df.copy()
            time_col = "time" if "time" in df.columns else "datetime"
            if not pd.api.types.is_datetime64_any_dtype(df[time_col]):
                df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
            df["_h"]  = df[time_col].dt.floor("h").dt.tz_localize(None)
            df["_wt"] = df["iso"].map(ISO_POP_WEIGHT).fillna(0.03)
            for h, grp in df.groupby("_h"):
                if h not in temp_map:  # first source wins per hour
                    temps = grp["temp_f"].dropna()
                    wts   = grp.loc[temps.index, "_wt"]
                    if len(temps):
                        temp_map[h] = float((temps * wts).sum() / wts.sum())
        except Exception:
            pass

    _ingest(congestion_df)   # priority: congestion forecast (24 h)
    _ingest(weather_df)      # fallback: 72-h Open-Meteo data

    return temp_map


# ── Main prediction function ─────────────────────────────────────────────────

def predict(
    demand_df: pd.DataFrame,
    congestion_df: Optional[pd.DataFrame] = None,
    weather_df: Optional[pd.DataFrame] = None,
    extend_hours: int = 36,
    now: Optional[datetime.datetime] = None,
) -> list[dict]:
    """
    Build extended load forecast starting from the last clean actual demand
    hour through ``extend_hours`` hours ahead.

    Predictions start from (last_actual_hour + 1 h), not from ``now``, so the
    AI line connects directly to the actual demand line with no gap.

    Parameters
    ----------
    demand_df    : EIA DataFrame [datetime, iso, type, mw]  (all types mixed)
    congestion_df: Congestion forecast DataFrame [iso, time, temp_f]  24 h
    weather_df   : Open-Meteo forecast DataFrame [iso, time, temp_f]  72 h
    extend_hours : total hours to predict ahead of last actual data
    now          : UTC reference for trend computation (defaults to utcnow)

    Returns
    -------
    List of dicts: {datetime, gw, model, trend, temp_f, temp_scale}
    where datetime is ISO-8601 UTC (T...:00:00 on the hour).
    """
    if demand_df.empty:
        return []

    if now is None:
        now = datetime.datetime.utcnow().replace(minute=0, second=0, microsecond=0)

    # ── Clean historical series ───────────────────────────────────────────
    hourly, raw_hourly = _hourly_gw(demand_df)
    if len(hourly) < 24:
        return []

    # Predictions start from last clean actual hour (covers EIA lag gap).
    actual_end: datetime.datetime = hourly.index[-1].to_pydatetime()  # type: ignore[union-attr]

    # Anchor for state correction: most recent RAW demand (what the JS will
    # display as the connector point on the actual-demand line).
    anchor_gw: Optional[float] = float(raw_hourly.iloc[-1]) if not raw_hourly.empty else None
    anchor_dt: Optional[datetime.datetime] = (
        raw_hourly.index[-1].to_pydatetime() if not raw_hourly.empty else None  # type: ignore[union-attr]
    )

    # ── Profile ───────────────────────────────────────────────────────────
    # hour_profile: stable, 7 samples/bin (vs 1-sample 168-bin matrix)
    # dow_scales: day-of-week multiplier on top of the smooth hourly curve
    hour_profile, dow_scales, global_avg = _build_profile(hourly)

    # ── Trend ─────────────────────────────────────────────────────────────
    trend = _trend_ratio(hourly, now)

    # ── Temperature ───────────────────────────────────────────────────────
    temp_map = _build_temp_map(congestion_df, weather_df)

    # ── Generate raw predictions ──────────────────────────────────────────
    raw_gw: list[float] = []
    meta: list[dict] = []

    for h in range(extend_hours):
        t = actual_end + datetime.timedelta(hours=h + 1)

        # Smooth baseline: hour-of-day mean × day-of-week scale
        base_gw = (hour_profile.get(t.hour) or global_avg) * dow_scales.get(t.weekday(), 1.0)

        t_naive = t.replace(tzinfo=None)
        temp_f  = temp_map.get(t_naive)
        tscale  = _temp_multiplier(temp_f) if temp_f is not None else 1.0

        raw_gw.append(float(base_gw) * trend * tscale)
        meta.append({
            "datetime":   t.strftime("%Y-%m-%dT%H:00:00"),
            "model":      "seasonal_trend_temp_v1",
            "trend":      round(trend, 4),
            "temp_f":     round(temp_f, 1) if temp_f is not None else None,
            "temp_scale": round(tscale, 4),
        })

    # ── Gaussian smooth (σ ≈ 1.5 h) to remove residual bin-to-bin noise ──
    # 7-point kernel keeps the daily cycle intact while smoothing out hour-to-hour
    # jitter from day-of-week scaling and temperature variation.
    if len(raw_gw) >= 7:
        sigma = 1.5
        k = np.arange(-3, 4)
        kernel = np.exp(-0.5 * (k / sigma) ** 2)
        kernel /= kernel.sum()
        gw_arr = np.array(raw_gw)
        padded = np.pad(gw_arr, 3, mode="edge")
        smoothed = np.convolve(padded, kernel, mode="valid")
    else:
        smoothed = np.array(raw_gw)

    # ── State correction: anchor to actual demand at the visible connection ──
    # The model predicts the historical *average* for each hour; actual demand
    # may differ significantly (holiday, heatwave, demand-response event, etc.).
    # Without correction, the AI line jumps to a different level the moment
    # the ISO forecast ends.
    #
    # Anchor: the most recent RAW EIA demand value (anchor_gw, anchor_dt).
    # This is the same timestamp the JS uses as the cyan-line connector point.
    # We ensure the model prediction at anchor_dt equals anchor_gw exactly
    # (correction = 1.0 at that hour), then fade exponentially back to the
    # free-running model baseline over the next 8 hours.
    if anchor_gw is not None and anchor_dt is not None and anchor_gw > 0:
        # anchor_lag_h: how many hours from actual_end to anchor_dt
        anchor_lag_h = int(round((anchor_dt - actual_end).total_seconds() / 3600))
        anchor_idx = anchor_lag_h - 1  # 0-based index into smoothed[]

        # Use the SMOOTHED value at anchor (not the raw hour-profile value).
        # Raw and smoothed can differ because Gaussian smoothing blends in
        # neighboring peak hours, biasing the anchor-hour value upward.
        if 0 <= anchor_idx < len(smoothed) and smoothed[anchor_idx] > 0:
            corr_ratio = float(np.clip(anchor_gw / smoothed[anchor_idx], 0.70, 1.30))
            fade_tau = 8.0
            for i in range(len(smoothed)):
                h_from_anchor = (i + 1) - anchor_lag_h
                # Full correction in gap zone (before anchor); exponential fade after
                fade = 1.0 if h_from_anchor <= 0 else float(np.exp(-h_from_anchor / fade_tau))
                smoothed[i] *= 1.0 + (corr_ratio - 1.0) * fade

            # ── Velocity (slope) correction ───────────────────────────────────
            # State correction above matches LEVEL but not slope.  When actual
            # demand is ramping fast (afternoon peak) or dropping fast (morning
            # trough), the AI line kinks at the handoff because the seasonal
            # model predicts the historical average slope, not the live one.
            #
            # Fix: fit a slope to the last 3 raw EIA hours, compare to the
            # model slope at anchor, and inject: slope_delta * h * exp(-h/tau).
            # This function is 0 at h=0 (no level bump), carries derivative
            # slope_delta at h=0+, and decays to near-zero by h ≈ 3·tau.
            if anchor_idx + 1 < len(smoothed) and len(raw_hourly) >= 3:
                recent_raw = raw_hourly.iloc[-3:]
                actual_slope = float(np.polyfit(range(3), recent_raw.values, 1)[0])
                actual_slope = float(np.clip(actual_slope, -40.0, 40.0))
                model_slope  = float(smoothed[anchor_idx + 1] - smoothed[anchor_idx])
                slope_delta  = actual_slope - model_slope
                tau_v = 1.5  # h — correction fades to ~5 % by h ≈ 6–7 h
                for i in range(len(smoothed)):
                    h_fa = (i + 1) - anchor_lag_h
                    if h_fa > 0:
                        vel_corr = slope_delta * h_fa * float(np.exp(-h_fa / tau_v))
                        smoothed[i] = float(np.clip(smoothed[i] + vel_corr, 50.0, 800.0))

    results = [
        {**m, "gw": round(float(smoothed[i]), 2)}
        for i, m in enumerate(meta)
    ]
    return results
