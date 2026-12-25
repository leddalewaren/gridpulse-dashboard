"""
GridPulse Natural-Language Query Engine
----------------------------------------
Wraps the Anthropic Claude API in a tool-use loop so a user can ask
plain-English questions about the grid and get back answers grounded in
live data fetched from the existing GridPulse client.

Usage (from web/app.py):
    from gridpulse.query_engine import answer
    result = answer("Which ISO is under most load stress right now?", gp)
    # → {"answer": "...", "tool_calls": [...], "error": None}
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import anthropic
from dotenv import load_dotenv, dotenv_values
from pathlib import Path

# Load from the gridpulse project root regardless of working directory.
# Use override=True so the key is set even if the process env already has
# a stale empty value from a parent shell.
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_ENV_PATH, override=True)
# Fallback: read directly if os.getenv still misses it (rare, but seen on Windows)
_ENV_VALS = dotenv_values(_ENV_PATH)

if TYPE_CHECKING:
    from .client import GridPulse

# ── System prompt ────────────────────────────────────────────────────────────

_SYSTEM = """\
You are GridPulse AI, an expert assistant for US electricity grid operators,
energy analysts, and developers. You have real-time access to live grid data
through the tools below. Always call the relevant tool(s) before answering —
never guess at numbers.

Context:
- Current UTC time: {now_utc}
- Available ISOs: CAISO (CA), ERCOT (TX), PJM (Mid-Atlantic/Midwest),
  MISO (Midwest/South), NYISO (NY), ISONE (New England), SPP (Great Plains),
  BPA (Pacific Northwest)
- EIA demand data has a ~3-hour reporting lag; the AI forecast fills this gap
- LMP prices are real-time 5-min or hourly depending on ISO

Response style:
- Lead with the direct answer in the first sentence
- Cite specific numbers with ISO name and approximate time
- Keep responses under 5 sentences unless a comparison table helps
- Flag data quality issues (e.g., known EIA reporting gaps) when relevant
- Do not speculate about causes beyond what the data shows
"""

# ── Tool definitions ─────────────────────────────────────────────────────────

_TOOLS = [
    {
        "name": "get_demand",
        "description": (
            "Fetch hourly actual demand (MW) and operator day-ahead demand "
            "forecasts for one ISO or all ISOs. Returns the most recent N hours. "
            "Use this to compare current load levels, spot peaks, or see how "
            "actual demand tracks the operator forecast."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "iso": {
                    "type": "string",
                    "description": (
                        "ISO key: 'all', 'caiso', 'ercot', 'pjm', 'miso', "
                        "'nyiso', 'isone', 'spp', 'bpa'"
                    ),
                },
                "hours": {
                    "type": "integer",
                    "description": "Number of recent hours to return (default 12, max 48)",
                },
            },
            "required": ["iso"],
        },
    },
    {
        "name": "get_ai_forecast",
        "description": (
            "Get the GridPulse AI demand forecast for total US grid demand, "
            "from the current hour through 36 hours ahead. Includes temperature "
            "scaling, trend adjustment, and state correction anchored to live EIA "
            "data. Use this for questions about expected load, overnight minimums, "
            "or tomorrow's peak."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "get_lmp",
        "description": (
            "Fetch real-time locational marginal prices ($/MWh) for an ISO. "
            "Returns the most recent price snapshots by zone or hub. "
            "Use for congestion questions, arbitrage spreads, or price spikes."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "iso": {
                    "type": "string",
                    "description": "ISO key: 'nyiso', 'caiso', 'ercot', 'pjm', 'isone', 'spp'",
                },
            },
            "required": ["iso"],
        },
    },
    {
        "name": "get_fuel_mix",
        "description": (
            "Hourly generation fuel mix (MW by fuel type) for one ISO or all ISOs. "
            "Includes solar, wind, natural gas, nuclear, hydro, coal, etc. "
            "Use for renewable penetration questions, curtailment signals, "
            "or carbon intensity estimates."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "iso": {
                    "type": "string",
                    "description": "ISO key or 'all'",
                },
                "hours": {
                    "type": "integer",
                    "description": "Recent hours to return (default 6)",
                },
            },
            "required": ["iso"],
        },
    },
    {
        "name": "get_weather",
        "description": (
            "Current temperature (°F), wind speed (mph), and solar irradiance "
            "(W/m²) for the hub city of each ISO, plus the 12-hour forecast range. "
            "Use for load-driver analysis, renewable output questions, or "
            "comparing thermal stress across regions."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "get_renewable_summary",
        "description": (
            "Current renewable generation summary across ISOs: total wind + solar "
            "output, share of load, recent trend, and curtailment signals. "
            "Good for high-level clean energy questions."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "iso": {
                    "type": "string",
                    "description": "ISO key or 'all' (default 'all')",
                },
            },
            "required": [],
        },
    },
    {
        "name": "get_interconnection_queue",
        "description": (
            "Interconnection queue projects filtered by technology, ISO, and/or "
            "minimum capacity. Returns project name, capacity (MW), technology, "
            "ISO, and queue status. Use for capacity planning, technology mix, "
            "or pipeline questions."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "tech": {
                    "type": "string",
                    "description": "Filter by tech: 'solar', 'wind', 'battery', 'offshore_wind', 'nuclear', 'gas'",
                },
                "iso": {
                    "type": "string",
                    "description": "Filter by ISO key",
                },
                "min_mw": {
                    "type": "number",
                    "description": "Minimum capacity filter (MW)",
                },
            },
            "required": [],
        },
    },
]

# ── Tool dispatcher ───────────────────────────────────────────────────────────

def _run_tool(name: str, inputs: dict, gp: "GridPulse") -> str:
    """Execute one tool call and return a JSON string result."""
    try:
        if name == "get_demand":
            df = gp.load(
                iso=inputs.get("iso", "all"),
                hours=min(int(inputs.get("hours", 12)), 48),
            )
            if df.empty:
                return json.dumps({"error": "no data returned"})
            df["datetime"] = df["datetime"].dt.strftime("%Y-%m-%dT%H:%M")
            return df.head(200).to_json(orient="records")  # rows arrive newest first

        elif name == "get_ai_forecast":
            import pandas as pd
            from .demand_model import predict as _predict

            df = gp.load(iso="all", hours=168)
            if df.empty:
                return json.dumps({"error": "no demand data for forecast"})
            if not pd.api.types.is_datetime64_any_dtype(df["datetime"]):
                df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

            cdf, wdf = pd.DataFrame(), pd.DataFrame()
            try:
                raw = gp._forecast.congestion_risk_forecast(hours=24)
                if raw is not None and not raw.empty:
                    cdf = raw.copy()
                    if "time" in cdf.columns:
                        cdf["time"] = pd.to_datetime(cdf["time"], errors="coerce")
            except Exception:
                pass
            try:
                raw_wx = gp._forecast.weather_forecast(72)
                if raw_wx is not None and not raw_wx.empty:
                    wdf = raw_wx.copy()
                    if "time" in wdf.columns:
                        wdf["time"] = pd.to_datetime(wdf["time"], errors="coerce")
            except Exception:
                pass

            rows = _predict(df, cdf, wdf, extend_hours=36)
            return json.dumps(rows)

        elif name == "get_lmp":
            iso = inputs.get("iso", "nyiso")
            df = gp.lmp(iso=iso)
            if df.empty:
                return json.dumps({"error": f"no LMP data for {iso}"})
            if hasattr(df["datetime"].dtype, "tz"):
                df["datetime"] = df["datetime"].dt.strftime("%Y-%m-%dT%H:%M")
            return df.tail(50).to_json(orient="records")

        elif name == "get_fuel_mix":
            df = gp.fuel_mix(
                iso=inputs.get("iso", "all"),
                hours=min(int(inputs.get("hours", 6)), 24),
            )
            if df.empty:
                return json.dumps({"error": "no fuel mix data"})
            df["datetime"] = df["datetime"].dt.strftime("%Y-%m-%dT%H:%M")
            return df.head(300).to_json(orient="records")  # rows arrive newest first

        elif name == "get_weather":
            df = gp._market.weather()
            if df.empty:
                return json.dumps({"error": "no weather data"})
            return df.to_json(orient="records")

        elif name == "get_renewable_summary":
            iso = inputs.get("iso", "all")
            summary = gp.renewable_summary(iso=iso)
            # summary is a dict; serialize safely
            if hasattr(summary, "to_dict"):
                return json.dumps(summary.to_dict())
            return json.dumps(summary if isinstance(summary, dict) else {"data": str(summary)})

        elif name == "get_interconnection_queue":
            df = gp.queue(
                tech=inputs.get("tech"),
                iso=inputs.get("iso"),
                min_mw=float(inputs.get("min_mw", 0)),
            )
            if df.empty:
                return json.dumps({"error": "no queue data matching filters"})
            return df.head(60).to_json(orient="records")

        return json.dumps({"error": f"unknown tool '{name}'"})

    except Exception as exc:
        return json.dumps({"error": str(exc)})


# ── Public entry point ────────────────────────────────────────────────────────

def answer(question: str, gp: "GridPulse", history: list | None = None) -> dict:
    """
    Answer a natural-language grid question using live data.

    Parameters
    ----------
    question : plain-English question from the user
    gp       : live GridPulse client instance (from web/app.py)
    history  : optional list of prior {"role", "content"} messages for
               multi-turn conversations

    Returns
    -------
    {
        "answer":     str   — natural-language answer,
        "tool_calls": list  — [{tool, input}] tools that were called,
        "error":      str | None
    }
    """
    api_key = os.getenv("ANTHROPIC_API_KEY") or _ENV_VALS.get("ANTHROPIC_API_KEY")
    if not api_key:
        return {
            "answer": "",
            "tool_calls": [],
            "error": "ANTHROPIC_API_KEY not set in environment",
        }

    client = anthropic.Anthropic(api_key=api_key)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    system = _SYSTEM.format(now_utc=now_utc)

    messages: list[dict] = list(history or [])
    messages.append({"role": "user", "content": question})

    tool_calls_log: list[dict] = []

    # Agentic loop — Claude may call multiple tools before producing a final answer
    for _round in range(8):
        try:
            resp = client.messages.create(
                model="claude-sonnet-4-5",
                max_tokens=1024,
                system=system,
                tools=_TOOLS,
                messages=messages,
            )
        except anthropic.APIError as exc:
            return {"answer": "", "tool_calls": tool_calls_log, "error": str(exc)}

        if resp.stop_reason == "tool_use":
            # Collect all tool calls in this response turn
            tool_results = []
            for block in resp.content:
                if block.type == "tool_use":
                    result_json = _run_tool(block.name, block.input, gp)
                    tool_calls_log.append({"tool": block.name, "input": block.input})
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result_json,
                    })

            # Feed results back to Claude
            messages.append({"role": "assistant", "content": resp.content})
            messages.append({"role": "user", "content": tool_results})

        elif resp.stop_reason == "end_turn":
            text = next(
                (b.text for b in resp.content if hasattr(b, "text")), ""
            )
            return {"answer": text, "tool_calls": tool_calls_log, "error": None}

        else:
            # Unexpected stop reason
            break

    return {
        "answer": "Could not complete the query within the tool-call limit.",
        "tool_calls": tool_calls_log,
        "error": "loop_limit_reached",
    }
