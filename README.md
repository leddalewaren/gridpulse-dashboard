# GridPulse

A dashboard for the U.S. power grid, with an agent you can ask questions in plain English.

![The grid map with the agent panel open](docs/map-and-agent.png)

It pulls live demand, generation, prices and weather for the seven U.S. grid markets and the Bonneville Power Administration, and puts them on one page. The agent in the corner answers questions from the same data the charts use.

This was a team project at Dartmouth in 2026. I interviewed six utility operators and energy traders before we settled on a first version. Their daily reports had gaps, so we built live numbers before forecasts. Most of the code is mine, written with Claude Code. It's a prototype, and we handed it back to the school when the team graduated. This is a clean copy of a private repo, so the history here is short.

![Risk score by market for the next 48 hours, each in its own local time](docs/risk-score.png)

## Run it

You need Python 3.10 or newer and a free key from the [U.S. Energy Information Administration](https://www.eia.gov/opendata/).

```bash
git clone https://github.com/leddalewaren/gridpulse-dashboard.git
cd gridpulse-dashboard
pip install -e .
cp .env.example .env      # then put your key in .env
python web/app.py         # http://127.0.0.1:8000
```

Only the EIA key is required. Without the others, the prices for that market or the agent stay off, and the rest still works.

There's a command line too:

```bash
gridpulse fuel-mix --iso caiso
gridpulse renewable
gridpulse queue --tech solar --stats
```

## How it fits together

| File | What it does |
|---|---|
| `gridpulse/_http.py` | One HTTP client for everything. It tries a request up to three times and waits longer each time. |
| `gridpulse/eia.py` | Federal demand, generation and gas data, cached for five minutes. If the API goes down it returns the last good copy. |
| `gridpulse/caiso.py`, `nyiso.py`, `pjm.py`, ... | One client for each grid operator. PJM allows six requests a minute, so its prices have a 15-second cache of their own. |
| `gridpulse/client.py` | The `GridPulse` object. The page, the command line and the agent all go through it. |
| `gridpulse/forecasting.py` | A risk score from 0 to 100 for each market and hour. The weights are set by hand, so it ranks hours. It doesn't predict a price. |
| `gridpulse/demand_model.py` | A 36-hour demand forecast from the usual shape of the day and the temperature. |
| `gridpulse/query_engine.py` | The agent. |
| `web/` | A FastAPI backend and the page, in JavaScript. |

## The agent

It's a tool loop on the Claude API with seven tools: demand, demand forecast, prices, fuel mix, weather, a renewables summary and the interconnection queue. It can go around eight times at most, and if it isn't done by then it says so.

A tool that fails sends its error back as the result, so the model can try something else or say what's missing. Every answer comes back with the tools it called and the inputs it used, and the page prints the tools under the answer.

## What I'd fix next

- The prompt tells the agent to call a tool before it answers and never guess at a number. Nothing in the loop checks that it did.
- The demand forecast has a step that compares the last three days with the week before. It needs ten days of history and only gets seven, so for now it does nothing.
- There are no automated tests.
