# GridPulse

A dashboard for the U.S. power grid, with an agent you can ask questions in plain English.

![The grid map with the agent panel open](docs/map-and-agent.png)

It pulls live demand, generation, prices and weather for the seven U.S. grid markets and the Bonneville Power Administration, and puts them on one page. The agent in the corner answers questions from the same data the charts use.

This was a team project at Dartmouth in 2026. I interviewed six utility operators and energy traders before we settled on a first version. Their daily reports had gaps, so we built live numbers before forecasts. Most of the code is mine, written with Claude Code. It's a prototype, and we handed it back to the school when the team graduated. This is a clean copy of a private repo, so the history here is short.

Version 0.2, from December 2026, is a rebuild with Claude Code. It replaced the numbers we had set by hand with measured ones, and it added the tests.

![One region in detail: demand with a 48-hour forecast, what is running, and prices](docs/region.png)

## Run it

You need a free key from the [U.S. Energy Information Administration](https://www.eia.gov/opendata/) (EIA) and Python 3.10 or newer. `python3 --version` says which one you have. The one that comes with a Mac is older, so get a new one from [python.org](https://www.python.org/downloads/).

```bash
git clone https://github.com/leddalewaren/gridpulse-dashboard.git
cd gridpulse-dashboard
python3 -m venv .venv && source .venv/bin/activate      # Windows: py -m venv .venv, then .venv\Scripts\activate
pip install -e .
cp .env.example .env      # then put your key in it. On a Mac, open -e .env opens the file, which Finder hides
python web/app.py         # http://127.0.0.1:8000
```

Only the EIA key is required. The agent needs a Claude API key. PJM and New England need free accounts for their prices, and until they are set the page says how to get one. Everything else works without them.

There's a command line too:

```bash
gridpulse fuel-mix --iso caiso
gridpulse prices --iso nyiso
gridpulse renewable
gridpulse queue --tech solar --stats
```

If something on the page stays empty, `python scripts/check_sources.py` asks every source once and says which one has the problem.

The page is open to your own computer only. `gridpulse serve --host 0.0.0.0` opens it to others. The agent is off then, because every question costs money, and a line in `.env` turns it on.

## Where the numbers come from

| What | Source | How old |
|---|---|---|
| Demand | EIA, and the operator's own numbers for California | 1 to 3 hours, under one in California |
| Generation | the operators' own feeds, for the hours before too, except that the Midwest's are from EIA. EIA for the Mid-Atlantic (PJM) and the utilities | minutes, or a day from EIA |
| Prices | the operators' own feeds | minutes. PJM publishes a day later |
| Day-ahead prices, which only the agent has | the operators' own files, without PJM | settled the day before, for each hour of today and, from about noon, of tomorrow |
| Projects waiting to connect | the seven markets' public queue lists | days to a month |
| Planned plants, retail prices, gas | EIA | days to two months |
| Weather and warnings | Open-Meteo and the National Weather Service. Tonight and tomorrow come from the Service's blend of models | minutes |

The page and the agent say how old their numbers are, and old ones are marked. When a source fails, its last numbers stay for a few hours, with their age, and weather warnings for one hour. After that the page says what is missing. It doesn't fill the gap with a guess.

EIA does. Until a region's reading arrives, it lists the operator's forecast as demand, and when a feed stops, it repeats old numbers, once for eleven days. GridPulse recognizes both and leaves them out. EIA also counts the charging of California's batteries as demand, which at noon is about a third of what it shows. That's why California's demand comes from its grid operator. And for the Midwest, EIA shows today's demand as the operator counts it, and replaces it the next morning with numbers about 2.2% lower. GridPulse lowers today's by that much right away, so that days can be compared.

The national total is EIA's sum of all utilities, corrected by the same amounts. If a region has no reading for an hour, the total holds an estimate for it, mostly from the operator's forecast.

## The demand forecast

EIA publishes the grid operators' own forecasts, but only until midnight. On their own sites some operators look days ahead, each in its own form. GridPulse makes one forecast for the next 48 hours, in the same form for the whole country and eight regions. It's a regression on the last 56 days: hour of the day, kind of day, and the temperature and sunlight in 46 cities. It is refitted every time from the newest data. Thanksgiving, Christmas and eight other days follow curves learned from the past eight years.

Two more steps make it better:

- **The whole country is the sum of its parts:** the eight regions, the utilities of the Southeast, of Florida and of the West, and the rest. Each part sees only its own weather. The single regression that was here before had to sort out the weather of ten areas at once, and was off by 1.7% on the first day. The sum is off by 1.3%.
- **From the morning to midnight, when EIA has it, the grid operator's forecast counts for two thirds.** It is put right first, by its steady gap to EIA's demand and by its newest miss. In seven regions, over the same hours, the operators alone were off by 1.9% on average, GridPulse alone by 2.5%, and the two together by 1.6%. New England is the exception, where the operator alone is better. Most of that gain over the operators comes from knowing the demand of the last hours, which they didn't when they made their forecast.

`scripts/backtest.py` replays the past year, at 736 moments, with the demand and the weather forecasts of each moment. EIA's later corrections are in that demand, because it keeps no first versions. For the whole country the forecast was off by 1.2% on average for the first 24 hours, and "same as yesterday" by 3.5%. For the 24 hours after that it was 2.4% against 5.5%, which is on the strict side, because the replay gets older weather forecasts for them than the real thing. The hardest region is New England, with 3.7% on the first day.

The grid operators' own forecasts are still a little better for the whole country, with 1.1% over the same hours. By region, their lead runs from next to nothing in the Mid-Atlantic to 1.5 points in New England. And the comparison is kind to GridPulse, which knows the newest demand and uses their forecasts until midnight, while most of theirs were made the day before. What GridPulse adds is one forecast in the same form for every region, which goes on where the federal data stops.

That comparison has a trap. Some operators' forecasts are above or below EIA's demand in every usual hour, often because the two don't count the same things. The Midwest's is about 2% higher, though by the operator's own count it is right on average. The script takes such a steady gap out, and the page and the agent mention it. In the Plains it is about 10%, too much for a fair comparison, so that region is left out. So is Southern Company in the national sum, because about a week later EIA's copies of its forecasts are replaced by numbers that nearly equal the demand.

`scripts/holidays.py` learns the special days and tests them on years it hasn't seen. On those days, the average error of seven regions fell from 3.8% to 2.9%, with the weather as it turned out.

## The agent

It's a tool loop on the Claude API with nine tools:

| Tool | What the agent can look up |
|---|---|
| Demand | the newest hour, whole days, any day since 2019 beside today, and growth by year |
| Demand forecast | the next 36 hours, with the error measured in the backtest |
| Prices | the newest by zone or hub, split into energy, congestion and losses |
| Day-ahead prices | what each market settled in advance for every hour of today and tomorrow |
| Generation | by fuel, now, hour by hour and day by day for ten days, with batteries and imports |
| State profile | power prices, bills and use, and the fuel mix since 2005 |
| Weather | now, tonight and tomorrow in 46 cities, and every alert of a state, county by county |
| Renewable share | all regions side by side |
| Projects | what waits for a connection, and what is planned or being built |

It can go around eight times at most, and if it isn't done by then it says so.

A tool that fails sends its error back as the result, so the model can try something else or say what's missing. The tools do the arithmetic, convert the times and say how old each reading is, because that's where the first version went wrong. It called day-old wind "current" and once slipped a decimal place.

After each answer, code compares the figures in it with the tool results. A figure can also follow from others: from a calculation that is written out, as the total of a table, or as the difference or share of two. If one can't be traced, the answer goes back once for a correction. The page prints the tools, the age of their data and the result of that check under the answer. Figures that only the question or an earlier answer has are listed as repeated. When figures in real answers were made wrong on purpose, the check caught more than 8 in 10.

## How it fits together

| File | What it does |
|---|---|
| `gridpulse/_http.py`, `_cache.py` | One way to ask every source: three tries, then a clear error. The last good copy stays for a while if a source goes down. |
| `gridpulse/eia.py` | Federal demand, forecasts and generation. |
| `gridpulse/caiso.py`, `nyiso.py`, `pjm.py`, ... | One client for each grid operator. |
| `gridpulse/queue.py` | Turns seven different queue lists into one table, and reads the federal list of planned plants. |
| `gridpulse/regions.py` | Names, clocks and record demand of every region, in one place. |
| `gridpulse/client.py` | The `GridPulse` object. The page, the command line and the agent all go through it. |
| `gridpulse/demand_model.py`, `holidays.py` | The demand forecast. Its measured error is in `backtest.json`. |
| `gridpulse/intelligence.py` | The "What stands out" list. Fixed rules, no AI. |
| `gridpulse/query_engine.py`, `tools/`, `checks.py` | The agent, its tools (one file for each subject) and the check of its figures. |
| `web/` | A FastAPI backend and the page, in plain JavaScript without libraries. |

`pip install pytest`, then `pytest`, runs more than 800 tests in seconds, without the internet.

## What I'd fix next

- The demand forecast isn't as good as the grid operators' own. New England's has the largest error, probably because so much solar power there sits on roofs, where no meter tells the operator how much it makes.
- The weather behind the forecast comes from one source. In a first test for Texas, the average of two others made the error of the second day a quarter smaller.
- The check on the agent's answers looks at figures. It misses some, and it doesn't notice a wrong explanation around a right number. Most mistakes that are left are of that kind.
