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
| Weather and warnings | Open-Meteo and the National Weather Service. Tonight and tomorrow come from the Service's blend of models, and the weather for the demand forecast from ECMWF's AI model | minutes. The AI model's newest run is 6 to 15 hours old |

The page and the agent say how old their numbers are, and old ones are marked. When a source fails, its last numbers stay for a few hours, with their age, and weather warnings for one hour. After that the page says what is missing. It doesn't fill the gap with a guess.

EIA does. Until a region's reading arrives, it lists the operator's forecast as demand, and when a feed stops, it repeats old numbers, once for eleven days. GridPulse recognizes both and leaves them out. EIA also counts the charging of California's batteries as demand, which at noon is about a third of what it shows. That's why California's demand comes from its grid operator. And for the Midwest, EIA shows today's demand as the operator counts it, and replaces it the next morning with numbers about 2.2% lower. GridPulse lowers today's by that much right away, so that days can be compared.

The national total is EIA's sum of all utilities, corrected by the same amounts. If a region has no reading for an hour, the total holds an estimate for it, mostly from the operator's forecast.

## The demand forecast

EIA publishes the grid operators' own forecasts, but only until midnight. On their own sites some operators look days ahead, each in its own form. GridPulse makes one forecast for the next 48 hours, in the same form for the whole country and eight regions.

It's a regression on the last 56 days: hour of the day, kind of day, temperature and sunlight. It is refitted every time from the newest data. Thanksgiving, Christmas and eight other days follow curves learned from the past eight years. Three more steps made it better for the whole country, and a fourth for single regions. Each line includes the ones above it, all on the same moments of the past year, about 650 of them:

| Average miss for the whole country | First 24 hours | Hours 25 to 48 |
|---|---|---|
| One regression for the total | 1.7% | 2.6% |
| Each part of the country with its own weather, then added up | 1.3% | 1.8% |
| plus the operators' forecasts, while EIA has them | 1.2% | 1.8% |
| plus the weather from an AI model | 1.1% | 1.5% |
| plus solar panels on roofs, and more places in New England and the Midwest | 1.1% | 1.5% |
| For scale: the same as yesterday | 3.5% | 5.5% |

- **Own weather:** the eight regions, the utilities of the Southeast, of Florida and of the West, and the rest each see only their own weather. A single regression had to sort out the weather of ten areas at once.
- **The operators' forecasts** count for two thirds from the morning to midnight. They are put right first, by their steady gap to EIA's demand and by their newest miss. In seven regions, over the hours until midnight, the operators alone were off by 1.9% on average, GridPulse alone by 2.0%, and the two together by 1.5%. About half of the gain over the operators comes from knowing the demand of the last hours, which they didn't when they made their forecasts. New England is the exception, where the operator alone is better.
- **The AI model** is the one of the European weather centre, ECMWF. With it, the forecast was better in every region than with Open-Meteo's usual choice, which steps in only when the AI model has gaps. It helped most in summer: in July and August the country's error on the first day fell from 1.3% to 0.9%. From September to December it stayed at 1.2%, and only the second day got better, from 1.9% to 1.6%.
- **Solar panels on roofs** take megawatts off the demand, and the grid operator can't see how many. It is the same amount whether much power is used or little. So the model adds to the past demand what the panels may have made, forecasts that sum, and takes off what they will make. How much fits is found anew each time. With that and eight more places for the weather, the error on the first day became 5% smaller in California, 7% in New England and 4% in the Midwest.

`scripts/backtest.py` replays the year with what was known at each moment: the demand, and the runs of the weather model that were out by then. Two things that nobody knew then are in it: EIA's later corrections of the demand, because EIA keeps no first versions, and settings that were chosen on days of the same year. So there is a second test, on a summer that nobody had looked at, May 1 to October 12, 2025. The country's error was 1.0% on the first day and 1.4% on the second there. The version without the AI model, the roofs and the extra places had 1.3% and 2.0%.

The script repeats the last two lines of the table. The others were measured once, on December 25, 2026. The first three are a little too good: the archive lacks some of the weather runs that the page would have had, and later ones stand in for them. So the AI model helps at least as much as the table says. The hardest region is New England, with 2.9% on the first day.

The grid operators' own forecasts are still a little better. For the whole country they were off by 0.9% over the same hours of the first day, and GridPulse by 1.1%. By region, they lead in five of seven, by 0.1 to 0.7 points. The Northwest is a tie, and in the Mid-Atlantic GridPulse leads by 0.2. The comparison is kind to GridPulse, which knows the newest demand and uses their forecasts until midnight, while most of theirs were made the day before. What GridPulse adds is one forecast in the same form for every region, which goes on where the federal data stops.

That comparison has three traps. Some operators' forecasts are above or below EIA's demand in every usual hour, often because the two don't count the same things. The Midwest's is about 2% higher, though by the operator's own count it is right on average. The script takes such a steady gap out, and the page and the agent mention it. In the Plains it is about 10%, too much for a fair comparison, so that region is left out. In the operators' national sum, Southern Company is left out, too, because about a week later EIA's copies of its forecasts are replaced by numbers that nearly equal the demand. And for three weeks in January and February 2026, EIA's sum lacked about 13 GW of forecasts. GridPulse notices that now, and those weeks don't count. With them, the operators would look no better than GridPulse.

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

- The demand forecast is still behind the grid operators', with 1.1% against 0.9% for the whole country. The gap is widest in New England, with 2.9% against 2.2%. So much solar power sits on roofs there, where the operator can't see how much it makes.
- The check on the agent's answers looks at figures. It misses some, and it doesn't notice a wrong explanation around a right number. Most mistakes that are left are of that kind.
