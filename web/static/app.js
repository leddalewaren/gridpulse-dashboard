// The page: asks the server for each part and draws it. Every part loads on its own, so if one source is
// down, its panel says so and the rest works.

import {
  h,
  get,
  number,
  dollars,
  gigawatts,
  power,
  percent,
  clock,
  dayAndClock,
  when,
  day,
  age,
  ago,
  countOn,
  missing,
  HOUR,
  DAY,
} from "./format.js";
import {
  FUELS,
  fuelOf,
  shade,
  scaleBar,
  withTip,
  lineChart,
  stackChart,
  barList,
  heatmap,
  usMap,
  legend,
  spark,
  NO_DATA,
} from "./charts.js";
import { startAgent } from "./agent.js";

const $ = (id) => document.getElementById(id);
const BLUE = "#338ced",
  ORANGE = "#e76624",
  GREY = "#8b93a0";
const LEVELS = { critical: "very high", high: "high", moderate: "medium", normal: "low" };
const EASTERN = "America/New_York";

let regions = {},
  shapes = null,
  latest = null,
  layer = "demand",
  plantKind = "",
  updated = null; // the time of the last good numbers
let focus = location.hash.slice(1);
addEventListener("hashchange", () => choose(location.hash.slice(1))); // "Back", from a section to a region
const tables = {}; // what the "Table" buttons show: {columns, rows} by name

// The last region, for a reload while the address names a section. A browser that refuses cookies refuses this, too
function remembered(iso) {
  try {
    if (iso) sessionStorage.region = iso;
    return sessionStorage.region;
  } catch {
    return "";
  }
}

// Runs one part of the page, and tells whether all of it worked. `work` returns false if something is still missing,
// and LATE if the reader chose something else in the meantime, so that its answer isn't shown.
// While it loads again, the old numbers stay visible but dimmed
const LATE = Symbol();
async function part(host, work) {
  const box = typeof host === "string" ? $(host) : host;
  let complete;
  box.classList.add("loading");
  try {
    complete = await work(box);
  } catch (error) {
    console.error(error);
    if (!box.dataset.drawn)
      box.replaceChildren(
        h(
          "p",
          { class: "empty" },
          error.message,
          error.steps
            ? h(
                "ol",
                {},
                error.steps.map((step) => h("li", {}, step)),
              )
            : null,
        ),
      );
    return false;
  } finally {
    box.classList.remove("loading");
    box.style.minHeight = "";
  }
  if (complete === LATE) return true;
  box.dataset.drawn = "yes";
  return complete !== false;
}
const forget = (...ids) =>
  ids.forEach((id) => {
    delete $(id).dataset.drawn;
  });

// ── Tables behind the charts ───────────────────────────────────────────────

document.querySelectorAll("[data-table]").forEach((button) =>
  button.addEventListener("click", () => {
    const on = button.getAttribute("aria-pressed") !== "true";
    button.setAttribute("aria-pressed", on);
    button.textContent = on ? "Chart" : "Table";
    showTable(button.dataset.table);
  }),
);
function showTable(name) {
  const button = document.querySelector(`[data-table="${name}"]`),
    chart = button.closest(".panel").querySelector(".chart");
  const on = button.getAttribute("aria-pressed") === "true",
    old = chart.parentElement.querySelector(".data-table"),
    before = old?.scrollTop;
  old?.remove();
  chart.hidden = on && name in tables; // without a table, the chart's place says why
  if (!on || !tables[name]) return;
  const { columns, rows, newest = 0 } = tables[name],
    table = h("div", { class: "data-table scroll tall" }, dataTable(columns, rows));
  chart.after(table);
  // A table with a forecast starts with hours that have no reading yet. It opens a little above the newest reading,
  // where every column has a number, and stays where the reader left it when the numbers are loaded again
  const line = table.querySelectorAll("tbody tr")[Math.max(0, newest - 3)];
  table.scrollTop = before ?? (line ? line.offsetTop - table.querySelector("thead").offsetHeight : 0);
}
function dataTable(columns, rows) {
  return h(
    "table",
    {},
    h(
      "thead",
      {},
      h(
        "tr",
        {},
        columns.map((c) => h("th", { scope: "col" }, c)),
      ),
    ),
    h(
      "tbody",
      {},
      rows.map((row) =>
        h(
          "tr",
          {},
          row.map((cell, i) => h("td", { class: i ? "num" : null }, cell)),
        ),
      ),
    ),
  );
}

// ── The numbers at the top ─────────────────────────────────────────────────

function tile(name, value, unit, about, extra) {
  return h(
    "article",
    { class: "tile" },
    h("h2", {}, name),
    h("div", { class: "tile-value" }, h("strong", {}, value), unit ? h("span", {}, unit) : null, extra || null),
    h("p", {}, about),
  );
}
function drawTiles(now) {
  const { total, gas, storage } = now,
    problem = (name, text) => now.problems[name] || text;
  const priced = now.regions
    .filter((r) => r.price && !isOld(r.price.datetime, OLD_PRICE))
    .sort((a, b) => a.price.average - b.price.average);
  const older = now.regions.filter((r) => r.generation && isOld(r.generation.datetime, 3)).map((r) => label(r.iso));
  const warned = now.regions.filter((r) => r.alerts.some((a) => !a.event.endsWith("Watch")));
  // The last price that is at least a week older. Around holidays, five trading days take longer
  const before = gas?.findLast((g) => new Date(gas.at(-1).date) - new Date(g.date) >= 7 * DAY),
    week = before ? (gas.at(-1).price_mmbtu / before.price_mmbtu - 1) * 100 : null;
  $("now").replaceChildren(
    tile(
      "U.S. demand",
      total ? gigawatts(total.mw, 0) : "–",
      "GW",
      total
        ? `${percent(total.percent_of_record)} of the record, in the hour to ${clock(total.datetime, EASTERN)}`
        : problem("total", "EIA has no recent total"),
    ),
    tile(
      "Average price",
      dollars(now.average_price),
      "/MWh",
      priced.length
        ? `in ${priced.length} markets, from ${dollars(priced[0].price.average, 0)} in ${place(priced[0].iso)} to ${dollars(priced.at(-1).price.average, 0)} in ${place(priced.at(-1).iso)}`
        : problem("prices", "No market has a current price"),
    ),
    tile(
      "Renewable share",
      percent(now.renewable_percent),
      "",
      now.renewable_percent === null
        ? problem("shares", "No data")
        : `of generation in ${now.renewable_regions} regions, hydro included${older.length ? `. Older reading: ${older.join(", ")}` : ""}`,
    ),
    tile(
      "Natural gas",
      gas ? dollars(gas.at(-1).price_mmbtu) : "–",
      "/MMBtu",
      gas
        ? `Henry Hub, ${day(gas.at(-1).date)}${week === null ? "" : `, ${number(Math.abs(week))}% ${week < 0 ? "down" : "up"} on the week`}`
        : problem("gas", "No price"),
      gas ? spark(gas.map((g) => g.price_mmbtu)) : null,
    ),
    tile(
      "Weather warnings",
      now.problems.alerts ? "–" : String(warned.length),
      warned.length === 1 ? "region" : "regions",
      now.problems.alerts ||
        (warned.length ? warned.map((r) => place(r.iso)).join(", ") : "None in the eight regions below"),
    ),
  );
}
const label = (iso) => regions[iso]?.label || iso;
const place = (iso) => regions[iso]?.place || label(iso); // for people who don't know the abbreviations

// ── Region cards ───────────────────────────────────────────────────────────

// A number that is older than usual says so. PJM's renewable share always does, because it has no live feed without a
// key
const isOld = (time, hours) => Date.now() - new Date(time) > hours * HOUR;
const OLD_PRICE = 1.5; // hours, the same as in web/app.py
const aged = (text, time, hours) => [
  text,
  isOld(time, hours) ? h("small", {}, ` (${age(time).replace(" ago", "")})`) : "",
];

function drawCards(now) {
  $("cards").replaceChildren(
    ...now.regions.map((r) => {
      const region = regions[r.iso],
        share = r.demand?.stress_pct;
      const warnings = r.alerts.filter((a) => !a.event.endsWith("Watch"));
      const price = r.price;
      return h(
        "button",
        {
          class: `card${r.iso === focus ? " active" : ""}`,
          type: "button",
          "data-iso": r.iso,
          "aria-pressed": r.iso === focus,
          onclick: () => choose(r.iso),
        },
        h(
          "span",
          { class: "card-top" },
          h("b", {}, region.label),
          warnings.length
            ? withTip(
                h("em", { class: "warn" }, "▲ ", warnings.length === 1 ? "warning" : `${warnings.length} warnings`),
                "Weather warnings",
                warnings.map((a) => ({ value: a.event, name: a.states })),
              )
            : null,
        ),
        h("span", { class: "card-name" }, region.name),
        h("span", { class: "card-main" }, h("strong", {}, r.demand ? gigawatts(r.demand.current_mw) : "–"), " GW"),
        h(
          "span",
          { class: "meter", title: "Share of the record" },
          h("i", { class: r.demand?.stress_level, style: { width: `${Math.min(100, share || 0)}%` } }),
        ),
        h(
          "span",
          { class: "card-line" },
          r.demand
            ? aged(`${percent(share)} of record, ${LEVELS[r.demand.stress_level]}`, r.demand.datetime, 4)
            : "No demand data",
        ),
        h(
          "span",
          { class: "card-pair" },
          h("span", {}, "Price"),
          h("b", {}, price ? aged(dollars(price.average), price.datetime, OLD_PRICE) : r.price_note),
        ),
        h(
          "span",
          { class: "card-pair" },
          h("span", {}, "Renewable"),
          h("b", {}, r.generation ? aged(percent(r.generation.renewable_pct), r.generation.datetime, 3) : "–"),
        ),
        h(
          "span",
          { class: "card-pair" },
          h("span", {}, r.weather ? r.weather.city : "Weather"),
          h("b", {}, r.weather ? aged(`${number(r.weather.temp_f)}°F ${r.weather.icon}`, r.weather.datetime, 3) : "–"),
        ),
      );
    }),
  );
}

// ── The map ────────────────────────────────────────────────────────────────

const PLANT_KINDS = ["", "Solar", "Battery", "Gas", "Wind", "Nuclear"];
const LAYERS = {
  demand: {
    tab: "Demand",
    about: "Newest demand of each state's grid region, as a share of the region's record",
    draw(data) {
      const at = data.states,
        value = (c) => at[c]?.stress_pct;
      return {
        fill: (c) => shade(value(c), 30, 100),
        scale: scaleBar(30, 100, (v) => `${v}%`),
        tip: (c) =>
          at[c] && [
            regions[at[c].region].name,
            [
              { value: percent(value(c), 1), name: "of record demand" },
              { value: power(at[c].current_mw), name: `hour to ${when(at[c].datetime, regions[at[c].region].tz)}` },
              {
                value: power(at[c].peak_mw),
                name: `record, ${day(regions[at[c].region].record_day, { month: "short", year: "numeric" })}`,
              },
            ],
          ],
        note: "Alaska, Hawaii and New Mexico are in none of the 18 regions GridPulse follows.",
      };
    },
  },
  prices: {
    tab: "Prices",
    about: "The newest price of a megawatt-hour in the wholesale market",
    draw(data) {
      const at = data.states,
        values = Object.values(at)
          .map((x) => x.price)
          .filter((v) => !missing(v)),
        low = Math.min(0, ...values),
        high = Math.max(40, ...values);
      return {
        fill: (c) => shade(at[c]?.price, low, high),
        scale: scaleBar(low, high, (v) => dollars(v, 0)),
        label: (c) => (missing(at[c]?.price) ? "" : dollars(at[c].price, 0)),
        tip: (c) =>
          at[c] && [
            shapes.states[c].name,
            missing(at[c].price)
              ? [{ value: at[c].note, name: `for ${label(at[c].region)} prices` }]
              : [
                  { value: dollars(at[c].price), name: "per MWh" },
                  { value: label(at[c].region), name: at[c].zone || `average of ${at[c].zones} zones` },
                ],
            at[c].datetime ? `${when(at[c].datetime, regions[at[c].region].tz)}, ${at[c].market}` : "",
          ],
        note: "Grey states have no wholesale market with public prices, need a free key, or gave no answer.",
      };
    },
  },
  warnings: {
    tab: "Warnings",
    about: "Active weather warnings and watches that can strain a grid, in every state",
    draw(data) {
      const at = data.states,
        real = (c) => at[c]?.some((a) => !a.event.endsWith("Watch"));
      return {
        fill: (c) => (real(c) ? "#b9632f" : at[c] ? "#6e5a2b" : NO_DATA),
        scale: legend([
          { name: "Warning: expected or happening", color: "#b9632f", box: true },
          { name: "Watch: possible", color: "#6e5a2b", box: true },
        ]),
        tip: (c) =>
          at[c] && [
            shapes.states[c].name,
            at[c].map((a) => {
              const from = new Date(a.begins) > Date.now() ? `from ${dayAndClock(a.begins, a.tz)} ` : "";
              const until = `until ${a.until ? dayAndClock(a.until, a.tz) : "further notice"}`;
              return { value: a.event, name: `${a.areas} ${a.areas === 1 ? "area" : "areas"}, ${from}${until}` };
            }),
            at[c][0].why,
          ],
        note: Object.keys(at).length
          ? "Heat, cold, snow, ice, wind, storms and fire weather. Floods, advisories and marine warnings are left out."
          : "There is no such warning anywhere in the country right now.",
      };
    },
  },
  plants: {
    tab: "Planned plants",
    about: "Power plants of 50 MW and more that are planned or being built",
    draw(data) {
      const kind = plantKind,
        points = data.points.filter((p) => !kind || p.technology.includes(kind));
      const total = points.reduce((sum, p) => sum + p.capacity_mw, 0);
      return {
        fill: () => "#181d24",
        tip: () => null,
        points: points.map((p) => ({
          lat: p.lat,
          lon: p.lon,
          size: 1.5 + Math.sqrt(p.capacity_mw) / 4.5,
          tip: [
            p.project,
            [
              { value: power(p.capacity_mw), name: p.technology },
              {
                value: [...new Set([p.planned_year, p.last_year])].filter(Boolean).join(" to ") || "–",
                name: "planned start",
              },
            ],
            `${p.state}. ${p.status}`,
          ],
        })),
        scale: h(
          "div",
          { class: "tabs" },
          PLANT_KINDS.map((k) =>
            h(
              "button",
              {
                type: "button",
                class: k === kind ? "active" : "",
                onclick: () => {
                  plantKind = k;
                  loadMap();
                },
              },
              k || "All",
            ),
          ),
        ),
        note: `${number(new Set(points.map((p) => p.plant)).size)} plants, ${gigawatts(total, 0)} GW. ${data.source}.`,
      };
    },
  },
  "data-centers": {
    tab: "Data centers",
    about: "Data centers on the open map, by county",
    draw(data) {
      const at = data.states,
        most = Math.max(...Object.values(at).map((x) => x.data_centers));
      return {
        fill: (c) => shade(at[c]?.data_centers ?? 0, 0, most * 1.6),
        scale: scaleBar(0, most, (v) => number(v), most * 1.6),
        tip: (c) => [
          shapes.states[c].name,
          [
            { value: number(at[c]?.data_centers || 0), name: "data centers" },
            { value: number(at[c]?.floor_million_sqft || 0, 1), name: "million square feet" },
          ],
        ],
        points: data.points.map((p) => ({
          lat: p.lat,
          lon: p.lon,
          size: 1.6 + Math.sqrt(p.data_centers) * 1.5,
          tip: [
            `${p.county}, ${p.state}`,
            [
              { value: number(p.data_centers), name: p.data_centers === 1 ? "data center" : "data centers" },
              { value: number(p.floor_million_sqft, 1), name: "million square feet" },
            ],
          ],
        })),
        note: "Volunteers map these, so some are missing. Source: IM3 Open Source Data Center Atlas, from OpenStreetMap.",
      };
    },
  },
  "power-cost": {
    tab: "Power cost",
    about: "What industry pays for electricity, in cents per kilowatt-hour",
    draw(data) {
      const at = data.states,
        period = Object.values(at)[0]?.period;
      return {
        fill: (c) => shade(at[c]?.price_cents_kwh, 4, 22),
        scale: scaleBar(4, 22, (v) => `${v}¢`),
        label: (c) => (at[c] ? number(at[c].price_cents_kwh, 1) : ""),
        tip: (c) =>
          at[c] && [
            shapes.states[c].name,
            [
              { value: `${number(at[c].price_cents_kwh, 2)}¢`, name: "per kWh" },
              missing(at[c].delta_pct)
                ? null
                : {
                    value: `${at[c].delta_pct > 0 ? "+" : "−"}${number(Math.abs(at[c].delta_pct), 1)}%`,
                    name: "against the 12 months before",
                  },
            ].filter(Boolean),
          ],
        note: `EIA, ${period ? day(`${period}-15`, { month: "long", year: "numeric" }) : "newest month"}. 22¢ and more have the same color${at.HI ? `, and Hawaii pays ${number(at.HI.price_cents_kwh)}¢` : ""}.`,
      };
    },
  },
  cooling: {
    tab: "Cooling need",
    about: "Cooling degree days of the last 12 months. More of them means more power for air conditioning",
    draw(data) {
      const at = data.states,
        until = Object.values(at)[0]?.until;
      return {
        fill: (c) => shade(at[c]?.cooling, 0, 3600),
        scale: scaleBar(0, 3600, (v) => number(v)),
        tip: (c) =>
          at[c] && [
            shapes.states[c].name,
            [
              { value: number(at[c].cooling), name: "cooling degree days" },
              { value: number(at[c].heating), name: "heating degree days" },
            ],
            "Base 65°F, weighted by where people live",
          ],
        note: `NOAA, 365 days to ${until ? day(until) : "now"}. The mainland only.`,
      };
    },
  },
};

function drawTabs() {
  $("map-tabs").replaceChildren(
    ...Object.entries(LAYERS).map(([key, l]) =>
      h(
        "button",
        {
          type: "button",
          role: "tab",
          "data-layer": key,
          onclick: () => {
            layer = key;
            markTab();
            forget("map");
            loadMap();
          },
        },
        l.tab,
      ),
    ),
  );
  markTab();
}
// Only marks the chosen tab. A new button in its place would lose the keyboard's focus
function markTab() {
  for (const button of $("map-tabs").children) {
    const on = button.dataset.layer === layer;
    button.classList.toggle("active", on);
    button.setAttribute("aria-selected", on);
  }
}
const loadMap = () =>
  part("map", async (box) => {
    const asked = layer,
      l = LAYERS[asked];
    $("map-title").textContent = l.tab;
    $("map-about").textContent = l.about;
    const data = await get(`/api/map/${asked}`).catch((error) => {
      if (asked === layer && !box.dataset.drawn) $("map-foot").replaceChildren(); // still the legend of the layer before
      throw error;
    });
    if (asked !== layer) return LATE; // someone chose another layer in the meantime
    const drawn = l.draw(data);
    usMap(box, shapes, {
      ...drawn,
      tipFor: drawn.tip,
      open: (code) => {
        const region = stateRegion(code);
        return region ? () => choose(region) : null;
      },
    });
    const foot = $("map-foot"),
      held = foot.contains(document.activeElement); // on "Solar" or "Gas" below the map
    foot.replaceChildren(drawn.scale || "", h("span", {}, drawn.note));
    if (held) foot.querySelector(".active")?.focus();
  });
const stateRegion = (code) =>
  Object.keys(regions).find((key) => regions[key].main && regions[key].states.includes(code));

// ── What stands out ────────────────────────────────────────────────────────

const loadSignals = () =>
  part("signals", async (box) => {
    const rows = await get("/api/signals"),
      marks = { alert: "●", warning: "▲", info: "○" },
      words = { alert: "Alert", warning: "Watch out", info: "Good to know" };
    box.replaceChildren(
      ...(rows.length
        ? rows.map((r) =>
            h(
              "li",
              { class: r.level },
              h("i", { title: words[r.level], "aria-label": words[r.level] }, marks[r.level]),
              h("div", {}, h("b", {}, r.headline), h("p", {}, r.detail)),
            ),
          )
        : [h("li", {}, h("div", {}, h("b", {}, "A quiet moment"), h("p", {}, "No rule found anything unusual.")))]),
    );
  });

// ── One region in detail ───────────────────────────────────────────────────

const time = (row) => new Date(row.datetime).getTime();

function demandLines(data, tz) {
  const line = (rows, name, color, extra = {}) => ({
    name,
    color,
    points: rows.map((r) => [time(r), r.mw / 1000]),
    ...extra,
  });
  const actual = line(data.actual, "Demand", BLUE),
    last = actual.points.at(-1);
  // The forecast can begin before the newest reading. Draw it from there on only
  const coming = data.forecast.filter((r) => time(r) > last[0]),
    ahead = coming.map((r) => [time(r), r.gw]);
  const series = [];
  if (data.operator.length) series.push(line(data.operator, "Operator's forecast", GREY, { thin: true }));
  if (ahead.length)
    series.push({
      name: "GridPulse forecast",
      color: ORANGE,
      points: [last, ...ahead],
      joined: true, // the line begins at the newest reading, which is no forecast
      band: coming.map((r) => [time(r), r.low_gw, r.high_gw]),
    });
  series.push(actual);
  const byTime = new Map();
  for (const l of series)
    for (const [t, v] of l.points.slice(l.joined ? 1 : 0)) byTime.set(t, { ...byTime.get(t), [l.name]: v });
  const names = ["Demand", "Operator's forecast", "GridPulse forecast"].filter((n) => series.some((l) => l.name === n));
  const hours = [...byTime].sort((a, b) => b[0] - a[0]);
  return {
    series,
    items: names.map((name) => ({ name, color: series.find((l) => l.name === name).color })),
    columns: ["Hour to", ...names.map((n) => `${n}, GW`)],
    rows: hours.map(([t, v]) => [dayAndClock(t, tz), ...names.map((n) => number(v[n], 1))]),
    newest: hours.findIndex(([t]) => t === last[0]), // the row of the newest reading
  };
}

function choose(iso) {
  if (!regions[iso]?.main) return;
  const changed = iso !== focus;
  focus = iso;
  history.replaceState(null, "", `#${iso}`);
  remembered(iso);
  document.querySelectorAll(".card").forEach((card) => {
    const on = card.dataset.iso === iso;
    card.classList.toggle("active", on);
    card.setAttribute("aria-pressed", on);
  });
  if (changed) {
    clearFocus();
    loadFocus();
  }
  showChosen();
}

// One region's numbers must not stand under the name of the next, not while that loads and not if it fails. The boxes
// keep their size until something new is in them, so that nothing jumps
function clearFocus() {
  const boxes = ["demand-chart", "mix", "prices", "history-chart"];
  forget(...boxes);
  for (const id of boxes) {
    $(id).observer?.disconnect(); // or it would draw the old chart again when the page gets narrower
    $(id).style.minHeight = `${$(id).offsetHeight}px`;
  }
  const words = ["focus-about", "demand-note", "mix-about", "mix-note", "prices-about", "prices-note"];
  for (const id of [...boxes, ...words, "demand-legend", "history-about", "history-legend", "history-note"])
    $(id).replaceChildren();
  for (const name of ["demand", "history"]) {
    delete tables[name];
    showTable(name);
  }
}

// Moves the page only if the chosen region is out of sight. The cards stay in view too, where both have room. On a
// phone they don't
function showChosen() {
  const top = 72, // below the bar at the top, as in style.css
    room = innerHeight - 90, // the first chart's title and numbers need this much
    cards = $("regions").getBoundingClientRect().top,
    detail = $("focus").getBoundingClientRect().top;
  if (detail >= top && detail <= room) return;
  $(top + detail - cards <= room ? "regions" : "focus").scrollIntoView({
    behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
    block: "start",
  });
}

function loadFocus() {
  const iso = focus,
    region = regions[iso],
    stale = () => iso !== focus;
  if (!region?.main) return false; // the numbers at the top, which choose the first region, aren't there yet
  $("focus-title").textContent = `${region.name}: demand`;
  const demand = get(`/api/demand?iso=${iso}`),
    generation = get(`/api/generation?iso=${iso}`);
  const chart = part("demand-chart", async (box) => {
    const data = await demand;
    if (stale()) return LATE;
    const drawn = demandLines(data, region.tz),
      last = data.actual.at(-1);
    $("focus-about").textContent =
      `${power(last.mw)} in the hour to ${when(last.datetime, region.tz)}. The record is ${power(region.record_mw)}, from ${day(region.record_day, { month: "long", year: "numeric" })}.`;
    $("demand-legend").replaceChildren(legend(drawn.items));
    $("demand-note").textContent = [data.usual_error, data.operator_note, data.forecast_problem]
      .filter(Boolean)
      .join(" ");
    lineChart(box, { series: drawn.series, tz: region.tz, unit: "GW", now: Date.now(), height: 270 });
    tables.demand = drawn;
    showTable("demand");
    return !data.forecast_problem;
  });
  part("mix", async (box) => {
    const data = await generation;
    if (stale()) return LATE;
    drawMix(box, data);
  });
  part("history-chart", async (box) => {
    const data = await generation;
    if (stale()) return LATE;
    drawHistory(box, data, region);
  });
  Promise.all([demand, generation]).then(
    ([used, made]) => stale() || $("mix-note").append(fromElsewhere(used, made)),
    () => {}, // the panel of the one that failed says so
  );
  part("prices", async (box) => {
    if (!region.market) {
      box.replaceChildren(
        h(
          "p",
          { class: "empty" },
          `${region.label} is a federal power seller without a market of its own, so there is no price to show.`,
        ),
      );
      return;
    }
    if (region.missing_key) {
      const steps = region.missing_key.map((step) => h("li", {}, step));
      box.replaceChildren(
        h("div", { class: "empty" }, h("p", {}, `${region.label} prices need a free key:`), h("ol", {}, steps)),
      );
      return;
    }
    const data = await get(`/api/prices?iso=${iso}`);
    if (stale()) return LATE;
    const zones = data.zones;
    $("prices-about").textContent =
      `${dollars(data.average)} per MWh on average, ${when(zones[0].datetime, region.tz)}`;
    const why = iso === "ercot" ? "full power lines keep" : "full power lines or losses keep"; // Texas doesn't price losses
    $("prices-note").textContent = [
      `${zones[0].market.replace(/^\w/, (c) => c.toUpperCase())}. Where zones differ, ${why} cheap power from getting there.`,
      data.note,
    ]
      .filter(Boolean)
      .join(" ");
    barList(
      box,
      zones.map((z) => ({
        name: z.zone,
        value: z.lmp,
        label: dollars(z.lmp),
        tip: {
          title: z.zone,
          rows: [
            { value: dollars(z.lmp), name: "price" },
            ...["energy", "congestion", "loss"]
              .filter((k) => !missing(z[k]))
              .map((k) => ({ value: dollars(z[k]), name: k })),
          ],
        },
      })),
    );
  });
  return chart;
}

// What batteries and pumped water give back right now. Below zero, they take in power
const fromStorage = (data) =>
  data.now.filter((r) => data.storage_codes.includes(r.fuel_code)).reduce((total, r) => total + r.mwh, 0);

// One more sentence if a region clearly makes less than it uses in the same hour. Its demand is measured if that reading
// is out, otherwise it is GridPulse's forecast. "Clearly" is more than 5%, and more than the forecast is usually off
function fromElsewhere(demand, generation) {
  const sum = generation.summary;
  if (!sum) return "";
  const hour = Math.ceil(new Date(sum.datetime) / HOUR) * HOUR,
    made = sum.total_mwh + Math.max(0, fromStorage(generation)),
    measured = demand.actual.find((r) => time(r) === hour)?.mw,
    likely = demand.forecast.find((r) => time(r) === hour),
    used = measured ?? likely?.gw * 1000;
  if (!(made < used * 0.95 && (measured || made < likely.low_gw * 1000))) return "";
  return measured
    ? ` Demand was ${power(used)}, and the rest came from other regions.`
    : ` Demand is likely near ${power(used)}, and the rest comes from other regions.`;
}

function drawMix(box, data) {
  const sum = data.summary,
    made = data.now.filter((r) => !data.storage_codes.includes(r.fuel_code) && Math.abs(r.mwh) >= 0.5);
  if (!sum) throw new Error("No generation data right now");
  const live = Date.now() - new Date(sum.datetime) < 3 * HOUR;
  $("mix-title").textContent = live ? "Running now" : "Newest generation";
  $("mix-about").replaceChildren(`${power(sum.total_mwh)}, `, ago(sum.datetime), `. Source: ${sum.source}`);
  barList(
    box,
    made.map((r) => ({
      name: r.fuel,
      value: Math.max(0, r.mwh),
      label: percent((Math.max(0, r.mwh) / sum.total_mwh) * 100),
      color: fuelOf(r.fuel_code).color,
      tip: { title: r.fuel, rows: [{ value: power(r.mwh), name: "running" }] },
    })),
  );
  const storage = fromStorage(data);
  $("mix-note").textContent =
    `${percent(sum.renewable_pct)} renewable, ${percent(sum.carbon_free_pct)} carbon-free with nuclear, about ${number(sum.co2_lbs_mwh)} lbs of CO2 per MWh.${Math.abs(storage) >= 1 ? ` Storage is ${storage > 0 ? "giving back" : "taking in"} ${power(Math.abs(storage))}.` : ""}`;
}

function drawHistory(chart, data, region) {
  if (!data.history.length) throw new Error(data.history_problem || "No hourly data");
  const hours = new Map();
  const both = data.history.some((row) => row.fuel_code === "VER"), // Bonneville puts its solar farms with the wind
    named = (fuel) => (both && fuel.name === "Wind" ? "Wind + Solar" : fuel.name);
  for (const row of data.history) {
    if (data.storage_codes.includes(row.fuel_code)) continue; // storage moves power, it doesn't make any
    const t = time(row),
      name = named(fuelOf(row.fuel_code));
    if (!hours.has(t)) hours.set(t, {});
    hours.get(t)[name] = (hours.get(t)[name] || 0) + row.mwh / 1000;
  }
  const rows = [...hours].sort((a, b) => a[0] - b[0]).map(([t, parts]) => ({ t, parts }));
  const keys = FUELS.map((fuel) => ({ ...fuel, name: named(fuel) })).filter((fuel) =>
    rows.some((row) => row.parts[fuel.name] > 0.0005),
  );
  const top = Math.max(...rows.map((row) => Object.values(row.parts).reduce((a, b) => a + Math.max(0, b), 0)));
  const digits = top < 10 ? 2 : 1;
  $("history-about").textContent =
    `GW by fuel, from ${dayAndClock(rows[0].t - HOUR, region.tz)} to ${dayAndClock(rows.at(-1).t, region.tz)}`;
  $("history-note").textContent = data.history_source.startsWith("EIA")
    ? "EIA publishes hourly generation about a day late, so this chart stops there."
    : `Source: ${data.history_source}.${isOld(rows[0].t, 44) ? "" : " It gave nothing older."}${rows.at(-1).t - rows[0].t > (rows.length - 1) * HOUR ? " It gave nothing for the hours left empty." : ""}`;
  $("history-legend").replaceChildren(legend(keys.map((k) => ({ ...k, box: true }))));
  stackChart(chart, { rows, keys, tz: region.tz, unit: "GW", digits });
  tables.history = {
    columns: ["Hour to", ...keys.map((k) => `${k.name}, GW`)],
    rows: [...rows]
      .reverse()
      .map((row) => [dayAndClock(row.t, region.tz), ...keys.map((k) => number(row.parts[k.name] ?? null, digits))]),
  };
  showTable("history");
}

// ── Next 48 hours ──────────────────────────────────────────────────────────

const loadTotal = () =>
  part("total-chart", async (box) => {
    const data = await get("/api/demand?iso=us48"),
      drawn = demandLines(data, EASTERN),
      ahead = data.forecast.filter((r) => r.hours_ahead > 0);
    if (ahead.length) {
      const top = ahead.reduce((a, b) => (b.gw > a.gw ? b : a));
      $("total-about").textContent =
        `Peak near ${number(top.gw)} GW, in the hour to ${dayAndClock(top.datetime, EASTERN)}`;
    }
    $("total-legend").replaceChildren(legend(drawn.items));
    $("total-note").textContent = [data.usual_error, data.operator_note, data.forecast_problem]
      .filter(Boolean)
      .join(" ");
    lineChart(box, { series: drawn.series, tz: EASTERN, unit: "GW", now: Date.now(), height: 270, digits: 0 });
    tables.total = drawn;
    showTable("total");
    return !data.forecast_problem;
  });

const loadHeat = () =>
  part("heat", async (box) => {
    const { hours } = await get("/api/outlook"),
      byRegion = Map.groupBy
        ? Map.groupBy(hours, (r) => r.iso)
        : hours.reduce((m, r) => m.set(r.iso, [...(m.get(r.iso) || []), r]), new Map());
    const rows = Object.keys(regions)
      .filter((key) => byRegion.has(key))
      .map((key) => ({
        key,
        name: label(key),
        cells: byRegion.get(key).map((r) => ({
          t: time(r),
          value: r.percent_of_record,
          tip: [
            `${label(key)}, hour to ${dayAndClock(r.datetime, regions[key].tz)}`,
            [
              { value: percent(r.percent_of_record), name: "of record" },
              { value: power(r.mw), name: `${gigawatts(r.low_mw)} to ${gigawatts(r.high_mw)} GW likely` },
              missing(r.temp_f) ? null : { value: `${number(r.temp_f)}°F`, name: "on average in its large cities" },
            ].filter(Boolean),
          ],
        })),
      }));
    heatmap(box, {
      rows,
      low: 30,
      high: 100,
      tz: EASTERN,
      write: (v) => number(v),
      onpick: choose,
    });
    const silent = Object.keys(regions).filter((key) => regions[key].main && !byRegion.has(key));
    $("heat-foot").replaceChildren(
      scaleBar(30, 100, (v) => `${v}%`),
      h("span", {}, "Each region's record is its highest hour since 2015, in any season."),
      silent.length ? h("span", {}, `No forecast right now: ${silent.map(label).join(", ")}.`) : "",
    );
    return !silent.length;
  });

// ── Projects ───────────────────────────────────────────────────────────────

const loadQueue = () =>
  part("queue-largest", async (box) => {
    const tech = $("queue-tech").value,
      iso = $("queue-iso").value,
      question = new URLSearchParams(Object.entries({ tech, iso }).filter(([, v]) => v));
    $("queue-csv").href = `/api/queue.csv?${question}`;
    const data = await get(`/api/queue?${question}`).catch((error) => {
      if (!box.dataset.drawn) {
        $("queue-total").textContent = "No project list yet";
        for (const id of ["queue-count", "queue-tech-bars", "queue-iso-bars", "queue-largest-about"])
          $(id).replaceChildren();
      }
      throw error;
    });
    if ($("queue-tech").value !== tech || $("queue-iso").value !== iso) return LATE; // another choice in the meantime
    const size = (mw) => gigawatts(mw, mw && mw < 9950 ? 1 : 0);
    $("queue-total").textContent = `${size(data.total_mw)} GW`;
    $("queue-count").textContent =
      `${number(data.total_projects)} projects, by technology` +
      (data.unclear.projects
        ? `. ${number(data.unclear.projects)} more (${size(data.unclear.total_mw)} GW) don't say clearly what they are`
        : "");
    const tops = data.by_technology.slice(0, 8),
      rest = data.by_technology.slice(8),
      row = (name, r, extra = {}) => ({
        name,
        value: r.total_mw,
        label: size(r.total_mw),
        tip: { title: name, rows: [{ value: power(r.total_mw), name: `in ${number(r.projects)} projects` }] },
        ...extra,
      });
    if (rest.length)
      tops.push({
        technology: `${rest.length} more kinds`,
        total_mw: rest.reduce((a, r) => a + r.total_mw, 0),
        projects: rest.reduce((a, r) => a + r.projects, 0),
      });
    barList(
      $("queue-tech-bars"),
      tops.map((r) => row(r.technology, r)),
    );
    barList(
      $("queue-iso-bars"),
      data.by_iso.map((r) => row(label(r.iso), r)),
    );
    $("queue-lists").replaceChildren(
      ...data.lists.map((l) =>
        h(
          "div",
          {},
          h("b", {}, label(l.iso)),
          l.problem
            ? ` ${l.problem.replace(new RegExp(`^${label(l.iso)}('s queue)? `), "")}`
            : ` ${number(l.projects)} projects, list of ${day(l.as_of)}`,
        ),
      ),
    );
    $("queue-largest-about").textContent = data.shown
      ? `${data.shown} of ${number(data.total_projects)}`
      : "Nothing matches";
    box.replaceChildren(
      ...data.largest.map((p) =>
        h(
          "div",
          { class: "project" },
          h("b", {}, power(p.capacity_mw)),
          h(
            "div",
            {},
            h("span", {}, p.project),
            h(
              "p",
              {},
              [
                p.technology,
                [p.county, p.state].filter(Boolean).join(", "),
                label(p.iso),
                p.status,
                p.online_date ? `planned for ${p.online_date.slice(0, 4)}` : "",
              ]
                .filter(Boolean)
                .join(" · "),
            ),
          ),
        ),
      ),
    );
  });

// ── Gas and news ───────────────────────────────────────────────────────────

const loadGas = () =>
  part("gas-chart", async (box) => {
    const { prices, storage, problems } = await get("/api/gas?days=120");
    if (storage) {
      $("storage-about").textContent =
        `${number(storage.bcf)} billion cubic feet in the week to ${day(storage.week_ending)}`;
      barList(
        $("storage"),
        storage.regions.map((r) => ({
          name: r.region,
          value: r.difference_percent,
          label: `${r.difference_percent > 0 ? "+" : "−"}${number(Math.abs(r.difference_percent), 1)}%`,
          color: r.difference_percent < 0 ? ORANGE : BLUE,
          tip: {
            title: r.region,
            rows: [
              { value: `${number(r.bcf)} Bcf`, name: "now" },
              { value: `${number(r.average_bcf)} Bcf`, name: "five-year average" },
              { value: `${number(r.year_ago_bcf)} Bcf`, name: "a year ago" },
            ],
          },
        })),
      );
      $("storage-note").textContent =
        `Against the five-year average for the week. The Lower 48 are ${number(Math.abs(storage.difference_percent), 1)}% ${storage.difference_percent < 0 ? "below" : "above"} it, and stocks ${storage.change_bcf < 0 ? "fell" : "rose"} by ${number(Math.abs(storage.change_bcf))} in the week. EIA reports every Thursday.`;
    } else $("storage").replaceChildren(h("p", { class: "empty" }, problems.storage || "No storage data"));
    if (!prices) throw new Error(problems.prices || "No gas price");
    const at = (r) => new Date(`${r.date.slice(0, 10)}T12:00:00Z`).getTime();
    lineChart(box, {
      series: [{ name: "Henry Hub", color: BLUE, points: prices.map((r) => [at(r), r.price_mmbtu]) }],
      tz: "UTC",
      unit: "$/MMBtu",
      digits: 2,
      height: 230,
      daily: true,
    });
    tables.gas = {
      columns: ["Day", "$ per MMBtu"],
      rows: [...prices].reverse().map((r) => [day(r.date), number(r.price_mmbtu, 2)]),
    };
    showTable("gas");
    return Boolean(storage);
  });
const loadNews = () =>
  part("news", async (box) => {
    const rows = await get("/api/news");
    box.replaceChildren(
      ...rows
        .slice(0, 6)
        .map((n) =>
          h(
            "li",
            {},
            h("a", { href: n.link, target: "_blank", rel: "noopener noreferrer" }, n.title),
            h("p", {}, n.source, n.day ? `, ${day(n.day)}` : ""),
          ),
        ),
    );
    if (!rows.length) throw new Error("No news source answered");
  });

// ── Start, and keep fresh ──────────────────────────────────────────────────

const loadNow = () =>
  part("cards", async () => {
    latest = await get("/api/now");
    if (!regions[focus]?.main) {
      // Open with the market closest to its record, among those with a price to show
      const busiest = latest.regions.filter((r) => r.demand && r.price);
      focus = busiest.sort((a, b) => b.demand.stress_pct - a.demand.stress_pct)[0]?.iso || "ercot";
    }
    drawTiles(latest);
    drawCards(latest);
    updated = clock(Date.now()).replace(/\s/g, "\u00a0"); // stays on one line on a phone
    $("fresh").textContent = `Updated ${updated}`;
    $("fresh").classList.remove("old");
  }).then((worked) => {
    if (worked) return !Object.keys(latest.problems).length;
    $("fresh").textContent = updated ? `Not updated since ${updated}` : "No numbers yet. Trying again soon";
    $("fresh").classList.add("old");
    return false;
  });

async function loadLive() {
  loadMap();
  loadSignals();
  const complete = await loadNow(); // it chooses the first region
  return (await loadFocus()) && complete;
}

// Loads something now and then again every so often. If a part of it was slow or failed, it is asked for again after
// 15 seconds, then after 30, and so on. Nothing loads while nobody looks at the page
const kept = [];
function keep(every, load) {
  const panel = async () => {
    panel.due = Infinity; // it is on its way
    panel.wait = (await load()) ? 0 : Math.min(every, 2 * panel.wait || 15_000);
    panel.due = Date.now() + (panel.wait || every);
  };
  panel.wait = 0;
  kept.push(panel);
  panel();
  return panel;
}
function catchUp() {
  if (document.hidden) return;
  countOn();
  kept.filter((panel) => panel.due <= Date.now()).forEach((panel) => panel());
}

// A link to a section, such as #projects, or a reload there: what loads above it would push it away, so the page goes
// back to it until the reader does something
function stayAt(section) {
  if (!section) return;
  const watch = new ResizeObserver(() => section.scrollIntoView({ behavior: "instant" }));
  watch.observe(document.querySelector("main"));
  for (const name of ["wheel", "touchmove", "keydown", "pointerdown"])
    addEventListener(name, () => watch.disconnect(), { once: true, passive: true });
}

async function start() {
  startAgent();
  drawTabs();
  try {
    [regions, shapes] = await Promise.all([get("/api/regions"), get("/static/us-states.json")]);
  } catch (error) {
    $("fresh").textContent = error.message;
    return;
  }
  for (const [key, region] of Object.entries(regions))
    if (region.market) $("queue-iso").append(h("option", { value: key }, region.label));
  if (!regions[focus]?.main) focus = remembered();
  stayAt(document.getElementById(location.hash.slice(1)));
  keep(2 * 60_000, loadLive);
  keep(20 * 60_000, loadTotal);
  keep(20 * 60_000, loadHeat);
  keep(6 * HOUR, loadGas);
  keep(6 * HOUR, loadNews);
  const projects = keep(6 * HOUR, loadQueue);
  for (const id of ["queue-tech", "queue-iso"])
    $(id).addEventListener("change", () => {
      forget("queue-largest"); // if the new choice fails, the numbers of the old one must not stay
      projects();
    });
  setInterval(catchUp, 5_000);
  document.addEventListener("visibilitychange", catchUp); // after a night asleep the numbers are old
}
start();
