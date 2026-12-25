// The charts, drawn as SVG and HTML. Each function draws into the element it gets and redraws when that
// element changes size. All of them share one tooltip, which also opens with the keyboard.

import { h, s, number, missing, HOUR, DAY, hourNumber, hourOnly, weekday, dayAndClock } from "./format.js";

// One color per fuel. This order is also the stacking order: neighbors stay easy to tell apart for
// color-blind readers, even where a region lacks one of the fuels.
export const FUELS = [
  { name: "Hydro", color: "#338ced", codes: ["WAT", "LHY", "SHY"] },
  { name: "Other", color: "#7d8590", codes: ["OIL", "BIO", "GEO", "OTH", "UNK", "REN"] },
  { name: "Gas", color: "#e76624", codes: ["NG", "FOS"] },
  { name: "Wind", color: "#00a888", codes: ["WND", "WNB", "VER"] },
  { name: "Nuclear", color: "#9887ef", codes: ["NUC"] },
  { name: "Solar", color: "#d28e05", codes: ["SUN", "SNB"] },
  { name: "Coal", color: "#e24d8b", codes: ["COL"] },
];
export const fuelOf = (code) => FUELS.find((fuel) => fuel.codes.includes(code)) || FUELS[1];

// One hue for "how much", from almost the color of the panel to bright
const RAMP = ["#16202c", "#173049", "#184368", "#1a5a90", "#2370b8", "#338ced", "#6aabf1", "#a9d0f8"];
export const NO_DATA = "#1b1f25";
export function shade(value, low, high) {
  if (missing(value)) return NO_DATA;
  const place = Math.max(0, Math.min(0.9999, (value - low) / (high - low || 1))) * (RAMP.length - 1);
  const from = RAMP[Math.floor(place)].match(/\w\w/g).map((x) => parseInt(x, 16));
  const to = RAMP[Math.floor(place) + 1].match(/\w\w/g).map((x) => parseInt(x, 16));
  const mix = from.map((x, i) => Math.round(x + (to[i] - x) * (place % 1)));
  return `rgb(${mix.join(",")})`;
}
// `brightest` is the value that would get the last color, if a map doesn't use all of them
export function scaleBar(low, high, write, brightest = high) {
  const colors = RAMP.map((_, i) => shade(low + ((high - low) * i) / (RAMP.length - 1), low, brightest));
  return h(
    "div",
    { class: "scale" },
    h("span", {}, write(low)),
    h("i", { style: { background: `linear-gradient(90deg, ${colors.join(",")})` } }),
    h("span", {}, write(high)),
  );
}

// ── Tooltip ────────────────────────────────────────────────────────────────

const tip = h("div", { class: "tip", role: "status", hidden: true });
document.body.append(tip);

// `rows` are {color, value, name}. The value comes first, because the reader knows the name already
export function showTip(x, y, title, rows = [], note = "") {
  tip.replaceChildren(
    h("div", { class: "tip-title" }, title),
    ...rows.map((row) =>
      h(
        "div",
        { class: "tip-row" },
        h("i", { style: { background: row.color || "transparent" } }),
        h("b", {}, row.value),
        h("span", {}, row.name),
      ),
    ),
    note ? h("div", { class: "tip-note" }, note) : "",
  );
  tip.hidden = false;
  const box = tip.getBoundingClientRect();
  const left = x + 16 + box.width > innerWidth - 8 ? x - box.width - 16 : x + 16;
  tip.style.left = `${Math.max(8, left)}px`;
  tip.style.top = `${Math.max(8, Math.min(y - box.height / 2, innerHeight - box.height - 8))}px`;
}
export const hideTip = () => {
  tip.hidden = true;
};
addEventListener("scroll", hideTip, { passive: true });
addEventListener("pointerdown", (event) => event.pointerType === "touch" && hideTip());

// The same tooltip for the mouse and for the keyboard
export function withTip(node, title, rows, note) {
  const show = (x, y) => showTip(x, y, title, typeof rows === "function" ? rows() : rows, note);
  node.addEventListener("pointermove", (event) => show(event.clientX, event.clientY));
  node.addEventListener("pointerleave", hideTip);
  node.addEventListener("click", (event) => show(event.clientX, event.clientY)); // a finger has no other way
  node.addEventListener("focus", () => {
    const b = node.getBoundingClientRect();
    show(b.right, b.top + b.height / 2);
  });
  node.addEventListener("blur", hideTip);
  return node;
}

// ── Axes ───────────────────────────────────────────────────────────────────

// Round numbers for the vertical axis: 0, 20, 40, 60
function ticks(low, high, most = 5) {
  const rough = (high - low || 1) / most,
    size = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map((x) => x * size).find((x) => x >= rough);
  const out = [];
  for (let v = Math.ceil(low / step) * step; v <= high + step * 1e-6; v += step) out.push(Math.round(v * 1e6) / 1e6);
  return out;
}

// Every number on an axis gets as many decimals as the one that needs most
const decimals = (levels) => Math.max(...levels.map((v) => (String(v).split(".")[1] || "").length));

// A mark at every midnight there, and at noon if there is room
function dayTicks(from, to, tz, width) {
  const out = [],
    room = width / ((to - from) / DAY);
  for (let t = Math.ceil(from / HOUR) * HOUR; t <= to; t += HOUR) {
    const hour = hourNumber(t, tz);
    if (hour === 0) out.push({ t, label: weekday(t, tz), strong: true });
    else if (hour === 12 && room > 130) out.push({ t, label: "noon" });
  }
  return out;
}

// Calls `draw(width)` now and whenever the element gets wider or narrower
function responsive(host, draw) {
  host.observer?.disconnect();
  let last = 0;
  host.observer = new ResizeObserver(([entry]) => {
    const width = Math.round(entry.contentRect.width);
    if (width > 40 && width !== last) {
      last = width;
      draw(width);
    }
  });
  host.observer.observe(host);
}

// ── Lines over time ────────────────────────────────────────────────────────

// series: {name, color, points: [[time, value]], band: [[time, low, high]], thin, dots, joined}. The first point of a
// `joined` line belongs to another line, from which it goes on
export function lineChart(host, { series, tz, unit, height = 260, now, digits = 1, daily = false }) {
  const all = series.flatMap((line) => line.points);
  if (!all.length) {
    host.replaceChildren(h("p", { class: "empty" }, "No data to draw"));
    return;
  }
  const times = all.map((p) => p[0]),
    from = Math.min(...times),
    to = Math.max(...times);
  const values = [...all.map((p) => p[1]), ...series.flatMap((line) => (line.band || []).flatMap((p) => [p[1], p[2]]))];
  const spread = Math.max(...values) - Math.min(...values) || 1;
  const low = Math.max(Math.min(...values) >= 0 ? 0 : -Infinity, Math.min(...values) - spread * 0.12),
    high = Math.max(...values) + spread * 0.08;
  const steps = [...new Set(times)].sort((a, b) => a - b);

  responsive(host, (width) => {
    const box = { left: 46, right: width - 12, top: 10, bottom: height - 26 };
    const x = (t) => box.left + ((t - from) / (to - from || 1)) * (box.right - box.left);
    const y = (v) => box.bottom - ((v - low) / (high - low)) * (box.bottom - box.top);
    const path = (points) =>
      points
        .map((p, i) => {
          // A gap in the data stays a gap in the line
          const gap = i === 0 || p[0] - points[i - 1][0] > (daily ? 6 * DAY : 3 * HOUR);
          return `${gap ? "M" : "L"}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`;
        })
        .join("");
    const chart = s("svg", {
      width,
      height,
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      tabindex: 0,
      "aria-label": `${series.map((line) => line.name).join(", ")} in ${unit}`,
    });

    const levels = ticks(low, high),
      places = decimals(levels);
    for (const v of levels)
      chart.append(
        s("line", { class: "grid", x1: box.left, x2: box.right, y1: y(v), y2: y(v) }),
        s("text", { class: "tick", x: box.left - 8, y: y(v) + 4, "text-anchor": "end" }, number(v, places)),
      );
    const marks = daily ? monthTicks(from, to) : dayTicks(from, to, tz, box.right - box.left);
    for (const mark of marks) {
      if (mark.strong)
        chart.append(s("line", { class: "grid", x1: x(mark.t), x2: x(mark.t), y1: box.top, y2: box.bottom }));
      const room = x(mark.t) > box.left + 12 && x(mark.t) < box.right - 20;
      if (room)
        chart.append(s("text", { class: "tick", x: x(mark.t), y: height - 8, "text-anchor": "middle" }, mark.label));
    }
    if (now && now > from && now < to)
      chart.append(
        s("rect", { class: "ahead", x: x(now), y: box.top, width: box.right - x(now), height: box.bottom - box.top }),
        s("text", { class: "tick", x: x(now) + 6, y: box.top + 11 }, "next hours"),
      );
    for (const line of series)
      if (line.band?.length) {
        const top = line.band.map((p) => `${x(p[0]).toFixed(1)},${y(p[2]).toFixed(1)}`),
          under = line.band.map((p) => `${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).reverse();
        chart.append(s("polygon", { points: [...top, ...under].join(" "), fill: line.color, "fill-opacity": 0.16 }));
      }
    for (const line of series)
      chart.append(
        s("path", {
          d: path(line.points),
          fill: "none",
          stroke: line.color,
          "stroke-width": line.thin ? 1.5 : 2,
          "stroke-linejoin": "round",
          "stroke-linecap": "round",
        }),
      );

    // The crosshair snaps to the nearest hour and reads every line there
    const hair = s("line", { class: "hair", y1: box.top, y2: box.bottom, visibility: "hidden" });
    const dots = series.map((line) => s("circle", { r: 4.5, fill: line.color, class: "dot", visibility: "hidden" }));
    chart.append(hair, ...dots);
    const lookup = series.map((line) => new Map(line.points.slice(line.joined ? 1 : 0).map((p) => [p[0], p[1]])));
    const bands = series.map((line) => new Map((line.band || []).map((p) => [p[0], p])));
    let at = -1;
    const show = (index) => {
      at = Math.max(0, Math.min(steps.length - 1, index));
      const t = steps[at],
        rows = [];
      hair.setAttribute("x1", x(t));
      hair.setAttribute("x2", x(t));
      hair.setAttribute("visibility", "visible");
      series.forEach((line, i) => {
        const v = lookup[i].get(t),
          band = bands[i].get(t);
        dots[i].setAttribute("visibility", missing(v) ? "hidden" : "visible");
        if (missing(v)) return;
        dots[i].setAttribute("cx", x(t));
        dots[i].setAttribute("cy", y(v));
        rows.push({
          color: line.color,
          value: `${number(v, digits)} ${unit}`,
          name: band ? `${line.name}, ${number(band[1], digits)} to ${number(band[2], digits)} likely` : line.name,
        });
      });
      const place = chart.getBoundingClientRect();
      const title = daily
        ? new Date(t).toLocaleDateString("en-US", { timeZone: "UTC", weekday: "short", month: "long", day: "numeric" })
        : `Hour to ${dayAndClock(t, tz)}`;
      showTip(place.left + x(t), place.top + height / 2, title, rows);
    };
    const hide = () => {
      hideTip();
      [hair, ...dots].forEach((mark) => mark.setAttribute("visibility", "hidden"));
      at = -1;
    };
    const point = (event) => {
      const t =
        from + ((event.clientX - chart.getBoundingClientRect().left - box.left) / (box.right - box.left)) * (to - from);
      let best = 0;
      steps.forEach((step, i) => {
        if (Math.abs(step - t) < Math.abs(steps[best] - t)) best = i;
      });
      show(best);
    };
    chart.addEventListener("pointermove", point);
    chart.addEventListener("click", point);
    chart.addEventListener("pointerleave", (event) => event.pointerType === "touch" || hide());
    chart.addEventListener("blur", hide);
    chart.addEventListener("keydown", (event) => {
      const move = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
      if (move) {
        event.preventDefault();
        show(at < 0 ? steps.length - 1 : at + move);
      }
      if (event.key === "Escape") hide();
    });
    host.replaceChildren(chart);
  });
}

function monthTicks(from, to) {
  const out = [],
    first = new Date(from);
  for (
    let d = Date.UTC(first.getUTCFullYear(), first.getUTCMonth() + 1, 1);
    d <= to;
    d = Date.UTC(new Date(d).getUTCFullYear(), new Date(d).getUTCMonth() + 1, 1)
  )
    out.push({
      t: d,
      strong: true,
      label: new Date(d).toLocaleDateString("en-US", { timeZone: "UTC", month: "short" }),
    });
  return out;
}

export function legend(items) {
  return h(
    "div",
    { class: "legend" },
    items.map((item) =>
      h(
        "span",
        {},
        h("i", {
          class: item.band ? "swatch band" : item.box ? "swatch" : "swatch line",
          style: { background: item.color },
        }),
        item.name,
      ),
    ),
  );
}

// ── Stacked columns, one per hour ──────────────────────────────────────────

// rows: [{t, parts: {name: value}}], keys: [{name, color}] from the bottom up
export function stackChart(host, { rows, keys, tz, unit, height = 240, digits = 1 }) {
  if (!rows.length) {
    host.replaceChildren(h("p", { class: "empty" }, "No data to draw"));
    return;
  }
  const from = rows[0].t,
    to = rows.at(-1).t,
    slots = Math.round((to - from) / HOUR) + 1;
  const total = (row) => keys.reduce((sum, key) => sum + Math.max(0, row.parts[key.name] || 0), 0);
  const high = Math.max(...rows.map(total)) * 1.05;
  responsive(host, (width) => {
    const box = { left: 46, right: width - 12, top: 10, bottom: height - 26 },
      slot = (box.right - box.left) / slots;
    const x = (t) => box.left + ((t - from) / HOUR) * slot,
      y = (v) => box.bottom - (v / high) * (box.bottom - box.top);
    const gap = slot > 6 ? 2 : 1;
    const chart = s("svg", {
      width,
      height,
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      "aria-label": `Generation by fuel in ${unit}, hour by hour`,
    });
    const levels = ticks(0, high, 4),
      places = decimals(levels);
    for (const v of levels)
      chart.append(
        s("line", { class: "grid", x1: box.left, x2: box.right, y1: y(v), y2: y(v) }),
        s("text", { class: "tick", x: box.left - 8, y: y(v) + 4, "text-anchor": "end" }, number(v, places)),
      );
    for (const mark of dayTicks(from, to, tz, box.right - box.left)) {
      const middle = x(mark.t) + slot / 2;
      if (middle > box.left + 12 && middle < box.right - 20)
        chart.append(s("text", { class: "tick", x: middle, y: height - 8, "text-anchor": "middle" }, mark.label));
    }
    for (const row of rows) {
      let base = 0;
      const column = s(
        "g",
        { class: "column", tabindex: -1 },
        s("rect", { x: x(row.t), y: box.top, width: slot, height: box.bottom - box.top, fill: "transparent" }),
      );
      for (const key of keys) {
        const v = Math.max(0, row.parts[key.name] || 0),
          top = y(base + v),
          bottom = y(base);
        if (bottom - top > 0.4)
          column.append(
            s("rect", {
              x: x(row.t),
              y: top,
              width: slot - gap,
              height: Math.max(0.6, bottom - top - (bottom - top > 3 ? 1 : 0)),
              fill: key.color,
            }),
          );
        base += v;
      }
      withTip(
        column,
        `Hour to ${dayAndClock(row.t, tz)}`,
        () =>
          [...keys]
            .reverse()
            .filter((key) => row.parts[key.name] > 0)
            .map((key) => ({
              color: key.color,
              value: `${number(row.parts[key.name], digits)} ${unit}`,
              name: key.name,
            })),
        `Total ${number(total(row), digits)} ${unit}`,
      );
      chart.append(column);
    }
    host.replaceChildren(chart);
  });
}

// ── Bars with names ────────────────────────────────────────────────────────

// rows: [{name, value, label, color, tip, onclick, active}]. Negative values grow to the left of the zero line
export function barList(host, rows, { color = "#338ced" } = {}) {
  const low = Math.min(0, ...rows.map((row) => row.value)),
    high = Math.max(0, ...rows.map((row) => row.value)),
    span = high - low || 1;
  host.replaceChildren(
    h(
      "div",
      { class: "bars" },
      rows.map((row) => {
        const start = ((Math.min(0, row.value) - low) / span) * 100,
          size = (Math.abs(row.value) / span) * 100;
        const line = h(
          row.onclick ? "button" : "div",
          { class: `bar${row.active ? " active" : ""}`, onclick: row.onclick || null, tabindex: row.tip ? 0 : null },
          h("span", { class: "bar-name" }, row.name),
          h(
            "span",
            { class: "bar-track" },
            h("i", {
              style: {
                left: `${start}%`,
                width: `${Math.max(size, 0.4)}%`,
                background: row.color || color,
                "border-radius": row.value < 0 ? "4px 0 0 4px" : "0 4px 4px 0",
              },
            }),
          ),
          h("span", { class: "bar-value" }, row.label),
        );
        return row.tip ? withTip(line, row.tip.title, row.tip.rows, row.tip.note) : line;
      }),
    ),
  );
}

// ── One cell per region and hour ───────────────────────────────────────────

// rows: [{name, tz, cells: [{t, value, tip}]}]. Every column is the same moment for all rows.
export function heatmap(host, { rows, low, high, tz, write, onpick }) {
  const hours = rows[0].cells.map((cell) => cell.t);
  const labels = hours.map((t) => {
    const hour = hourNumber(t, tz);
    return hour === 0 ? weekday(t, tz) : hour % 6 === 0 ? hourOnly(t, tz) : "";
  });
  const top = rows.map((row) =>
    row.cells.reduce((best, cell) => (cell.value > best.value ? cell : best), row.cells[0]),
  );
  host.replaceChildren(
    h(
      "div",
      { class: "heat", style: { "--hours": hours.length } },
      h("span", { class: "heat-corner" }, "Eastern"),
      labels.map((label) => h("span", { class: "heat-hour" }, label)),
      rows.map((row, i) => [
        h("button", { class: "heat-name", onclick: () => onpick(row.key) }, row.name),
        row.cells.map((cell) =>
          withTip(
            h(
              "i",
              {
                class: `heat-cell${cell === top[i] ? " peak" : ""}`,
                tabindex: cell === top[i] ? 0 : null,
                style: { background: shade(cell.value, low, high) },
              },
              cell === top[i] ? h("b", {}, write(cell.value)) : null,
            ),
            ...cell.tip,
          ),
        ),
      ]),
    ),
  );
}

// ── The map ────────────────────────────────────────────────────────────────

// The same projection as the outlines in us-states.json: Albers, as d3's geoAlbersUsa draws the 48 states
const RAD = Math.PI / 180,
  S1 = Math.sin(29.5 * RAD),
  S2 = Math.sin(45.5 * RAD),
  N = (S1 + S2) / 2,
  C = 1 + S1 * (2 * N - S1);
const radius = (lat) => Math.sqrt(C - 2 * N * Math.sin(lat * RAD)) / N;
const flat = (lon, lat) => [
  radius(lat) * Math.sin(N * lon * RAD),
  Math.sqrt(C) / N - radius(lat) * Math.cos(N * lon * RAD),
];
const CENTER = flat(-0.6, 38.7);
export function project(lon, lat) {
  const [x, y] = flat(lon + 96, lat);
  return [487.5 + 1300 * (x - CENTER[0]), 305 - 1300 * (y - CENTER[1])];
}

// fill(code) -> color, tipFor(code) -> [title, rows, note], points: [{lat, lon, size, color, tip}]
// open(code) -> what a click on that state does, or null if it does nothing
export function usMap(host, shapes, { fill, tipFor, points = [], open = () => null, label }) {
  const map = s("svg", {
    viewBox: `0 0 ${shapes.width} ${shapes.height}`,
    class: "map",
    role: "group",
    "aria-label": "Map of the United States",
  });
  const stops = [];
  for (const [code, state] of Object.entries(shapes.states)) {
    const about = tipFor(code),
      go = open(code);
    const shape = s("path", {
      d: state.d,
      class: `state${go ? " pick" : ""}`,
      fill: fill(code),
      "aria-label": state.name,
      onclick: go,
    });
    if (about) stops.push({ code, x: state.x, y: state.y, go, shape: withTip(shape, ...about) });
    map.append(shape);
  }
  for (const point of [...points].sort((a, b) => b.size - a.size)) {
    if (point.lat < 24 || point.lat > 50 || point.lon < -125 || point.lon > -66) continue; // the 48 states only
    const [x, y] = project(point.lon, point.lat);
    map.append(
      withTip(
        s("circle", {
          cx: x.toFixed(1),
          cy: y.toFixed(1),
          r: point.size.toFixed(1),
          class: "point",
          fill: point.color || "#6aabf1",
        }),
        ...point.tip,
      ),
    );
  }
  const held = host.querySelector(".state:focus-visible"); // the keyboard was on a state when new numbers came
  host.replaceChildren(map);
  if (label) labelStates(map, shapes, fill, label);
  if (stops.length) walk(host, map, stops, held);
}

// With the keyboard the whole map is one stop. The arrow keys go to the nearest state on that side, Enter opens it
const SIDES = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
export function neighbor(stops, from, [right, down]) {
  const ways = stops
    .map((to) => {
      const ahead = (to.x - from.x) * right + (to.y - from.y) * down,
        aside = Math.abs((to.x - from.x) * down) + Math.abs((to.y - from.y) * right);
      return { to, ahead, aside, way: ahead + 2 * aside }; // straight ahead counts more than near
    })
    .filter((w) => w.ahead > 0);
  const straight = ways.filter((w) => w.ahead >= w.aside);
  return (straight.length ? straight : ways).sort((a, b) => a.way - b.way)[0]?.to;
}
function walk(host, map, stops, held) {
  // Starts in the northwest corner, close to the tabs, or where the reader was before the map was drawn again
  let now =
    stops.find((stop) => stop.code === host.dataset.state) ||
    stops.reduce((first, stop) => (stop.x + stop.y < first.x + first.y ? stop : first));
  const stay = (stop) => {
    now.shape.setAttribute("tabindex", -1);
    now = stop;
    now.shape.setAttribute("tabindex", 0);
    host.dataset.state = now.code;
  };
  for (const stop of stops) {
    stop.shape.setAttribute("tabindex", -1);
    stop.shape.addEventListener("focus", () => stay(stop));
  }
  now.shape.setAttribute("tabindex", 0);
  map.setAttribute("aria-label", "Map of the United States. Arrow keys go from state to state");
  map.addEventListener("keydown", (event) => {
    if (event.key === "Enter") now.go?.();
    if (!SIDES[event.key]) return;
    event.preventDefault(); // the page itself doesn't scroll
    const next = neighbor(stops, now, SIDES[event.key]);
    if (next) visit(next);
  });
  const visit = (stop) => {
    stop.shape.scrollIntoView({ block: "nearest", behavior: "instant" });
    stop.shape.focus({ preventScroll: true });
    // If the page had to scroll, that closed the tooltip again. This opens it
    requestAnimationFrame(() => {
      if (document.activeElement === stop.shape) stop.shape.dispatchEvent(new FocusEvent("focus"));
    });
  };
  if (held) now.shape.focus({ preventScroll: true });
}

// Writes a number on every state that has room for it, the largest first. The small ones in the Northeast would
// cover each other, and their numbers are in the tooltip.
function labelStates(map, shapes, fill, label) {
  const paths = [...map.querySelectorAll(".state")],
    taken = [];
  const states = Object.entries(shapes.states).map(([code, state], i) => ({ code, state, box: paths[i].getBBox() }));
  for (const { code, state, box } of states.sort((a, b) => b.box.width * b.box.height - a.box.width * a.box.height)) {
    const text = label(code);
    if (!text) continue;
    const light = fill(code).match(/\d+/g)?.[0] > 90; // the red part of the color grows along the ramp
    const node = s("text", { class: `state-label${light ? " on-light" : ""}`, x: state.x, y: state.y + 4 }, text);
    map.append(node);
    const at = node.getBBox();
    const covers = (b) =>
      at.x < b.x + b.width && b.x < at.x + at.width && at.y < b.y + b.height && b.y < at.y + at.height;
    if (at.width > box.width * 1.5 || taken.some(covers)) node.remove();
    else taken.push(at);
  }
}

// A very small line without axes, for the tiles at the top
export function spark(values, { width = 120, height = 28 } = {}) {
  const low = Math.min(...values),
    high = Math.max(...values);
  const points = values.map((v, i) => [
    (i / (values.length - 1)) * (width - 8) + 4,
    height - 4 - ((v - low) / (high - low || 1)) * (height - 8),
  ]);
  return s(
    "svg",
    { width, height, viewBox: `0 0 ${width} ${height}`, class: "spark", "aria-hidden": "true" },
    s("polyline", { points: points.map((p) => p.map((n) => n.toFixed(1)).join(",")).join(" "), fill: "none" }),
    s("circle", { cx: points.at(-1)[0], cy: points.at(-1)[1], r: 3 }),
  );
}
