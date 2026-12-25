// Small helpers: making page elements, and writing numbers and times the way people read them.

const SVG = "http://www.w3.org/2000/svg";

// A line can end after a minus sign, and then the price below it looks like a gain. The sign that can't be seen
// (U+2060) keeps the two together
const tied = (text) => text.replace(/−(?=[$\d])/g, "−\u2060");

// Makes an element. Text always goes in as text, never as HTML, so a project name or a headline from the
// internet can't smuggle a script into the page. Attributes whose value is null or false are left out.
function make(node, attributes, children) {
  for (const [name, value] of Object.entries(attributes || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (name === "style") Object.entries(value).forEach(([k, v]) => node.style.setProperty(k, v));
    else node.setAttribute(name, value === true ? "" : value);
  }
  const shown = children.flat(3).filter((child) => child !== null && child !== undefined && child !== false);
  node.append(...shown.map((child) => (typeof child === "string" ? tied(child) : child)));
  return node;
}
export const h = (tag, attributes, ...children) => make(document.createElement(tag), attributes, children);
export const s = (tag, attributes, ...children) => make(document.createElementNS(SVG, tag), attributes, children);

export const missing = (value) => value === null || value === undefined || Number.isNaN(value);

export function number(value, digits = 0) {
  return missing(value)
    ? "–"
    : value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}
export function dollars(value, digits = 2) {
  if (missing(value)) return "–";
  const text = number(Math.abs(value), digits);
  return tied(`${value < 0 && /[1-9]/.test(text) ? "−" : ""}$${text}`); // no minus before a zero
}
// 88,659 MW is easier to read as 88.7 GW
export const gigawatts = (mw, digits = 1) => (missing(mw) ? "–" : number(mw / 1000, digits));
export const power = (mw) => (missing(mw) ? "–" : Math.abs(mw) >= 1000 ? `${gigawatts(mw)} GW` : `${number(mw)} MW`);
export const percent = (value, digits = 0) => (missing(value) ? "–" : `${number(value, digits)}%`);

export const HOUR = 3600e3;
export const DAY = 24 * HOUR;

// One formatter per clock and style, because making them is slow and charts need hundreds of labels
const formatters = new Map();
function write(time, tz, options) {
  const key = tz + JSON.stringify(options);
  if (!formatters.has(key)) formatters.set(key, new Intl.DateTimeFormat("en-US", { timeZone: tz, ...options }));
  return formatters.get(key).format(new Date(time));
}
export const clock = (time, tz) => write(time, tz, { hour: "numeric", minute: "2-digit", timeZoneName: "short" });
export const hourOnly = (time, tz) => write(time, tz, { hour: "numeric" });
export const hourNumber = (time, tz) => Number(write(time, tz, { hour: "numeric", hourCycle: "h23" }));
export const weekday = (time, tz) => write(time, tz, { weekday: "short", day: "numeric" });
export const dayAndClock = (time, tz) =>
  write(time, tz, {
    weekday: "short",
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
    timeZoneName: "short",
  });
// A time of today needs no day, and any other time does
export const when = (time, tz) =>
  weekday(time, tz) === weekday(Date.now(), tz) ? clock(time, tz) : dayAndClock(time, tz);
// "2026-12-22" is a calendar day and must not slip to the day before in American time zones
export const day = (text, options = { month: "short", day: "numeric" }) =>
  text ? write(`${text.slice(0, 10)}T12:00:00Z`, "UTC", options) : "–";

export function age(time) {
  const hours = (Date.now() - new Date(time)) / HOUR;
  if (hours < 0.03) return "just now";
  if (hours < 1.5) return `${Math.round(hours * 60)} min ago`;
  if (hours < 48) return `${Math.round(hours)} h ago`;
  return `${Math.round(hours / 24)} days ago`;
}

// The same as an element. The page keeps counting, also when nothing new comes
export const ago = (time) => h("span", { "data-since": time }, age(time));
export const countOn = () =>
  document.querySelectorAll("[data-since]").forEach((node) => {
    node.textContent = age(node.dataset.since);
  });

// "EIA answered with error 503" helps a programmer. A reader wants to know that nothing came, and from whom
export const plain = (text, instead = "did not send its data") => text.replace(/answered with error \d+/g, instead);

export async function get(address) {
  let answer;
  try {
    answer = await fetch(address, { signal: AbortSignal.timeout(90_000) });
  } catch {
    throw new Error("GridPulse did not answer. Is it still running?");
  }
  const body = await answer
    .text()
    .then((text) => JSON.parse(plain(text)))
    .catch(() => ({ error: "GridPulse sent an answer that can't be read" }));
  if (!answer.ok || body.error) throw Object.assign(new Error(body.error || "GridPulse sent an error"), body);
  return body;
}
