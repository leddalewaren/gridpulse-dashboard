// The panel where people ask questions. It shows the answer, what was looked up for it, and whether the
// figures in the answer come from the data or follow from it.

import { h, plain } from "./format.js";

const $ = (id) => document.getElementById(id);
const IDEAS = [
  "Which of the eight main regions is closest to its record demand right now?",
  "Which market has the highest renewable share right now, and what does power cost there?",
  "How much of Texas runs on wind right now?",
  "How will U.S. demand develop over the next 36 hours?",
  "What are the largest nuclear projects waiting to connect?",
];
const TOOLS = {
  get_demand: "Demand",
  get_ai_forecast: "Demand forecast",
  get_lmp: "Prices",
  get_day_ahead_prices: "Day-ahead prices",
  get_state_profile: "State profile",
  get_fuel_mix: "Generation",
  get_weather: "Weather",
  get_renewable_summary: "Renewable share",
  get_interconnection_queue: "Project queue",
};
let history = [],
  busy = false;

// The answers use a little Markdown: paragraphs, **bold**, lists and tables. This builds elements for just
// these, so nothing in an answer can become HTML.
function inline(text) {
  return text
    .split(/(\*\*[^*]+\*\*|`[^`]+`)/)
    .map((piece) =>
      piece.startsWith("**") && piece.endsWith("**") && piece.length > 4
        ? h("b", {}, piece.slice(2, -2))
        : piece.startsWith("`") && piece.length > 2
          ? h("code", {}, piece.slice(1, -1))
          : piece,
    );
}
export function richText(text) {
  const out = [],
    lines = text.replace(/\r/g, "").split("\n");
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    if (line.startsWith("|") && /^\|?[\s:|-]+\|?$/.test(lines[i + 1]?.trim() || "")) {
      const cells = (row) =>
        row
          .trim()
          .replace(/^\||\|$/g, "")
          .split("|")
          .map((c) => inline(c.trim()));
      const head = cells(line),
        body = [];
      for (i += 2; i < lines.length && lines[i].trim().startsWith("|"); i++) body.push(cells(lines[i]));
      i--;
      out.push(
        h(
          "div",
          { class: "scroll" },
          h(
            "table",
            {},
            h(
              "thead",
              {},
              h(
                "tr",
                {},
                head.map((c) => h("th", {}, c)),
              ),
            ),
            h(
              "tbody",
              {},
              body.map((row) =>
                h(
                  "tr",
                  {},
                  row.map((c) => h("td", {}, c)),
                ),
              ),
            ),
          ),
        ),
      );
      continue;
    }
    const bullet = /^([-*•]|\d+[.)])\s+/;
    if (bullet.test(line)) {
      const items = [],
        numbered = /^\d/.test(line);
      // The points below a numbered line are a list of their own, and the next number goes on where the last one was
      for (; i < lines.length && bullet.test(lines[i].trim()) && /^\d/.test(lines[i].trim()) === numbered; i++)
        items.push(h("li", {}, inline(lines[i].trim().replace(bullet, ""))));
      i--;
      out.push(h(numbered ? "ol" : "ul", { start: numbered ? parseInt(line) : null }, items));
      continue;
    }
    out.push(/^#{1,4}\s/.test(line) ? h("p", {}, h("b", {}, line.replace(/^#+\s/, ""))) : h("p", {}, inline(line)));
  }
  return out;
}

function proof(result) {
  const looked = result.tool_calls.map((call) => {
    const { iso, state, day } = call.input || {};
    const what = [iso && iso !== "all" && String(iso).toUpperCase(), state, day].filter(Boolean).join(" ");
    const failed = call.ok === false;
    return h(
      "span",
      { class: failed ? "look bad" : "look", title: failed ? plain(call.problem || "") : "" },
      `${TOOLS[call.tool] || call.tool} ${what}`.trim(),
      h("em", {}, failed ? "no data" : day ? "" : call.age || ""),
    );
  });
  // The check doesn't see every figure, so the page says how many it looked at
  const { figures: count, sourced: found, unsourced: lost = [], repeated = [] } = result.check || {},
    checked = count === 1 ? "1 figure checked" : `${count} figures checked`,
    said = repeated.length ? `. Only repeated from the conversation: ${repeated.join(", ")}` : "";
  const verdict = !count
    ? null
    : lost.length
      ? h(
          "p",
          { class: "verdict bad" },
          `▲ ${checked}, ${lost.length} not traced to the data: ${lost.join(", ")}${said}`,
        )
      : !repeated.length
        ? h("p", { class: "verdict" }, `✓ ${checked}, ${count === 1 ? "" : "all "}traced to the data`)
        : found
          ? h("p", { class: "verdict" }, `✓ ${checked}, ${found} traced to the data${said}`)
          : h("p", { class: "verdict said" }, `○ ${checked}${said}`);
  return h("div", { class: "proof" }, looked.length ? h("div", { class: "looks" }, looked) : null, verdict);
}

const say = (kind, ...children) => {
  const box = h("div", { class: `say ${kind}` }, ...children);
  $("agent-log").append(box);
  $("agent-log").scrollTop = $("agent-log").scrollHeight;
  return box;
};

function welcome() {
  history = [];
  $("agent-log").replaceChildren(
    h(
      "div",
      { class: "ideas" },
      h("p", {}, "Try one of these, or ask your own."),
      IDEAS.map((idea) => h("button", { type: "button", onclick: () => ask(idea) }, idea)),
    ),
  );
}

async function ask(question) {
  question = question.trim();
  if (!question || busy) return;
  busy = true;
  $("agent-send").disabled = true;
  document.querySelector(".ideas")?.remove();
  const asked = say("you", question);
  const started = Date.now(),
    wait = say("wait", h("i"), h("span", {}, "Looking it up"));
  const timer = setInterval(() => {
    wait.lastChild.textContent = `Looking it up, ${Math.round((Date.now() - started) / 1000)} s`;
  }, 1000);
  try {
    const answer = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history }),
      signal: AbortSignal.timeout(180_000),
    });
    const result = await answer.json();
    if (result.answer) {
      say(
        "it",
        ...richText(result.answer),
        proof(result),
        result.error ? h("p", { class: "verdict bad" }, `▲ ${plain(result.error, "can't answer right now")}`) : null,
      );
      history.push({ role: "user", content: question }, { role: "assistant", content: result.answer });
    } else say("it trouble", h("p", {}, plain(result.error || "No answer came back.", "can't answer right now")));
  } catch (error) {
    say(
      "it trouble",
      h(
        "p",
        {},
        error.name === "TimeoutError"
          ? "That took longer than three minutes, so I stopped waiting."
          : "GridPulse did not answer. Is it still running?",
      ),
    );
  } finally {
    clearInterval(timer);
    wait.remove();
    busy = false;
    $("agent-send").disabled = false;
    $("agent-input").focus();
    // Start reading at the question, also when the answer is longer than the panel
    $("agent-log").scrollTop = asked.offsetTop - $("agent-log").offsetTop - 12;
  }
}

export function startAgent() {
  const panel = $("agent"),
    open = $("ask-open"),
    input = $("agent-input");
  const toggle = (on) => {
    panel.hidden = !on;
    open.setAttribute("aria-expanded", on);
    document.body.classList.toggle("asking", on);
    if (on) input.focus();
    else open.focus();
  };
  open.addEventListener("click", () => toggle(panel.hidden));
  $("ask-close").addEventListener("click", () => toggle(false));
  $("agent-new").addEventListener("click", () => {
    if (!busy) welcome();
  });
  addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !panel.hidden) toggle(false);
    if ((event.metaKey || event.ctrlKey) && event.key === "k") {
      event.preventDefault();
      toggle(panel.hidden);
    }
  });
  const send = () => {
    const question = input.value;
    if (!question.trim() || busy) return;
    input.value = "";
    input.style.height = "";
    ask(question);
  };
  $("agent-form").addEventListener("submit", (event) => {
    event.preventDefault();
    send();
  });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      send();
    }
  });
  input.addEventListener("input", () => {
    input.style.height = "";
    input.style.height = `${Math.min(input.scrollHeight, 140)}px`;
  });
  welcome();
}
