// Three ideas from other papers that did not help: the results as bars, and what explains them.
import { lineChart } from "./chart.js";

const whole = (v) => `${Math.floor(v + 0.5)} %`;
const PLAIN = "rgb(255 255 255 / 0.34)"; // the policy by itself
const IDEA = "var(--ink)";
const NEW = "var(--gold)"; // new exploration

export function tried({ memory, verifier, credit }) {
  const part = (idea, what) => document.querySelector(`#tried-${idea} .${what}`);
  bars(
    part("memory", "bars"),
    "tries that work",
    [
      ["new noise", NEW],
      ["stored noise", IDEA],
    ],
    [
      ["in the same state", memory.same],
      ["in a similar state of another failure", memory.other],
    ],
  );
  const line = (values) => values.map((v, k) => [k, ...v]);
  lineChart(part("memory", "tried__chart"), {
    label: "Tries that work in another failure, from the most similar situations to the least similar ones",
    x: { from: -0.2, to: 3.2, ticks: [[0.18, "most similar"], [2.82, "least similar"]], title: "the two situations" },
    y: { from: 0, to: 60, ticks: [0, 20, 40, 60].map((v) => [v, `${v} %`]), text: whole },
    start: 0,
    lines: [
      { name: "new noise", color: NEW, points: line(memory.fresh) },
      { name: "stored noise", color: IDEA, points: line(memory.borrowed) },
    ],
  });
  bars(
    part("verifier", "bars"),
    "success",
    [
      ["plain retries", PLAIN],
      ["with the verifier", IDEA],
    ],
    [
      ["of the retries (Transport)", verifier.retries],
      ["of the policy trained on them (Transport)", verifier.transport],
      ["of the policy trained on them (Square)", verifier.square],
    ],
  );
  const { both, only_teacher, only_policy, neither } = verifier.solved;
  stack(part("verifier", "tried__chart"), `failures solved within ten tries, of ${both + only_teacher + only_policy + neither} on Transport`, [
    ["in both ways", both, "var(--ours)", both],
    ["only with the verifier", only_teacher, IDEA, only_teacher],
    ["only by the policy alone", only_policy, PLAIN, only_policy],
    ["never", neither, "var(--other)", neither],
  ]);
  bars(
    part("verifier", "tried__best"),
    "decisions with one of the best motions, where the ten scores differ",
    [],
    [["", verifier.best, [PLAIN, IDEA]]],
  );
  bars(
    part("credit", "bars"),
    "success of the policy trained on",
    [],
    [
      ["successful retries", [credit.success[0]], [PLAIN]],
      ["also the good parts of failures", [credit.success[1]], [IDEA]],
      ["also, but only the clearly good parts", [credit.success[2]], [IDEA]],
    ],
  );
  const [won, open, lost] = credit.marks;
  stack(part("credit", "tried__chart"), "where the parts marked as good come from", [
    ["from successful attempts", won, "var(--ours)", whole(won)],
    ["from failed attempts, not lost yet", open, PLAIN, whole(open)],
    ["from failed attempts, already lost", lost, "var(--other)", whole(lost)],
  ]);
  value(part("credit", "value"), credit);
}

/** Bars from 0 to 90 %. The numbers in a group stand below each other, and the key names their colours. */
function bars(host, title, key, groups) {
  const names = key.map(([name, color]) => `<span style="--c:${color}"><i></i>${name}</span>`).join("");
  const rows = groups.map(([name, values, colors = key.map((k) => k[1])]) => {
    const each = values.map(([v, low, high], k) => `<div class="bar-row" style="--c:${colors[k]}" title="95 % interval from ${low} to ${high} %"><i style="width:${(100 * v) / 90}%"></i><b>${whole(v)}</b></div>`);
    return `${name && `<p>${name}</p>`}${each.join("")}`;
  });
  host.innerHTML = `<div class="bars__key"><span>${title}</span>${names}</div>${rows.join("")}`;
}

/** One bar in parts, with a line for each of them below. */
function stack(host, title, parts) {
  const all = parts.reduce((sum, part) => sum + part[1], 0);
  const drawn = parts.map(([name, share, color]) => `<i style="width:${(100 * share) / all}%;background:${color}" title="${name}"></i>`);
  const told = parts.map(([name, , color, says]) => `<li style="--c:${color}"><i></i><span>${name}</span><b>${says}</b></li>`);
  host.innerHTML = `<p class="stack__title">${title}</p><div class="stack">${drawn.join("")}</div><ul class="stack__key">${told.join("")}</ul>`;
}

/** The value over one failed attempt, and below it which parts are marked as good. Point at a part to read it. */
function value(host, { parts, seconds }) {
  const [wide, left, right, top, low] = [560, 34, 552, 16, 170];
  const x = (k) => left + ((right - left) * k) / parts.length;
  const y = (v) => low - (low - top) * v;
  const lost = parts.findIndex(([v]) => v < 0.02);
  const after = parts.slice(lost).filter(([, good]) => good).length;
  const says = `The attempt is lost after ${(lost * seconds).toFixed(1)} seconds. ${after} of the ${parts.length - lost} parts from there on are marked as good.`;
  const marks = parts.map(([, good], k) => `<rect x="${x(k) + 0.8}" y="184" width="${x(1) - x(0) - 1.6}" height="22" fill="${good ? "var(--ours)" : "rgb(240 131 148 / 0.36)"}" />`);
  const ticks = [0, 5, 10, 15, 20, 25].map((s) => `<text x="${x(s / seconds)}" y="228" text-anchor="middle">${s}${s === 25 ? " s" : ""}</text>`);
  host.innerHTML = `<svg viewBox="0 0 ${wide} 234" role="img" aria-label="${says}">
      <rect x="${x(lost)}" y="${top}" width="${right - x(lost)}" height="${low - top}" fill="rgb(240 131 148 / 0.13)" />
      <path d="M${left} ${top}V${low}H${right}" class="value__axis" />
      <text x="${left - 9}" y="${y(1) + 5}" text-anchor="end">1</text><text x="${left - 9}" y="${y(0) + 5}" text-anchor="end">0</text>
      <path d="M${parts.map(([v], k) => `${x(k).toFixed(1)} ${y(v).toFixed(1)}`).join("L")}" class="value__line" />
      <text x="${x(lost) + 14}" y="${top + 28}" class="value__lost">the attempt is lost</text>
      ${marks.join("")}${ticks.join("")}<path class="value__at" d="M0 ${top}V206" hidden /></svg>
    <p class="value__key"><span style="--c:var(--ours)"><i></i>good, the value rises</span><span style="--c:rgb(240 131 148 / 0.5)"><i></i>bad, it falls</span></p>
    <p class="value__says">${says}</p>`;
  const [svg, line, told] = ["svg", ".value__at", ".value__says"].map((name) => host.querySelector(name));
  svg.addEventListener("pointermove", (event) => {
    const box = svg.getBoundingClientRect();
    const k = Math.floor((((event.clientX - box.left) / box.width) * wide - left) / (x(1) - x(0)));
    if (k < 0 || k >= parts.length) return;
    line.removeAttribute("hidden");
    line.setAttribute("transform", `translate(${x(k + 0.5)} 0)`);
    told.textContent = `At ${(k * seconds).toFixed(1)} seconds, the value is ${parts[k][0].toFixed(3)}. The part that begins there counts as ${parts[k][1] ? "good" : "bad"}.`;
  });
  svg.addEventListener("pointerleave", () => {
    line.setAttribute("hidden", "");
    told.textContent = says;
  });
}
