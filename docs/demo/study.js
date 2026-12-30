// The numbers of the study: the charts of the page and the list of all comparisons.
import { lineChart } from "./chart.js";
import { tried } from "./tried.js";

const $ = (id) => document.getElementById(id);
const signed = (v) => `${v > 0 ? "+" : v < 0 ? "\u2212" : ""}${Math.abs(v).toFixed(1)}`;

export function study(told) {
  loop(told.loop);
  exploring(told.exploring);
  learning(told.learning);
  tried(told.tried);
  ideas(told.ideas);
}

/** The two small charts in the overview: the training data and the success from round to round. */
function loop({ episodes, success }) {
  const names = ["start", "round 1", "round 2", "round 3"];
  const wide = 118 / Math.max(...episodes);
  const bars = episodes.map((count, k) => {
    const y = 30 + 34 * k;
    const own = count - episodes[0];
    return `<text x="60" y="${y + 14}" text-anchor="end">${names[k]}</text>
      <rect x="68" y="${y}" width="${wide * episodes[0]}" height="19" fill="var(--person)" />
      <rect x="${68 + wide * episodes[0]}" y="${y}" width="${wide * own}" height="19" fill="var(--ours)" />
      <text x="${74 + wide * count}" y="${y + 14}" fill="var(--ink)">${count}</text>`;
  });
  $("data-by-round").innerHTML = `<svg viewBox="0 0 240 180" role="img" aria-label="Episodes in the training data: ${episodes.join(", ")}">${bars.join("")}</svg>`;
  const at = success.map((value, k) => [36 + 56 * k, 122 - 5 * (value - 58)]);
  const dots = at.map(
    ([x, y], k) => `<circle cx="${x}" cy="${y}" r="5" fill="var(--ours)" /><text x="${x}" y="${k ? y - 13 : y + 22}" text-anchor="middle" class="is-value">${Math.round(success[k])} %</text>
      <text x="${x}" y="164" text-anchor="middle">${k ? k : "start"}</text>`,
  );
  $("success-by-round").innerHTML = `<svg viewBox="0 0 240 180" role="img" aria-label="Success rate in test scenes: ${success.map((v) => `${Math.round(v)} %`).join(", ")}"><path d="M${at.map((p) => p.join(" ")).join("L")}" fill="none" stroke="var(--ours)" stroke-width="2.4" />${dots.join("")}</svg>`;
}

/** From the hardest failures to the easiest: how many retries work without and with exploration. */
function exploring(tasks) {
  const most = 10 * Math.ceil(Math.max(...tasks.flatMap((t) => [t.itself, t.every_second, t.every].flat().map((v) => v[2]))) / 10);
  const ticks = [0, 20, 40, 60, 80, 100].filter((v) => v <= most);
  tasks.forEach(({ task, sorted_by, kinds, itself, every_second, every }, n) => {
    $(`exploring-${n}`).querySelector("h3").textContent = task;
    const line = (values) => values.map((v, k) => [k, ...v]);
    lineChart($(`exploring-${n}`).querySelector("div"), {
      label: `${task}: share of retries that work, from the hardest failures to the easiest`,
      x: { from: -0.25, to: kinds.length - 0.75, ticks: kinds.map((name, k) => [k, name]), title: sorted_by },
      y: { from: 0, to: most, ticks: ticks.map((v) => [v, `${v} %`]), text: (v) => `${v < 10 ? v.toFixed(1) : Math.round(v)} %` },
      start: 0,
      lines: [
        { name: "plain retries", color: "var(--text)", points: line(itself) },
        { name: "exploration in every other step", color: "var(--gold)", points: line(every_second) },
        { name: "exploration in every step", color: "rgb(236 186 85 / 0.5)", dash: "5 5", points: line(every) },
      ],
    });
  });
}

/** The same failures without and with exploration: how many are solved within one to ten retries. */
function learning({ own, explored }) {
  const line = (values) => values.map((v, k) => [k + 1, ...v]);
  lineChart($("rescued"), {
    label: "Share of failures that are solved within one to ten retries",
    x: { from: 0.6, to: 10.4, ticks: own.map((_, k) => [k + 1, `${k + 1}`]), title: "number of retries for each failure" },
    y: { from: 0, to: 90, ticks: [0, 20, 40, 60, 80].map((v) => [v, `${v} %`]), text: (v) => `${Math.round(v)} %` },
    start: 10,
    lines: [
      { name: "plain retries", color: "var(--text)", points: line(own) },
      { name: "exploration in every other step", color: "var(--gold)", points: line(explored) },
    ],
  });
}

/** All comparisons on one scale: the effect in points with its 95 % confidence interval. */
function ideas(groups) {
  const host = $("ideas-list");
  const [low, high] = [-26, 66];
  const x = (v) => (100 * (Math.min(high, Math.max(low, v)) - low)) / (high - low);
  for (const { title, about, rows } of groups) {
    const box = document.createElement("div");
    box.className = "ideas__group";
    box.innerHTML = `<h3>${title}</h3><p>${about}</p><div class="idea idea--head"><span>change</span><span class="idea__against">compared with</span><span class="idea__task">task</span><span></span><span class="idea__value">points</span></div>`;
    for (const { name, against, task, value, ends } of rows) {
      const sure = ends[0] > 0 ? "good" : ends[1] < 0 ? "bad" : "open";
      const row = document.createElement("div");
      row.className = `idea is-${sure}${name ? "" : " is-same"}`; // no name: the same idea on another task
      row.innerHTML = `<span class="idea__name">${name}</span><span class="idea__against">${against}</span><span class="idea__task">${task}</span>
        <span class="idea__line" style="--zero:${x(0)}%"><i style="left:${x(ends[0])}%;width:${x(ends[1]) - x(ends[0])}%"></i><b style="left:${x(value)}%"></b></span>
        <span class="idea__value">${signed(value)}</span>`;
      row.title = `${signed(value)} points, 95 % confidence interval from ${signed(ends[0])} to ${signed(ends[1])}`;
      box.append(row);
    }
    host.append(box);
  }
}
