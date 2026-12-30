// The study on RoboMimic: every idea with its effect, and some of the failures behind the numbers.
import { lineChart } from "./chart.js";

const $ = (id) => document.getElementById(id);
const signed = (v) => `${v > 0 ? "+" : v < 0 ? "\u2212" : ""}${Math.abs(v).toFixed(1)}`;

export function study(told) {
  exploring(told.exploring);
  learning(told.learning);
  ideas(told.ideas);
  failures(told.failures);
}

/** From the hardest failures to the easiest: how many tries work when the policy tries again, and when it explores. */
function exploring(tasks) {
  const most = 10 * Math.ceil(Math.max(...tasks.flatMap((t) => [t.itself, t.every_second, t.every].flat().map((v) => v[2]))) / 10);
  const ticks = [0, 20, 40, 60, 80, 100].filter((v) => v <= most);
  tasks.forEach(({ task, sorted_by, kinds, itself, every_second, every }, n) => {
    $(`exploring-${n}`).querySelector("h3").textContent = task;
    const line = (values) => values.map((v, k) => [k, ...v]);
    lineChart($(`exploring-${n}`).querySelector("div"), {
      label: `${task}: share of tries that work, from the hardest failures to the easiest`,
      x: { from: -0.25, to: kinds.length - 0.75, ticks: kinds.map((name, k) => [k, name]), title: sorted_by },
      y: { from: 0, to: most, ticks: ticks.map((v) => [v, `${v} %`]), text: (v) => `${v < 10 ? v.toFixed(1) : Math.round(v)} %` },
      start: 0,
      lines: [
        { name: "tries again", color: "var(--text)", points: line(itself) },
        { name: "explores in every other step", color: "var(--ours)", points: line(every_second) },
        { name: "explores in every step", color: "var(--other)", points: line(every) },
      ],
    });
  });
}

/** The same failures, tried again and explored: how many are rescued within one to ten tries. */
function learning({ own, explored }) {
  const line = (values) => values.map((v, k) => [k + 1, ...v]);
  lineChart($("rescued"), {
    label: "Share of failures that are rescued within one to ten tries",
    x: { from: 0.6, to: 10.4, ticks: own.map((_, k) => [k + 1, `${k + 1}`]), title: "tries for each failure" },
    y: { from: 0, to: 90, ticks: [0, 20, 40, 60, 80].map((v) => [v, `${v} %`]), text: (v) => `${Math.round(v)} %` },
    start: 10,
    lines: [
      { name: "tries again", color: "var(--text)", points: line(own) },
      { name: "explores in every other step", color: "var(--ours)", points: line(explored) },
    ],
  });
}

/** Every idea on one scale: its effect in points, with the interval that surely holds it. */
function ideas(groups) {
  const host = $("ideas-list");
  const [low, high] = [-26, 66];
  const x = (v) => (100 * (Math.min(high, Math.max(low, v)) - low)) / (high - low);
  for (const { title, about, rows } of groups) {
    const box = document.createElement("div");
    box.className = "ideas__group";
    box.innerHTML = `<h3>${title}</h3><p>${about}</p><div class="idea idea--head"><span>idea</span><span class="idea__against">compared with</span><span class="idea__task">task</span><span></span><span class="idea__value">points</span></div>`;
    for (const { name, against, task, value, ends } of rows) {
      const sure = ends[0] > 0 ? "good" : ends[1] < 0 ? "bad" : "open";
      const row = document.createElement("div");
      row.className = `idea is-${sure}${name ? "" : " is-same"}`; // no name: the same idea on another task
      row.innerHTML = `<span class="idea__name">${name}</span><span class="idea__against">${against}</span><span class="idea__task">${task}</span>
        <span class="idea__line" style="--zero:${x(0)}%"><i style="left:${x(ends[0])}%;width:${x(ends[1]) - x(ends[0])}%"></i><b style="left:${x(value)}%"></b></span>
        <span class="idea__value">${signed(value)}</span>`;
      row.title = `${signed(value)} points, surely between ${signed(ends[0])} and ${signed(ends[1])}`;
      box.append(row);
    }
    host.append(box);
  }
}

/** One failed episode of the study beside the same episode with a second try, and how the chance to save it fades. */
function failures(list) {
  const seg = $("failure");
  const [left, right] = document.querySelectorAll("#real video");
  let draw = null;
  const show = (n) => {
    const f = list[n];
    [...seg.children].forEach((button, k) => button.classList.toggle("is-on", k === n));
    left.src = `assets/failures/${f.video}-failed.mp4`;
    right.src = `assets/failures/${f.video}-rescued.mp4`;
    $("failure-about").textContent = f.about;
    $("failure-from").textContent = `from step ${f.step}`;
    const line = (curve) => curve.map(([step, good, tries]) => [step, good / tries]);
    const { fresh_noise: alone, one_chunk: changed } = f.curves;
    const [, good, tries] = changed.find(([step]) => step === f.step);
    const last = Math.max(...changed.map(([step]) => step));
    const spec = {
      label: "Share of tries that succeed when they start at different steps of this failure",
      x: { from: 0, to: last * 1.06, ticks: changed.map(([step]) => [step, `${step}`]), title: "step of the failed attempt from which it goes on" },
      y: { from: 0, to: 1, ticks: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, `${100 * v} %`]), text: (v) => `${Math.round(100 * v)} %` },
      start: f.step,
      lines: [
        { name: "one changed second", color: "var(--ours)", points: line(changed) },
        { name: "only new random numbers", color: "var(--other)", points: line(alone) },
      ],
      dots: [{ x: f.step, y: good / tries, color: "var(--gold)" }],
    };
    draw ? draw(spec) : (draw = lineChart($("failure-chart"), spec));
  };
  list.forEach(({ name }, n) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = name;
    button.addEventListener("click", () => show(n));
    seg.append(button);
  });
  // both run together, and the one that is done first waits
  const play = () => Promise.all([left, right].map((v) => ((v.currentTime = 0), v.play()))).catch(() => {});
  for (const v of [left, right]) v.addEventListener("ended", () => left.ended && right.ended && setTimeout(play, 1400));
  new IntersectionObserver(([e]) => (e.isIntersecting ? [left, right].forEach((v) => v.play().catch(() => {})) : [left, right].forEach((v) => v.pause())), { threshold: 0.3 }).observe($("real"));
  show(0);
}
