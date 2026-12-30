// The study on RoboMimic: every idea with its effect, and some of the failures behind the numbers.
import { lineChart } from "./chart.js";

const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const make = (tag, at = {}, parent, text) => {
  const el = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(at)) el.setAttribute(key, value);
  if (text !== undefined) el.textContent = text;
  parent?.append(el);
  return el;
};
const signed = (v) => `${v > 0 ? "+" : v < 0 ? "\u2212" : ""}${Math.abs(v).toFixed(1)}`;

export async function study(get) {
  const told = await get("study.json").then((r) => r.json());
  ideas(told.ideas);
  failures(told.failures);
}

/** Every idea on one scale: its effect in points, with the interval that surely holds it. */
function ideas(groups) {
  const host = $("ideas-list");
  const [low, high] = [-26, 66];
  const x = (v) => (100 * (Math.min(high, Math.max(low, v)) - low)) / (high - low);
  for (const { title, about, rows } of groups) {
    const box = document.createElement("div");
    box.className = "ideas__group";
    box.innerHTML = `<h3>${title}</h3><p>${about}</p>`;
    for (const { name, task, value, ends } of rows) {
      const sure = ends[0] > 0 ? "good" : ends[1] < 0 ? "bad" : "open";
      const row = document.createElement("div");
      row.className = `idea is-${sure}${name ? "" : " is-same"}`; // no name: the same idea on another task
      row.innerHTML = `<span class="idea__name">${name}</span><span class="idea__task">${task}</span>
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
