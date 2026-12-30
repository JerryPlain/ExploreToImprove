// FailForward: a robot that fails, live. The visitor goes back to any moment of its attempt and lets it try again.
import * as THREE from "three";
import loadMujoco from "mujoco";
import { Attempt, CHUNK, FRAMES, MOMENTS, NutWorld, Policy, randomness, STEPS } from "./nut.js";
import { BLUE, createBody, PINK, trail } from "./body.js";
import { createStage, fail, reduced } from "./stage.js";
import { practice } from "./practice.js";
import { study } from "./study.js";

const $ = (id) => document.getElementById(id);
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const nextFrame = () => new Promise(requestAnimationFrame);
const version = new URL(import.meta.url).search; // the data goes with this file
const get = async (name) => {
  const answer = await fetch(`demo/data/${name}${version}`);
  if (!answer.ok) throw new Error(`${name}: ${answer.status}`);
  return answer;
};
const TRIES = 20;
const END = STEPS * FRAMES; // an episode in frames, 50 in a second

const results = get("practice.json").then((r) => r.json());
study(get).catch(console.error);
let stage = null;
practice(results, (scene, policy) => stage?.then((s) => s.show(scene, policy))).catch(console.error);
stage = start().catch((error) => fail($("stage"), error));

async function start() {
  const [mujoco, xml, told] = await Promise.all([loadMujoco(), get("nut.xml").then((r) => r.text()), results]);
  const world = new NutWorld(mujoco, xml);
  const policies = {};
  const policy = (name) => (policies[name] ??= get(`${name}.bin`).then(async (r) => new Policy(await r.arrayBuffer(), { ...told.network, ...told.policies[name] })));
  await policy("base");

  // ---------------------------------------------------------------- the scene
  const box = $("stage");
  const wide = box.clientWidth > 700;
  const view = createStage(box, { position: wide ? [0.25, -0.98, 0.47] : [0.2, -1.02, 0.66], target: [0.01, 0.01, wide ? 0.03 : 0], fov: wide ? 32 : 33, distance: [0.4, 2.2], shadow: 0.42, light: [0.45, -0.55, 1.1], aspect: 1.05 });
  const { scene, camera, controls, renderer } = view;
  view.floor({ square: 0.12, radius: 1.5, z: -0.02 });
  const body = createBody(scene);

  const opening = told.scenes[told.opening.scene];
  body.pose(Float32Array.from(opening.slice(1, 14)), 0);

  // ---------------------------------------------------------------- what is on the stage
  const now = { scene: null, policy: "base", attempt: null, at: 0, playing: false, back: null, tried: 0, line: null, fan: [], chance: Array(MOMENTS).fill(null) };
  let job = 0; // a new wish of the visitor ends whatever is still being computed
  let seed = 1;
  const say = (words, tone = "") => {
    $("say").textContent = words;
    $("say").dataset.tone = tone;
  };
  const moment = () => clamp(Math.floor(now.at / (CHUNK * FRAMES) + 1e-6), 0, MOMENTS - 1);
  const seconds = (m) => (m ? `${(m / 2).toFixed(1).replace(".0", "")} s` : "the start");

  // ---------------------------------------------------------------- the time line
  const slider = $("time");
  const bars = Array.from({ length: MOMENTS }, (_, m) => {
    const bar = document.createElement("i");
    bar.style.setProperty("--at", m / MOMENTS);
    $("bars").append(bar);
    return bar;
  });
  function draw() {
    const { attempt, at, chance } = now;
    slider.value = at;
    const done = attempt?.over;
    const good = attempt && attempt.solved !== null;
    slider.style.setProperty("--at", `${(100 * at) / END}%`);
    slider.style.setProperty("--end", `${attempt ? (100 * attempt.last) / STEPS : 0}%`);
    slider.style.setProperty("--from", `${attempt?.before ? (100 * attempt.moment) / MOMENTS : 0}%`);
    slider.style.setProperty("--c", done && at >= attempt.last * FRAMES - 1 ? (good ? "var(--ours)" : "var(--other)") : "var(--ink)");
    const here = moment();
    bars.forEach((bar, m) => {
      const c = chance[m];
      bar.style.setProperty("--v", c ? c.good / c.tries : 0);
      bar.classList.toggle("is-here", m === here && !now.playing);
      bar.classList.toggle("is-known", !!c);
    });
    $("clock").textContent = `${(at / 50).toFixed(1)} s`;
    const c = chance[here];
    $("from").textContent = here ? `from ${seconds(here)}` : "from the start";
    if (c && !now.playing && now.back === null) say(`From ${seconds(here)}: ${c.good} of ${c.tries} tries work`, c.good ? "good" : "bad");
  }

  // ---------------------------------------------------------------- attempts
  const clearFan = () => now.fan.splice(0).forEach((t) => t.remove());
  function forget() {
    clearFan();
    now.chance.fill(null);
  }
  function take(attempt) {
    now.line?.remove();
    now.attempt = attempt;
    const good = attempt.solved !== null;
    now.line = trail(scene, attempt, { color: good ? BLUE : PINK, radius: 0.0021, opacity: 0.95 });
  }
  /** Compute an attempt while the page stays alive. */
  async function compute(attempt, mine) {
    let begun = performance.now();
    while (!attempt.over) {
      attempt.advance();
      if (performance.now() - begun < 12) continue;
      await nextFrame();
      if (mine !== job) return null;
      begun = performance.now();
    }
    return attempt;
  }
  const branch = (m, brain) => new Attempt(world, brain, m && now.attempt ? now.attempt.states[m * CHUNK] : now.scene, randomness(seed++), m, m ? now.attempt : null);

  async function tryAgain(m = moment(), first = null) {
    const mine = ++job;
    const attempt = first ?? (await compute(branch(m, await policy(now.policy)), mine));
    if (!attempt || mine !== job) return;
    clearFan();
    take(attempt);
    now.tried++;
    now.at = m * CHUNK * FRAMES;
    now.playing = true;
    say(now.tried === 1 ? "First try" : `Try ${now.tried}, from ${seconds(m)}`);
    draw();
  }

  /** Many tries from one moment: how often does it work from here? */
  async function manyTries(m, mine, brain) {
    clearFan();
    now.playing = false;
    now.at = m * CHUNK * FRAMES;
    const count = { good: 0, tries: 0 };
    let begun = performance.now();
    for (let n = 0; n < TRIES; n++) {
      const attempt = branch(m, brain);
      while (!attempt.over) {
        attempt.advance();
        if (performance.now() - begun > 12) {
          await nextFrame();
          if (mine !== job) return false;
          begun = performance.now();
        }
      }
      const good = attempt.solved !== null;
      count.tries++;
      count.good += good;
      now.chance[m] = { ...count };
      const from = m * CHUNK * FRAMES;
      now.fan.push(trail(scene, attempt, good ? { color: BLUE, radius: 0.0012, opacity: 0.7, from } : { color: PINK, radius: 0.0008, opacity: 0.3, from, to: from + 90 })); // prettier-ignore
      draw();
    }
    return true;
  }
  async function twenty() {
    const mine = ++job;
    await manyTries(moment(), mine, await policy(now.policy));
  }
  async function everyMoment() {
    const mine = ++job;
    const brain = await policy(now.policy);
    now.chance.fill(null);
    const last = Math.min(MOMENTS, Math.ceil(now.attempt.last / CHUNK));
    for (let m = 0; m < last; m++) if (!(await manyTries(m, mine, brain))) return;
    const open = now.chance.findLastIndex((c) => c && c.good / c.tries >= 0.2);
    if (open >= 0) {
      now.at = open * CHUNK * FRAMES;
      if (await manyTries(open, mine, brain)) say(open === last - 1 ? "It can be saved until the end" : `The last way out: ${seconds(open)}. Later, fewer than 1 in 5 tries work`, "good");
    } else say("Nothing saves this one", "bad");
  }

  /** A new scene: the robot starts over. */
  async function show(state, name = now.policy, first = null) {
    job++;
    forget();
    now.policy = name;
    now.scene = Float64Array.from(state);
    now.attempt = null;
    now.tried = 0;
    now.at = 0;
    for (const button of document.querySelectorAll("[data-policy]")) button.classList.toggle("is-on", button.dataset.policy === name);
    await tryAgain(0, first);
  }
  const random = randomness(Math.floor(Math.random() * 1e9));
  const anywhere = () => NutWorld.start(-0.15 + 0.12 * random.uniform(), -0.09 + 0.18 * random.uniform(), (2 * random.uniform() - 1) * Math.PI, -0.12 + 0.08 * random.uniform(), -0.05 + 0.1 * random.uniform());

  // ---------------------------------------------------------------- the visitor
  let mine = false;
  const taken = () => {
    if (mine) return;
    mine = true;
    $("hint").classList.add("is-done");
  };
  const wish = (id, what) =>
    $(id).addEventListener("click", () => {
      taken();
      now.back = null;
      if (now.attempt) what();
    });
  wish("again", () => tryAgain());
  wish("many", twenty);
  wish("every", everyMoment);
  wish("new", () => show(anywhere()));
  slider.addEventListener("input", () => {
    taken();
    if (!now.attempt) return;
    job++;
    now.playing = false;
    now.back = null;
    const m = clamp(Math.round(slider.value / (CHUNK * FRAMES)), 0, Math.min(MOMENTS - 1, Math.ceil(now.attempt.last / CHUNK) - 1));
    if (m !== moment() || !now.fan.length) clearFan();
    now.at = m * CHUNK * FRAMES;
    say(`Back at ${seconds(m)}`);
    draw();
  });
  for (const button of document.querySelectorAll("[data-policy]"))
    button.addEventListener("click", () => {
      taken();
      if (now.scene) show(now.scene, button.dataset.policy);
    });

  // the nut can be put anywhere: its ring moves it, its handle turns it
  const ray = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  const canvas = renderer.domElement;
  const board = new THREE.Plane(new THREE.Vector3(0, 0, 1), -0.01);
  const spot = new THREE.Vector3();
  const aim = (e) => {
    const r = canvas.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2);
    ray.setFromCamera(ndc, camera);
  };
  let grip = null;
  canvas.addEventListener(
    "pointerdown",
    (e) => {
      aim(e);
      const hit = ray.intersectObject(body.nut, false)[0];
      if (!hit || !now.scene) return;
      const local = body.nut.worldToLocal(hit.point.clone());
      ray.ray.intersectPlane(board, spot);
      job++;
      taken();
      now.playing = false;
      now.back = null;
      now.line?.remove();
      forget();
      const [w, , , z] = now.scene.subarray(10, 14);
      grip = { turns: local.x > 0.036, x: now.scene[7], y: now.scene[8], yaw: 2 * Math.atan2(z, w) };
      if (now.at === 0) [grip.dx, grip.dy] = [grip.x - spot.x, grip.y - spot.y];
      else [grip.dx, grip.dy] = [0, 0];
      controls.enabled = false;
      canvas.setPointerCapture(e.pointerId);
    },
    { capture: true },
  );
  canvas.addEventListener("pointermove", (e) => {
    aim(e);
    if (!grip) {
      canvas.style.cursor = ray.intersectObject(body.nut, false).length ? "pointer" : "";
      return;
    }
    ray.ray.intersectPlane(board, spot);
    if (grip.turns) grip.yaw = Math.atan2(spot.y - grip.y, spot.x - grip.x);
    else [grip.x, grip.y] = [clamp(spot.x + grip.dx, -0.15, -0.03), clamp(spot.y + grip.dy, -0.09, 0.09)];
    now.scene = NutWorld.start(grip.x, grip.y, grip.yaw, now.scene[1], now.scene[2]);
    now.attempt = null;
    now.at = 0;
    body.pose(Float32Array.from(now.scene.subarray(1, 14)), 0);
    say(grip.turns ? "Turning the nut" : "Moving the nut");
  });
  for (const type of ["pointerup", "pointercancel"])
    canvas.addEventListener(type, () => {
      if (!grip) return;
      grip = null;
      controls.enabled = true;
      show(now.scene);
    });
  controls.addEventListener("start", taken);

  // ---------------------------------------------------------------- the loop
  view.run((dt) => {
    if (!now.attempt || grip) return;
    const end = now.attempt.last * FRAMES;
    if (now.back !== null) {
      now.at = Math.max(now.back, now.at - dt * 50 * 4.5);
      if (now.at === now.back) now.back = null;
      draw();
    } else if (now.playing) {
      now.at = Math.min(end, now.at + dt * 50 * (reduced ? 4 : 1.25));
      if (now.at >= end) {
        now.playing = false;
        const good = now.attempt.solved !== null;
        say(good ? (now.tried === 1 ? "Done, at the first try" : `Done, at try ${now.tried}`) : "It failed", good ? "good" : "bad");
        box.dispatchEvent(new Event("ended"));
      }
      draw();
    }
    now.line.until(now.at);
    body.pose(now.attempt.frames, now.at);
  });

  // ---------------------------------------------------------------- until the visitor takes over: one failure, and its rescue
  const ended = () => new Promise((done) => box.addEventListener("ended", done, { once: true }));
  const wait = (ms) => new Promise((done) => setTimeout(done, ms));
  const brain = await policy("base");
  (async () => {
    const { fails, moment: m, works } = told.opening;
    const begun = Float64Array.from(opening);
    const find = async (seeds, begin, at, before, good) => {
      for (const n of [...seeds, ...Array.from({ length: 60 }, (_, k) => 5000 + k)]) {
        const attempt = await compute(new Attempt(world, brain, begin, randomness(n), at, before), job);
        if (!attempt || (attempt.solved !== null) === good) return attempt;
      }
      return null;
    };
    const first = await find([fails], begun, 0, null, false);
    const second = first && (await find([works], first.states[m * CHUNK], m, first, true));
    if (mine) return;
    await show(opening, "base", first);
    if (!second) return;
    await ended();
    await wait(900);
    if (mine) return;
    now.back = m * CHUNK * FRAMES;
    say(`Back to ${seconds(m)}, and once more`);
    while (now.back !== null) await nextFrame();
    await wait(500);
    if (mine) return;
    await tryAgain(m, second);
    await ended();
    if (!mine) $("hint").classList.add("is-in");
  })();
  return { show };
}
