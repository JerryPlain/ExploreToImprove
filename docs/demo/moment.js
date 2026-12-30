// Our idea on single failures: go back to every second of a failed attempt, find the second in which it was decided,
// and change only that second. The attempts come from scripts/repair_square.py.
import * as THREE from "three";
import { attempts, get, lastRow, version } from "./attempts.js";
import { BLUE, createNut, createRobot, createThread, GOLD, parts, PINK, placeNut } from "./robot.js";
import { createStage, fail, reduced } from "./stage.js";

const WAYS = ["alone", "changed"];
const [FAILED, FIND, CHANGE] = [0, 1, 2];
const NAMES = { alone: "The policy tries again from this second", changed: "The robot explores for this second, then the policy goes on" };
const count = (n) => ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"][n];

export async function moment() {
  const host = document.getElementById("moment");
  const about = await get("repairs.json");
  const line = timeline(host.querySelector(".moment__line"), about);
  const steps = [...host.querySelectorAll("[data-step]")];
  const seg = host.querySelector(".seg");
  let shown = about.failures[0];
  let play = null; // the robot, as soon as it is there

  const say = () => sentences(shown, about).forEach((text, k) => (steps[k].querySelector("span").innerHTML = text));
  const mark = (step) => steps.forEach((button, k) => button.classList.toggle("is-on", k === step));
  const choose = (n) => {
    shown = about.failures[n];
    [...seg.children].forEach((button, k) => button.classList.toggle("is-on", k === n));
    line.show(shown);
    say();
    mark(FAILED);
    play?.show(shown);
  };
  about.failures.forEach(({ name }, n) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = name;
    button.addEventListener("click", () => choose(n));
    seg.append(button);
  });
  choose(0);
  steps.forEach((button, k) => button.addEventListener("click", () => play?.step(k, true)));
  line.host.addEventListener("click", (event) => {
    const cell = event.target.closest("button[data-second]");
    if (cell) play?.tries(cell.dataset.way, +cell.dataset.second, true);
  });

  // the robot is only made when the visitor comes near
  const box = host.querySelector(".moment__stage");
  new IntersectionObserver(
    async ([entry], observer) => {
      if (!entry.isIntersecting) return;
      observer.disconnect();
      play = await stage(box, about, line, mark).catch((error) => fail(box, error));
      play?.show(shown);
    },
    { rootMargin: "900px" },
  ).observe(box);
}

/** What happens in the three steps, in the numbers of this failure. */
function sentences({ second, alone, changed, about }, { tries }) {
  const open = alone.slice(0, second);
  const best = open.indexOf(Math.max(...open));
  return [
    about,
    `We put the robot back to each second of this attempt, and the policy finishes it ${count(tries)} times by itself. From second ${best}, <b>${alone[best]} of ${tries}</b> tries still work. From second ${second} on, ${Math.max(...alone.slice(second)) ? "at most one" : "none"} of them does. By then, the mistake has been made.`,
    `We put the robot back to second ${second}. It explores for one second, and then the policy goes on by itself. Now <b>${changed[second]} of ${tries}</b> tries work. Without the change, ${alone[second] ? "only one of them did" : "none of them did"}.`,
  ];
}

/** Twenty seconds, and for each of them how many of ten tries work, without and with one changed second. */
function timeline(host, { seconds, tries, per_second }) {
  host.innerHTML = `
    <div class="line__row line__row--failed"><span>The failed attempt</span><div class="line__bar"><i></i></div></div>
    ${WAYS.map((way) => `<div class="line__row" data-way="${way}"><span>${NAMES[way]}</span><div class="line__cells"></div></div>`).join("")}
    <div class="line__row line__row--axis"><span></span><div>${[0, 5, 10, 15, 20].map((s) => `<em style="left:${(100 * s) / seconds}%">${s}${s === 20 ? " s" : ""}</em>`).join("")}</div></div>
    <div class="line__mark"><span>the mistake has been made</span></div>`;
  const cells = Object.fromEntries(
    WAYS.map((way) => {
      const row = host.querySelector(`[data-way="${way}"] .line__cells`);
      return [
        way,
        Array.from({ length: seconds }, (_, second) => {
          const cell = document.createElement("button");
          Object.assign(cell, { type: "button", innerHTML: `${"<i></i>".repeat(tries)}<b></b>` });
          Object.assign(cell.dataset, { way, second });
          row.append(cell);
          return cell;
        }),
      ];
    }),
  );
  const all = WAYS.flatMap((way) => cells[way]);
  return {
    host,
    show(failure) {
      host.style.setProperty("--second", failure.second);
      for (const way of WAYS)
        cells[way].forEach((cell, second) => {
          const good = failure[way][second];
          [...cell.querySelectorAll("i")].forEach((dot, k) => dot.classList.toggle("is-won", tries - k <= good));
          cell.querySelector("b").textContent = good;
          cell.classList.toggle("is-chosen", second === failure.second);
          cell.title = `From second ${second}${way === "changed" ? ", with one changed second" : ""}: ${good} of ${tries} tries work. Click to watch them.`;
          cell.setAttribute("aria-label", cell.title);
        });
    },
    /** Where the robot is in the attempt, and which tries are shown. */
    at(row, way = null, second = null) {
      host.style.setProperty("--at", row / per_second / seconds);
      all.forEach((cell) => cell.classList.toggle("is-on", cell.dataset.way === way && +cell.dataset.second === second));
    },
  };
}

async function stage(box, about, line, mark) {
  const robot = await parts(version);
  const view = createStage(box, { position: [1.55, -0.85, 0.5], target: [-0.03, 0.03, 0.2], fov: 27, distance: [0.7, 4], shadow: 1.2, light: [1.2, -1.3, 2.6], aspect: 1.3 });
  view.floor({ square: 0.25, radius: 3.5, z: -0.04 });
  const { tries: many, units, per_second } = about;
  const top = robot.table.top;
  const arm = createRobot(robot, view.scene);
  // the nuts of the other nine tries; when a try is over, its nut takes the colour of how it ended
  const glass = (color, opacity) => new THREE.MeshStandardMaterial({ color, roughness: 0.4, transparent: true, opacity });
  const [others, over] = [glass(GOLD, 0.45), [glass(PINK, 0.72), glass(BLUE, 0.72)]];
  const nuts = Array.from({ length: many }, () => arm.root.add(createNut(robot, others)).children.at(-1));
  const solid = (color) => new THREE.MeshStandardMaterial({ color, roughness: 0.5, emissive: color, emissiveIntensity: 0.3 });
  const faint = (color, opacity) => new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false });
  const colours = { threads: [solid(PINK), solid(BLUE)], ahead: [faint(PINK, 0.22), faint(BLUE, 0.22)], whole: [faint(PINK, 0.75), faint(BLUE, 0.9)], gold: solid(GOLD), kept: faint(0xffffff, 0.55) };

  let failure = null;
  let paths = null; // { failed, alone: [second][try], changed: [second][try] }
  let scene = null; // what is played: a function of the time in seconds that says when it is over
  let time = 0;
  let mine = false; // the visitor has chosen something: do not go on by itself
  const drawn = [];

  const clear = () => {
    for (const mesh of drawn.splice(0)) (mesh.removeFromParent(), mesh.traverse((part) => part.geometry?.dispose()));
  };
  const draw = (path, material, ahead, radius) => {
    const thread = createThread(path, top, material, ahead, { radius });
    arm.root.add(thread.mesh);
    drawn.push(thread.mesh);
    return thread;
  };
  const rows = (path, from, to) => path.subarray(16 * from, 16 * (Math.min(to, lastRow(path)) + 1));
  const alone = () => nuts.forEach((nut) => (nut.visible = false));

  /** The failed attempt from its start to its end. */
  function failed() {
    clear();
    alone();
    const path = paths.failed;
    const last = lastRow(path);
    const way = draw(path, colours.threads[0], colours.ahead[0]);
    const speed = 3.2 * per_second;
    return (t) => {
      const row = Math.min(last, t * speed);
      arm.pose(path, row);
      way.until(row);
      arm.tell(-Math.min(1, Math.max(0, (row - last + 8) / 8)));
      line.at(row);
      return t * speed > last + 1.1 * speed;
    };
  }

  /** Back to every second, with the ten tries from there; in the end, the ten from the second of the mistake. */
  function find() {
    const each = 0.36;
    let on = -1;
    let then = null;
    alone();
    return (t) => {
      const second = Math.floor(t / each);
      if (second < about.seconds) {
        if (second !== on) {
          on = second;
          clear();
          paths.alone[second].forEach((path, n) => draw(path, colours.whole[failure.solved.alone[second][n]], null, 0.002));
          arm.pose(paths.failed, second * per_second);
          arm.tell(0);
          line.at(second * per_second, "alone", second);
        }
        return false;
      }
      then ??= from("alone", failure.second);
      return then(t - about.seconds * each);
    };
  }

  /** Ten tries from one second of the attempt. The arm shows one of them; of the others there is only the nut. */
  function from(way, second) {
    clear();
    const list = paths[way][second];
    const solved = failure.solved[way][second];
    const shown = Math.max(0, solved.indexOf(way === "changed" || !solved.includes(0) ? 1 : 0));
    const start = second * per_second;
    if (second) draw(rows(paths.failed, 0, start), colours.kept, null, 0.002);
    const ways = list.map((path, n) => draw(path, colours.threads[solved[n]], colours.ahead[solved[n]]));
    const changes = way === "changed" ? list.map((path) => draw(rows(path, 0, per_second), colours.gold, null, 0.0036)) : [];
    const last = Math.max(...list.map(lastRow));
    const slow = way === "changed" ? 0.5 : 0; // the changed second is shown at half the speed
    const speed = 2 * per_second;
    return (t) => {
      const row = Math.min(last, t < 2 * slow * 2 ? (t * per_second) / 2 : slow ? per_second + (t - 2) * speed : t * speed);
      arm.pose(list[shown], Math.min(row, lastRow(list[shown])));
      nuts.forEach((nut, n) => {
        const end = lastRow(list[n]);
        nut.visible = n !== shown;
        nut.material = row >= end ? over[solved[n]] : others;
        placeNut(nut, list[n], Math.min(row, end), top);
      });
      ways.forEach((thread) => thread.until(row));
      changes.forEach((thread) => thread.until(Math.min(row, per_second)));
      const ended = Math.min(1, Math.max(0, (row - lastRow(list[shown]) + 6) / 6));
      arm.tell(ended * (solved[shown] ? 1 : -1), way === "changed" && row < per_second ? GOLD : null);
      line.at(start + row, way, second);
      return row >= last && t > 3 + last / speed;
    };
  }

  const go = (what) => ((scene = what), (time = 0));
  let at = FAILED;
  const player = {
    async show(chosen) {
      failure = chosen;
      const { rows: long } = chosen;
      const flat = await attempts(chosen.file, [long.failed, ...long.alone.flat(), ...long.changed.flat()], units);
      if (failure !== chosen) return;
      const group = (first) => Array.from({ length: about.seconds }, (_, s) => flat.slice(first + s * many, first + (s + 1) * many));
      paths = { failed: flat[0], alone: group(1), changed: group(1 + about.seconds * many) };
      mine = false;
      player.step(FAILED);
    },
    step(k, byHand = false) {
      if (!paths) return;
      mine = byHand;
      at = k;
      mark(k);
      go(k === FAILED ? failed() : k === FIND ? find() : from("changed", failure.second));
    },
    tries(way, second, byHand = false) {
      if (!paths) return;
      mine = byHand;
      mark(null);
      go(from(way, second));
    },
  };
  view.run((dt) => {
    if (!scene) return;
    time += dt * (reduced ? 3 : 1);
    if (scene(time) && !mine) player.step((at + 1) % 3);
  });
  return player;
}
