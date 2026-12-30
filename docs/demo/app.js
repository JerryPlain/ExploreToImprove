// ExploreToImprove: ten tries in the same scene, before practice, while it explores and after practice.
import * as THREE from "three";
import { BLUE, createNut, createRobot, createThread, GOLD, parts, PINK, placeNut } from "./robot.js";
import { bytes, createStage, fail, reduced } from "./stage.js";
import { rounds } from "./rounds.js";
import { study } from "./study.js";

const $ = (id) => document.getElementById(id);
const version = new URL(import.meta.url).search; // the data goes with this file
const get = async (name) => {
  const answer = await fetch(`demo/data/${name}${version}`);
  if (!answer.ok) throw new Error(`${name}: ${answer.status}`);
  return answer.json();
};
const WAYS = ["before", "exploring", "after"];
const APART = 1.08; // metres from robot to robot
const SPEED = 2; // twice as fast as the robot
const NUMBERS = 16; // seven joints, two fingers, the nut

const told = get("tries.json");
get("study.json")
  .then((data) => (rounds(data.rounds), study(data)))
  .catch(console.error);
const player = start().catch((error) => fail($("stage"), error));
told.then(table).catch(console.error);

/** The tries as rows of 16 numbers: the file holds, column after column, the differences to the row before. */
async function unpack(about) {
  const steps = new Int16Array(await bytes(`demo/data/tries.bin.gz${version}`));
  const many = steps.length / NUMBERS;
  const at = new Int16Array(1);
  let first = 0;
  const one = (count) => {
    const path = new Float32Array(count * NUMBERS);
    for (let k = 0; k < NUMBERS; k++) {
      at[0] = 0;
      for (let row = 0; row < count; row++) {
        at[0] += steps[k * many + first + row];
        path[row * NUMBERS + k] = at[0] / about.units[k];
      }
    }
    first += count;
    return path;
  };
  return Object.fromEntries(WAYS.map((way) => [way, about.ways[way].rows.map((tries) => tries.map(one))]));
}

async function start() {
  const about = await told;
  const [robot, paths] = await Promise.all([parts(version), unpack(about)]);
  const box = $("stage");
  const phone = matchMedia("(max-width: 760px)");
  const view = createStage(box, { position: [2.6, 0, 1.46], target: [-0.08, 0, 0.27], fov: 30, distance: [0.9, 6], shadow: 2, light: [1.5, -1.1, 2.6], aspect: 2.2 });
  view.floor({ square: 0.25, radius: 4.5, z: -0.04 });

  // the arm shows one of the ten tries; of the others there is only the nut
  const top = robot.table.top;
  const others = new THREE.MeshStandardMaterial({ color: GOLD, roughness: 0.4, transparent: true, opacity: 0.32, depthWrite: false });
  const threads = [PINK, BLUE].map((color) => new THREE.MeshStandardMaterial({ color, roughness: 0.5, emissive: color, emissiveIntensity: 0.3 }));
  const ahead = [PINK, BLUE].map((color) => new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.22, depthWrite: false })); // where they will go
  const stands = Object.fromEntries(
    WAYS.map((way, k) => {
      const arm = createRobot(robot, view.scene, { at: [0, (k - 1) * APART, 0] });
      const nuts = Array.from({ length: about.tries }, () => arm.root.add(createNut(robot, others)).children.at(-1));
      return [way, { arm, nuts, ways: [], shown: 0 }];
    }),
  );

  const now = { scene: 0, at: 0, last: 1, playing: true, rest: 0, mine: false, seen: "before" };
  const slider = $("time");

  /** Put everything where it is at this moment; the edge of a board tells how the try that the arm shows has ended. */
  function pose() {
    for (const way of WAYS) {
      const { arm, nuts, ways, shown } = stands[way];
      const tries = paths[way][now.scene];
      const end = tries[shown].length / NUMBERS - 1;
      arm.pose(tries[shown], Math.min(now.at, end));
      nuts.forEach((nut, n) => ((nut.visible = n !== shown), placeNut(nut, tries[n], now.at, top)));
      ways.forEach((thread) => thread.until(now.at));
      const over = Math.min(1, Math.max(0, (now.at - end + 6) / 6));
      arm.tell(over * (about.ways[way].solved[now.scene][shown] ? 1 : -1));
    }
    slider.max = now.last;
    slider.value = now.at;
    slider.style.setProperty("--at", `${(100 * now.at) / now.last}%`);
    $("clock").textContent = `${(now.at / about.per_second).toFixed(1)} s`;
    box.classList.toggle("is-playing", now.playing);
  }

  function show(scene) {
    Object.assign(now, { scene, at: 0, rest: 0, playing: true });
    now.last = Math.max(...WAYS.flatMap((way) => paths[way][scene].map((path) => path.length / NUMBERS - 1)));
    for (const way of WAYS) {
      const stand = stands[way];
      for (const { mesh } of stand.ways) (mesh.removeFromParent(), mesh.geometry?.dispose());
      const solved = about.ways[way].solved[scene];
      stand.ways = paths[way][scene].map((path, n) => createThread(path, top, threads[solved[n]], ahead[solved[n]]));
      for (const { mesh } of stand.ways) stand.arm.root.add(mesh);
      stand.shown = 0;
      tiles(way, solved);
    }
    document.querySelectorAll("[data-scene]").forEach((cell) => cell.classList.toggle("is-on", +cell.dataset.scene === scene));
    $("which").textContent = `Test scene ${scene + 1}`;
    pose();
  }

  /** The ten tries of one robot as squares. A click lets the arm show that one. */
  function tiles(way, solved) {
    const host = document.querySelector(`[data-way="${way}"]`);
    host.querySelector("b").innerHTML = `${solved.reduce((a, b) => a + b)}<small> of ${solved.length} work</small>`;
    host.querySelector(".tiles").replaceChildren(
      ...solved.map((won, n) => {
        const tile = document.createElement("button");
        tile.type = "button";
        tile.className = `${won ? "is-won" : ""} ${n === stands[way].shown ? "is-on" : ""}`;
        tile.title = `Try ${n + 1}: ${won ? "it works" : "it fails"}`;
        tile.setAttribute("aria-label", tile.title);
        tile.addEventListener("click", () => {
          Object.assign(now, { mine: true, at: 0, playing: true });
          stands[way].shown = n;
          tiles(way, solved);
          pose();
        });
        return tile;
      }),
    );
  }

  const count = about.ways.before.solved.length;
  const order = about.order;
  const after = (scene) => order[(order.indexOf(scene) + 1) % count];
  $("next").addEventListener("click", () => ((now.mine = true), show(after(now.scene))));
  $("play").addEventListener("click", () => {
    if (now.at >= now.last) now.at = 0;
    now.playing = !now.playing;
    now.mine = true;
    pose();
  });
  slider.addEventListener("input", () => {
    Object.assign(now, { at: +slider.value, playing: false, mine: true });
    pose();
  });

  // a phone shows one robot at a time
  const eye = new THREE.Vector3();
  const goal = new THREE.Vector3();
  function look(way) {
    now.seen = way;
    document.querySelectorAll("[data-look]").forEach((button) => button.classList.toggle("is-on", button.dataset.look === way));
  }
  document.querySelectorAll("[data-look]").forEach((button) => button.addEventListener("click", () => look(button.dataset.look)));
  look("before");
  let narrow = null;
  function frame(dt) {
    if (phone.matches !== narrow) {
      narrow = phone.matches;
      const y = narrow ? (WAYS.indexOf(now.seen) - 1) * APART : 0;
      view.camera.position.set(...(narrow ? [1.5, y - 0.5, 0.98] : [2.6, 0, 1.46]));
      view.controls.target.set(-0.1, y, 0.27);
    }
    if (!narrow) return;
    goal.set(-0.1, (WAYS.indexOf(now.seen) - 1) * APART, 0.27);
    eye.copy(goal).sub(view.controls.target).multiplyScalar(1 - Math.exp(-9 * dt));
    view.controls.target.add(eye);
    view.camera.position.add(eye);
  }

  show(about.first);
  view.run((dt) => {
    frame(dt);
    if (!now.playing) return;
    if (now.at < now.last) now.at = Math.min(now.last, now.at + dt * about.per_second * SPEED * (reduced ? 3 : 1));
    else if (now.mine) now.playing = false;
    else if ((now.rest += dt) > 2) return show(after(now.scene));
    pose();
  });
  return { show: (scene) => ((now.mine = true), show(scene)) };
}

/** All scenes in one table: how many of ten tries work. A click takes the robots there. */
function table(about) {
  const host = $("table");
  const names = { before: "Before practice", exploring: "Exploring", after: "After practice" };
  for (const way of WAYS) {
    const { solved } = about.ways[way];
    const line = document.createElement("div");
    line.className = "table__row";
    line.innerHTML = `<span>${names[way]}</span>`;
    const cells = document.createElement("div");
    for (const scene of about.order) {
      const good = solved[scene].reduce((a, b) => a + b);
      const cell = document.createElement("button");
      cell.type = "button";
      cell.dataset.scene = scene;
      cell.textContent = good;
      cell.style.setProperty("--k", good / about.tries);
      cell.classList.toggle("is-never", good === 0);
      cell.classList.toggle("is-always", good === about.tries);
      cell.title = `Test scene ${scene + 1}, ${names[way].toLowerCase()}: ${good} of ${about.tries} tries work`;
      cell.setAttribute("aria-label", cell.title);
      cell.addEventListener("click", () => player.then((p) => p?.show(scene)));
      cells.append(cell);
    }
    const all = solved.flat();
    const share = document.createElement("b");
    share.innerHTML = `${Math.round((100 * all.reduce((a, b) => a + b)) / all.length)}<small> %</small>`;
    line.append(cells, share);
    host.append(line);
  }
}
