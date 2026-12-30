// ExploreToImprove: ten attempts in the same scene, by the first policy and after each round of practice.
import * as THREE from "three";
import { attempts, get, lastRow, version } from "./attempts.js";
import { moment } from "./moment.js";
import { BLUE, createNut, createRobot, createThread, GOLD, parts, PINK, placeNut } from "./robot.js";
import { rounds } from "./rounds.js";
import { createStage, fail, reduced } from "./stage.js";
import { study } from "./study.js";

const $ = (id) => document.getElementById(id);
const APART = 0.96; // metres from robot to robot
const SPEED = 2; // twice as fast as the robot

const told = get("tries.json");
get("study.json")
  .then((data) => (rounds(data.rounds), study(data)))
  .catch(console.error);
const player = start().catch((error) => fail($("stage"), error));
told.then(table).catch(console.error);
moment().catch(console.error);

async function start() {
  const [about, robot] = await Promise.all([told, parts(version)]);
  const { policies, order } = about;
  const box = $("stage");
  const phone = matchMedia("(max-width: 760px)");
  const EYE = [3.42, 0, 1.7];
  const AIM = [-0.12, 0, 0.2];
  const view = createStage(box, { position: EYE, target: AIM, fov: 25, distance: [0.9, 7], shadow: 2.6, light: [1.5, -1.1, 2.6], aspect: 2.52 });
  view.floor({ square: 0.25, radius: 5.5, z: -0.04 });

  // the arm shows one of the ten attempts; of the others there is only the nut
  const top = robot.table.top;
  const others = new THREE.MeshStandardMaterial({ color: GOLD, roughness: 0.4, transparent: true, opacity: 0.32, depthWrite: false });
  const threads = [PINK, BLUE].map((color) => new THREE.MeshStandardMaterial({ color, roughness: 0.5, emissive: color, emissiveIntensity: 0.3 }));
  const ahead = [PINK, BLUE].map((color) => new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.22, depthWrite: false })); // where they will go
  const middle = (policies.length - 1) / 2;
  const stands = policies.map((policy, k) => {
    const arm = createRobot(robot, view.scene, { at: [0, (k - middle) * APART, 0] });
    const nuts = Array.from({ length: about.tries }, () => arm.root.add(createNut(robot, others)).children.at(-1));
    return { policy, arm, nuts, paths: [], ways: [], shown: 0 };
  });

  const now = { scene: null, at: 0, last: 1, playing: true, rest: 0, mine: false, seen: 0 };
  const slider = $("time");

  /** Everything where it is at this moment. The edge of a board tells how the attempt that the arm shows has ended. */
  function pose() {
    for (const { policy, arm, nuts, paths, ways, shown } of stands) {
      const end = lastRow(paths[shown]);
      arm.pose(paths[shown], Math.min(now.at, end));
      nuts.forEach((nut, n) => ((nut.visible = n !== shown), placeNut(nut, paths[n], now.at, top)));
      ways.forEach((thread) => thread.until(now.at));
      const over = Math.min(1, Math.max(0, (now.at - end + 6) / 6));
      arm.tell(over * (policy.solved[now.scene][shown] ? 1 : -1));
    }
    slider.max = now.last;
    slider.value = now.at;
    slider.style.setProperty("--at", `${(100 * now.at) / now.last}%`);
    $("clock").textContent = `${(now.at / about.per_second).toFixed(1)} s`;
    box.classList.toggle("is-playing", now.playing);
  }

  /** All attempts in one scene: those of the first policy, then those after each round. */
  const load = (scene) => {
    const name = `scene-${String(scene).padStart(2, "0")}.bin.gz`;
    return attempts(name, policies.flatMap((policy) => policy.rows[scene]), about.units); // prettier-ignore
  };

  async function show(scene) {
    now.wanted = scene;
    const paths = await load(scene);
    if (now.wanted !== scene) return; // the visitor has gone on
    Object.assign(now, { scene, at: 0, rest: 0, playing: true, last: Math.max(...paths.map(lastRow)) });
    stands.forEach((stand, k) => {
      for (const { mesh } of stand.ways) (mesh.removeFromParent(), mesh.geometry?.dispose());
      const solved = stand.policy.solved[scene];
      stand.paths = paths.slice(k * about.tries, (k + 1) * about.tries);
      stand.ways = stand.paths.map((path, n) => createThread(path, top, threads[solved[n]], ahead[solved[n]]));
      for (const { mesh } of stand.ways) stand.arm.root.add(mesh);
      stand.shown = 0;
      tiles(k);
    });
    document.querySelectorAll("[data-scene]").forEach((cell) => cell.classList.toggle("is-on", +cell.dataset.scene === scene));
    $("which").textContent = `Test scene ${scene + 1}`;
    pose();
    load(after(scene)).catch(() => {}); // the next one is there when it is needed
  }

  /** The ten attempts of one robot as squares. A click lets the arm show that one. */
  function tiles(k) {
    const stand = stands[k];
    const solved = stand.policy.solved[now.scene];
    const host = document.querySelector(`[data-policy="${k}"]`);
    host.querySelector("b").innerHTML = `${solved.reduce((a, b) => a + b)}<small> of ${solved.length} work</small>`;
    host.querySelector(".tiles").replaceChildren(
      ...solved.map((won, n) => {
        const tile = document.createElement("button");
        tile.type = "button";
        tile.className = `${won ? "is-won" : ""} ${n === stand.shown ? "is-on" : ""}`;
        tile.title = `Attempt ${n + 1}: ${won ? "it works" : "it fails"}`;
        tile.setAttribute("aria-label", tile.title);
        tile.addEventListener("click", () => {
          Object.assign(now, { mine: true, at: 0, playing: true });
          stand.shown = n;
          tiles(k);
          pose();
        });
        return tile;
      }),
    );
  }

  const after = (scene) => order[(order.indexOf(scene) + 1) % order.length];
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
  const looks = [...document.querySelectorAll("[data-look]")];
  function look(k) {
    now.seen = k;
    looks.forEach((button) => button.classList.toggle("is-on", +button.dataset.look === k));
  }
  looks.forEach((button) => button.addEventListener("click", () => look(+button.dataset.look)));
  look(0);
  let narrow = null;
  const place = () => (now.seen - middle) * APART;
  function frame(dt) {
    if (phone.matches !== narrow) {
      narrow = phone.matches;
      view.camera.position.set(...(narrow ? [2.05, place() - 0.6, 1.16] : EYE));
      view.controls.target.set(...(narrow ? [-0.1, place(), 0.27] : AIM));
    }
    if (!narrow) return;
    goal.set(-0.1, place(), 0.27);
    eye.copy(goal).sub(view.controls.target).multiplyScalar(1 - Math.exp(-9 * dt));
    view.controls.target.add(eye);
    view.camera.position.add(eye);
  }

  await show(about.first);
  view.run((dt) => {
    frame(dt);
    if (!now.playing) return;
    if (now.at < now.last) now.at = Math.min(now.last, now.at + dt * about.per_second * SPEED * (reduced ? 3 : 1));
    else if (now.mine) now.playing = false;
    else if ((now.rest += dt) > 2) return ((now.rest = -1e9), show(after(now.scene)));
    pose();
  });
  return { show: (scene) => ((now.mine = true), show(scene)) };
}

/** All scenes in one table: how many of ten attempts work. A click takes the robots there. */
function table({ policies, order, tries }) {
  const host = $("table");
  for (const { name, solved } of policies) {
    const line = document.createElement("div");
    line.className = "table__row";
    line.innerHTML = `<span>${name}</span>`;
    const cells = document.createElement("div");
    for (const scene of order) {
      const good = solved[scene].reduce((a, b) => a + b);
      const cell = document.createElement("button");
      cell.type = "button";
      cell.dataset.scene = scene;
      cell.textContent = good;
      cell.style.setProperty("--k", good / tries);
      cell.classList.toggle("is-never", good === 0);
      cell.classList.toggle("is-always", good === tries);
      cell.title = `Test scene ${scene + 1}, ${name.toLowerCase()}: ${good} of ${tries} attempts work`;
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
