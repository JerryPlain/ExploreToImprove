// The small task in the browser: the same model file, physics (MuJoCo, compiled to WebAssembly) and policies as in
// src/failforward. A state is one row of 31 numbers, as in nut.py: the time, 13 positions, 12 speeds and the last command.

export const STEPS = 60; // actions in an episode, ten in a second
export const CHUNK = 5; // so many of them are planned at once
export const MOMENTS = STEPS / CHUNK;
const TICKS = 25; // physics steps for each action
const EVERY = 5; // physics steps between two frames that are kept to be shown
export const FRAMES = TICKS / EVERY; // for each action
const FLOW = 10; // steps from noise to a plan
const COMMAND = 26;
export const COLUMNS = 31;
export const SHOWN = 13; // columns of a frame: the positions
export const PEG = [0.12, 0];
export const OPEN = 0.024;
const LOW = [-0.2, -0.15, 0.002, -7];
const HIGH = [0.2, 0.15, 0.15, 7];

/** Random numbers that can be repeated: uniform (sfc32) and normal (Box and Muller). */
export function randomness(seed) {
  let a = 0x9e3779b9 ^ seed;
  let b = 0x243f6a88 ^ (seed >>> 7);
  let c = 0xb7e15162;
  let d = 1;
  const uniform = () => {
    const t = (((a + b) | 0) + d) | 0;
    d = (d + 1) | 0;
    a = b ^ (b >>> 9);
    b = (c + (c << 3)) | 0;
    c = ((c << 21) | (c >>> 11)) + t;
    c |= 0;
    return (t >>> 0) / 4294967296;
  };
  for (let i = 0; i < 15; i++) uniform();
  const normal = (n) => Float64Array.from({ length: n }, () => Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform()));
  return { uniform, normal };
}

/** Half precision (two bytes) to numbers. */
function half(buffer, at, n) {
  const h = new Uint16Array(buffer, at, n);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const e = (h[i] >> 10) & 31;
    const f = h[i] & 1023;
    out[i] = (h[i] >> 15 ? -1 : 1) * (e ? 2 ** (e - 15) * (1 + f / 1024) : 2 ** -14 * (f / 1024));
  }
  return out;
}

/** From what it sees and random numbers to the next five actions: flow matching, as in policy.py. */
export class Policy {
  constructor(buffer, { layers, width, seen, planned }) {
    this.width = width;
    this.seen = seen; // [means, spreads]
    this.planned = planned;
    this.size = planned[0].length;
    let at = 0;
    const take = (n) => half(buffer, (at += n) * 2 - n * 2, n);
    this.layers = layers.map(({ kind, rows, columns }) => (kind === "norm" ? { kind, w: take(rows), b: take(rows) } : { kind, rows, columns, w: take(rows * columns), b: take(rows) }));
  }

  static linear({ rows, columns, w, b }, x, out) {
    for (let i = 0, k = 0; i < rows; i++) {
      let s = b[i];
      for (let j = 0; j < columns; j++, k++) s += w[k] * x[j];
      out[i] = s;
    }
    return out;
  }

  static norm({ w, b }, x, out) {
    const n = x.length;
    let mean = 0;
    for (let i = 0; i < n; i++) mean += x[i];
    mean /= n;
    let spread = 0;
    for (let i = 0; i < n; i++) spread += (x[i] - mean) ** 2;
    const scale = 1 / Math.sqrt(spread / n + 1e-5);
    for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * scale * w[i] + b[i];
    return out;
  }

  /** The plan, five actions of six numbers, that these random numbers lead to. */
  plan(observation, noise) {
    const { layers, width, size } = this;
    const [enter, ...rest] = layers;
    const input = new Float32Array(enter.columns);
    const plan = Float64Array.from(noise);
    observation.forEach((v, i) => (input[size + 8 + i] = (v - this.seen[0][i]) / this.seen[1][i]));
    const x = new Float32Array(width);
    const [p, q] = [new Float32Array(width), new Float32Array(width)];
    const move = new Float32Array(size);
    for (let step = 0; step < FLOW; step++) {
      input.set(plan);
      [1, 2, 4, 8].forEach((f, i) => {
        input[size + i] = Math.sin((step / FLOW) * f * Math.PI);
        input[size + 4 + i] = Math.cos((step / FLOW) * f * Math.PI);
      });
      Policy.linear(enter, input, x);
      for (let l = 0; l + 3 <= rest.length - 2; l += 3) {
        Policy.linear(rest[l + 1], Policy.norm(rest[l], x, p), q);
        for (let i = 0; i < width; i++) q[i] /= 1 + Math.exp(-q[i]); // SiLU
        Policy.linear(rest[l + 2], q, p);
        for (let i = 0; i < width; i++) x[i] += p[i];
      }
      Policy.linear(rest.at(-1), Policy.norm(rest.at(-2), x, p), move);
      for (let i = 0; i < size; i++) plan[i] += move[i] / FLOW;
    }
    return plan.map((v, i) => v * this.planned[1][i] + this.planned[0][i]);
  }
}

/** The scene: robot, nut and peg. */
export class NutWorld {
  constructor(mujoco, xml) {
    this.mj = mujoco;
    this.model = mujoco.MjModel.from_xml_string(xml);
    this.data = new mujoco.MjData(this.model);
  }

  /** The first state of a scene: where the nut lies, how it is turned, and where the hand waits. */
  static start(x, y, yaw, handX = -0.08, handY = 0) {
    const s = new Float64Array(COLUMNS);
    s.set([handX, handY, 0.11, 0, OPEN, OPEN], 1);
    s.set([x, y, 0.01, Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)], 7);
    s.set(s.subarray(1, 6), COMMAND);
    return s;
  }

  /** What a policy sees: the hand, the nut, the way from the hand to the handle and from the peg to the nut. */
  static observe(s) {
    const [w, x, y, z] = s.subarray(10, 14);
    const forward = [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)]; // the axis along the handle
    const up = [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)];
    const yaw = s[4];
    const nut = Math.atan2(forward[1], forward[0]);
    const way = [0, 1, 2].map((i) => s[7 + i] + 0.055 * forward[i] - s[1 + i]);
    const [c, d] = [Math.cos(yaw), Math.sin(yaw)];
    const angles = [yaw, nut, nut - yaw, 4 * nut];
    return [10 * s[1], 10 * s[2], 10 * s[3], s[5] / OPEN, 10 * s[9], ...way.map((v) => 20 * v), 20 * (c * way[0] + d * way[1]), 20 * (c * way[1] - d * way[0]), 20 * (s[7] - PEG[0]), 20 * (s[8] - PEG[1]), ...angles.map(Math.cos), ...angles.map(Math.sin), ...up];
  }

  /** Does the nut lie around the peg, and has the robot let go of it? */
  static solved(s) {
    return Math.hypot(s[7] - PEG[0], s[8] - PEG[1]) < 0.012 && s[9] < 0.02 && s[5] > 0.6 * OPEN;
  }

  load(s) {
    const { data } = this;
    this.mj.mj_resetData(this.model, data);
    data.time = s[0];
    data.qpos.set(s.subarray(1, 14));
    data.qvel.set(s.subarray(14, 26));
  }

  /** Where one action of a plan sends the robot, given where the hand was when the plan was made. */
  static goal(begin, plan, action) {
    const a = plan.subarray(6 * action, 6 * action + 6);
    const goal = [a[0] + begin[1], a[1] + begin[2], a[2] + begin[3], Math.atan2(a[4], a[3]) + begin[4]];
    return [...goal.map((v, i) => Math.min(HIGH[i], Math.max(LOW[i], v))), a[5] > OPEN / 2 ? OPEN : 0];
  }

  /** Carry out one action from the state that is loaded; the frames on the way go to ``frames``. Returns the new state. */
  act(before, goal, frames, at) {
    const { mj, model, data } = this;
    for (let tick = 1; tick <= TICKS; tick++) {
      const part = tick / TICKS;
      const ctrl = data.ctrl;
      for (let i = 0; i < 5; i++) ctrl[i] = before[COMMAND + i] * (1 - part) + goal[i] * part;
      mj.mj_step(model, data);
      if (frames && tick % EVERY === 0) frames.set(data.qpos, (at + tick / EVERY) * SHOWN);
    }
    const s = new Float64Array(COLUMNS);
    s[0] = data.time;
    s.set(data.qpos, 1);
    s.set(data.qvel, 14);
    s.set(goal, COMMAND);
    return s;
  }
}

/** One attempt, from any moment of an episode to its end. It is computed chunk by chunk, so that the page stays alive. */
export class Attempt {
  /** ``before``: the attempt it branches off from, whose past it shares. */
  constructor(world, policy, state, random, moment = 0, before = null) {
    Object.assign(this, { world, policy, random, moment, before });
    this.states = before ? before.states.slice(0, moment * CHUNK) : [];
    this.states.push(state);
    this.frames = new Float32Array((STEPS * FRAMES + 1) * SHOWN);
    if (before) this.frames.set(before.frames.subarray(0, (moment * CHUNK * FRAMES + 1) * SHOWN));
    else this.frames.set(state.subarray(1, 14));
    this.now = moment; // the next chunk
    this.solved = NutWorld.solved(state) ? moment * CHUNK : null; // the action after which the nut was on the peg
    this.over = this.solved !== null || this.now >= MOMENTS;
  }

  get last() {
    return this.states.length - 1;
  }

  /** Plan and carry out the next five actions. */
  advance() {
    const { world, states } = this;
    const begin = states.at(-1);
    const plan = this.policy.plan(NutWorld.observe(begin), this.random.normal(this.policy.size));
    world.load(begin);
    let s = begin;
    for (let action = 0; action < CHUNK; action++) {
      s = world.act(s, NutWorld.goal(begin, plan, action), this.frames, this.last * FRAMES);
      states.push(s);
      if (this.solved === null && NutWorld.solved(s)) this.solved = this.last;
    }
    this.now++;
    this.over = this.solved !== null || this.now >= MOMENTS;
    return this;
  }

  finish() {
    while (!this.over) this.advance();
    return this;
  }
}
