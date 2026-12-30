// What the visitor sees of the small task: the gantry robot, the nut, the peg, and the paths of the hand.
// Sizes are those of nut.xml; the frame that carries the robot is only drawn.
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { FRAMES, SHOWN } from "./nut.js";

export const BLUE = 0x6fabec;
export const PINK = 0xf08394;
export const GOLD = 0xecba55;

export function createBody(scene) {
  const paint = (color, roughness = 0.45, metalness = 0) => new THREE.MeshStandardMaterial({ color, roughness, metalness });
  const [shell, joint, gold, sky, slate] = [paint(0xe6eaee), paint(0x39424e, 0.5), paint(GOLD, 0.38), paint(0xa2ccf4, 0.5), paint(0x64788f, 0.85)];
  const add = (geometry, material, parent = scene, at = [0, 0, 0]) => {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.set(...at);
    mesh.castShadow = mesh.receiveShadow = true;
    parent.add(mesh);
    return mesh;
  };
  const box = (x, y, z, r = 0.002) => new RoundedBoxGeometry(x, y, z, 3, r);

  const board = add(box(0.5, 0.36, 0.02, 0.006), slate, scene, [0, 0, -0.01]);
  board.castShadow = false;
  add(box(0.036, 0.036, 0.056, 0.0015), sky, scene, [0.12, 0, 0.022]);
  add(box(0.5, 0.026, 0.026, 0.004), joint, scene, [0, 0.215, 0.26]);
  for (const x of [-0.236, 0.236]) add(box(0.022, 0.022, 0.27, 0.004), joint, scene, [x, 0.215, 0.115]);

  const beam = new THREE.Group();
  scene.add(beam);
  beam.position.z = 0.26;
  add(box(0.024, 0.4, 0.02), shell, beam, [0, 0.015, 0]);
  add(box(0.06, 0.04, 0.04, 0.005), shell, beam, [0, 0.215, 0]);
  const carriage = add(box(0.052, 0.052, 0.04, 0.005), shell, scene, [0, 0, 0.26]);
  const column = add(new THREE.CylinderGeometry(0.007, 0.007, 0.24, 28).rotateX(Math.PI / 2), joint);
  const hand = new THREE.Group();
  scene.add(hand);
  add(box(0.026, 0.074, 0.022, 0.004), shell, hand, [0, 0, 0.059]);
  const jaws = [1, -1].map((side) => add(box(0.016, 0.008, 0.048, 0.0015), joint, hand, [0, 0.004 * side, 0.024]));

  // a square ring with a handle, 20 mm thick
  const [o, i, h, e] = [0.035, 0.022, 0.009, 0.075];
  const outline = new THREE.Shape([[-o, -o], [o, -o], [o, -h], [e, -h], [e, h], [o, h], [o, o], [-o, o]].map((p) => new THREE.Vector2(...p))); // prettier-ignore
  outline.holes.push(new THREE.Path([[-i, -i], [-i, i], [i, i], [i, -i]].map((p) => new THREE.Vector2(...p)))); // prettier-ignore
  const bevel = 0.0012;
  const ring = new THREE.ExtrudeGeometry(outline, { depth: 0.02 - 2 * bevel, bevelThickness: bevel, bevelSize: bevel, bevelOffset: -bevel, bevelSegments: 2 });
  const nut = add(ring.translate(0, 0, bevel - 0.01), gold);

  const [p, q] = [new THREE.Quaternion(), new THREE.Quaternion()];
  return {
    nut,
    board,
    /** Show the frames of an attempt at any time in between: ``at`` is counted in frames. */
    pose(frames, at) {
      const a = Math.floor(at) * SHOWN;
      const b = Math.min(a + SHOWN, frames.length - SHOWN);
      const t = at - Math.floor(at);
      const v = (k) => frames[a + k] * (1 - t) + frames[b + k] * t;
      const [x, y, z] = [v(0), v(1), v(2)];
      beam.position.x = x;
      carriage.position.set(x, y, 0.26);
      column.position.set(x, y, z + 0.19);
      hand.position.set(x, y, z);
      hand.rotation.z = v(3);
      jaws[0].position.y = 0.004 + v(4);
      jaws[1].position.y = -0.004 - v(5);
      nut.position.set(v(6), v(7), v(8));
      p.set(frames[a + 10], frames[a + 11], frames[a + 12], frames[a + 9]);
      q.set(frames[b + 10], frames[b + 11], frames[b + 12], frames[b + 9]);
      nut.quaternion.slerpQuaternions(p, q, t);
    },
  };
}

/** The way of the hand as a thin line in space. ``until(frame)`` shows the part before this frame. */
export function trail(scene, attempt, { color, opacity = 0.9, radius = 0.0012, from = 0, to = Infinity }) {
  const last = Math.min(to, attempt.last * FRAMES);
  const points = [];
  for (let f = from; f <= last; f += 2) points.push(new THREE.Vector3(...attempt.frames.subarray(f * SHOWN, f * SHOWN + 3)).add(new THREE.Vector3(0, 0, 0.006)));
  const some = points.filter((v, n) => !n || v.distanceToSquared(points[n - 1]) > 1e-9);
  if (some.length < 2) return { until() {}, remove() {} };
  const segments = Math.min(150, some.length * 2);
  const curve = new THREE.CatmullRomCurve3(some, false, "centripetal");
  const geometry = new THREE.TubeGeometry(curve, segments, radius, 7);
  const material = new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.renderOrder = 5;
  scene.add(mesh);
  // how long the hand stands still differs between frames: count the way, not the time
  const way = [0];
  for (let f = from + 2, w = 0; f <= last; f += 2) {
    const [a, b] = [f - 2, f].map((g) => attempt.frames.subarray(g * SHOWN, g * SHOWN + 3));
    way.push((w += Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2])));
  }
  return {
    until(frame) {
      const n = Math.min(way.length - 1, Math.max(0, (frame - from) / 2));
      const done = (way[Math.floor(n)] + (n % 1) * ((way[Math.ceil(n)] ?? 0) - way[Math.floor(n)])) / way.at(-1);
      geometry.setDrawRange(0, Math.ceil(segments * done) * 7 * 6);
    },
    remove() {
      scene.remove(mesh);
      geometry.dispose();
      material.dispose();
    },
  };
}
