// RoboMimic's task Square as the visitor sees it: the Franka arm, the board, the two pegs and the square nut.
// The shapes are those of robosuite (scripts/export_web_robot.py); an attempt is a list of joint angles.
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { bytes, unpackMesh } from "./stage.js";

export const BLUE = 0x6fabec;
export const PINK = 0xf08394;
export const GOLD = 0xecba55;
const SLATE = 0x5d7188;

let loaded = null;
/** The robot's parts, fetched once for all robots on the page. */
export function parts(version = "") {
  loaded ??= Promise.all([fetch(`demo/data/robot.json${version}`).then((r) => r.json()), bytes(`demo/data/robot.bin.gz${version}`)]).then(([about, data]) => {
    for (const part of about.parts) for (const mesh of part.meshes) mesh.geometry = unpackMesh(data, mesh);
    return about;
  });
  return loaded;
}

const paint = (color, roughness = 0.45, more = {}) => new THREE.MeshStandardMaterial({ color, roughness, metalness: 0, ...more });
const quaternion = ([w, x, y, z]) => new THREE.Quaternion(x, y, z, w); // the simulator writes w first

/** The two rows of an attempt around a moment, and how far it is from the first to the second. */
function between(path, moment) {
  const last = path.length / 16 - 1;
  const a = Math.min(last, Math.floor(moment));
  return [a, Math.min(last, a + 1), Math.min(1, Math.max(0, moment - a))];
}

/** Put a nut where it is in this moment of an attempt. `top` is the height of the board. */
export function placeNut(nut, path, moment, top) {
  const [a, b, t] = between(path, moment);
  const [from, to] = [16 * a + 9, 16 * b + 9];
  nut.position.fromArray(path, from).lerp(spot.fromArray(path, to), t);
  nut.position.z -= top;
  nut.quaternion.copy(quaternion(path.slice(from + 3, from + 7))).slerp(quaternion(path.slice(to + 3, to + 7)), t);
}
const spot = new THREE.Vector3();

/** The way of the nut through an attempt as a thread that grows: until(moment). `ahead` paints the part that is to come. */
export function createThread(path, top, material, ahead = null, { radius = 0.0028 } = {}) {
  const [points, rows, lengths] = [[], [], []];
  for (let row = 0; row < path.length / 16; row++) {
    const p = new THREE.Vector3().fromArray(path, 16 * row + 9);
    p.z -= top;
    const step = points.length ? p.distanceTo(points.at(-1)) : 0;
    if (points.length && step < 0.003) continue; // the nut stands still
    points.push(p);
    rows.push(row);
    lengths.push((lengths.at(-1) ?? 0) + step);
  }
  if (points.length < 2) return { mesh: new THREE.Group(), until() {} };
  const [along, around] = [Math.min(400, points.length * 3), 6];
  const shape = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points, false, "centripetal"), along, radius, around);
  const mesh = new THREE.Mesh(shape, material);
  if (ahead) mesh.add(new THREE.Mesh(shape.clone(), ahead));
  return {
    mesh,
    until(moment) {
      const n = rows.findLastIndex((row) => row <= moment);
      const part = n < rows.length - 1 ? (moment - rows[n]) / (rows[n + 1] - rows[n]) : 0;
      const far = lengths[n] + part * ((lengths[n + 1] ?? 0) - lengths[n]);
      mesh.geometry.setDrawRange(0, Math.ceil((along * far) / lengths.at(-1)) * around * 6);
    },
  };
}

/** The nut as one piece: a square ring with a handle. */
export function createNut(about, material) {
  const pieces = about.nut.map(([x, y, z, a, b, c, ...turn]) => new RoundedBoxGeometry(a, b, c, 2, 0.0016).applyQuaternion(quaternion(turn)).translate(x, y, z));
  return new THREE.Mesh(mergeGeometries(pieces), material);
}

/** One robot at its board. `about` comes from parts(); the origin is the middle of the board's top. */
export function createRobot(about, scene, { at = [0, 0, 0] } = {}) {
  const root = new THREE.Group();
  root.position.set(...at);
  scene.add(root);
  const add = (geometry, material, parent = root, place = [0, 0, 0]) => {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.set(...place);
    mesh.castShadow = mesh.receiveShadow = true;
    parent.add(mesh);
    return mesh;
  };
  const top = about.table.top;
  const [shell, joint] = [paint(0xeef1f4, 0.36), paint(0x3a434f, 0.46)];

  // the board carries the robot and the task; its edge tells how the attempt went
  const board = add(new RoundedBoxGeometry(1.2, 0.86, 0.03, 4, 0.012), paint(SLATE, 0.85), root, [-0.16, 0, -0.0155]);
  board.castShadow = false;
  const rim = add(new RoundedBoxGeometry(1.232, 0.892, 0.022, 4, 0.01), paint(0x8294a8, 0.6), root, [-0.16, 0, -0.0215]);
  rim.castShadow = false;
  for (const { at: [x, y, z], size, round } of about.pegs) {
    const height = z + (round ? size[1] : size[2]) - top;
    const shape = round ? new THREE.CylinderGeometry(size[0], size[0], height, 40).rotateX(Math.PI / 2) : new RoundedBoxGeometry(2 * size[0], 2 * size[1], height, 3, 0.0012);
    add(shape, round ? paint(0x8796a8, 0.6) : paint(0xa9d1f7, 0.42), root, [x, y, height / 2]);
  }

  const nut = createNut(about, paint(GOLD, 0.36));
  nut.castShadow = nut.receiveShadow = true;
  root.add(nut);

  // the chain of joints
  const nodes = [];
  for (const { parent, kind, at: place, turn, meshes } of about.parts) {
    const frame = new THREE.Group();
    frame.position.set(...place);
    if (parent === null) frame.position.z -= top;
    frame.quaternion.copy(quaternion(turn));
    (parent === null ? root : nodes[parent].moved).add(frame);
    const moved = new THREE.Group();
    frame.add(moved);
    for (const { dark, geometry } of meshes) add(geometry, dark ? joint : shell, moved);
    nodes.push({ kind, moved });
  }
  const [bx, by, bz] = about.parts[0].at;
  add(new THREE.CylinderGeometry(0.088, 0.1, bz - top, 48).rotateX(Math.PI / 2), joint, root, [bx - 0.02, by, (bz - top) / 2]);

  const joints = nodes.filter(({ kind }) => kind !== "fixed");
  const Z = new THREE.Vector3(0, 0, 1);
  const tint = new THREE.Color();
  return {
    root,
    board,
    rim,
    nut,
    materials: { shell, joint },
    /** Show an attempt, 16 numbers for each moment (seven joints, two fingers, the nut), between two of them. */
    pose(path, moment) {
      const [a, b, t] = between(path, moment);
      const v = (k) => path[16 * a + k] * (1 - t) + path[16 * b + k] * t;
      joints.forEach(({ kind, moved }, k) => (kind === "turn" ? moved.quaternion.setFromAxisAngle(Z, v(k)) : moved.position.set(0, v(k), 0)));
      placeNut(nut, path, moment, top);
    },
    /** Colour the edge of the board: 1 it has worked, -1 it has not, 0 not known yet; in between, it fades. `now` paints it at once. */
    tell(result, now = null) {
      const share = now === null ? Math.min(1, Math.abs(result)) : 1;
      const color = tint.set(0x8294a8).lerp(new THREE.Color(now ?? (result > 0 ? BLUE : PINK)), share);
      rim.material.color.copy(color);
      rim.material.emissive.copy(color).multiplyScalar(0.55 * share);
    },
  };
}
