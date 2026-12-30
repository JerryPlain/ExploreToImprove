"""Write the robot of the demo page: the Franka arm, its hand and the nut, as robosuite has them, light enough for a phone.

    python scripts/export_web_robot.py        # writes docs/demo/data/robot.json and robot.bin.gz

Every part of the arm keeps its place in the chain of joints, so that the page only needs the joint angles of an attempt.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import mujoco
import numpy as np

from explore_to_improve import square

DATA = Path(__file__).resolve().parents[1] / "docs/demo/data"
CELL = 0.0022  # corners closer together than about this become one (metres)
ARM = [f"robot0_link{number}" for number in range(8)]
HAND = "gripper0_right_gripper"
FINGERS = ["gripper0_leftfinger", "gripper0_rightfinger"]


def turn(quaternion: np.ndarray) -> np.ndarray:
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, quaternion)
    return matrix.reshape(3, 3)


def triangles(model, geom: int) -> tuple[np.ndarray, np.ndarray]:
    """The corners of a mesh, three for each triangle, and their normals, in the frame of its body."""
    mesh = model.geom_dataid[geom]
    faces = slice(model.mesh_faceadr[mesh], model.mesh_faceadr[mesh] + model.mesh_facenum[mesh])
    corners = model.mesh_vert[model.mesh_vertadr[mesh] + model.mesh_face[faces].ravel()]
    normals = model.mesh_normal[model.mesh_normaladr[mesh] + model.mesh_facenormal[faces].ravel()]
    turned = turn(model.geom_quat[geom])
    return corners @ turned.T + model.geom_pos[geom], normals @ turned.T


def lighter(corners: np.ndarray, normals: np.ndarray, cell: float = CELL) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fewer corners: those of one small cube become one. Where the surface has an edge, its two sides stay apart."""
    _, cube = np.unique(np.floor(corners / cell).astype(int), axis=0, return_inverse=True)
    cube = cube.ravel()
    count = np.bincount(cube)
    middle = np.stack([np.bincount(cube, corners[:, axis]) for axis in range(3)], axis=1) / count[:, None]
    side = np.round(normals * 1.2).astype(int)
    _, rows = np.unique(np.column_stack([cube, side]), axis=0, return_inverse=True)
    rows = rows.ravel()
    many = rows.max() + 1
    place, normal = np.zeros((many, 3)), np.zeros((many, 3))
    place[rows] = middle[cube]
    np.add.at(normal, rows, normals)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    of, faces = cube.reshape(-1, 3), rows.reshape(-1, 3)
    real = (of[:, 0] != of[:, 1]) & (of[:, 1] != of[:, 2]) & (of[:, 0] != of[:, 2])
    faces = np.unique(faces[real], axis=0)
    used, faces = np.unique(faces, return_inverse=True)
    return place[used], normal[used], faces.reshape(-1, 3)


class Blob:
    def __init__(self):
        self.data = bytearray()

    def add(self, array: np.ndarray) -> int:
        self.data += b"\0" * (-len(self.data) % 4)
        at = len(self.data)
        self.data += np.ascontiguousarray(array).tobytes()
        return at


def main() -> None:
    square._open_scene()
    env = square._env
    np.random.seed(0)
    env.reset()
    model = env.sim.model._model
    body = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b): b for b in range(model.nbody)}
    blob, parts = Blob(), []

    def add(
        name: str, parent: int | None, kind: str, place: np.ndarray, quaternion: np.ndarray, bodies: list[int]
    ) -> None:
        meshes = []
        for dark in (False, True):
            found = [
                triangles(model, g)
                for g in range(model.ngeom)
                if model.geom_bodyid[g] in bodies and model.geom_group[g] == 1 and model.geom_type[g] == 7
                and (colour(model, g) < 0.6) == dark
            ]  # fmt: skip
            if not found:
                continue
            corners, normals, faces = lighter(*(np.concatenate(both) for both in zip(*found)))
            centre = (corners.max(0) + corners.min(0)) / 2
            reach = float(np.abs(corners - centre).max())
            meshes.append(
                {
                    "dark": dark,
                    "n": len(corners),
                    "f": len(faces),
                    "o": centre.round(6).tolist(),
                    "s": round(reach, 6),
                    "p": blob.add(np.round((corners - centre) / reach * 32767).astype("<i2")),
                    "k": blob.add(np.round(normals * 127).astype("i1")),
                    "i": blob.add(faces.astype("<u2")),
                    "w": 2,
                }
            )
            assert len(corners) < 65536
        parts.append(
            {
                "name": name,
                "parent": parent,
                "kind": kind,
                "at": np.round(place, 6).tolist(),
                "turn": np.round(quaternion, 6).tolist(),
                "meshes": meshes,
            }
        )

    for number, link in enumerate(ARM):
        b = body[link]
        place = model.body_pos[body["robot0_base"]] if number == 0 else model.body_pos[b]
        add(link, number - 1 if number else None, "turn" if number else "fixed", place, model.body_quat[b], [b])
    wrist, hand = body["robot0_right_hand"], body[HAND]
    place = model.body_pos[wrist] + turn(model.body_quat[wrist]) @ model.body_pos[hand]
    quaternion = np.zeros(4)
    mujoco.mju_mulQuat(quaternion, model.body_quat[wrist], model.body_quat[hand])
    add("hand", len(ARM) - 1, "fixed", place, quaternion, [wrist, hand])
    for finger in FINGERS:
        b = body[finger]
        add(finger, len(ARM), "slide", model.body_pos[b], model.body_quat[b], [b])

    boxes = lambda name: [  # noqa: E731
        [
            *model.geom_pos[g].round(5).tolist(),
            *(2 * model.geom_size[g]).round(5).tolist(),
            *model.geom_quat[g].round(5).tolist(),
        ]
        for g in range(model.ngeom)
        if model.geom_bodyid[g] == body[name] and model.geom_group[g] == 1
    ]
    told = {
        "parts": parts,
        "nut": boxes("SquareNut_main"),  # place, sides, quaternion of every box
        "pegs": [
            {"at": model.body_pos[body[name]].round(4).tolist(), "size": model.geom_size[g].round(4).tolist(), "round": bool(model.geom_type[g] == 5)}
            for name in ("peg1", "peg2")
            for g in range(model.ngeom)
            if model.geom_bodyid[g] == body[name] and model.geom_group[g] == 1
        ],
        "table": {"top": float(env.table_offset[2]), "size": [0.8, 0.8]},
    }  # fmt: skip
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "robot.bin.gz").write_bytes(gzip.compress(bytes(blob.data), 9, mtime=0))
    (DATA / "robot.json").write_text(json.dumps(told, separators=(",", ":")) + "\n")
    print(f"{sum(m['f'] for p in parts for m in p['meshes']):,} triangles, {len(blob.data) / 1e6:.2f} MB")
    env.close()


def colour(model, geom: int) -> float:
    """How bright a part is, from 0 to 1."""
    material = model.geom_matid[geom]
    rgba = model.mat_rgba[material] if material >= 0 else model.geom_rgba[geom]
    return float(rgba[:3].mean())


if __name__ == "__main__":
    main()
