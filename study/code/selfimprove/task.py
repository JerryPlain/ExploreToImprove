"""Environment, success check, and simulator snapshots.

A snapshot is everything needed to continue an episode exactly from a given step:

* the MuJoCo state vector (time, joint positions and velocities, ...);
* the gripper command of each robot: robosuite integrates gripper commands over time
  (``gripper.current_action``), and rebuilding the scene would reset it to 0;
* the episode clock (``timestep`` and ``cur_time``), which a scene rebuild also resets;
* the actuator command of the last physics substep (``data.ctrl``): robosuite's next step runs
  ``sim.forward()`` before it sets the new command, so that forward pass still sees the old one;
* MuJoCo's constraint-solver warm start (``qacc_warmstart``), which is not in the state vector.
  ``sim.forward()`` overwrites it, so it is set last, after the observation has been computed;
* the arm controller's reference pose (``initial_joint``, ``initial_ee_pos``, ``initial_ee_ori_mat``),
  the null-space target of the OSC controller. robosuite samples it with initialization noise on
  every reset, so a rebuilt scene would otherwise get a slightly different one.

After a restore, the arm controller is also told to refresh its cached end-effector pose: robosuite's
OSC controller only recomputes it when its ``new_update`` flag is set, which a normal step does but
a rebuilt scene does not, so the first command would otherwise be relative to the reset pose.

Restoring only the MuJoCo state diverges after a single step; restoring everything above
reproduces the original run (tests/test_snapshot.py).

Observations are always recomputed from the simulator state after ``sim.forward()``. After a step,
robosuite leaves derived positions one physics substep out of date (about 1e-3), so the
observation returned by ``env.step`` would differ from the one seen after restoring the same state.
Recomputing it also matches how robomimic builds its training observations (reset to each state).
"""

from dataclasses import dataclass

import numpy as np
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.obs_utils as ObsUtils

from selfimprove import actions


@dataclass
class Snapshot:
    """Full simulator state at a given episode step (before the action of that step is taken)."""

    step: int
    state: np.ndarray  # MuJoCo state vector
    aux: dict = None  # hidden simulator state, see get_aux


def make_env(dataset_path, obs_meta, absolute=True, images=True, offscreen=False):
    """The robomimic environment recorded in the dataset's metadata.

    ``obs_meta`` maps observation keys to {"type": "rgb" | "low_dim", ...} (a config's ``policy.obs``);
    with ``images`` False only its low-dim keys are observed and nothing is rendered (enough for the
    physics, and no GPU needed). ``absolute`` runs the OSC controller on absolute goals, as SOE's
    policies act (actions.py); False keeps the dataset's delta controller. ``offscreen`` adds a
    renderer for videos; it does not change the observations or the physics.
    """
    rgb = [k for k, m in obs_meta.items() if m["type"] == "rgb"] if images else []
    low = [k for k, m in obs_meta.items() if m["type"] == "low_dim"]
    ObsUtils.initialize_obs_utils_with_obs_specs({"obs": {"low_dim": low, "rgb": rgb}, "goal": {}})
    return EnvUtils.create_env_from_metadata(
        env_meta=actions.env_meta(dataset_path, absolute),
        render=False,
        render_offscreen=offscreen or bool(rgb),
        use_image_obs=bool(rgb),
        use_depth_obs=False,
    )


def is_success(env):
    """Task success as defined by the environment itself."""
    return bool(env.is_success()["task"])


def storable(obs):
    """An observation as the datasets store it: images (float CHW in [0, 1], as robomimic returns
    them) as uint8 HWC, which is exact, everything else as numpy arrays."""
    out = {}
    for k, v in obs.items():
        v = np.asarray(v)
        out[k] = np.round(v * 255.0).astype(np.uint8).transpose(1, 2, 0) if k.endswith("_image") else np.array(v)
    return out


def without_images(obs):
    """An observation without its camera images. Saved episodes keep images only where they are
    used (successful retries, the training data): those of one `Transport` episode are about 60 MB."""
    return {k: v for k, v in obs.items() if not k.endswith("_image")}


def get_state(env):
    """Flattened MuJoCo state of the current simulator."""
    return np.array(env.env.sim.get_state().flatten())


_CONTROLLER_REFERENCE = ("initial_joint", "initial_ee_pos", "initial_ee_ori_mat")


def get_aux(env):
    """Simulator-side state that is not in the MuJoCo state vector."""
    inner = env.env
    return {
        "gripper": [np.array(r.gripper.current_action, dtype=float) for r in inner.robots],
        "timestep": int(inner.timestep),
        "cur_time": float(inner.cur_time),
        "ctrl": np.array(inner.sim.data.ctrl),
        "qacc_warmstart": np.array(inner.sim.data.qacc_warmstart),
        "controller": [{k: np.array(getattr(r.controller, k)) for k in _CONTROLLER_REFERENCE} for r in inner.robots],
    }


def set_aux(env, aux):
    """Set everything except the solver warm start (see load_scene for the order)."""
    inner = env.env
    for robot, action in zip(inner.robots, aux["gripper"]):
        robot.gripper.current_action = np.array(action, dtype=float)
    inner.timestep = aux["timestep"]
    inner.cur_time = aux["cur_time"]
    inner.sim.data.ctrl[:] = aux["ctrl"]
    for robot, ref in zip(inner.robots, aux["controller"]):
        for k, v in ref.items():
            setattr(robot.controller, k, np.array(v))


PARKED_Z = 2.0  # m; robosuite parks a task's unused objects 10 m up, where they fall freely


def object_poses(env):
    """Pose of every object in use in the current simulator state, by body name: position and
    quaternion (w, x, y, z) of the scene's free bodies, without those parked above ``PARKED_Z``."""
    m, qpos = env.env.sim.model, env.env.sim.data.qpos
    out = {}
    for j in range(m.njnt):
        if m.jnt_type[j] == 0:
            a = int(m.jnt_qposadr[j])
            if qpos[a + 2] <= PARKED_Z:
                out[m.body_id2name(int(m.jnt_bodyid[j]))] = np.array(qpos[a : a + 7])
    return out


def first_robot_contact(env, states):
    """Index of the first of ``states`` in which a robot touches an object in use, or None.

    The scene of the states must be loaded in ``env``; every state is set and propagated, so use an
    environment that is not acting. Objects are the scene's free bodies (the robots are fixed to the
    world); those that start above ``PARKED_Z`` are the task's unused ones and are ignored. Contacts
    come from MuJoCo's own contact list, so this needs no distance threshold.
    """
    sim = env.env.sim
    m = sim.model
    first = np.asarray(states[0])
    roots = [int(m.body_rootid[b]) for b in range(m.nbody)]
    objects = {
        int(m.jnt_bodyid[j])
        for j in range(m.njnt)
        if m.jnt_type[j] == 0 and first[1 + int(m.jnt_qposadr[j]) + 2] <= PARKED_Z
    }
    robots = {b for b in range(m.nbody) if roots[b] == b and (m.body_id2name(b) or "").startswith("robot")}
    object_geoms = {g for g in range(m.ngeom) if roots[m.geom_bodyid[g]] in objects}
    robot_geoms = {g for g in range(m.ngeom) if roots[m.geom_bodyid[g]] in robots}
    for i, state in enumerate(states):
        sim.set_state_from_flattened(np.asarray(state))
        sim.forward()
        for c in range(sim.data.ncon):
            g1, g2 = sim.data.contact[c].geom1, sim.data.contact[c].geom2
            if (g1 in object_geoms and g2 in robot_geoms) or (g2 in object_geoms and g1 in robot_geoms):
                return i
    return None


def get_model(env):
    """MuJoCo scene XML; needed to rebuild the scene before restoring a state."""
    return env.env.sim.model.get_xml()


def observe(env):
    """Observation recomputed from the current simulator state (after propagating it).

    Call it exactly once per step, as rollout.run_segment does: ``sim.forward()`` also rewrites
    the solver warm start, so an extra call changes the next physics step slightly (about 1e-12,
    which contact can amplify) and breaks bit-exact replay.
    """
    env.env.sim.forward()
    return env.get_observation()


def load_scene(env, model_xml, state, aux=None):
    """Rebuild the scene from its XML, set the full state, and return the observation."""
    env.reset_to({"model": model_xml, "states": np.asarray(state)})
    if aux is not None:
        set_aux(env, aux)
    for robot in env.env.robots:
        robot.controller.new_update = True  # refresh the cached end-effector pose on the next command
    obs = observe(env)
    if aux is not None:
        # last, because sim.forward() (inside observe) overwrites it
        env.env.sim.data.qacc_warmstart[:] = aux["qacc_warmstart"]
    return obs
