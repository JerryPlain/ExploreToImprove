"""When to step in: can a model tell from a state of a failure whether it is already lost?

The parts that do not touch the simulator: the inputs of the model W that are computed from recorded
observations or sampled chunks, the labels joined from the attempts of scripts/point_of_no_return.py,
recheck_points.py and repeat_rescues.py, and W itself.

States are the chunk boundaries of the failed episodes, not only the measured steps: those are denser
just before each frontier (the point of no return), so locating a frontier among them would hint where
it is.
"""

import numpy as np

from selfimprove.actions import ABS_ARM

POINT = ["split", "index", "t"]
# low-dim observations of the simulator's true state for the upper bound, per robot
ROBOT_KEYS = (
    "joint_pos_cos",
    "joint_pos_sin",
    "joint_vel",
    "eef_pos",
    "eef_quat",
    "eef_vel_lin",
    "eef_vel_ang",
    "gripper_qpos",
    "gripper_qvel",
)


def privileged(obs_now, obs_before, t, horizon, arms=2):
    """The simulator's true state at step ``t``: the object observation, every robot's
    joints, end effector and gripper, the object observation's change since ``obs_before`` (one chunk
    earlier; an approximate object velocity, zero at the start) and the time ``t / horizon``."""
    robots = [np.asarray(obs_now[f"robot{i}_{k}"], dtype=np.float64) for i in range(arms) for k in ROBOT_KEYS]
    obj = np.asarray(obs_now["object"], dtype=np.float64)
    change = obj - np.asarray(obs_before["object"], dtype=np.float64) if obs_before is not None else np.zeros_like(obj)
    return np.concatenate([obj, *robots, change, [t / horizon]])


def dispersion(samples):
    """How much chunks sampled at one state disagree: for position, rotation (6d) and
    gripper, the standard deviation across samples, averaged over the chunk's steps, both arms and
    the coordinates. ``samples``: (n, steps, arms * 10) absolute actions."""
    s = np.asarray(samples, dtype=np.float64)
    arms = s.reshape(*s.shape[:-1], -1, ABS_ARM).std(axis=0)  # steps x arms x 10
    return np.array([arms[..., :3].mean(), arms[..., 3:9].mean(), arms[..., 9].mean()])


def counts(attempts, arm, name):
    """Attempts and successes of ``arm`` per point, as columns ``<name>_n`` and ``<name>_s``."""
    a = attempts[attempts.arm == arm].groupby(POINT).success.agg(["count", "sum"])
    return a.rename(columns={"count": f"{name}_n", "sum": f"{name}_s"}).reset_index()


def label_states(states, measured, frontier_attempts, recheck_attempts, retest_attempts):
    """Join the outcomes of the attempts onto ``states`` (one row per chunk boundary):

        measured_n/_s, decision   the policy alone, at measured steps (point_of_no_return.py)
        recheck_n/_s              the policy alone again, at perturbed points (recheck_points.py)
        soe_one_n/_s              one chunk perturbed, at perturbed points (point_of_no_return.py)
        fresh_n/_s                one chunk perturbed, new draws (repeat_rescues.py)

    Missing counts are 0: the state was not measured with that arm.
    """
    m = measured[POINT + ["trials", "successes", "decision"]].rename(
        columns={"trials": "measured_n", "successes": "measured_s"}
    )
    out = states.merge(m, on=POINT, how="left")
    for frame, arm, name in (
        (recheck_attempts, "reseed_fresh", "recheck"),
        (frontier_attempts, "soe_one", "soe_one"),
        (retest_attempts, "fresh", "fresh"),
    ):
        out = out.merge(counts(frame, arm, name), on=POINT, how="left")
    cols = [c for c in out.columns if c.endswith("_n") or c.endswith("_s")]
    out[cols] = out[cols].fillna(0).astype(int)
    return out


# -- locating the frontier of unseen failures ----------------------------------------------------------

CONTINUE, PERTURB = 0, 1
TAU = 0.2  # as the frontier is defined (frontier.py)
BINARY_TAU = 0.5  # the binary-target variant predicts "not yet past the frontier"; fixed before results


def option_counts(states, frontier_attempts):
    """Attempts and successes of each option per state: continue = every attempt in which the policy
    went on alone with a fresh seed ("reseed" and "reseed_fresh"); perturb = one chunk perturbed
    ("soe_one", and "fresh" of repeat_rescues.py). Returns arrays (states, 2) of attempts and successes."""
    reseed = counts(frontier_attempts, "reseed", "reseed")
    s = states[POINT].merge(reseed, on=POINT, how="left").fillna(0)
    n = np.stack(
        [s.reseed_n.to_numpy() + states.recheck_n.to_numpy(), states.soe_one_n.to_numpy() + states.fresh_n.to_numpy()],
        1,
    )
    k = np.stack(
        [s.reseed_s.to_numpy() + states.recheck_s.to_numpy(), states.soe_one_s.to_numpy() + states.fresh_s.to_numpy()],
        1,
    )
    return n.astype(int), k.astype(int)


def attempt_rows(state_ids, n, k):
    """One row per attempt for the states ``state_ids``, since every attempt is a training sample:
    (state, option, outcome)."""
    st, opt, y = [], [], []
    for s in state_ids:
        for o in (CONTINUE, PERTURB):
            st += [s] * int(n[s, o])
            opt += [o] * int(n[s, o])
            y += [1.0] * int(k[s, o]) + [0.0] * int(n[s, o] - k[s, o])
    return np.array(st, dtype=int), np.array(opt, dtype=int), np.array(y)


def guess_frontier(ts, p, tau=TAU, horizon=700):
    """First step from which every later prediction is below ``tau`` (the frontier's own rule, applied
    to W's predicted continue rate along the episode); the episode end if the last one is not."""
    order = np.argsort(ts)
    ts, p = np.asarray(ts)[order], np.asarray(p)[order]
    guess = horizon
    for t, q in zip(ts[::-1], p[::-1]):
        if q >= tau:
            break
        guess = t
    return int(guess)


def time_guess(train_frontiers, chunk=20):
    """The time-only rule: the training failures' median frontier, at the nearest chunk boundary."""
    return int(round(float(np.median(train_frontiers)) / chunk) * chunk)


def _w_net(dims, project):
    import torch

    from selfimprove.scorer import DROPOUT, HIDDEN

    class Net(torch.nn.Module):
        """Two outputs (continue, perturb). With ``project`` = (columns, k), those input columns (the
        policy's observation features) first pass through a learned linear map to k dimensions."""

        def __init__(self):
            super().__init__()
            self.projected = bool(project)
            d = dims
            if project:
                cols, k = project
                self.register_buffer("cols", torch.as_tensor(cols))
                self.register_buffer("rest", torch.as_tensor(np.setdiff1d(np.arange(dims), cols)))
                self.proj = torch.nn.Linear(len(cols), k)
                d = dims - len(cols) + k
            self.mlp = torch.nn.Sequential(
                torch.nn.Linear(d, HIDDEN),
                torch.nn.ReLU(),
                torch.nn.Dropout(DROPOUT),
                torch.nn.Linear(HIDDEN, HIDDEN),
                torch.nn.ReLU(),
                torch.nn.Dropout(DROPOUT),
                torch.nn.Linear(HIDDEN, 2),
            )

        def forward(self, x):
            if self.projected:
                x = torch.cat([self.proj(x[:, self.cols]), x[:, self.rest]], 1)
            return self.mlp(x)

    return Net()


def fit_w(x_states, rows, x_test, seed=0, project=None):
    """Train W on attempt rows (state, option, outcome) with cross-entropy on the option's output and
    the settings of scorer.py; return predicted probabilities (len(x_test), 2). Inputs are standardized
    with the training states only."""
    import torch

    from selfimprove.scorer import BATCH, EPOCHS, LR, WEIGHT_DECAY

    st, opt, y = rows
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # a small MLP: the GPU only saves time
    used = np.unique(st)
    mean, std = x_states[used].mean(0), x_states[used].std(0) + 1e-6
    xs = torch.as_tensor((x_states - mean) / std, dtype=torch.float32, device=dev)
    st_t, opt_t = torch.as_tensor(st, device=dev), torch.as_tensor(opt, device=dev)
    y_t = torch.as_tensor(y, dtype=torch.float32, device=dev)
    model = _w_net(x_states.shape[1], project).to(dev)
    optim = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    model.train()
    for _ in range(EPOCHS):
        for b in np.array_split(rng.permutation(len(st)), max(1, len(st) // BATCH)):
            logit = model(xs[st_t[b]]).gather(1, opt_t[b, None]).squeeze(1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y_t[b])
            optim.zero_grad()
            loss.backward()
            optim.step()
    model.eval()
    with torch.no_grad():
        test = torch.as_tensor((x_test - mean) / std, dtype=torch.float32, device=dev)
        return torch.sigmoid(model(test)).cpu().numpy()


def fit_w_logistic(x_states, rows, x_test, seed=0, project=None):
    """The same with one logistic regression per option (a simpler model, same interface)."""
    from sklearn.linear_model import LogisticRegression

    st, opt, y = rows
    used = np.unique(st)
    mean, std = x_states[used].mean(0), x_states[used].std(0) + 1e-6
    out = np.zeros((len(x_test), 2))
    for o in (CONTINUE, PERTURB):
        m = opt == o
        model = LogisticRegression(max_iter=2000).fit((x_states[st[m]] - mean) / std, y[m] > 0.5)
        out[:, o] = model.predict_proba((x_test - mean) / std)[:, 1]
    return out
