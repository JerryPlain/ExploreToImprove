"""The scorer and what chooses chunks with it (selfimprove/verifier.py, scripts/train_verifier.py)."""

import numpy as np
import pytest
import torch
from selfimprove import verifier as V
from selfimprove.config import load_config
from selfimprove.policy import ChunkPolicy, build_model
from selfimprove.rollout import Segment

from tests.test_policy import POLICY

UFOPS = load_config("transport_image_300")["scorer"]
LOWDIM = load_config("square_lowdim")["scorer"]


def kinds(seq):
    """The layers of a sequence by type."""
    return [type(m).__name__ for m in seq]


def test_time_embedding_distinguishes_steps():
    e = V.time_embedding(np.array([0, 20, 40]), 64)
    assert e.shape == (3, 64) and not torch.allclose(e[1], e[2])


def test_classifier_is_ufops_image_transport():
    """UF-OPS's classifier for images: widths 64 / 64 / 128 / 64; the observation through a LayerNorm and, in
    training only, noise; encoders spectral-norm linear, LayerNorm, GELU, spectral-norm linear, LayerNorm;
    trunk with ReLU and a dropout in between; head dropout 0.5."""
    net = V.Net(30, 8, UFOPS)
    assert kinds(net.obs) == ["Linear", "LayerNorm", "GELU", "Linear", "LayerNorm"]
    assert net.obs[0].weight_orig.shape == (64, 30) and net.block1[0].weight_orig.shape == (128, 2 * 64 + 64)
    assert kinds(net.block1) == ["Linear", "LayerNorm", "ReLU", "Dropout"] and net.block1[3].p == 0.1
    assert kinds(net.block2) == ["Linear", "LayerNorm", "ReLU"] and net.block2[0].weight_orig.shape == (64, 128)
    assert net.head[0].p == 0.5 and isinstance(net.obs_norm, torch.nn.LayerNorm)
    obs, act, steps = torch.randn(4, 30), torch.randn(4, 8), torch.arange(4)
    net.eval()
    assert torch.equal(net.features(obs, act, steps), net.features(obs, act, steps))  # no noise when evaluating


def test_classifier_is_ufops_low_dim(tmp_path):
    """UF-OPS's low-dim classifier (its Table VIII): no spectral norm, encoders linear, ReLU, linear,
    ReLU without LayerNorm, no observation LayerNorm or noise, dropout only before the head; it saves
    and loads without spectral norm's parameters."""
    net = V.Net(46, 160, LOWDIM)
    assert kinds(net.obs) == ["Linear", "ReLU", "Linear", "ReLU"] and net.obs[0].weight.shape == (64, 46)
    assert not any(hasattr(m, "weight_orig") for m in net.modules())
    assert kinds(net.block1) == ["Linear", "LayerNorm", "ReLU", "Dropout"] and net.block1[3].p == 0.0
    assert kinds(net.block2) == ["Linear", "LayerNorm", "ReLU"] and net.head[0].p == 0.5
    assert not hasattr(net, "obs_norm")
    obs, act, steps = torch.randn(4, 46), torch.randn(4, 160), torch.arange(4)
    net.eval()
    assert torch.equal(net.features(obs, act, steps), net.features(obs, act, steps))
    stats = {"obs_mean": np.zeros(46), "obs_std": np.ones(46)}
    V.Scorer(net, stats, torch.device("cpu")).save(tmp_path / "s.pt")
    back = V.Scorer.load(tmp_path / "s.pt", device=torch.device("cpu"))
    cond, targets = np.random.default_rng(0).normal(size=(5, 46)), np.random.default_rng(1).normal(size=(5, 160))
    assert np.allclose(
        back.score(cond, targets, np.arange(5)),
        V.Scorer(net, stats, torch.device("cpu")).score(cond, targets, np.arange(5)),
    )


def test_contrastive_is_zero_beyond_the_margin_and_positive_within():
    rng = np.random.default_rng(0)
    y = torch.tensor([1.0, 1.0, 0.0, 0.0])
    far = torch.tensor([[0.0], [0.0], [5.0], [5.0]])
    near = torch.tensor([[0.0], [0.0], [0.2], [0.2]])
    assert float(V.contrastive(far, y, rng, 1.0)) == 0.0
    assert np.isclose(float(V.contrastive(near, y, rng, 1.0)), (1.0 - 0.2) ** 2)
    assert float(V.contrastive(near, torch.ones(4), rng, 1.0)) == 0.0  # one class: no pairs


def test_segment_samples_take_every_predicted_chunk_with_the_outcome():
    seg = Segment(start_step=40, success=True)
    seg.cond = [np.ones(3), None, np.zeros(3)]
    seg.targets = [np.ones((2, 2)), None, np.zeros((2, 2))]
    cond, targets, steps, y = V.segment_samples(seg)
    assert cond.shape == (2, 3) and targets.shape == (2, 4) and list(steps) == [40, 42] and list(y) == [1.0, 1.0]


def test_split_groups_keeps_groups_whole():
    groups = np.repeat(np.arange(10), 4)
    val = V.split_groups(groups, 0.2)
    assert val.sum() == 8
    for g in range(10):
        assert val[groups == g].all() or not val[groups == g].any()


def test_scorer_learns_which_action_succeeds_and_round_trips(tmp_path):
    rng = np.random.default_rng(0)
    n = 4000
    cond = rng.normal(size=(n, 6))
    targets = rng.normal(size=(n, 8))
    y = (rng.random(n) < 1 / (1 + np.exp(-3 * targets[:, 0]))).astype(float)  # the action decides
    scorer, hist = V.train(
        cond, targets, np.full(n, 20), y, np.arange(n) // 4, dict(UFOPS, lr=1e-3, batch_size=256), epochs=15
    )
    from sklearn.metrics import roc_auc_score

    test = rng.normal(size=(500, 8))
    p = scorer.score(rng.normal(size=(500, 6)), test, np.full(500, 20))
    assert roc_auc_score(test[:, 0] > 0, p) > 0.8 and hist["best_epoch"] >= 0
    train_rows = ~V.split_groups(np.arange(n) // 4, UFOPS["val_fraction"])  # standardized by the training rows
    assert np.allclose(scorer.stats["obs_mean"], cond[train_rows].mean(0), atol=1e-5)
    assert (
        np.allclose(scorer.stats["obs_std"], cond[train_rows].std(0) + 1e-6, atol=1e-5)
        and "act_mean" not in scorer.stats
    )
    scorer.save(tmp_path / "s.pt")
    again = V.Scorer.load(tmp_path / "s.pt")
    assert np.allclose(
        again.score(cond[:5], targets[:5], np.full(5, 20)), scorer.score(cond[:5], targets[:5], np.full(5, 20))
    )


class _SumScorer:
    """Scores a candidate by the sum of its targets: the selector must pick the largest."""

    def score(self, cond, targets, steps):
        return np.asarray(targets).reshape(len(targets), -1).sum(axis=1)


def test_selector_picks_the_best_candidate_and_queues_it():
    torch.manual_seed(0)
    model = build_model(POLICY)
    policy = ChunkPolicy(model, POLICY, torch.device("cpu"))
    obs = {"cam_image": np.random.default_rng(2).random((3, 20, 20)), "robot0_eef_pos": np.array([0.1, 0.2, 1.0])}
    for mode in ("plain10", "mixed", "soe10"):
        sel = V.Selector(_SumScorer(), mode, scale=2.0)
        policy.reset()
        info = sel(policy, obs, step=20, stream=(1, 2))
        scores = np.array(info["scores"])
        assert info["candidate"] == int(np.argmax(scores)) and info["kind"] == V.MODES[mode][info["candidate"]]
        assert len(set(np.round(scores, 6))) == 10  # candidates differ
        j = info["candidate"]
        kind = V.MODES[mode][j]
        expected = policy.predict_chunk(
            obs, 20, (1, 2, V.CANDIDATE + j), "soe" if kind == "soe" else None, 2.0 if kind == "soe" else None
        )
        policy.reset()
        sel(policy, obs, step=20, stream=(1, 2))
        played = [policy.act(obs, s, stream=(1, 2)) for s in range(20, 20 + POLICY["chunk"])]
        assert np.array_equal(np.array(played), expected)  # the chosen chunk is what is played
        assert (policy.last_eps is None) == (kind == "plain")


def test_plain_candidates_are_shared_between_modes():
    torch.manual_seed(0)
    model = build_model(POLICY)
    policy = ChunkPolicy(model, POLICY, torch.device("cpu"))
    obs = {"cam_image": np.random.default_rng(3).random((3, 20, 20)), "robot0_eef_pos": np.array([0.1, 0.2, 1.0])}
    a = V.Selector(_SumScorer(), "plain10", 2.0)(policy, obs, 0, (1, 2))["scores"]
    b = V.Selector(_SumScorer(), "mixed", 2.0)(policy, obs, 0, (1, 2))["scores"]
    assert a[:5] == b[:5]


def _small_policy(seed):
    torch.manual_seed(0)
    policy = ChunkPolicy(build_model(POLICY), POLICY, torch.device("cpu"))
    obs = {"cam_image": np.random.default_rng(seed).random((3, 20, 20)), "robot0_eef_pos": np.array([0.1, 0.2, 1.0])}
    return policy, obs


def test_random_pick_plays_the_candidate_mixed_would_have_offered():
    policy, obs = _small_policy(4)
    sel = V.Selector(None, "mixed_random", scale=2.0)
    picks = []
    for step in range(0, 400, 8):
        policy.reset()
        info = sel(policy, obs, step, (1, 2, 1, 0))
        picks.append(info["candidate"])
        j, kind = info["candidate"], info["kind"]
        played = [policy.act(obs, s, stream=(1, 2, 1, 0)) for s in range(step, step + POLICY["chunk"])]
        expected = policy.predict_chunk(
            obs, step, (1, 2, 1, 0, V.CANDIDATE + j), "soe" if kind == "soe" else None, 2.0 if kind == "soe" else None
        )
        assert kind == V.MODES["mixed"][j] and np.array_equal(np.array(played), expected)
        policy.reset()
        assert sel(policy, obs, step, (1, 2, 1, 0))["candidate"] == j  # reproducible
    assert len(set(picks)) >= 8  # spread over the 10 candidates
    with pytest.raises(ValueError):
        V.Selector(_SumScorer(), "mixed_random", 2.0)  # chance needs no scorer


def test_coin_flip_takes_each_kind_half_the_time_reproducibly():
    policy, obs = _small_policy(5)
    coin = V.CoinFlip(scale=2.0)
    kinds = []
    for step in range(0, 1600, 8):
        policy.reset()
        info = coin(policy, obs, step, (3, 7))
        kinds.append(info["kind"])
        policy.reset()
        assert coin(policy, obs, step, (3, 7))["kind"] == info["kind"]
        assert (policy.last_eps is None) == (info["kind"] == "plain")
    assert abs(np.mean([k == "soe" for k in kinds]) - 0.5) < 0.1


def test_periodic_explores_every_other_chunk():
    policy, obs = _small_policy(5)
    every = V.Periodic(scale=2.0, period=16)
    for step in range(0, 160, 8):
        policy.reset()
        info = every(policy, obs, step, (3, 7))
        assert info["kind"] == ("soe" if step % 16 == 0 else "plain")
        assert (policy.last_eps is None) == (info["kind"] == "plain")


def _canonical(entropy):
    """NumPy's SeedSequence pads entropy of up to 4 numbers with zeros: equal after padding means
    the same seed."""
    e = tuple(int(x) for x in entropy)
    return e + (0,) * (4 - len(e)) if len(e) < 4 else e


def test_seed_streams_are_distinct():
    """Every (stream, step) that draws randomness must give its own seed: the scorer's episodes, with and
    without the coin (split 3), the practice episodes (split 1), the retries and their candidates, random
    picks and coins."""
    steps8, steps20 = range(0, 700, 8), range(0, 700, 20)
    used = {}

    def add(stream, steps, what):
        for t in steps:
            key = _canonical(list(stream) + [t])
            assert key not in used or used[key] == (what, tuple(stream), t), (
                f"{what} {stream} step {t} collides with {used[key]}"
            )
            used[key] = (what, tuple(stream), t)

    for idx in (0, 1, 7, 8, 20, 100, 104):
        add((3, idx), steps8, "scorer episode")
        for j in range(10):
            add((3, idx, V.CANDIDATE + j), steps8, "its candidate")
        add((3, idx, V.COIN), steps8, "coin")
        add((1, idx), steps8, "pool")
        for k in range(10):
            add((1, idx, 1, k), set(steps8) | set(steps20), "rerun")
            for j in range(10):
                add((1, idx, 1, k, V.CANDIDATE + j), steps8, "rerun candidate")
            add((1, idx, 1, k, V.PICK), steps8, "pick")


def test_training_script_reads_every_episode_in_order(tmp_path):
    import pickle
    import sys
    from pathlib import Path

    import pandas as pd

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from selfimprove.rollout import Episode
    from train_verifier import load_samples

    runs = []
    for r, success in enumerate((True, False)):
        run = tmp_path / f"run{r}"
        (run / "data" / "episodes" / "verifier").mkdir(parents=True)
        (run / "tables").mkdir()
        (run / "config.yaml").write_text("config: transport_image_300\nexecute: 2\n")
        rows = []
        for index in range(5):
            seg = Segment(start_step=0, success=success)
            seg.cond = [np.full(3, index), None, np.full(3, index)]
            seg.targets = [np.ones((2, 2)), None, np.zeros((2, 2))]
            with open(run / "data" / "episodes" / "verifier" / f"{index:04d}.pkl", "wb") as f:
                pickle.dump({"episode": Episode(seed=0, model_xml="", segment=seg)}, f)
            rows.append({"split": "verifier", "index": index, "repeat": 0, "length": 3})
        pd.DataFrame(rows).to_csv(run / "tables" / "episodes.csv", index=False)
        runs.append(run)
    cond, targets, steps, y, groups, source = load_samples(runs)
    assert len(y) == 20 and list(groups[:4]) == [0, 0, 1, 1] and list(source[:10]) == [0] * 10
    assert y[:10].all() and not y[10:].any() and list(cond[:, 0][:4]) == [0, 0, 1, 1] and list(steps[:2]) == [0, 2]


def test_rendering_check_reports_differences():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from render_reruns import compare

    img = np.zeros((4, 4, 3), dtype=np.uint8)
    other = img.copy()
    other[0, 0, 1] = 1
    rec = [{"a_image": img, "pos": np.zeros(3)}, {"a_image": img, "pos": np.ones(3)}]
    ren = [{"a_image": img, "pos": np.zeros(3)}, {"a_image": other, "pos": np.ones(3)}]
    row = compare(rec, ren)
    assert row["low_dim_max_diff"] == 0 and row["a_image_max_diff"] == 1
    assert row["a_image_pixels_differing"] == 1 / 32
