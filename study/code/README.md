# The code of the study

This is the code behind the tables in [`study/tables`](../tables), all but those named `cpu_...`, which come from the
repository's own [`scripts`](../../scripts). It trains diffusion policies on [RoboMimic](https://robomimic.github.io)'s
tasks `Square` and `Transport` and lets them practise. It goes back to any moment of a failed episode and continues from
there exactly, trains a scorer that picks among ten plans, and trains the next policy on the rescues. The questions, the
rules and the answers are in [`study/README.md`](../README.md); to compute the numbers from the tables, none of this is
needed.

| Folder | What is in it |
|---|---|
| `selfimprove/` | the package: policy, exploration, training, snapshots of the simulator, episodes, scorer. Start with its `__init__.py`, which lists the modules. |
| `scripts/` | one script for each step. Its first lines say how to call it, what it does and what it writes. |
| `configs/` | the settings, named after the task, what the policy sees, and the number of demonstrations |
| `tests/` | the tests |

Every run writes its settings, tables, metrics and data to `runs/<task>/<kind>/<date>_<tag>/`, or to `runs_debug/` with
`--debug`.

## Setting it up

It needs Linux and, in practice, an NVIDIA GPU for training and for camera images (more on this below).

```bash
cd study/code
conda env create -f environment.yml
conda activate selfimprove
pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@e73a7e7bfc580d1f9225ad9ff7d2c753c320aabd"
git clone https://github.com/ARISE-Initiative/robomimic third_party/robomimic
git -C third_party/robomimic checkout 9273f9cce85809b4f49cb02c6b4d4eeb2fe95abb
pip install -e third_party/robomimic               # from the clone: a plain install lacks the script that draws images
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl         # on a machine without a GPU: MUJOCO_GL=disabled

python -m robomimic.scripts.download_datasets --download_dir datasets \
    --tasks square transport --dataset_types ph mh --hdf5_types low_dim
```

The last command fetches RoboMimic's demonstrations (1.1 GB): `ph` are those of one skilled person, `mh` those of six
people. By hand, `http://downloads.cs.stanford.edu/downloads/rt_benchmark/<task>/<ph or mh>/low_dim_v141.hdf5` belongs in
`datasets/<task>/<ph or mh>/`. For the images of `Transport`, `make_dataset.py` also needs your own clone of
[SOE's code](https://github.com/EricJin2002/SOE):

```bash
git clone https://github.com/EricJin2002/SOE third_party/SOE && git -C third_party/SOE checkout 4d4f069
```

## Which scripts answer which question

In the order in which they run. Each question builds on the runs of the ones before it with the same config.

| Question | Scripts | Tables |
|---|---|---|
| Do the published methods work here? `square_image_20`, `transport_image_20` | `make_demo_subset`, `make_dataset`, `make_splits`, `improvement_round` (`--round 0`, then `--round 1`) | `reproduction`, `practised_scenes` |
| 1. Can a failed attempt still be saved from its middle? | `point_of_no_return`, `recheck_points`; `rescue_videos` shows rescues | `failures`, `measured`, `middle_retries` |
| 2. Skill or luck? | `repeat_rescues` | `stored_rescues` |
| 3. Does a rescue transfer to another failure? (`Transport`, as 4 and 5) | `describe_rescues`, `borrow_rescues` | `borrowed_rescues` |
| 4. Can one predict which perturbation will work? | `rescue_data`, `best_possible_scorer`, `predict_rescue` | `rescue_scores` |
| 5. Can one predict when to step in? | `moment_data`, `predict_moment` | `guessed_steps` |
| 6/7. Does picking among several candidates help? `transport_image_300` | `make_dataset`, `make_splits`, `train_policy`, `plan_spread`, `rollout` (`--split verifier`), `train_verifier`, `rollout` (`--split eval`, then `--split pool`), `rerun_failures` | `candidate_spread`, `transport_tests`, `transport_retries` |
| 8. When does exploring help in the retries? | `rerun_failures` with other options (below); to look for the reason, `plan_spread` with `--scales`, `plan_spread_rollouts` and `train_exploration` | `transport_retries` |
| 8. Does learning from rescues close the loop? | `render_reruns`, `subset_reruns`, `train_policy` (`--reruns`), `rollout` | `transport_tests` |
| 12. What do rounds of practice bring? `square_lowdim` | the commands below, three times; then `plan_spread` and `plan_outcomes` | `square_*`, `candidate_spread` |
| 13. Can the good parts of failed attempts teach something? | `value_within_episode`, `label_segments`, `train_policy` (`--labelled`), `rollout` | `value_by_step`, `credited_segments`, `square_tests` |

## One round of practice on Square

A policy that has seen 60 demonstrations practises once. On one A40 this took about 35 hours. The longest parts are the
scorer's episodes (12 hours) and the three trainings at the end (9 hours).

```bash
C="--config square_lowdim"
run() { ls -d runs/square/$1/*_$2; }               # the folder of a run, from its kind and its tag

# the data and the scenes, once
python scripts/make_dataset.py --task square --kind mh --low-dim --tag actions
python scripts/make_splits.py $C --tag scenes
SCENES="--splits $(run splits scenes)"

# the policy before practice, and its success on the test scenes
python scripts/train_policy.py $C --kind dp --demonstrations 20_percent --seed 233 --tag before
BEFORE="--checkpoint $(run base_policy before)/data/ckpt/last.pt"
python scripts/rollout.py $C $BEFORE $SCENES --split eval --repeats 5 --experiment eval --tag before

# a scorer, trained on 6,048 episodes of this policy (in parts with --start and --count)
python scripts/rollout.py $C $BEFORE $SCENES --split verifier --tag before_scorer
python scripts/train_verifier.py --runs $(run rollouts before_scorer) --tag before
SCORER="$(run train_verifier before)/data/verifier.pt"

# practice on 300 other scenes; every failure is retried 20 times, the scorer picks one of ten plans (--parts, --part)
python scripts/rollout.py $C $BEFORE $SCENES --split pool --tag before_pool
python scripts/rerun_failures.py $C $BEFORE --rollouts $(run rollouts before_pool) --explore none \
    --select plain10 --scorer $SCORER --round 1 --tries 20 --tag round1
python scripts/subset_reruns.py --run $(run reruns round1) --first --tag round1

# the next policy, from scratch: the demonstrations and the first rescue of every failure; three training seeds
for SEED in 233 234 235; do
    python scripts/train_policy.py $C --kind dp --demonstrations 20_percent --seed $SEED \
        --reruns $(run rerun_subset round1) --tag round1_s$SEED
    python scripts/rollout.py $C --checkpoint $(run base_policy round1_s$SEED)/data/ckpt/last.pt $SCENES \
        --split eval --repeats 5 --experiment eval --tag round1_s$SEED
done
```

The next round does the same with the new policy of seed 233 and a scorer trained on that policy's own episodes. It
practises on new scenes (`--split pool2`, later `pool3`) with `--round 2`, and `--reruns` gets the rescues of all rounds so
far. For retries of the policy alone, leave out `--select` and `--scorer`; to let the scorer pick in the test as well, add
them to `rollout.py`.

## Names

The tables use plain words; code and options are older and keep theirs.

| In the tables | In the code |
|---|---|
| `middle_retries`: `fresh_noise`, `one_chunk`, `to_the_end`, `fresh_noise_again` | `reseed`, `soe_one`, `soe_all`, `reseed_fresh` |
| `stored_rescues`: `replay`, `same_latent_noise`, `fresh_perturbation` | `replay`, `same_eps`, `fresh` |
| `transport_retries`, all with `rerun_failures.py --round 1 --tries 10` | its options: |
| `policy`; `policy_again` | `--explore none`; also `--first-try 10` |
| `perturbed`, `perturbed_gently`, `path_only` | `--explore soe`; also `--scale 0.7`; also `--scale 0` |
| `every_other`, `every_other_gently`, `every_other_path_only` | the same three with `--soe-every 16` |
| `half_at_random` | `--explore soe --coin` |
| `teacher`; `teacher_1500_episodes`, ... | `--explore none --select plain10`; with the scorer of `train_verifier.py --states 1500`, ... |
| `picks_from_10_own`, `picks_from_10_perturbed`, `picks_from_5_own_5_perturbed` | `--explore none` and `--select plain10`, `soe10` or `mixed`, with `--scale 0.7` and a scorer that has also seen episodes of `rollout.py --coin` |
| `random_from_5_own_5_perturbed` | `--explore none --select mixed_random --scale 0.7` |
| `square_tests`: `credit_1`, `credit_2` | `train_policy.py --labelled` with the runs of `label_segments.py`, without and with `--margin 0.015` |

## What needs a GPU

- **Camera images.** All that uses a config with `image` in its name. The images are drawn on the GPU (to try things
  out, Mesa's software renderer does it on a CPU). Training on 20 demonstrations took 14 to 46 GB of GPU memory, the most
  on `Transport` with SOE's exploration path, and 2 to 3 hours; on 300 demonstrations 10 GB, but about 35 hours.
- **Speed.** With `square_lowdim` everything also runs on a CPU (`device: cpu` in the config), only much more slowly. The
  simulator always runs on the CPU, one episode per core; the study ran 10 to 16 episodes side by side on each GPU.
- **Not at all:** `make_dataset.py --low-dim`, `make_splits.py` and the tests.

## Tests

```bash
MUJOCO_GL=disabled python -m pytest tests
```

They take about five minutes on a CPU. The ones that run the simulator need `make_dataset.py` for `square_lowdim` (the
first command of the round above) and are skipped without it.

## How it was run, and what is adapted

The study ran with Python 3.8 on NVIDIA A40 cards; the tables are its outcomes, copied from the runs' own tables. For
publication the code was renamed and cleaned, SOE's and SIME's parts were written anew from their papers, and three faults
that the study's runs never met were mended. On a CPU this version computes bit for bit what the one of the study did: the
same weights, losses, actions and episodes. On other hardware or with other versions of the libraries the numbers will
differ a little, as after any change of a seed.

The policy network and the handling of actions are adapted from Diffusion Policy; robomimic, robosuite and PyTorch3D are
used as libraries. [THIRD_PARTY.md](THIRD_PARTY.md) has the details and the licences.
