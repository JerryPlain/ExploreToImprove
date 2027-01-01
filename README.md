<div align="center">

# ExploreToImprove

**Targeted Exploration for Robot Policy Self-Improvement**

[![Python](https://img.shields.io/badge/python-3.10%20to%203.12-3776AB?logo=python&logoColor=white)](#getting-started)
[![Tasks](https://img.shields.io/badge/tasks-RoboMimic-6f42c1)](https://robomimic.github.io)
[![Policy](https://img.shields.io/badge/policy-diffusion%20%7C%20flow%20matching-d98e04)](#method)
[![Tests](https://github.com/JerryPlain/ExploreToImprove/actions/workflows/ci.yml/badge.svg)](https://github.com/JerryPlain/ExploreToImprove/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**[Demo page](https://jerryplain.github.io/ExploreToImprove/)** · **[Explained video, 9 min](https://jerryplain.github.io/ExploreToImprove/#video)** · **[Study in detail](study/README.md)** · **[Code of the large experiments](study/code/README.md)**

<a href="https://jerryplain.github.io/ExploreToImprove/"><img src="docs/assets/film.webp" width="100%" alt="Ten simulated robots try to put a square nut on a peg in the same scene. At the start two of them succeed, after the first round of practice six, after the second round all ten, and after the third round eight. Then one failed attempt is shown. New tries from its first seconds mostly work, and from second 7 on none of them does. If the robot changes only this second, eight of ten tries work."></a>

</div>

A robot policy is usually trained on demonstrations, which a person records by steering the robot through the task. After the training it still fails in some scenes, and the usual remedy is to record more demonstrations. In this project the policy practises by itself instead. It tries the task in new scenes, retries the ones where it failed, and is then trained again on the attempts that worked.

- Practice improves the policy, but mostly in the first round. On *Square*, in which a robot arm puts a square nut on a peg, three rounds raise the success rate in new scenes from 59 to 74 % without any new demonstration. The first round alone reaches 71 %. On *Transport*, where two arms hand over a hammer, one round raises it from 54 to 69 %.
- Exploration helps only where the policy is stuck. In the hardest scenes on Transport, 48 instead of 33 % of the retries work with it. In the easiest scenes, it lowers the share from 71 to 59 %.
- Our own idea changes only one second of a failed attempt. The robot goes back to the moment in which a failed attempt was decided, explores for one second, and then lets the policy finish. This rescues 48 of 66 failures, and the policy alone rescues 14.
- Three ideas from other papers did not make the policy better. We found a reason for each of them, which led to the [insights](#insights) at the end.

Both tasks come from the [RoboMimic](https://robomimic.github.io) benchmark, and all experiments run in simulation.

## Motivation

Demonstrations are expensive, because a person has to steer the robot for each of them. Attempts of the robot itself cost only time. A policy that learns from its own successful attempts could therefore improve without help.

The difficulty is that a policy mostly repeats itself. If it fails in a scene, its next tries in this scene look nearly the same and often fail as well. And if a try works, it looks much like what the policy already does, so there is little to learn from it. This project examines how a failed scene should be retried so that the policy learns more from it.

## Method

<p align="center"><img src="docs/assets/pipeline.png" width="100%" alt="Pipeline in four parts. a: one round of self-improvement, from 60 demonstrations to a diffusion policy, one attempt in each of 300 new scenes, up to 20 retries of every failure, and a new policy trained on the successful retries as well. b: SOE adds noise to 16 numbers inside the policy. c: four ways to retry, which differ in when the exploration is switched on; ours goes back to the point of no return and explores for one second. d: three ideas from other papers, a memory, a verifier and credit for parts of attempts."></p>

<sub>The policy practises, retries its failures and learns from the retries that work (a). Exploration makes the retries differ more (b), and it can be switched on at different moments (c). Three ideas from other papers were tested in the same loop (d).</sub>

<details>
<summary>What each part of the figure shows</summary>
<br>

- **(a)** A diffusion policy is trained on 60 demonstrations (violet dots). It then tries the task once in each of 300 new scenes. Every failed scene is tried again up to 20 times, the retries that succeed are added to the training data (blue dots, one shade for each of the three rounds), and the next policy is trained from scratch.
- **(b)** Exploration with [SOE](https://arxiv.org/abs/2509.19292). The encoder *E* turns the observation into features *c*, and the denoiser *D* computes the next actions from them. SOE adds a second path: *p<sub>θ</sub>* compresses *c* to 16 numbers, noise is added to them with α = 2, and *q<sub>φ</sub>* turns them back into features *c̃*. Only *p<sub>θ</sub>* and *q<sub>φ</sub>* learn from the loss, so the policy itself stays as it is. The switch *s<sub>t</sub>* selects the path for each plan. On the right, the hand in ten recorded tries each, without exploration (grey) and with one second of it (orange, shaded second).
- **(c)** When the switch is on, for four ways to retry; each box is a plan of half a second. For our idea, the simulator restores the failed attempt at every second, and the policy finishes it ten times from there. The point of no return *t*<sup>\*</sup> is the first second from which on fewer than 20 % of these tries work. There the robot explores for one second, and the policy does the rest.
- **(d)** Three ideas from other papers. A memory stores the noise of rescues and reuses it in the most similar new failure ([Retrieve-then-Steer](https://arxiv.org/abs/2605.10094), [Rewind-IL](https://arxiv.org/abs/2604.16683)). A verifier scores ten sampled motions, and the robot carries out the best one ([UF-OPS](https://arxiv.org/abs/2603.10282)). Credit marks the parts of an attempt in which the predicted success rises, and the policy learns from these marks ([RECAP](https://arxiv.org/abs/2511.14759), [CFGRL](https://arxiv.org/abs/2505.23458)). All pictures, numbers and curves are recorded data: (a) to (c) and the memory show the small policy on RoboMimic's Square, which gets the positions of the objects as features instead of camera images, and the value curve in (d) belongs to an attempt of the large experiment.

</details>

### (a) One round of self-improvement

A person records 60 demonstrations of Square, and a diffusion policy is trained on them. The policy then practises in 300 new scenes, in which the nut lies in different places, and fails in 110 of them. Each of these scenes is set up again, and the policy gets up to 20 more tries, which solves 97 of the 110 scenes. The successful retries are added to the demonstrations, and a new policy is trained from scratch on all of them. It then starts the next round.

### (b) Exploration with SOE

Our starting point is [SOE](https://arxiv.org/abs/2509.19292) (Jin et al., 2025), a published method for making the retries differ more. Random noise on the motion itself would only make the hand shake. SOE adds the noise inside the policy instead. An encoder first turns the camera images into a list of numbers, the features $c$. A small second network compresses them to 16 numbers $z$, adds noise to these, and turns them back into features. The policy then plans as if the scene looked slightly different, so the motion changes but remains smooth.

With this noise, ten motions planned for the same situation differ by 3.1 mm instead of 0.4 mm. We first reproduced SOE with its published settings. We kept its policies and its way to explore, and changed [how it is tested](docs/experiments.md#background-soe).

### (c) When the robot explores

SOE explores in every failed scene and during the whole attempt. We compared this with exploration in every other step, and with our own idea.

Large parts of a failed attempt are usually fine. The robot moves to the nut, picks it up and carries it to the peg, and only one part goes wrong. If the robot explores all the time, it can also spoil the parts that already worked. We therefore look for the moment in which the attempt was decided:

1. The simulator puts the robot back to one second of the failed attempt after the other.
2. From each of these seconds, the policy finishes the attempt many times by itself, always with new random numbers.
3. From some second on, fewer than 20 % of these tries work. We call it the *point of no return* $`t^*`$.

At $`t^*`$ the robot explores for one second in the way of SOE, and the policy does the rest. In the example in the figure, $`t^*`$ is second 7. From there, none of ten tries of the policy works, and with one changed second eight of ten do. In [the demo](https://jerryplain.github.io/ExploreToImprove/#idea), all of these tries can be watched.

### (d) Three ideas from other papers

A round of practice leaves hundreds of attempts behind, and only the successful retries are used for the training. Recent papers suggest three ways to get more out of them, and we tested a simple version of each:

- **Memory.** The noise that rescued one failure is stored and used again in the most similar new failure ([Retrieve-then-Steer](https://arxiv.org/abs/2605.10094), [Rewind-IL](https://arxiv.org/abs/2604.16683)).
- **Verifier.** A small network predicts from the situation, the planned motion and the time whether an attempt will succeed. The policy samples ten motions, and the robot carries out the one with the best score ([UF-OPS](https://arxiv.org/abs/2603.10282)).
- **Credit.** Failed attempts are cut into short parts. A part counts as good if the predicted success rises in it, and the policy learns from all parts together with these marks ([RECAP](https://arxiv.org/abs/2511.14759), [CFGRL](https://arxiv.org/abs/2505.23458)).

## Results

<p align="center"><img src="docs/assets/results.png" width="100%" alt="Results in six parts. a: success in new scenes rises from 59 to 74 per cent on Square in three rounds and from 54 to 69 per cent on Transport in one. b: more scenes are always solved, but the unsolved ones remain. c: exploration helps in the hardest scenes and costs success in the easiest ones. d: one round raises the success rate from 58 to 66 per cent with plain retries and to 69 per cent with exploration. e: 48 of 66 failures are rescued with one changed second and 14 without. f: differences with confidence intervals."></p>

<sub>Three rounds of self-improvement (a, b), when exploration helps (c, d), our idea (e), and the other ideas (f).</sub>

<details>
<summary>What each part of the figure shows</summary>
<br>

- **(a)** Success in 200 new test scenes of RoboMimic. On Square, three rounds raise it from 59 to 74 %, and most of the gain comes from the first round. On Transport, one round raises it from 54 to 69 %. In the retries on Square a verifier chose among ten motions; without it, the first round gives 69 %. Bands are 95 % confidence intervals.
- **(b)** How many of five attempts succeed in each of these scenes. The scenes that always work increase from 22 to 53 %, and the scenes that never work remain. Ten motions sampled for the same situation also become more alike (right column).
- **(c)** Retries on Transport, sorted by how many of ten other plain retries work in the same scene. Exploration in every other plan helps in the hardest scenes and costs success in the easiest ones.
- **(d)** One round on Square with a small policy, for ten repetitions with other demonstrations, scenes and trainings (thin lines).
- **(e)** The 66 failures on Square and Transport that were decided on the way, each as a dot at its point of no return *t*<sup>\*</sup>. Filled dots were rescued from there.
- **(f)** Differences with 95 % confidence intervals. The upper part compares policies trained on each kind of successes with policies trained on plain retries. The rows for SOE in every plan belong to policies that started from 20 demonstrations, and in the row of the demonstrations a person solved the same failed scenes. The lower part compares single tries: the noise of a rescue works again in the same state, but not in a similar state of another failure.

</details>

All success rates are measured in scenes in which the policy has never practised. [docs/experiments.md](docs/experiments.md) describes every experiment in detail.

### Three rounds of self-improvement

| Square | Start | Round 1 | Round 2 | Round 3 |
|---|:---:|:---:|:---:|:---:|
| failures in 300 new practice scenes | | 110 | 89 | 76 |
| of these, solved in a retry | | 97 | 78 | 58 |
| episodes in the training data | 60 | 157 | 235 | 293 |
| **success rate in 200 test scenes** | **59 %** | **71 %** | **73 %** | **74 %** |
| 95 % confidence interval | 55–64 % | 67–75 % | 69–77 % | 69–78 % |

<sub>The numbers after a round are averages over three trainings. In these rounds, a verifier helped to choose the motions of the retries. Without it, the first round leads to 69 %.</sub>

Most of the gain comes from the first round. The policy learns to repeat what has worked before, so scenes that it solved only now and then are afterwards solved almost every time. The scenes that it never solves do not become fewer, because it has nothing to learn from there. At the same time, its motions for the same situation become more and more similar, from 2.5 mm apart at the start to 1.0 mm after three rounds. Its retries then differ less from its failures.

### When exploration helps

Exploration helps in hard scenes and does harm in easy ones, because the noise also disturbs motions that would have worked. On Transport, the two lines in part (c) of the figure cross where about half of the plain retries work. A second experiment on Square with a rule that was fixed beforehand gave the same picture.

The exploration should also be switched on only in every other step. With exploration in every step, 31 % of all retries on Transport work, compared with 48 % without it. The noise is not the reason, because the result is almost as low without it. The reason is the second network of SOE, whose small errors add up over the attempt.

A policy also learns more from retries with exploration. On Square, we repeated one round ten times with a small policy. It gained 11.1 points with exploration in every other step and 7.7 points with plain retries. The difference of 3.4 points has a 95 % confidence interval from 0.5 to 6.2.

### Going back to the point of no return

We tested our idea on 144 failures. In 66 of them, the attempt was still open at the start and was decided on the way. A failure counts as rescued if at least one of the tries from $`t^*`$ on works.

| Failures that were decided on the way | Square | Transport |
|---|:---:|:---:|
| number of failures | 17 | 49 |
| rescued if the policy just tries again from there | 2 | 12 |
| **rescued if one second is changed there** | **10** | **38** |

The idea has two limits. It cannot help if an attempt is lost from the first second, as in 66 of the 83 failures on Square. And finding $`t^*`$ needs a simulator and about 200 tries for each failure. We therefore used it to understand the failures. Whether a policy improves more from such rescues has not been tested yet.

### Three ideas that did not help

| Idea | What we saw | Why it did not help |
|---|---|---|
| [Memory](docs/experiments.md#storing-a-rescue-as-a-skill) | The stored noise works again in exactly the same state (54 % of the tries, new noise 33 %). In a similar state of another failure it is no better than new noise (36 and 33 %). | The noise only says how to deviate from the policy's plan. Two situations that look the same to the policy can need opposite corrections. |
| [Verifier](docs/experiments.md#choosing-the-motions-with-a-verifier) | More retries work (56 instead of 48 % on Transport), but the policy trained on them is not measurably better. | With ten tries for each failure, nearly the same failures are solved with and without the verifier. The new policy learns from nearly the same scenes. |
| [Credit](docs/experiments.md#credit-for-the-good-parts-of-failed-attempts) | The success rate on Square is lower, 63 instead of 69 %. | 62 % of the parts marked as good come from attempts that were already lost. |

The verifier is useful in another place. If it chooses the motions while the robot is doing the task, the success rate rises by 7 points on Square and by 11 on Transport.

### Compared with demonstrations

If successes in failed scenes are what counts, a person could provide them as well. On Square with the small policy, training on about 50 of its own successful retries raised the success rate from 58 to 66 %. With a person's demonstrations of the same 50 scenes, it rose to 79 %. Practising by itself thus gives a little more than a third of this improvement, and nobody has to steer the robot for it.

## Insights

Taken together, the experiments say that **a policy gets better from complete successes in scenes where it has failed, and that choosing more carefully among its own motions hardly helps.** This is what we would do in the next project:

1. **Use the tries to solve more failures.** With a verifier, the retries contained better motions but solved nearly the same failures, and the new policy was equally good. With exploration, more failures were solved (76 instead of 69 %), and the policy gained more.
2. **Measure after every round how similar the policy's motions have become.** When they hardly differ any more, another round of the same kind brings little. The policy then needs exploration in the unsolved scenes, or a few demonstrations of them.
3. **Explore only where the policy is stuck, and only briefly.** Ten plain retries show in which scenes this is the case. One second of exploration at the right moment was as good as exploring until the end of the attempt.
4. **Try it out instead of predicting it, wherever a state can be restored.** A network could not predict which noise would work in a new failure, and another one found the second of a mistake less precisely than a rule that only looks at the clock. Small differences of position decide about success, and the networks did not see them.
5. **Test a verifier within one situation before relying on it.** Ours was good at telling successes from failures (AUC 0.91), but this came mostly from the situation. It judged nearly as well when it was given the motion of another situation.
6. **Test in scenes in which the policy has not practised.** In its practice scenes, the gain of SOE looked like 16.5 points. In new scenes it was 7.0.

## Getting started

| Folder | Content |
|---|---|
| `src/explore_to_improve` | the whole loop in a small version for the CPU |
| [`study/code`](study/code/README.md) | the code of the large experiments, which need a GPU |
| [`study/tables`](study/README.md) | the outcome of every attempt, with all questions and rules |

The small version runs on Square without a GPU. The policy sees positions instead of images.

```bash
git clone https://github.com/JerryPlain/ExploreToImprove.git && cd ExploreToImprove
pip install torch --index-url https://download.pytorch.org/whl/cpu    # only if PyTorch is not installed yet
pip install -e ".[dev]"
sudo apt install libgl1    # only on a server without a display, because robosuite needs OpenCV

# 200 demonstrations of the benchmark, 53 MB
curl -LO http://downloads.cs.stanford.edu/downloads/rt_benchmark/square/ph/low_dim_v141.hdf5

# a short trial run of less than ten minutes, too small for reliable numbers
python scripts/improve_square.py low_dim_v141.hdf5 --quick

# one full round, about half an hour on four cores
python scripts/improve_square.py low_dim_v141.hdf5
```

The experiments above repeat this ten times. Together they take about four hours on 16 cores:

```bash
python scripts/improve_square.py low_dim_v141.hdf5 --seeds 0-9 --jobs 4 --keep    # one round, and the comparison with a person
python scripts/explain_square.py low_dim_v141.hdf5 --seeds 0-9 --jobs 4           # in which scenes exploration helps
python scripts/practise_exploring.py low_dim_v141.hdf5 --seeds 0-9 --jobs 4       # one round with exploration
```

Two more scripts belong to the demo page. The first runs three rounds of practice, and the second looks for the second of the mistake in every failure. Each takes 40 to 50 minutes with the given number of cores:

```bash
python scripts/practise_rounds.py low_dim_v141.hdf5 --seed 1 --rounds 3 --workers 12
python scripts/repair_square.py --seeds 0-1 --workers 12    # 12 cores for each of the two repetitions
```

All numbers in this text and in the figures are computed from the tables in `study/tables`. `scripts/paper_figures/draw.py` typesets the two large figures above, and `scripts/figures/draw_figures.py` the ones in [docs/experiments.md](docs/experiments.md):

```bash
python scripts/study_report.py    # needs only numpy
pytest -q
```

The large experiments were run on NVIDIA A40 GPUs. One round of practice took about 35 hours on one of them. [study/code](study/code/README.md) explains the set-up and says which script belongs to which question.

## Using it with your own robot

The files `attempts.py`, `practice.py`, `rescue.py` and `explore.py` do not depend on the task. They need an environment and a policy with the following functions:

| | | |
|---|---|---|
| **environment** | `steps`, `chunk` | number of actions in an episode, and how many are planned at once |
| | `observe(states)` | what the policy sees |
| | `run(states, plans)` | carries out the planned actions and returns the states after each action |
| | `solved(states)` | which states count as a success |
| **policy** | `plan(seen, noise)`, `size` | turns random numbers of this size into a plan, as diffusion and flow matching policies do |

```python
from explore_to_improve.attempts import go_on
from explore_to_improve.policy import train
from explore_to_improve.practice import try_again

paths, solved = go_on(world, policy, scenes, 0, rng)  # one attempt in each scene
rescued, used = try_again(world, policy, scenes[~solved], 10, rng)  # retry each failure up to ten times
better = train(world, demonstrations + list(rescued.values()), seed=0)  # train on demonstrations and successful retries
again, solved = go_on(world, policy, paths[:, 60], 6, rng)  # or continue from step 60 of each attempt
```

[tests/test_practice.py](tests/test_practice.py) contains a very small example environment. If you want to go back into the middle of an attempt, check first that the simulation continues exactly as before from a restored state ([test for Square](tests/test_square.py)). MuJoCo's own state is not enough for this. [square.py](src/explore_to_improve/square.py) lists what else has to be saved.

## Limitations

- All experiments run in simulation. Going back into the middle of an attempt is only possible there. Retrying from the start also works on a real robot, if somebody puts the objects back.
- There are only two tasks, and in both of them a single object is grasped and moved.
- Most policies in the large experiments were trained once or three times, so their confidence intervals cover the choice of scenes and not the randomness of the training. The reproduction of SOE (four trainings) and the small version (ten) are more reliable in this respect.
- That a policy learns more with exploration was measured once, on Square with the small policy.
- On Transport, the first action of most demonstrations contains a wrong orientation of one hand, which we noticed only later. It affects the policies with 300 demonstrations, all in the same way ([details](study/README.md#what-was-run)).
- We tested simple versions of each idea. Fine-tuning with reinforcement learning was not tested.

## Related work

Methods for self-improvement differ in where the better attempts come from:

- **The policy's own samples.** [RoboCat](https://arxiv.org/abs/2306.11706) and [SOAR](https://arxiv.org/abs/2407.20635) learn from attempts that worked. [UF-OPS](https://arxiv.org/abs/2603.10282) and [V-GPS](https://arxiv.org/abs/2410.13816) choose or steer the motions with a learned network. [Bellman-Guided Retrials](https://arxiv.org/abs/2406.15917) notice a failure while it happens and try something else.
- **Exploration close to the policy.** [SIME](https://arxiv.org/abs/2505.01396) and [SOE](https://arxiv.org/abs/2509.19292) add noise inside the policy. [ReGuide](https://arxiv.org/abs/2606.28939) and [FAR](https://arxiv.org/abs/2607.01111) learn from guided rescues and retries. [DPPO](https://arxiv.org/abs/2409.00588), [ResiP](https://arxiv.org/abs/2407.16677) and [DSRL](https://arxiv.org/abs/2506.15799) use reinforcement learning.
- **Attempts that are used again.** [Retrieve-then-Steer](https://arxiv.org/abs/2605.10094) and [Rewind-IL](https://arxiv.org/abs/2604.16683) keep successful motions or states in a memory. [RECAP](https://arxiv.org/abs/2511.14759), the method behind π*₀.₆, and [CFGRL](https://arxiv.org/abs/2505.23458) learn from all attempts, with a mark for how good each part was.
- **A person or a planner.** [DAgger](https://arxiv.org/abs/1011.0686), [HG-DAgger](https://arxiv.org/abs/1810.02890) and [RaC](https://arxiv.org/abs/2509.07953) ask a person, and [MimicGen](https://arxiv.org/abs/2310.17596) generates new demonstrations from existing ones.

Going back to an earlier state is not new in itself. [Go-Explore](https://arxiv.org/abs/2004.12919) returns to promising states before it explores. [Kintsugi-VLA](https://arxiv.org/abs/2609.31048) restores states of failed robot attempts and also measures from when on they cannot be recovered. There, an expert continues from these states. In [Hi-WM](https://arxiv.org/abs/2604.21741) it is a person, and in [MAGMA-GEN](https://arxiv.org/abs/2609.20056) and in the work of [Zhang et al.](https://arxiv.org/abs/2610.05151) another model that gives the correction. In our version the correction comes from the policy's own exploration and lasts one second, and we tested whether it can be used again.

That robots gain little from their own attempts has been reported before ([Mirchandani et al.](https://arxiv.org/abs/2411.01813)), and similar effects are known from language models ([Huang et al.](https://arxiv.org/abs/2412.01951), [Yue et al.](https://arxiv.org/abs/2504.13837)). This project builds on [Diffusion Policy](https://arxiv.org/abs/2303.04137), [flow matching](https://arxiv.org/abs/2210.02747) and [RoboMimic](https://arxiv.org/abs/2108.03298).

## Citation

```bibtex
@software{zhou2026exploretoimprove,
  author = {Zhou, Shijie},
  title  = {ExploreToImprove: Targeted Exploration for Robot Policy Self-Improvement},
  year   = {2026},
  url    = {https://github.com/JerryPlain/ExploreToImprove}
}
```

The code is released under the MIT licence. The pictures and videos of Square and Transport show tasks of [RoboMimic](https://github.com/ARISE-Initiative/robomimic) in [robosuite](https://github.com/ARISE-Initiative/robosuite), both under the MIT licence. The robot on the demo page [comes from robosuite, too](docs/demo/data/NOTICE.txt).
