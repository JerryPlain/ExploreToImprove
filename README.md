<div align="center">

# ExploreToImprove

**Targeted Exploration for Robot Policy Self-Improvement**

[![Python](https://img.shields.io/badge/python-3.10%20to%203.12-3776AB?logo=python&logoColor=white)](#getting-started)
[![Tasks](https://img.shields.io/badge/tasks-RoboMimic-6f42c1)](https://robomimic.github.io)
[![Policy](https://img.shields.io/badge/policy-diffusion%20%7C%20flow%20matching-d98e04)](#background-soe)
[![Tests](https://github.com/JerryPlain/ExploreToImprove/actions/workflows/ci.yml/badge.svg)](https://github.com/JerryPlain/ExploreToImprove/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**[Demo page](https://jerryplain.github.io/ExploreToImprove/)** · **[Explained video, 5 min](https://jerryplain.github.io/ExploreToImprove/#video)** · **[Study in detail](study/README.md)** · **[Code of the large experiments](study/code/README.md)**

<a href="https://jerryplain.github.io/ExploreToImprove/"><img src="docs/assets/film.webp" width="100%" alt="Ten simulated robots try to put a square nut on a peg in the same scene. At the start two of them succeed, after the first round of practice six, after the second round all ten, and after the third round eight. Then one failed attempt is shown. New tries from its first seconds mostly work, and from second 7 on none of them does. If the robot changes only this second, eight of ten tries work."></a>

</div>

A robot policy is usually trained on demonstrations, which a person records by steering the robot through the task. After the training it still fails in some scenes, and the usual remedy is to record more demonstrations. In this project the policy practises by itself instead. It tries the task in new scenes, retries the ones where it failed, and is then trained again on the attempts that worked.

We ran three rounds of this on the task *Square*, in which a robot arm puts a square nut on a peg. The success rate in new test scenes rose from 59 % to 71, 73 and 74 %, without any new demonstration. On *Transport*, where two arms hand over a hammer, one round raised it from 54 to 69 %. We also examined how a failed scene should be retried, and tried an idea of our own for this: to go back to the moment in which an attempt went wrong and to change only that second.

Both tasks come from the [RoboMimic](https://robomimic.github.io) benchmark, and all experiments run in simulation.

## Overview

<p align="center"><img src="docs/assets/overview.png" width="100%" alt="Overview of the method. The upper row shows one round of self-improvement in five pictures. 1, learn from a person: the robot arm carries a nut to a peg, and the way of the nut is drawn in violet. 2, practise: twelve robots in different scenes, eight succeed and four fail. 3, try again: a failed scene is tried again ten times. 4, keep what worked: the training data grows from 60 demonstrations to 157, 235 and 293 episodes. 5, train again: the success rate rises from 59 to 71, 73 and 74 per cent. An arrow leads from the last step back to the second. The lower half shows three ways to try again on the same task: plain retries, whose ways are nearly the same and mostly fail; exploration with SOE, whose ways differ more; and our idea, in which the robot goes back into the failed attempt and only one second is changed."/></p>

The upper row shows one round of self-improvement on Square. A person records 60 demonstrations, and a diffusion policy is trained on them. This policy practises in 300 new scenes, in which the nut lies in different places, and fails in 110 of them. Each of these scenes is set up again, and the policy gets up to 20 more tries. In this way, 97 of the 110 scenes are solved. The successful retries are added to the demonstrations, and a new policy is trained from scratch on all of these episodes. It then starts the next round.

How much the policy can learn is decided in the third step, because a retry only teaches something new if it is different from the failure. The lower half of the figure shows the three ways to retry that we compared:

- **(a) Plain retry.** A diffusion policy starts from random numbers. With new random numbers it moves a little differently, and sometimes this is enough.
- **(b) Exploration.** [SOE](https://arxiv.org/abs/2509.19292), a published method, adds noise inside the policy, so that the tries differ more. We used it as our starting point and examined when it helps.
- **(c) Our idea.** We go back to the second in which the failure was decided, let the robot explore for this one second, and leave the rest of the attempt to the policy.

## Three rounds of self-improvement

| Square | Start | Round 1 | Round 2 | Round 3 |
|---|:---:|:---:|:---:|:---:|
| failures in 300 new practice scenes | | 110 | 89 | 76 |
| of these, solved in a retry | | 97 | 78 | 58 |
| episodes in the training data | 60 | 157 | 235 | 293 |
| **success rate in 200 test scenes** | **59 %** | **71 %** | **73 %** | **74 %** |
| 95 % confidence interval | 55–64 % | 67–75 % | 69–77 % | 69–78 % |

<p align="center"><img src="docs/assets/rounds.png" width="100%" alt="Three rounds of self-improvement on Square. (a) The success rate in new test scenes rises from 59 to 71, 73 and 74 per cent. (b) The share of the scenes that are always solved in five attempts grows from 22 to 44, 51 and 53 per cent, while the share that is never solved stays between 10 and 12 per cent. (c) Ten motions sampled for the same situation lie 2.5 mm apart before the first round and 1.5, 1.1 and 1.0 mm after the rounds."/></p>

<sub>The policy never practises in the test scenes. The numbers after a round are averages over three trainings. In these rounds, a second network (a *verifier*, see [Choosing the training data](#choosing-the-training-data)) helped to choose the actions of the retries. Without it, the first round leads to 69 %. On Transport, the policy started from 300 demonstrations and retried without a verifier.</sub>

Most of the gain comes from the first round, and parts (b) and (c) of the figure show why. The policy learns to repeat what has worked before, so scenes that it solved only now and then are afterwards solved almost every time. The scenes that it never solves do not become fewer, because it has nothing to learn from there. At the same time, the motions that it samples for one and the same situation become more and more similar. Its retries then differ less from the failures, and there is less to learn from them.

## Background: SOE

The project started from [SOE](https://arxiv.org/abs/2509.19292) (Jin et al., 2025), a published method for this kind of loop. SOE deals with policies that were trained on very few demonstrations. Such a policy does almost the same thing every time. After 20 demonstrations on Transport, ten motions sampled for the same situation differ by only 0.4 mm. If the policy fails in a scene, it mostly fails in the retries as well, and there is nothing to learn from.

<p align="center"><img src="docs/assets/soe.png" width="100%" alt="How SOE explores. Beside the usual path from what the policy sees through its features to the motion, a small network compresses the features to 16 numbers, adds noise to them, and turns them back into features, from which the policy plans another motion. Without it, ten motions for the same situation lie 0.4 mm apart and all miss the peg. With it, they lie 3.1 mm apart, and one of them reaches the peg."/></p>

One could add random noise to the motion itself, but then the hand shakes and the task fails. SOE adds the noise in another place. The policy first turns what it sees into a list of numbers, the features $c$, and then computes the motion from them. SOE trains a second, small network next to it, which compresses these features to 16 numbers $z$ and keeps only what matters for the motion (a *variational information bottleneck*). The noise is added to $z$, and the result is turned back into features. The policy then plans as if the scene looked slightly different, so the motion changes but remains smooth and sensible. The ten motions now differ by 3.1 mm.

<details>
<summary>The same in formulas</summary>

```math
z = \mu_\theta(c) + \alpha\,\sigma_\theta(c)\,\varepsilon, \qquad \tilde a = D\big(q_\varphi(z)\big), \qquad
\min_{\theta,\varphi}\; \mathcal L_{\text{act}}(\tilde a) + \beta\, D_{\mathrm{KL}}\big(p_\theta(z \mid c)\,\Vert\,\mathcal N(0, I)\big)
```

$D$ is the part of the policy that computes the motion, $\varepsilon$ is random noise, and $\alpha = 2$ sets how strongly the robot explores. The first loss makes the 16 numbers sufficient for the motion, and the second one limits how much information they carry. The policy itself is not changed.

</details>

We reproduced SOE with its published settings and four trainings per result. In one round, the policy acts in 100 scenes, retries every failure five times with this exploration switched on, and is trained again. After 20 demonstrations on Square, this raised the success rate from 15 to 22 %, while a round with plain retries raised it from 16 to 17 %. On Transport it was 38 to 54 % with SOE and 40 to 51 % with plain retries.

We kept SOE's policies, its settings and its way to explore. What we changed is the test. SOE's public code tests a policy in the same 100 scenes in which it has practised. There the gain on Square looks like 16.5 points, but in scenes that the policy has never seen it is 7.0 points. We therefore always test in new scenes.

## Our idea: go back to the mistake and change one second

### Motivation

SOE repeats a failed scene from the beginning and explores in every step. When we looked at failed attempts, however, large parts of what the robot did were fine. It moved to the nut, picked it up and carried it to the peg. Only one part went wrong, for example the grasp, and because of it the nut did not get onto the peg at the end. If the robot starts over, it has to repeat all the parts that already worked, and the exploration can spoil them.

If the mistake is limited to one moment, the repair should be, too. So we go back to this moment, let the robot explore for one second, and then leave the rest of the attempt to the policy. The parts before the mistake stay as they were, and we also learn in which second the attempt was decided.

### Finding the second

A mistake is often made long before one can see it. We therefore find it by trying. In the simulator, the complete state of the robot and the objects can be saved at every step and restored later. For each failed attempt we do the following:

1. We put the robot back to one moment of the failed attempt after the other.
2. From each of these moments, the policy finishes the attempt by itself, without exploration. This is repeated many times with new random numbers.
3. We count how many of these tries work. As long as some of them do, the attempt can still be saved. From some second on, almost none of them work, no matter how often the policy tries. By then the mistake has been made. We call this second the *point of no return*.

<p align="center"><img src="docs/assets/moment.png" width="100%" alt="Our idea on one failure. (a) Four pictures of the failed attempt: the hand grips the nut, carries it, sets it down on the edge of the peg, and the nut tips over. Below, a bar for each of the 20 seconds shows how many of ten new tries work from there: 8, 9, 9, 8, 6, 6 and 3 from the seconds 0 to 6, and none from second 7 on. With one changed second at second 7, 8 of ten tries work. (b) Failures that were decided on the way and could be rescued from there on: on Square 2 of 17 when the policy tries again and 10 with one changed second, on Transport 12 and 38 of 49. (c) Tries that work with new noise and with the stored noise: in the same state on Square 40 and 74 per cent and on Transport 33 and 54 per cent, in a similar state of another failure on Transport 33 and 36 per cent."/></p>

Part (a) of the figure shows an example. The robot picks up the nut and carries it to the peg, but there the nut comes down on the edge of the peg and lies at an angle. The robot keeps pushing until the nut tips over. If the policy starts again from one of the seconds 0 to 6, between 3 and 9 of ten tries still work. From second 7 on, none of them does. In [the demo](https://jerryplain.github.io/ExploreToImprove/#idea) one can watch all of these tries for this failure and two others.

### Changing it

The robot goes back to the point of no return once more. For one second, which is 20 actions, it explores in the way of SOE. Then the exploration is switched off, and the policy finishes the attempt as usual. In the example, 8 of ten tries now put the nut on the peg.

We tested this on 144 failures of the policies that were trained on 20 demonstrations. In 66 of them, the attempt was still open at the start and was decided on the way. The other 78 were lost from the first second. A failure counts as rescued if at least one of the tries from its point of no return on works. One changed second rescued 48 of the 66 failures, and trying again without a change rescued 14:

| Failures that were decided on the way | Square | Transport |
|---|:---:|:---:|
| number of failures | 17 | 49 |
| rescued if the policy just tries again from there | 2 | 12 |
| **rescued if one second is changed there** | **10** | **38** |

One changed second is thus often enough where the policy alone is stuck. Exploring from there to the end of the attempt does not work better. With the small policy of the demo, which was trained on 30 demonstrations and sees positions instead of images, the difference is smaller. There, 37 of 54 failures were decided on the way. One changed second rescued 22 of them, and trying again rescued 13. The three failures in the demo were chosen because they show the idea clearly.

The idea has a limit. On Square, 66 of the 83 failures were lost from the very first second, which means that the policy can hardly solve these scenes at all. Here one changed second rescued only 3 of 66. On Transport, which is a longer task, this was the case for only 12 of 61 failures.

### Storing a rescue as a skill

There was a second part of the idea. A rescue could be stored as a small skill, that is the situation together with the noise that saved it, and used again when the robot gets into a similar situation. We tested this, and it did not help. If the robot is put back into exactly the same state, the stored noise works much more often than new noise, with 74 against 40 % on Square and 54 against 33 % on Transport. A rescue is therefore not just luck. In a similar moment of another failure, however, the stored noise was no better than new noise (36 against 33 % on Transport). We also trained networks to predict which noise will work and when to step in, and neither was reliable enough to be of use.

Finding the second needs a simulator and many tries, on average 171 for each failure on Square and 252 on Transport. We used it to understand the failures, and not as a cheaper way to collect training data. Whether a policy improves more if it is trained on rescues with one changed second has not been tested yet.

## When exploration helps

SOE explores in every retry and in every step. We compared this with plain retries for policies with more training data, 300 demonstrations on Transport and 30 on Square. The Square part of this section uses a small policy that runs on a CPU, so that everybody can repeat it.

<p align="center"><img src="docs/assets/explore.png" width="100%" alt="When exploration helps. (a) Share of the retries that work, from the hardest failures on the left to the easiest on the right. On Transport, plain retries reach 33, 40, 62 and 71 per cent, exploration in every other step 48, 53, 50 and 59. On Square the lines cross in the same way. (b) All failures on Transport together: plain retries 48 per cent, exploration in every step 31, the same without noise 34, exploration in every other step 52."/></p>

**Exploration helps in hard scenes and does harm in easy ones.** In the figure, the failures are sorted by how often plain retries solve them. On the hardest failures on Transport, 33 % of the plain retries work, and 48 % of the retries with exploration. On the easiest failures it is the other way round, with 71 and 59 %. The two lines cross where about half of the plain retries work. We found this only after the experiment, so we tested it again on Square with new tries and a rule that was fixed beforehand. There, too, exploration helps in the hard scenes and not in the easy ones. In scenes where ten plain retries had all failed, 4 % of further plain retries worked, and 13 % of the retries with exploration.

**The robot should explore in every other step.** With exploration in every step, only 31 % of all retries on Transport worked, compared with 48 % of the plain retries. The noise is not the reason, because the result is almost as low without it. The reason is the second network. While it is switched on, the policy works with features that were compressed to 16 numbers and restored again, and the small errors of this add up over the attempt. If the exploration is switched on only in every other step, this does not happen.

**The policy also learns more from it.** On Square, we ran one round with plain retries and one round with exploration in every other step, for the same failures and with the same number of tries. This was repeated ten times with different demonstrations, scenes and trainings. With exploration, one round raised the success rate by 11.1 points on average, and with plain retries by 7.7 points. The difference of 3.4 points has a 95 % confidence interval from 0.5 to 6.2.

<p align="center"><img src="docs/assets/learn.png" width="100%" alt="One round with plain retries and one round with exploration in every other step, on Square. (a) After ten retries, 69 per cent of the failures are solved with plain retries and 76 per cent with exploration. (b) The success rate rises from 58 to 66 per cent with plain retries and to 69 per cent with exploration. Every repetition is drawn as a line. (c) Scenes that are never solved in two attempts: 22 per cent after plain retries and 17 per cent after exploration."/></p>

## Choosing the training data

The successful retries are enough. We tried two ways to improve the training data further, and neither of them helped:

- **A verifier.** This is a small network that has learned from earlier episodes which motions lead to success ([UF-OPS](https://arxiv.org/abs/2603.10282)). The policy samples ten motions, and the verifier picks the best one. With it, 56 % of the retries on Transport work instead of 48 %. The policy that is trained on these retries is not measurably better, though (+2.2 points on Square and +1.0 on Transport, both within the margin of error), because after ten attempts plain retries have solved nearly the same scenes. While the robot is acting, the verifier does help, by 7 to 11 points.
- **Credit for the good parts of failures.** A failed attempt also contains parts that went well. We let a second network mark the parts that brought the robot closer to success and trained the policy on those, too. The success rate became 6 points lower.

For comparison, we measured what demonstrations by a person would have brought in the same scenes. This was done on Square with the small policy. Training on about 50 of its own successful retries raised the success rate from 58 to 66 %. With a person's demonstrations of the same 50 scenes, it rose to 79 %. Practising thus gives a little more than a third of the improvement, and nobody has to steer the robot for it.

<details>
<summary><b>All comparisons with their confidence intervals</b></summary>
<br>

<p align="center"><img src="docs/assets/ideas.png" width="100%" alt="All comparisons as points with 95 per cent confidence intervals. The same numbers are in the table below."/></p>

| Compared | Task | Difference in points | 95 % interval |
|---|---|:---:|:---:|
| *Retrying* | | | |
| One round of plain retries, compared with the policy before | Square | **+9.7** | +5.6 to +13.8 |
|  | Transport | **+14.5** | +10.1 to +18.9 |
| The second round, compared with the first | Square | +2.0 | −0.6 to +4.6 |
| The third round, compared with the second | Square | +0.4 | −1.7 to +2.5 |
| *Exploring* | | | |
| One round with SOE, after 20 demonstrations, compared with plain retries | Square | **+5.0** | +2.2 to +7.7 |
|  | Transport | +2.7 | −0.5 to +5.8 |
| Retries with SOE in every step, compared with plain retries | Transport | **−16.9** | −21.8 to −12.1 |
| Retries with SOE in every other step, compared with plain retries | Transport | +4.0 | −0.2 to +8.2 |
| The same, only in the hardest scenes, compared with plain retries | Transport | **+15.3** | +6.9 to +23.4 |
|  | Square (CPU) | **+8.8** | +2.6 to +15.0 |
| One round with SOE in every other step, compared with plain retries | Square (CPU) | **+3.4** | +0.5 to +6.2 |
| *Our idea: changing one second* | | | |
| One changed second, compared with the policy alone from there | Square | **+3.6** | +1.1 to +6.5 |
|  | Transport | **+13.3** | +9.6 to +16.9 |
| Its noise stored and used again there, compared with new exploration there | Square | **+39.6** | +29.0 to +50.5 |
|  | Transport | **+21.0** | +15.8 to +26.4 |
| Its noise used in a similar failure, compared with new exploration there | Transport | +0.2 | −11.5 to +12.5 |
| *Choosing the training data* | | | |
| Retries that a verifier has guided, compared with plain retries | Square | +2.2 | −1.7 to +5.9 |
|  | Transport | +1.0 | −3.2 to +5.2 |
| Also the good parts of failed attempts, compared with plain retries | Square | **−6.0** | −9.5 to −2.6 |
| The verifier while the robot acts, compared with the policy alone | Square | **+7.2** | +3.0 to +11.3 |
|  | Transport | **+11.3** | +7.3 to +15.4 |

Bold: the whole 95 % interval lies on one side of zero. Every difference is first computed for each scene or failure and then averaged, so it can differ from the difference between two percentages in the text.

</details>

## How we would set up self-improvement

1. Let the policy sample ten motions for the same situation and see how much they differ. After 20 demonstrations they differed by 0.4 mm, and exploration was useful from the start. After 300 demonstrations they differed by 1.3 mm, and exploring in every step did harm.
2. Retry every failed scene from its start, up to ten times. This alone brought 10 to 15 points in the first round.
3. In scenes where fewer than half of the retries work, switch on exploration in every other step.
4. Add the successful retries to the demonstrations and train the policy again. A verifier or credit for failures is not needed for this.
5. Test in scenes in which the policy has not practised, several times each. If the scenes that it never solves do not become fewer, further rounds will bring little, and new demonstrations are the better choice.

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

All numbers in this text and in the figures are computed from the tables in `study/tables`:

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

<p align="center"><img src="docs/assets/sources.png" width="100%" alt="Where better attempts can come from. The policy's own samples: ten motions for the same situation, of which one may work. Exploration close to the policy: noise inside the policy makes them differ more. A person or a planner: a demonstration that the policy would not find."/></p>

- **The policy's own samples.** [RoboCat](https://arxiv.org/abs/2306.11706) and [SOAR](https://arxiv.org/abs/2407.20635) learn from attempts that worked. [UF-OPS](https://arxiv.org/abs/2603.10282) and [V-GPS](https://arxiv.org/abs/2410.13816) choose or steer the motions with a learned network. [Bellman-Guided Retrials](https://arxiv.org/abs/2406.15917) notice a failure while it happens and try something else.
- **Exploration close to the policy.** [SIME](https://arxiv.org/abs/2505.01396) and [SOE](https://arxiv.org/abs/2509.19292) add noise inside the policy. [ReGuide](https://arxiv.org/abs/2606.28939) and [FAR](https://arxiv.org/abs/2607.01111) learn from guided rescues and retries. [DPPO](https://arxiv.org/abs/2409.00588), [ResiP](https://arxiv.org/abs/2407.16677), [DSRL](https://arxiv.org/abs/2506.15799) and [π*₀.₆](https://arxiv.org/abs/2511.14759) use reinforcement learning.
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
