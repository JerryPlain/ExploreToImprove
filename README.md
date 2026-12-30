<div align="center">

# ExploreToImprove

**Targeted Exploration for Robot Policy Self-Improvement**

[![Python](https://img.shields.io/badge/python-3.10%20to%203.12-3776AB?logo=python&logoColor=white)](#run-it)
[![Tasks](https://img.shields.io/badge/tasks-RoboMimic-6f42c1)](https://robomimic.github.io)
[![Policy](https://img.shields.io/badge/policy-diffusion%20%7C%20flow%20matching-d98e04)](#the-starting-point-soe)
[![Tests](https://github.com/JerryPlain/ExploreToImprove/actions/workflows/ci.yml/badge.svg)](https://github.com/JerryPlain/ExploreToImprove/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<a href="https://jerryplain.github.io/ExploreToImprove/"><img src="docs/assets/film.webp" width="100%" alt="From the explained film. A robot arm tries to put a nut on a peg, fails, and tries again. In one hard scene of Square, 2 of 10 tries work when the policy tries again, and 9 of 10 when it explores. A chart goes from the hardest failures to the easiest: trying again works more and more often, exploring about equally often, and the lines cross. Then four ideas for the lessons: trying again brings 59 to 69 per cent on Square and 54 to 69 on Transport; compared with it, a judge brings 2 and 1 points, credit for the good parts of failures takes 6, and exploring in every other step brings 3: one round 11 instead of 8 points, and 17 instead of 22 per cent of the new scenes are never solved. The end says: self-improvement runs on variety that works. Try again first. Explore where it keeps failing. Stop when it only repeats itself."></a>

**[Watch ten tries in the same scene, live](https://jerryplain.github.io/ExploreToImprove/)** · **[See it explained, 3:49 min](https://jerryplain.github.io/ExploreToImprove/#video)** · **[Every rule, table and number](study/README.md)** · **[The code of the study](study/code/README.md)**

</div>

## The question

A robot policy learns from demonstrations, and for every one of them somebody has to steer the robot. Its own attempts cost only time, but the failed ones are thrown away. So:

> **Can a robot policy improve itself from its own attempts? And how should each step of that be done?**

The methods for this share one loop: the policy tries, what works is kept, and a new policy learns from it. One of them is [SOE](https://arxiv.org/abs/2509.19292) (2025), and this project began with it.
We ran it again, took it apart, and tried an idea of our own and others at every step of the loop, always against the simplest thing one could do instead.
The two tasks come from the benchmark [RoboMimic](https://robomimic.github.io) and are simulated: in **Square**, one arm puts a nut on a peg, and in **Transport**, two arms hand over a hammer.

**The answer in short.** If a policy only repeats itself, it learns nothing new. The loop runs on **variety that works**: tries that differ, and some that succeed. Trying again gives it for free. Exploring adds to it, but only if it is **targeted**: at the failures where trying again rarely works, and not in every step.
Then up to three times as many tries work, and the policy learns more: one round brings 11 instead of 8 points, and fewer scenes are left that it never solves.
Practice uses the variety up, so it is time to stop when all tries look alike.

| Step of the loop | What to do | What we measured |
|---|---|---|
| **Try** | Just try again first. A diffusion policy starts from random numbers, so trying again is exploring, too. | one round: from 59 to 69 % on Square, from 54 to 69 % on Transport |
| **Explore** | Where fewer than about half of its own tries work, and only in every other step. Such rescues also teach more. | on the hardest failures, 48 instead of 33 % of the tries work on Transport, and 13 instead of 4 % on Square; learning from it brings +11.1 instead of +7.7 points (Square); on the easiest failures it does harm (59 instead of 71 % on Transport), and so does exploring in every step (31 instead of 48 % of all) |
| **Go back** | Change one second of a failure. That is enough. But it only helps where it was found, so the robot has to learn from it by training. | where the policy alone is stuck (0.4 and 2.3 % of its tries work), 6 and 19 % work; in a similar failure +0.2 points |
| **Learn** | From what worked, without a judge and without credit for failures. | a judge that picks the plans: +2 and +1 points, not sure; credit for the good parts of failures: −6 |
| **Repeat** | Stop when the tries become alike. | second round +2.0 points, third +0.4, while the plans for the same moment move from 2.5 to 1.0 mm apart |
| **Test** | In scenes in which it has not practised. | SOE's gain on Square looks like 16.5 points in the practised scenes, and is 7.0 in new ones |

## Three places where variety that works comes from

The methods for self-improvement differ in which of them they use.

<p align="center"><img src="docs/assets/sources.png" width="100%" alt="(a) From its own plans: a diffusion policy starts from random numbers, so its plans differ. The first round of trying again brings 10 to 15 points, then little, for ten plans for the same moment lie 2.5 mm apart before practice and 1.0 mm after three rounds. (b) From close to them: with few lessons all its plans are alike, 0.4 mm apart, and with SOE 3.1 mm. That brings 5 points more than trying again after 20 demonstrations, and does harm after 300. (c) From outside: a person solves the scene. One round in the same scenes brings 8 points with its own successes, and 21 with a person's."/></p>

<sub>The map of this project. Gray: plans of the policy itself. Blue: plans that work. Gold: a person's way. A *plan* is what the policy wants to do in the next second.</sub>

## The starting point: SOE

**Why it is needed.** A policy that has seen 20 demonstrations does nearly the same every time: on Transport, ten plans for the same moment lie 0.4 mm apart. After a failure, four of five new tries fail as well, and on Square 19 of 20. So there is little to learn from.
Random noise on the hand would make the tries differ, but a shaking hand solves nothing.

<p align="center"><img src="docs/assets/soe.png" width="100%" alt="(a) The loop of self-improvement: the policy tries 100 scenes once, explores in five more tries for each failure, the successes join the 20 demonstrations, and the policy is trained again. (b) SOE's second path: beside the way from what the policy sees, o, through the encoder E and the features c to the action decoder D, the features are squeezed into 16 numbers z, moved by noise, and unfolded again. (c) Ten plans for the same moment lie 0.4 mm apart and all miss the peg; with SOE they lie 3.1 mm apart and one hits."/></p>

**How it explores.** SOE does not change what the hand does, but what the policy thinks it sees. A second path squeezes the features $c$ of the scene into 16 numbers $z$. It learns to act from them (first loss),
and pays for every bit they carry (second loss, a *variational information bottleneck*). So only what matters for the action gets through, and noise on $z$ leads to another plan that makes sense:

```math
z = \mu_\theta(c) + \alpha\,\sigma_\theta(c)\,\varepsilon, \qquad \tilde a = D\big(q_\varphi(z)\big), \qquad
\min_{\theta,\varphi}\; \mathcal L_{\text{act}}(\tilde a) + \beta\, D_{\mathrm{KL}}\big(p_\theta(z \mid c)\,\Vert\,\mathcal N(0, I)\big)
```

**How it learns.** The policy acts in 100 scenes and tries every failure five more times, exploring in every step. What works joins the demonstrations, and a new policy learns from all of them. This is *self-imitation*, the plainest kind of reinforcement learning.

| What we took from SOE | What we changed | Why |
|---|---|---|
| the loop, and the policies with their settings | the test: 200 scenes in which no policy has practised | SOE's public code tests in the 100 practised scenes, and that flatters the gain |
| the exploration | every moment of an attempt can be saved and loaded again, exactly | to go back into the middle of a failure |
| its two rivals: plain retries, and [SIME](https://arxiv.org/abs/2505.01396) | plain retries get as many tries as every cleverer idea | they turned out to be the hardest rival |
| | what counts as a success was written down before each run | so that the answer cannot follow the hope |

**What came out when we ran it again.** One round after 20 demonstrations, four trainings each: on Square, SOE rises from 15 to 22 % and plain retries from 16 to 17 %. On Transport, SOE rises from 38 to 54 % and plain retries from 40 to 51 %.

## What we found

### 1. Trying again is exploring, too

A diffusion policy turns random numbers into a plan. Other numbers, another plan. So a policy that has failed can just try again, up to ten times, and learn from the tries that worked.
After 60 demonstrations on Square, one such round brings **9.7 points** [5.6, 13.8], and after 300 on Transport **14.5 points** [10.1, 18.9]. It needs no second path, no judge and no saved moments. Every cleverer idea has to beat this first.

### 2. Explore where fewer than half of its own tries work

<p align="center"><img src="docs/assets/explore.png" width="100%" alt="(a) How many new tries work, from the hardest failures on the left to the easiest on the right. Transport: by itself 33, 40, 62 and 71 per cent; exploring in every other step 48, 53, 50 and 59; exploring in every step 28, 31, 32 and 35. Square on a CPU: by itself 4, 25, 39 and 57 per cent; exploring in every other step 13, 32, 45 and 51; in every step 11, 20, 26 and 32. (b) All these failures on Transport together: by itself 48 per cent, exploring in every step 31, the same without noise 34, exploring in every other step 52."/></p>

<sub>(a) Transport: 131 failures, sorted by ten other retries. Square (CPU) is the part that you can run yourself, with a smaller policy. Bands are 95 % intervals. (b) All of these failures on Transport together. A coarser split of the failures was fixed beforehand, this one was made afterwards.</sub>

**Exploring has a success rate of its own.** On Transport, 48 to 59 % of its tries work, whatever the failure. Trying again depends on the failure: 33 % work on the hardest ones, and 71 % on the easiest. So the lines cross, at 5.7 of ten tries [5.0, 6.6].
Left of the crossing, exploring finds what the policy alone does not: +15 points on the hardest failures [7, 23]. Right of it, it spoils what would have worked: −12 on the easiest [−20, −4].
And since it helps where help is needed, more failures are rescued with the same number of tries: within three, 88 % instead of 82 %.

**Every other step, not every step.** SOE explores in every step. After 20 demonstrations, when all plans are alike, this beats plain retries, by 5.0 points on Square [2.2, 7.7]. (On Transport the lead of 2.7 is not sure.) After 300 it does harm: 31 % of the retries work instead of 48 %.
The noise is not to blame, for without it the loss is nearly as large. The policy then acts on a copy of the scene, rebuilt from 16 numbers, and this copy is a little blurred. One step with it is harmless, many in a row lead the hand astray. With the policy itself in every other step, the harm is gone, and the use stays.

**It held a second time.** We had found this border only after the study. So we fixed a rule and made new tries, on Square and a CPU, in ten repetitions. Where ten retries had all failed, 4 % of the policy's own new tries work, and 13 % with exploring in every other step: three times as many, +8.8 points [2.6, 15.0]. Exploring in every step does harm here, too, over all failures by 8.8 points [4.5, 13.2]. And the lines cross at the same place, where about half of the policy's own tries work.

**And the policy learns more from it.** On Square, only 31 % of the policy's own new tries work on its failures, so here it should explore. We let it practise in both ways, on the same failures and with as many tries.

<p align="center"><img src="docs/assets/learn.png" width="100%" alt="Practice by trying again, and practice with exploring in every other step, on Square and a CPU. (a) Failures rescued: both begin with 30 per cent after one try; after ten tries it is 69 per cent by trying again and 76 with exploring. (b) Success in new scenes: 58 per cent before, 66 after a round of trying again, 69 after a round of exploring; every repetition is a line, and eight of ten rise from the second to the third. (c) Scenes that are never solved in two tries: 22 per cent after trying again, 17 after exploring."/></p>

<sub>Ten repetitions, each with other demonstrations, scenes and trainings. Exploring is in every other step, from the first retry on. What works joins the same 30 demonstrations, and a new policy learns from it. The bands in (a) and the thick lines in (b) and (c) are 95 % intervals. (b) and (c): 300 new scenes, two tries each; *before*, one try.</sub>

With exploring, one round brings **11.1 points instead of 7.7**, 3.4 points more [0.5, 6.2]. The rule for this was fixed before the runs. And fewer of the new scenes are never solved, 17 instead of 22 % (−4.7 points [−7.4, −2.0]), while those that are always solved hardly change.
So trying again makes a policy surer of what it can already do. Exploring teaches it something new.

### 3. One changed second is enough, but it only helps where it was found

This was our own idea. SOE disturbs a whole attempt, but most mistakes are made in one moment. So we went back into the middle of a failure, explored for one second only, and left the rest to the policy.
That keeps what already works, and it shows where the mistake was made. The rescue would then be stored as a **skill**: used at once in similar failures (learning fast), and built into the policy later (learning slowly).

<p align="center"><img src="docs/assets/rescue.png" width="100%" alt="(a) Five pictures each of two attempts at Square. Above, as it was: the hand grasps the nut, carries it to the peg, and the nut tips over. Below, with other actions in second 2 to 3: the grasp looks almost the same, but the nut slides down the peg. (b) Failures that are saved from their middle: by going back and trying again 16 per cent on Square and 69 on Transport, with one changed second 22 and 89. (c) How often a new try and the same rescue again work: on Square 40 against 87 per cent, on Transport 33 against 66."/></p>

<sub>(a) One failure on Square and its rescue. The mistake is made in the grasp, long before it is seen. (b) Of 83 failures on Square and 61 on Transport; both ways have the same moments and the same number of tries. (c) At the moments where a rescue was found. Lines are 95 % intervals.</sub>

**The first half worked.** From some moment on, a failure is lost for the policy alone: only 0.4 % of its tries from there work on Square, and 2.3 % on Transport. With one changed second, 6 and 19 % work, about as many as with exploring to the end.
And the same rescue works again. So it is a skill, and not luck.

**The second half did not.** A rescue belongs to its place, and nobody can look it up:

| Idea | What happened |
|---|---|
| Use it in the most similar moment of another failure | no better than a random try: +0.2 points [−11.5, +12.5] |
| Let a network predict which rescue will work | hardly better than guessing: AUC 0.53 [0.49, 0.56], where 0.5 is guessing |
| Let a network say when it is time to step in | worse than looking at the clock, by 26 steps [4, 51] |

So the fast way is closed. The robot has to *learn* from a rescue by training, as from a demonstration. That makes the next question the important one: which tries should it learn from?

### 4. What works is lesson enough

Exploring makes better lessons, because it finds more that works. Two other ideas did not.

**A judge.** A *verifier* is a small network that has learned from the policy's own episodes which plans lead to success ([UF-OPS](https://arxiv.org/abs/2603.10282)). When it picks the best of ten plans at every step, 56 % of the retries work instead of 48 %.
Yet the policy that learns from them is not surely better: +2.2 points on Square [−1.7, +5.9] and +1.0 on Transport [−3.2, +5.2]. After ten tries, plain retries have rescued nearly the same scenes: of 131 failures, only 6 were left to the judge alone.
(While the robot acts, the judge does help, by 7 to 11 points. But it needs seven times as much simulation as the retries.)

**Credit.** A failed attempt is not bad from start to end. So a *value model* marked the steps that brought it closer to success, and the policy learned those, too. That made it 6.0 points worse [−9.5, −2.6]. What looks good in a failure may still be what led to it.

### 5. Practice uses up what it lives on

<p align="center"><img src="docs/assets/practice.png" width="100%" alt="(a) How many of 200 test scenes are never and always solved in five tries. On Square, never: 11 per cent before, 12 after three rounds; always: 22 before, then 44, 51 and 53. On Transport, never: 8 before and 1 after one round; always: 11 before, 26 after. (b) Success on Square: 59 per cent before, then 71, 73 and 74, while ten plans for the same moment lie 2.5, 1.5, 1.1 and 1.0 mm apart. (c) The yardstick: one round in the same scenes brings 58 per cent to 66 with the policy's own solutions, and to 79 with a person's."/></p>

<sub>(a) 200 test scenes, five tries each. (b) Three rounds; in each, a verifier picked the plans of the retries. Without it, the first round brings about as much. (c) Ten repetitions on a CPU, each with other demonstrations, other scenes and other trainings. Every gray line is one of them.</sub>

The first round brings much, the second little, the third nothing. The reason is in the tries: what the policy learns from its own successes is to do again what worked. The scenes that it solves in all of five tries grow from 22 to 53 %.
Those that it never solves stay: 11 % before, 12 % after. And its plans for the same moment move closer together, from 2.5 to 1.0 mm. It gets surer, but not more able, and soon there is nothing left to choose from.
(On Transport, the few scenes that it never solved nearly vanish after one round, from 8 to 1 %.)

**What is such a round worth?** The yardstick is a person who solves the same scenes. RoboMimic has such solutions for Square, so we could compare them (on a CPU, ten repetitions). The policy has seen 30 demonstrations, practises in 170 other scenes, and learns from about 50 failures that it has rescued itself.
That brings it from 58 to 66 %, by 7.5 points [5.9, 9.1]. With the person's solutions of the same 50 scenes instead, it reaches 79 %. So a round of its own brings a little more than a third of what as many demonstrations bring, and nobody has to steer the robot for it. (With exploring, which rescues a few more scenes, it is about half.)
What the two do to the plans is the opposite. For the same moment, ten plans lie 6.2 mm apart at first. After its own solutions it is 5.3 mm, after the person's 7.6 mm. Its own lessons make the policy narrower, lessons from outside make it wider.

### Every idea at a glance

<p align="center"><img src="docs/assets/ideas.png" width="100%" alt="Every idea with its gain in points of success and a 95 per cent interval, by the steps of the loop. The same numbers are in the table below."/></p>

<details>
<summary><b>The same as a table, with the intervals</b></summary>
<br>

| | Idea | Compared with | Task | Points [95 % interval] |
|---|---|---|---|---|
| **Try again** | One round of plain retries | the policy before | Square | **+9.7 [+5.6, +13.8]** |
|  |  |  | Transport | **+14.5 [+10.1, +18.9]** |
|  | The second round | the first | Square | +2.0 [−0.6, +4.6] |
|  | The third round | the second | Square | +0.4 [−1.7, +2.5] |
| **Explore** | One round with SOE, after 20 demonstrations | plain retries | Square | **+5.0 [+2.2, +7.7]** |
|  |  |  | Transport | +2.7 [−0.5, +5.8] |
|  | SOE in every step, after 300 | plain retries | Transport | **−16.9 [−21.8, −12.1]** |
|  | SOE in every other step, after 300 | plain retries | Transport | +4.0 [−0.2, +8.2] |
|  | The same, only in the hardest failures | plain retries | Transport | **+15.3 [+6.9, +23.4]** |
|  |  |  | Square (CPU) | **+8.8 [+2.6, +15.0]** |
|  | One round with SOE in every other step | plain retries | Square (CPU) | **+3.4 [+0.5, +6.2]** |
|  | SOE for one second of a failure | the policy alone | Square | **+3.6 [+1.1, +6.5]** |
|  |  |  | Transport | **+13.3 [+9.6, +16.9]** |
| **Keep a rescue as a skill** | In the same place | a new random try there | Square | **+52.8 [+42.4, +63.2]** |
|  |  |  | Transport | **+32.7 [+26.8, +38.8]** |
|  | In a failure that looks alike | a new random try there | Transport | +0.2 [−11.5, +12.5] |
| **Judge** | Lessons from retries that it has steered | plain retries | Square | +2.2 [−1.7, +5.9] |
|  |  |  | Transport | +1.0 [−3.2, +5.2] |
|  | Lessons from the good parts of failures, too | plain retries | Square | **−6.0 [−9.5, −2.6]** |
|  | It picks the best of ten plans while the robot acts | the policy alone | Square | **+7.2 [+3.0, +11.3]** |
|  |  |  | Transport | **+11.3 [+7.3, +15.4]** |

Bold: the whole interval is on one side of zero.

</details>

## How to let a policy improve itself

What we would do with a policy that still fails, in this order:

1. **See how much it varies.** Let it plan ten times for the same moment. After 20 demonstrations the plans lay 0.4 mm apart, and exploring was the better start. After 300 they lay 1.3 mm apart, and exploring in every step did harm.
2. **Try again first.** Every failure from its start, up to ten times. This alone brought 10 to 15 points. It needs no saved moments, so it can also be done with a real robot, if somebody puts the scene back.
3. **Explore where that rarely works.** If fewer than half of its tries work, explore in every other step. That rescues more, and the policy learns more from it. If most of its tries work, let the policy do it alone.
4. **Learn from what worked.** Add the successes to the demonstrations and train again.
5. **Test in new scenes, and stop in time.** Try each test scene five times. When the scenes that it *never* solves do not get fewer, more practice only makes it surer.

## Run it

| Folder | What is in it |
|---|---|
| [`study/code`](study/code/README.md) | the code with which the study was done: policies with SOE's settings and its exploration, going back into failures, stored rescues, the verifier, rounds of practice, credit |
| [`study/tables`](study/README.md) | the outcome of every attempt, and next to them the questions and the rules |
| `src/explore_to_improve` | the same loop, small enough for a CPU |

**Square on a CPU.** This part needs no GPU: a small policy that sees positions instead of images, SOE's exploration, and a simulator that can go back to any moment.

```bash
git clone https://github.com/JerryPlain/ExploreToImprove.git && cd ExploreToImprove
pip install torch --index-url https://download.pytorch.org/whl/cpu    # only if there is no PyTorch yet
pip install -e ".[dev]"
sudo apt install libgl1    # only on a server without a display: OpenCV, which robosuite brings along, asks for it

# 200 demonstrations by one person, 53 MB
curl -LO http://downloads.cs.stanford.edu/downloads/rt_benchmark/square/ph/low_dim_v141.hdf5

# to see it run: under ten minutes, too short to say anything
python scripts/improve_square.py low_dim_v141.hdf5 --quick

# one repetition: about half an hour on four cores
python scripts/improve_square.py low_dim_v141.hdf5
```

One repetition trains a policy with 30 demonstrations, lets it try its failures again, trains it with what worked, and tests it in 300 new scenes. All ten, and the two questions that follow from them, take about four hours on 16 cores:

```bash
python scripts/improve_square.py low_dim_v141.hdf5 --seeds 0-9 --jobs 4 --keep    # practice, and the yardstick
python scripts/explain_square.py low_dim_v141.hdf5 --seeds 0-9 --jobs 4           # when is exploring worth it?
python scripts/practise_exploring.py low_dim_v141.hdf5 --seeds 0-9 --jobs 4       # does a policy learn more from it?
```

**The numbers of the study.** Every number in this text and in the figures is computed from the tables with the outcome of each attempt:

```bash
python scripts/study_report.py    # a few seconds, needs only numpy
pytest -q
```

**The study itself.** Its [README](study/code/README.md) says how to set it up, and which script answers which question. It needs a GPU; one round of practice took about 35 hours on one A40.

## Use it with your own robot

`attempts.py`, `practice.py`, `rescue.py` and `explore.py` know nothing about nuts and pegs. They need two things:

| | must have | |
|---|---|---|
| **a world** | `steps`, `chunk` | actions in an episode, and how many are planned at once |
| | `observe(states)` | what the policy sees |
| | `run(states, plans)` | carries the plans out and returns the states after each action |
| | `solved(states)` | which states are a success |
| **a policy** | `plan(seen, noise)`, `size` | random numbers in, a plan out: diffusion, flow matching, or anything else that can plan differently a second time |

```python
from explore_to_improve.attempts import go_on
from explore_to_improve.policy import train
from explore_to_improve.practice import try_again

paths, solved = go_on(world, policy, scenes, 0, rng)  # one try in each scene
rescued, used = try_again(world, policy, scenes[~solved], 10, rng)  # each failure again, up to ten times
better = train(world, lessons + list(rescued.values()), seed=0)  # learn from everything
again, solved = go_on(world, policy, paths[:, 60], 6, rng)  # or go on from step 60, the start of the seventh plan
```

[tests/test_practice.py](tests/test_practice.py) has the smallest world there can be, in twenty lines. A state is one row of numbers from which the simulation goes on exactly as before. That is worth a [test of its own](tests/test_square.py):
if going back is not exact, a "rescue" may only be an error of the simulation. For Square, MuJoCo's own state is not enough, and [square.py](src/explore_to_improve/square.py) says what else belongs to it.

## What this does not say

- **Everything is simulated.** Going back into the middle of a failure only works in a simulator. Practice from the start does not need it.
- **Two tasks.** Both move one object with a gripper. Where a robot fails for other reasons, the answer may be another one.
- **Most policies of the study were trained once or three times.** Its intervals cover the choice of scenes, not the luck of training. The reproduction of SOE (four trainings) and the experiments on a CPU (ten) do better.
- **That a policy learns more with exploring was measured once:** on Square, with a small policy, in ten repetitions. The lead of 3.4 points may also be as small as half a point.
- **One fault in the data was found afterwards.** On Transport, the first action of most demonstrations carries a wrong orientation of one hand. Only the policies with 300 demonstrations have learned from it, all of them alike ([more](study/README.md#what-was-run)).
- **Cleverer methods may still win elsewhere.** Tested were simple versions: SOE as published, a verifier that picks the best of ten plans, and credit from a value model. Fine-tuning with reinforcement learning was not tested.

## Related work

| Where the variety comes from | |
|---|---|
| **its own plans** | [RoboCat](https://arxiv.org/abs/2306.11706) and [SOAR](https://arxiv.org/abs/2407.20635) learn from attempts that worked; [UF-OPS](https://arxiv.org/abs/2603.10282) and [V-GPS](https://arxiv.org/abs/2410.13816) pick or steer plans with a learned judge; [Bellman-Guided Retrials](https://arxiv.org/abs/2406.15917) notice a failure while it happens and try something else |
| **close to them** | [SIME](https://arxiv.org/abs/2505.01396) and [SOE](https://arxiv.org/abs/2509.19292) explore; [ReGuide](https://arxiv.org/abs/2606.28939) and [FAR](https://arxiv.org/abs/2607.01111) learn from guided rescues and retries; [DPPO](https://arxiv.org/abs/2409.00588), [ResiP](https://arxiv.org/abs/2407.16677), [DSRL](https://arxiv.org/abs/2506.15799) and [π*₀.₆](https://arxiv.org/abs/2511.14759) use reinforcement learning |
| **outside** | [DAgger](https://arxiv.org/abs/1011.0686), [HG-DAgger](https://arxiv.org/abs/1810.02890) and [RaC](https://arxiv.org/abs/2509.07953) ask a person; [MimicGen](https://arxiv.org/abs/2310.17596) makes new demonstrations from old ones |

Others have seen that robots gain little from their own attempts ([Mirchandani et al.](https://arxiv.org/abs/2411.01813)). For language models, too, learning from their own answers has been described as
[sharpening](https://arxiv.org/abs/2412.01951), and reinforcement learning as [not going beyond the first model](https://arxiv.org/abs/2504.13837). What is added here is a count of the scenes and a measure of the plans, which show the same in a robot, step by step of the loop.
The ground on which this stands: [Diffusion Policy](https://arxiv.org/abs/2303.04137), [flow matching](https://arxiv.org/abs/2210.02747) and [RoboMimic](https://arxiv.org/abs/2108.03298).

## Citation

```bibtex
@software{zhou2026exploretoimprove,
  author = {Zhou, Shijie},
  title  = {ExploreToImprove: Targeted Exploration for Robot Policy Self-Improvement},
  year   = {2026},
  url    = {https://github.com/JerryPlain/ExploreToImprove}
}
```

MIT licence. The pictures and videos of Square and Transport show tasks of [RoboMimic](https://github.com/ARISE-Initiative/robomimic) in [robosuite](https://github.com/ARISE-Initiative/robosuite), both under the MIT licence.
The robot on the demo page is [robosuite's, too](docs/demo/data/NOTICE.txt).
