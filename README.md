<div align="center">

# FailForward

**What Makes a Robot Policy Improve from Its Own Failures**

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#try-it-on-a-laptop)
[![Physics](https://img.shields.io/badge/physics-MuJoCo-6f42c1)](#try-it-on-a-laptop)
[![Policy](https://img.shields.io/badge/policy-flow%20matching-d98e04)](#how-it-works)
[![Tests](https://github.com/JerryPlain/FailForward/actions/workflows/ci.yml/badge.svg)](https://github.com/JerryPlain/FailForward/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<a href="https://jerryplain.github.io/FailForward/"><img src="docs/assets/film.webp" width="100%" alt="A robot carries a nut to a peg and drops it askew; its board turns red. It goes back to an earlier moment, tries again and succeeds; the board turns blue. The light grows and shows 41 more robots, all with a red board. Each goes back and tries again, and one board after the other turns blue."></a>

**[Take the robot back in time, live](https://jerryplain.github.io/FailForward/)** · **[Watch it explained, 2.5 min](https://jerryplain.github.io/FailForward/#video)** · **[Every table and rule of the study](study/README.md)**

</div>

A robot that has learned from a few demonstrations often fails in every second attempt, and these attempts are usually thrown away. Can it get better from them, without new help?
Many methods promise that: better exploration, a learned verifier, credit for the good parts of a failure. Here such ideas are tried one by one, on two tasks of the benchmark
[RoboMimic](https://robomimic.github.io) and on a small one that runs on a laptop. Each has to beat the simplest thing one could do instead.

**What came out:**

1. **Failures can be saved, and a rescue is no luck.** Other actions for one second save 33 % of the failures on one task and 90 % on the other. The same rescue in the same place works again.
2. **But a rescue belongs to its place.** In a similar failure it is worth nothing, and no network could tell beforehand which one will work.
3. **So let the robot practise, as simply as possible.** It tries each failure again until it works, adds that episode to its lessons and learns from all of them. Where it already solves
   about half of the scenes, one round brings 10 to 15 points, and nothing cleverer was better. Exploration pays earlier: after only 20 demonstrations on Square,
   [SOE](https://arxiv.org/abs/2509.19292) brought 7 points and plain retries 1.
4. **After one round it dries up.** Rounds two and three bring 0 to 3 points.
5. **From then on it counts who solves the scenes.** The same scenes lead to 70 % success when the robot has solved them itself, and to 88 % when a demonstrator has shown them.

Points 1 to 4 hold on RoboMimic and on the small task. The clean test of point 5 was made on the small one only; on RoboMimic, the numbers point the same way ([below](#who-should-solve-the-scene)).

## The question in one picture

<p align="center"><img src="docs/assets/pipeline.png" width="100%" alt="Four steps from left to right. (a) The policy fails in 90 of 200 new scenes: the robot has dropped the nut beside the peg. (b) Somebody solves these scenes: the robot itself, in up to ten tries, or a demonstrator, in the same scenes. (c) A new policy learns from all episodes: 40 demonstrations and 68 new episodes in both ways, from scratch, by flow matching. (d) Success in new scenes: 55 per cent before, 70 after the robot's own episodes, 88 after the demonstrator's. An arrow leads back: next round, the new policy in 200 new scenes."/></p>

<sub>The small task, average of ten trainings. Both ways start from the same failures and add the same number of episodes; only who solves the scene is different. The 22 failures that the robot does not
solve in ten tries are left out of both.</sub>

## Can a failure be saved?

**Why a second try can work at all.** The policies here are diffusion policies, or their simplest relative, flow matching. They start from random numbers and turn them into the next few actions.
Other random numbers give another plan. On the small task the plans differ by 1.6 mm, and the peg leaves 4 mm of play: enough to miss it, or to save a failure.

**Until when.** A failure is seen at the end, but it is made earlier. The simulator saves every moment, so one can go back to any of them and let the robot act again from there.

<p align="center"><img src="docs/assets/rescue.png" width="100%" alt="(a) Five pictures each of two attempts at the task Square. Above, as it was: the hand grasps the nut, carries it to the peg, and the nut tips over. Below, with other actions in second 2 to 3: the same grasp looks almost the same, but the nut slides down the peg. (b) Failures that can be saved: 33 per cent on Square, 90 on Transport, 88 on the small task. (c) How often a new try and the same rescue again work: on Square 40 against 87 per cent, on Transport 33 against 66, on the small task 24 against 36."/></p>

<sub>(a) One failure on Square, and its rescue: in second 2 to 3 the robot explores with <a href="https://arxiv.org/abs/2509.19292">SOE</a>, then it goes on alone. The mistake is made in the grasp, long before it is seen.
(b) Saved by one such second (Square, Transport), or by a new try from a later moment than the start (small task). (c) At moments where a rescue was found. Lines are 95 % intervals.</sub>

**But the skill stays where it was found.** Three ways to use a rescue more than once were tried, and none worked:

| Idea | What happened |
|---|---|
| Copy it to the most similar moment of another failure | no better than a random try: +0.2 points [−11.5, +12.5] on Transport, −1.7 [−3.5, +0.1] on the small task |
| Let a network predict which try will work | hardly better than guessing: AUC 0.53 [0.49, 0.56], where 0.5 is guessing |
| Let a network say when it is time to step in | worse than looking at the clock, by 26 steps [4, 51] |

So a robot cannot look a rescue up. It has to *learn* from it, as from a demonstration.

## What practice brings

The robot acts in new scenes and tries every failure again **from the start**, until it works. That episode joins the lessons, and a new policy learns from all of them. This is self-imitation,
the plainest kind of reinforcement learning: what succeeds counts, what fails does not. It needs no saved moments, so it can also be done with a real robot, if somebody puts the scene back.

Every cleverer idea is measured against it:

<p align="center"><img src="docs/assets/ideas.png" width="100%" alt="All ideas with their gain in points of success and a 95 per cent interval. The same numbers are in the table below."/></p>

<details>
<summary><b>The same as a table, and what each idea was compared with</b></summary>
<br>

| Idea | Compared with | Task | Points [95 % interval] |
|---|---|---|---|
| The same rescue in the same place | a new random try there | Square | **+52.8** [42.4, 63.2] |
| | | Transport | **+32.7** [26.8, 38.8] |
| | | small task | **+11.7** [10.3, 13.1] |
| The rescue of a similar failure | a new random try there | Transport | +0.2 [−11.5, 12.5] |
| | | small task | −1.7 [−3.5, 0.1] |
| First round of plain practice | the policy before | Square | **+9.7** [5.6, 13.8] |
| | | Transport | **+14.5** [10.1, 18.9] |
| | | small task | **+15.0** [13.0, 17.0] |
| Second round | the first | Square, with a verifier | +2.0 [−0.6, 4.6] |
| | | small task | +2.6 [−0.8, 6.0] |
| Third round | the second | Square, with a verifier | +0.4 [−1.7, 2.5] |
| | | small task | **+2.7** [0.5, 5.0] |
| A learned verifier picks the actions of the retries | plain retries | Square | +2.2 [−1.7, 5.9] |
| | | Transport | +1.0 [−3.2, 5.2] |
| SOE's exploration in every step of the retries, after 20 demonstrations | plain retries | Square | **+5.0** [2.2, 7.7] |
| | | Transport | +2.7 [−0.5, 5.8] |
| The same after 300 demonstrations | plain retries | Transport | **−16.9** [−21.8, −12.1] of the retries work |
| Learn also from the good parts of failed tries | plain retries | Square | **−6.0** [−9.5, −2.6] |
| Practise on failures | as many episodes of scenes it had solved | small task | −3.3 [−8.1, 1.5] |
| Shown by a demonstrator | solved by the robot itself, same scenes | small task | **+17.5** [10.6, 24.5] |
| | as many episodes, 97 of 157 its own, other scenes | Square | **+7.0** [2.1, 11.9] |
| Shown where it had failed | shown where it had succeeded | small task | **+1.7** [0.2, 3.1] |

Bold: the whole interval is on one side of zero. A *verifier* is a small network that has learned from the policy's own episodes which actions lead to success; the tables of the study call it a scorer.

</details>

**Exploration pays early.** SOE changes every step of a retry a little. After 20 demonstrations, one round with it brings 7 points on Square and 16 on Transport; plain retries bring 1 and 11. After 300, it does harm:
48 % of the plain retries work, and 31 % of those with SOE. A likely reason is that the first policy hardly varies by itself. On Transport, its own plans are 0.4 mm apart, those of the second 1.3 mm.

**The verifier is not useless, but it does not pay as a teacher.** While the robot acts, picking the best of ten plans brings 7 points on Square and 11 on Transport. In practice, its rescues teach no more
than plain ones, and it needs almost eight times as much simulation. After a round of practice, picking brings only 1 to 3 points.

**Most of the gain is certainty.** Practice makes the robot reliable where it was unsure. On Square, the scenes that it solves in all of five tries grow from
22 to 53 % in three rounds. The scenes that it never solves stay: 11 % before, 12 % after.

## Who should solve the scene?

If practice dries up, where should the next episodes come from? Four sources were compared on the small task. They differ in two things only: who solves the scene, and what the policy had made of it before.

<p align="center"><img src="docs/assets/practice.png" width="100%" alt="(a) Small task: success over the number of episodes. From 55 per cent with 40 demonstrations, episodes shown by a demonstrator lead to 94 and 92 per cent after three rounds, the robot's own to 80 and 75. (b) Square: from 59 per cent with 60 demonstrations, 144 and 300 demonstrations from people lead to 78 and 84 per cent; 157, 235 and 293 episodes, most of them its own, lead to 71, 73 and 74. (c) The share of scenes solved never, sometimes and always in five tries. Small task: always 22 before, 50 after three rounds of its own, 79 when shown. Square: 22, 53, and 64 with 300 demonstrations. Transport: 11 before, 26 after one round."/></p>

**Who solves it matters most, and which scene it is matters little.** One round, success in 200 new scenes:

| | solved by the robot itself | shown by a demonstrator |
|---|:---:|:---:|
| **scenes that it had failed** | 70 % | **88 %** |
| **scenes that it had solved at once** | 73 % | **86 %** |

**Why are its own episodes worse lessons?** They reach the goal, but they also teach the detours. In 18 % of its rescues the robot had to grasp the nut a second time. In demonstrations, that never happens.

**On RoboMimic it looks the same.** On Square, 144 demonstrations from people lead to 78 %, and 157 episodes of which 97 are its own lead to 71 %. With 300 and 293 episodes it is 84 and 74 %.
These demonstrations show other scenes, though, so this is a hint and not a test.

## What to do with a policy that fails

1. **Keep the scene, and try again.** Plain retries from the start, up to ten. On the small task they rescued 77 % of the failures. If the policy solves only a few scenes, let it explore while it retries.
2. **One round.** Add the rescues to the demonstrations and train again. In a simulator this costs nobody's time.
3. **Then count scenes, not only successes.** Try each test scene five times. If the scenes that it *never* solves do not get fewer, more practice has little left to give.
4. **Now show it something.** Any scenes will do; the ones it fails are only a little better.
5. **Compare every clever idea with plain retries**, with as many tries. This was the hardest opponent of the whole study.

## Try it on a laptop

The small task has its own robot, demonstrator and policy, and needs no GPU:

```bash
git clone https://github.com/JerryPlain/FailForward.git && cd FailForward
pip install torch --index-url https://download.pytorch.org/whl/cpu    # only if there is no PyTorch yet
pip install -e ".[dev]"

python scripts/nut_study.py                # 40 demonstrations, one training, one round of practice: a few minutes
python scripts/nut_study.py --look-back    # also goes back to every moment of its failures
python scripts/study_report.py             # every number of the RoboMimic study, from its tables: a few seconds
pytest -q
```

One training alone says little: with seed 0, practice brings 4 points, and 15 on average. All numbers above come from ten trainings, which take about ten hours of one processor core:

```bash
python scripts/nut_study.py --seeds 10-19 --rounds 3 --look-back --jobs 10 \
    --ways own_failed own_solved shown_failed shown_solved
```

The parts are small enough to be used alone:

```python
import numpy as np
from failforward.attempts import go_on
from failforward.demonstrator import demonstrate
from failforward.nut import NutWorld
from failforward.policy import train
from failforward.practice import cut, try_again
from failforward.rescue import look_back

world, rng = NutWorld(), np.random.default_rng(0)
shown = demonstrate(world, world.scenes(0, 40), seed=0)
lessons = [cut(world, path) for path in shown[world.solved(shown).any(axis=1)]]
policy = train(world, lessons, seed=0)

scenes = world.scenes(1_000, 200)
paths, solved = go_on(world, policy, scenes, 0, rng)  # one try in 200 new scenes
rescued, used = try_again(world, policy, scenes[~solved], 10, rng)  # each failure again, up to ten times
better = train(world, lessons + list(rescued.values()), seed=0)  # learn from everything

back = look_back(world, policy, paths[~solved][:20], tries=20, seed=0)
back.chance  # from which moment does which share work?
```

## Use it with your own robot

`attempts.py`, `practice.py` and `rescue.py` know nothing about nuts. They need two things:

| | must have | |
|---|---|---|
| **a world** | `steps`, `chunk` | actions in an episode, and how many are planned at once |
| | `observe(states)` | what the policy sees |
| | `run(states, plans)` | carries the plans out and returns the states after each action |
| | `solved(states)` | which states are a success |
| **a policy** | `plan(seen, noise)`, `size` | random numbers in, a plan out: diffusion, flow matching, or anything else that can plan differently a second time |

A state is one row of numbers from which the simulation goes on exactly as before. That is worth a test of its own, [as here](tests/test_nut.py): if going back is not exact, a "rescue" may only be a simulation error.

## How it works

| | RoboMimic, Square and Transport | small task |
|---|---|---|
| **Task** | one arm puts a nut on a peg; two arms hand over a hammer | a gantry with two jaws puts a nut over a peg |
| **Policy** | diffusion policy, with camera images or with positions | flow matching, with positions |
| **Lessons at the start** | 20 to 300 demonstrations from people | 40 demonstrations from a script that moves like a person with a joystick |
| **Practice** | 100 or 300 new scenes in a round, up to 20 tries | 200 new scenes in a round, up to 10 tries |
| **Test** | 200 other scenes, 3 or 5 tries each | 200 other scenes, 5 tries each |
| **Repeated** | 1 to 4 trainings, see [the tables](study/README.md) | 10 trainings, each with new demonstrations and scenes |

**The training.** The network $v_\theta$ learns to turn random numbers $x_0$ into the actions $x_1$ of a lesson, seen from the state $s$. A rescue is simply one more lesson in $D$:

```math
D \leftarrow D \cup \{\text{rescues}\}, \qquad
\min_\theta \; \mathbb{E}_{(s,\,x_1) \in D,\; x_0,\, \tau} \, \big\lVert v_\theta(x_\tau, \tau, s) - (x_1 - x_0) \big\rVert^2, \qquad x_\tau = (1-\tau)\, x_0 + \tau\, x_1
```

**The rules came first.** What would count as a success was written down before each run and not changed afterwards: a gain counts only if the whole 95 % interval is above zero. The rules, and which of them were
not met, are in [study/README.md](study/README.md) and [docs/small_task.md](docs/small_task.md). SOE's own loop was repeated first, with
four trainings: one round lifts it from 15 to 22 % on Square and from 38 to 54 % on Transport; plain retries go from 16 to 17 % and from 40 to 51 %.

**What is in this repository.** The small task, completely. Of the RoboMimic study, the records: 18 tables with the outcomes of the attempts, and the script that computes every number from them. Its training
code adapts published code that comes without a licence, so it cannot be passed on here.

## What this does not say

- **Everything is simulated.** Going back to the middle of a failure only works in a simulator. Practice from the start does not need it.
- **Three tasks, two kinds of policy.** All of them put or hand over one object. Where a robot fails for other reasons, the answer may be another one.
- **The clean test of who should solve a scene was made on the small task only.** Its demonstrator is a script that is as good in hard scenes as in easy ones; people are not.
- **On RoboMimic, most policies were trained once or three times.** The intervals cover the choice of scenes, not the luck of training.
- **Cleverer methods may still win elsewhere.** Tested were simple versions: SOE as published, a verifier that picks the best of ten plans, and credit from a value network.

## Related work

- [SIME](https://arxiv.org/abs/2505.01396) lets a policy change between the ways it has seen, and [SOE](https://arxiv.org/abs/2509.19292) explores close to valid actions. Both learn from the tries that work. SOE's exploration is one of the ideas tested here.
- [Update-Free On-Policy Steering](https://arxiv.org/abs/2603.10282) trains a verifier on the policy's own episodes and steers the frozen policy with it. Here it only picks the best of ten plans, the simplest form; the paper finds that guiding every step of the denoising works better.
- [FAR](https://arxiv.org/abs/2607.01111) and [ReGuide](https://arxiv.org/abs/2606.28939) learn from retries and from guided rescues, and report clear gains. They were not run here. The comparison to ask for is the one above: plain retries, with as many tries.
- [Bellman-Guided Retrials](https://arxiv.org/abs/2406.15917) notice a failure while it happens and try something else, without training again.
- [Diffusion Policy](https://arxiv.org/abs/2303.04137), [flow matching](https://arxiv.org/abs/2210.02747) and [RoboMimic](https://arxiv.org/abs/2108.03298) are the ground on which this stands.

## Citation

```bibtex
@software{zhou2026failforward,
  author = {Zhou, Shijie},
  title  = {FailForward: What Makes a Robot Policy Improve from Its Own Failures},
  year   = {2026},
  url    = {https://github.com/JerryPlain/FailForward}
}
```

MIT licence. The pictures and videos of Square and Transport show tasks of [RoboMimic](https://github.com/ARISE-Initiative/robomimic) in [robosuite](https://github.com/ARISE-Initiative/robosuite), both under the MIT licence.
