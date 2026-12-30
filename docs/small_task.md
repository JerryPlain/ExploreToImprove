# The small task

The study behind this project ran on RoboMimic, needed a GPU cluster and used training code that cannot be shared here. So
there is a second, small experiment that anyone can repeat: a robot puts a nut over a peg, the policy learns in a minute on
one processor core, and the same questions are asked again. Nothing from RoboMimic is in it.

| | |
|---|---|
| Robot | a gantry with two jaws: it moves in x, y and z and turns the hand; simulated in MuJoCo |
| Scene | a square nut with a handle lies anywhere on the board, turned any way; the peg is always in the same place |
| Solved | the nut lies around the peg (4 mm of play on each side), and the jaws have let go |
| An episode | at most 60 actions, ten per second |
| Demonstrations | written by a script that acts like a person with a joystick: it aims a little beside the best place, is faster or slower, and does not always choose the shortest way; it succeeds in more than 99 % of the scenes |
| The policy sees | 23 numbers: the hand, the nut, and the ways between hand, nut and peg |
| The policy | flow matching, the simplest relative of a diffusion policy: random numbers are turned into the next five actions; other random numbers give another plan |
| Training | from scratch every time, 640 times over all moments, about a minute for 40 demonstrations |

A saved moment goes on exactly as before, to the last digit. That is what "going back" rests on, and a test checks it.

## What is compared

**Looking back.** The first policy acts once in 100 new scenes. Every failure is taken back to each of its 12 moments, half
a second apart, and the policy goes on from there 20 times with new random numbers. At every moment after the start from
which one of the 20 tries has worked, three beginnings are compared, with 10 tries each: a new plan, the plan that had
worked, and the plan that had worked at the most similar moment of *another* failure. After this first plan the policy goes
on with new random numbers in all three.

**Practice.** One round: the policy acts once in 200 new scenes. It tries every failure again from the start, up to ten
times, until it succeeds. New episodes are added to the lessons, and a new policy learns from all of them. There are four ways to
choose the new episodes. All add the same number of episodes, and they differ in two things only: which scenes they show,
and who solves them.

| | solved by the policy itself | shown by the demonstrator |
|---|---|---|
| **scenes it had failed** (and rescued later) | `own_failed`: practice on its failures | `shown_failed` |
| **scenes it had solved at once** | `own_solved` | `shown_solved` |

The scenes that no try has rescued get no demonstration either, so the demonstrator has no advantage from them.

**The test.** 200 scenes that are used for nothing else, the same for all policies, and five tries on each. A scene is
*never* solved if all five fail and *always* if none does.

## Fixed before the final runs

The size of the task was chosen on training seeds 0 to 5 and on other test scenes: 40 demonstrations, because then the first
policy solves about half of the scenes, and 640 passes, because more do not make the first policy better. The comparisons
were tried once on seeds 0 to 2. The final numbers come from seeds 10 to 19, each with its own demonstrations and its own
practice scenes, and from test scenes that were not used before. These questions were written down before the final runs. "Surely" means that the whole 95 % interval is on
that side.

1. Can failures still be saved after the start? More than 10 % of them surely can.
2. Is a rescue skill or luck? The plan that had worked is surely better than a new one.
3. Does a rescue help elsewhere? The borrowed plan is surely better than a new one, at moments that are alike.
4. Does practice on the failures help? The policy after round 1 is surely better than before.
5. Does it go on? Rounds 2 and 3 are surely better than the round before.
6. Is it because of the failures? Practice on failures is surely better than as many episodes of what it can already do.
7. Is it enough? Demonstrations of the same scenes are surely better than the policy's own rescues.

When these seven had been answered, one more question was open, and `shown_solved` was added for it. It was written down
before its runs:

8. Where should somebody show how it is done? Demonstrations of scenes it had failed are surely better than as many
   demonstrations of scenes it had solved at once.

Intervals over trainings are Student's t over the ten seeds. Those of questions 1 to 3 treat every failure as one draw (Wilson
for the share, bootstrap for differences).

## What came out

The ten final seeds, summed up in [`data/small_task.json`](data/small_task.json). In brackets: the 95 % interval.

**Looking back.** The first policy failed in 444 of 1,000 scenes.

| Question | Met? | What came out |
|---|---|---|
| 1. Can failures still be saved after the start? | yes | 88.1 % of them [84.7, 90.8]. From the 12 moments, 32, 28, 25, 22, 19, 16, 12, 7, 5, 2, 1 and 0 % of the tries work: the later, the harder. |
| 2. Skill or luck? | skill | Where a try had worked, a new plan works in 24.2 % of the tries, and the plan that had worked in 35.9 %: +11.7 points [+10.3, +13.1]. |
| 3. Does a rescue help elsewhere? | no | The borrowed plan is no better than a new one, -1.7 points [-3.5, +0.1]. At moments that are alike it is surely worse, -2.6 points [-4.6, -0.5]. |

**Practice.** Success in 200 test scenes, mean of ten trainings.

| | before | round 1 | round 2 | round 3 |
|---|:---:|:---:|:---:|:---:|
| `own_failed`: its own rescues | 55.2 % | 70.2 % | 72.8 % | 75.5 % |
| `own_solved`: its own successes | 55.2 % | 73.5 % | 77.7 % | 79.8 % |
| `shown_failed`: demonstrations where it had failed | 55.2 % | 87.7 % | 92.3 % | 94.0 % |
| `shown_solved`: demonstrations where it had succeeded | 55.2 % | 86.0 % | 89.5 % | 91.8 % |

| Question | Met? | What came out |
|---|---|---|
| 4. Does practice on the failures help? | yes | Round 1 brings +15.0 points [+13.0, +17.0]. |
| 5. Does it go on? | hardly | Round 2 not surely, +2.6 [-0.8, +6.0]. Round 3 surely, but little, +2.7 [+0.5, +5.0]. |
| 6. Is it because of the failures? | no | As many episodes of scenes it could already do are at least as good: failures minus successes -3.3 [-8.1, +1.5], -4.9 [-9.6, -0.2] and -4.3 [-9.3, +0.6] in rounds 1, 2 and 3. |
| 7. Is it enough? | no | Demonstrations of the same scenes are far better: +17.5 [+10.6, +24.5], +19.5 and +18.5 points. |
| 8. Where should somebody show it? | where it failed | Surely, but it matters little: +1.7 [+0.2, +3.1], +2.7 [+1.1, +4.4] and +2.2 [+0.7, +3.6] points against demonstrations of scenes it had solved. |

So **who solves the scene matters most, and which scene it is matters little.** The scenes that the first policy solved in none of
five tries say the same: after one round of its own practice, 45 % [37, 53] of the tries work there, and after as many
demonstrations 79 % [75, 83].

**Why are its own episodes worse lessons?** This was looked at afterwards, so it is a description, not a test. In 18 % of the
rescues the robot has grasped the nut a second time, and in 21 % the nut was tilted by more than 15 degrees on the way. In its
own successes, it is 7 and 12 %. In demonstrations, neither ever happens. A rescue reaches the goal, but it also teaches the
detour ([`data/lessons.json`](data/lessons.json), made by [`compare_lessons.py`](../scripts/compare_lessons.py)).

## What this small task cannot say

- The demonstrator is a script. It is as good in the hard scenes as in the easy ones, which people are not.
- The policy sees exact positions, no images.
- The two comparisons of question 8 and of "who solves it" were only made here, not on RoboMimic. There, the policies with more
  demonstrations point the same way, but these demonstrations show other scenes.
