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
| The policy sees | 24 numbers: the hand, the nut, and the ways between hand, nut and peg |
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
times, until it succeeds. New episodes are added to the lessons, and a new policy learns from all of them. There are three
ways to choose the new episodes, and they differ in one thing only:

| | which scenes | who solves them | how many |
|---|---|---|---|
| its failures | failed at first, rescued later | the policy itself | all rescued ones |
| what it can do | solved at once | the policy itself | as many |
| a demonstration | the same rescued scenes | the demonstrator | as many |

The first two answer whether it matters that the policy practises on its *failures*. The first and the third answer whether
it matters *who* solves them. The scenes that no try has rescued get no demonstration either, so the third way has no
advantage from them.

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

Intervals over trainings are Student's t over the ten seeds. Those of questions 1 to 3 treat every failure as one draw (Wilson
for the share, bootstrap for differences).
