# The study: tables and numbers

Can a robot policy improve itself from its own attempts, and how should each step of that be done? We asked this step by
step with simulated robots, and wrote down the outcome of every attempt. This folder holds those outcomes as small
tables, and [the code](code/README.md) that made them. One script recomputes every number from the tables, with its 95 %
interval:

```
python scripts/study_report.py
```

It needs numpy and nothing else, takes a few seconds, prints each number with the table it comes from, and writes the
same numbers to `study/results.json`.

## What was run

The tasks come from [RoboMimic](https://robomimic.github.io) and run in a physics simulator. In **Square**, one arm
puts a square nut on a peg. In **Transport**, two arms work together to hand over a hammer. An attempt succeeds within
the time limit or it fails; nothing else is recorded about its quality. All policies are diffusion policies: they turn
random noise into the next few actions, so two attempts from the same start differ.

| | Reproduction, questions 1 to 5 | Questions 6 to 8 | Questions 12 and 13 |
|---|---|---|---|
| Task | Square and Transport | Transport | Square |
| The policy sees | camera images | camera images | positions of robot and objects (low-dimensional) |
| Settings follow | SOE, public configuration | UF-OPS, with SOE's exploration path added | UF-OPS |
| Demonstrations | 20, from one skilled person | 300, from six people | the same kind: 300, or RoboMimic's own subsets of 60 and 144 |
| Steps played per decision | 20 | 8 | 8 |
| Time limit in steps | 400 (Square), 700 (Transport) | 700 | 500 |
| Practice scenes | 100 | 300 | 300 new ones in every round |
| Test scenes | 200, 3 episodes each | 200, 5 episodes each | 200, 5 episodes each |
| Training seeds | 4 for the reproduction, 1 for the questions | 1 | 1 before practice, 3 after it |
| Episodes to train the scorer | none | 12,000 | 6,048 in every round |

The numbers of the questions are those of the study; numbers without a result of their own are left out. Practice
scenes, test scenes and the scorer's scenes never overlap.

**A fault that was found later**, while the code was prepared for this repository: on Transport, the first action of
nearly every demonstration tells one arm not to turn, and the conversion to absolute poses then kept an old orientation,
off by 14 to 16 degrees in the median. The reproduction and questions 1 to 5 never train on that action. The policies of
questions 6 to 8 do, in one step of each demonstration. They all share it, so none of them is favoured, but what it does
to their success was not measured. The [code](code/selfimprove/actions.py) keeps it as it was and says where it is.

**Whose policies these are.** The policies with images in the reproduction and in questions 1 to 5 are those of SOE
(Jin et al., [SOE: Sample-Efficient Robot Policy Self-Improvement via On-Manifold
Exploration](https://arxiv.org/abs/2509.19292)) in its public configuration. The low-dimensional ones, and the image
policies of questions 6 to 8, follow UF-OPS (Attarian et al., [Update-Free On-Policy Steering via
Verifiers](https://arxiv.org/abs/2603.10282)), which also is where the learned scorer comes from. What of the code is ours
and what comes from others is written in [code/THIRD_PARTY.md](code/THIRD_PARTY.md).

## Words used below

| Word | Meaning |
|---|---|
| scene | One starting position of all objects. |
| chunk | The actions the policy plays before it looks again: 20 or 8 steps. |
| fresh noise | The policy goes on by itself, only with new random numbers. |
| perturbation | SOE's way to explore: random *latent noise* (scale 2) is added to the policy's inner description of the situation, which is then turned into actions. |
| point of no return | The first measured step from which fresh noise surely succeeds in fewer than 20 % of the attempts, there and at every later measured step. |
| scorer | A small network, trained on the policy's own episodes, that predicts success from the state and the proposed actions. The main README calls it a verifier. [How it is built](#how-the-scorer-is-built) |
| picking | At every decision the policy proposes 10 candidates and the scorer picks the one with the best score. |
| plain retries | The policy retries its failures by itself, without a scorer. |
| AUC | The chance that a random success gets a higher score than a random failure. 0.5 is guessing, 1 is perfect. |

## How the scorer is built

The scorer follows the classifier of UF-OPS. The [code](code/selfimprove/verifier.py) and the
[settings](code/configs/square_lowdim.yaml) are in this repository, and the main README has a
[figure](../docs/experiments.md#choosing-the-motions-with-a-verifier).

**What it learns from.** The policy acts once in each scene of a set that is used for nothing else. Every decision of these
episodes is one example: the state, the chunk that was predicted, and the step. All examples of an episode carry its
outcome as the label, 1 for a success and 0 for a failure. Nothing tells the scorer which of the decisions caused it. After
a round of practice the policy has changed, so a new scorer is trained on new episodes of the new policy.

| | Square | Transport |
|---|---|---|
| Episodes | 6,048 | 12,000 |
| Examples | 268,944 before practice | 933,123 |
| State | 46 numbers: two steps with the pose of the nut, the pose of the hand and the two fingers | 4,132 numbers: the output of the policy's image encoder and the poses of the hands, for two steps |
| Chunk | 160 numbers: 16 steps with position (3), rotation (6) and gripper (1) | 320 numbers: the same for two arms |
| Step in the episode | 64 numbers, sines and cosines of different frequencies | the same |
| AUC on held-out scenes | 0.908 before practice | 0.852 |

**The network.** State and chunk each pass through two linear layers with 64 units. The results are joined with the 64
numbers of the step to 192 numbers, followed by a layer with 128 units and one with 64 units, whose output is called `z`. A
last linear layer turns `z` into one number, and a sigmoid turns this into the probability of success `p`. On Square the
network has about 55,000 weights. On Transport, with its many inputs, the layers are also regularized (spectral norm, layer
norm, a little noise on the state).

**The loss.** Cross-entropy between `p` and the label, plus a second term from UF-OPS, which pushes the `z` of successful and
of failed examples at least a distance of 1 apart:

```math
\mathcal L = -\,y \log p - (1-y)\log(1-p) \;+\; 0.1\, \max\!\big(0,\; 1 - \lVert z^{+} - z^{-} \rVert\big)^2
```

It is trained for 200 epochs with AdamW. A fifth of the scenes is held out, and the epoch with the lowest loss there is kept.

**How it is used.** At every decision, the policy proposes ten candidates from ten different random noises. The scorer gives
each of them a score for the same state and step, and the robot plays the first 8 of the 16 steps of the best one. The policy
is not changed.

**What it costs.** The episodes for the scorer of the first round took 2.13 million simulator steps. All plain retries of
that round took 0.31 million.

## Questions, rules and answers

Every rule was written down before the runs it judges and was not changed afterwards. "Surely" means that the whole 95 %
interval is on that side.

| Question | Rule fixed beforehand | Met? | What came out |
|---|---|---|---|
| Do the published methods work here? | none, a check | | Square, one round: SOE 14.8 to 21.9 %, SIME 15.5 to 20.1 %, plain diffusion policy (DP) 15.5 to 16.9 %. Transport: SOE 37.7 to 53.9 %, SIME 39.9 to 44.3 %, DP 39.9 to 51.2 %. After that round, SOE is 5.0 points [+2.2, +7.7] better than DP on Square, and not surely better on Transport: +2.7 points [-0.5, +5.8]. |
| 1. Can a failed attempt still be saved from its middle? | A perturbation after step 0 saves surely more than 10 % of the failures. | yes, both tasks | Square 32.5 % [23.4, 43.2], Transport 90.2 % [80.2, 95.4] |
| | One perturbed chunk is surely better than fresh noise at the same moments. | yes, both tasks | Square +3.6 points [+1.2, +6.6], Transport +13.9 points [+10.4, +17.6] |
| 2. Skill or luck? | The stored actions of a rescue, replayed in the same state, are surely better than a fresh perturbation. | yes, both tasks | Square +52.8 points [+42.4, +63.2], Transport +32.7 points [+26.8, +38.8] |
| | So is the stored latent noise with new sampling. | yes, both tasks | Square +39.6 points [+29.0, +50.5], Transport +21.0 points [+15.8, +26.4] |
| 3. Does a rescue transfer to another failure? | At moments that are alike (distance below 1.480), the borrowed rescue is surely better than a fresh perturbation. | no | +0.2 points [-11.5, +12.5] |
| 4. Can one predict which perturbation will work? | The AUC of scorer A, or of scorer B, within a state is surely above 0.5. | no, neither | A 0.525 [0.493, 0.558], B 0.468 [0.435, 0.503]; the best possible scorer would reach about 0.86 to 0.92 |
| 5. Can one predict when to step in? | The learned model guesses the point of no return surely better than the clock alone. | no, surely worse | +26.2 steps [+3.6, +50.5] more error |
| 6/7. Does picking among several candidates help? | The policy with its scorer is surely better than the policy alone. | yes | +11.3 points [+7.3, +15.4]. A first try with the 20-demonstration policy was stopped before its test: its candidates were nearly the same (0.44 mm apart). |
| | Retrying failures with SOE's perturbation in every chunk is surely better than plain retries. | no, surely worse | -16.9 points [-21.8, -12.1] |
| 8. When does exploring help in the retries? | One way to explore is surely better than plain retries on all failures. | no, none | noise in every other decision +4.0 points [-0.2, +8.2]; in every decision, as published, -16.9 points [-21.8, -12.1] |
| | The exploration path itself does harm: every decision on it, without noise, is surely worse than plain retries. | yes | -14.3 points [-18.9, -9.8] |
| | With a scorer that picks: SOE's candidates added to the policy's own are surely better than ten of its own. | no | -1.0 points [-5.6, +3.4] |
| 8. Does learning from rescues close the loop? | The retrained policy is surely better than before. | yes | +15.5 points [+11.2, +19.7] |
| | Learning from the rescues of policy and scorer is surely better than learning from the policy's own. | no | +1.0 points [-3.2, +5.2] |
| 12. What do rounds of practice bring? | To start: the policy succeeds in 20 to 80 % of the episodes, and picking helps (no interval asked). | 60 and 144 demonstrations yes, 300 no | 59.3, 78.1 and 83.5 % |
| | At least 20 % of the failures are rescued by policy and scorer only, in the first and again in the second ten tries. | no; a method that would build on such failures was dropped | 13 of 110 and 7 of 110 |
| | Round 1 surely helps. | yes | +11.8 points [+7.9, +15.7] |
| | After round 1, picking still surely helps. | no; a second round was run all the same | +2.9 points [-0.2, +6.0] |
| | Round 2 surely helps. | no | +2.0 points [-0.6, +4.6] |
| | Stop after two rounds in a row without a sure gain (fixed before round 3). | stopped after round 3 | +0.4 points [-1.7, +2.5] |
| | A scorer trained again on the improved policy surely picks better than the one of the round before. | no | +0.5 points [-2.5, +3.4] |
| | Rescues of policy and scorer are surely better to learn from than plain retries. | no | +2.2 points [-1.7, +5.9] |
| 13. Can the good parts of failed attempts teach something? | At step 96 the value model tells later success from later failure with an AUC surely above 0.6. | no; the next step was run all the same | 0.626 [0.583, 0.669] |
| | Learning from the parts called good is surely better than plain retries. | no, surely worse, twice | -6.0 points [-9.5, -2.6] and -7.7 points [-11.2, -4.3] |

**What exactly saves a failure from its middle?** Question 1 counts a failure as saved if one of the two perturbations
worked, the one of a single chunk or the one to the end. Together they have twice as many tries as each alone. Side by
side, at the same moments and with the same number of tries, they save

| Way to go on from the middle | Square | Transport |
|---|---|---|
| fresh noise (measured again) | 15.7 % [9.4, 25.0] | 68.9 % [56.4, 79.1] |
| one perturbed chunk | 21.7 % [14.2, 31.7] | 88.5 % [78.2, 94.3] |
| perturbed to the end | 30.1 % [21.3, 40.7] | 80.3 % [68.7, 88.4] |

of the failures. So going back is worth something even if nothing is changed. A single chunk is enough: try by try, it is
as good as perturbing to the end, -1.1 points [-3.0, +0.8] on Square and -0.3 points [-3.1, +2.5] on Transport. And it
matters most where the policy is stuck. After the point of no return, fresh noise works in 0.4 % and 2.3 % of the tries,
one perturbed chunk in 6.1 % and 19.0 %.

One more question was asked after the study, when the tables were complete, so no rule was fixed beforehand: **what does
practice change?** Every test scene was tried five times by every policy. Counting the scenes that are solved in none and
in all of these tries shows it:

| | never solved | always solved |
|---|---|---|
| Square, before practice | 10.5 % [6.5, 15.0] | 21.5 % [16.0, 27.5] |
| Square, after round 3 | 12.0 % [8.2, 16.3] | 52.5 % [46.8, 58.2] |
| Square, 300 demonstrations instead of 60 | 4.0 % [1.5, 7.0] | 64.0 % [57.5, 70.5] |
| Transport, before practice | 7.5 % [4.0, 11.5] | 11.0 % [7.0, 15.5] |
| Transport, after one round on its own rescues | 1.0 % [0.0, 2.5] | 26.0 % [20.0, 32.0] |

On both tasks, practice more than doubles the scenes that the policy always solves. On Square, that is all it does: the
scenes it never solves stay (+1.5 points [-2.3, +5.3]), while more demonstrations from people surely remove some of them
(-6.5 points [-11.5, -1.5]). On Transport, the few scenes that were never solved nearly vanish (-6.5 points [-10.5, -2.5]).
After three rounds, the policy on Square has learned from nearly as many episodes, 293, as the one with 300
demonstrations, and that one is surely better (+9.9 points [+4.5, +15.3]). It was trained with one seed only.

**When does exploring help?** The failures were sorted beforehand by ten other plain retries: *unlucky* if four or more of
them work (99 of 131), *hard* if one to three do (29), *never saved* if none does (3). Only the difference between the
kinds explains the results:

| Retries, minus plain ones | unlucky failures | hard failures |
|---|---|---|
| noise in every decision, as published | -20.9 points [-26.3, -15.6] | -6.2 points [-16.9, +4.1] |
| no noise, but every decision on the exploration path | -17.4 points [-22.7, -12.0] | -7.2 points [-14.5, +0.0] |
| noise in every other decision | +0.4 points [-4.2, +4.9] | +16.2 points [+7.2, +25.2] |

So the noise is not what does harm. The exploration path rebuilds the policy's inner description from 16 numbers, and this
copy is a little blurred. One decision with it is harmless, many in a row lead the hand astray. With a decision of the
policy itself in between, exploring saves hard failures more often. Only 29 failures are hard, and this split was one of
several looks at the data, so it is a good guess and not a proof. It was tested again later, with new tries on Square and
a rule fixed beforehand, and it held: see [below](#afterwards-on-a-cpu).

**Where is the border?** The kind *unlucky* reaches from four to ten of ten tries, and that hid something. Split further,
which was done after the study, exploring in every other decision helps the harder half of these failures and harms the
easier half:

| Of ten other plain retries work | failures | plain retries | noise in every other decision | the difference | noise in every decision |
|---|---|---|---|---|---|
| 0 to 3 | 32 | 32.5 % [25.6, 39.7] | 47.8 % [41.3, 54.1] | +15.3 points [+6.9, +23.4] | 28.1 % [22.8, 33.4] |
| 4 or 5 | 50 | 40.4 % [35.0, 45.6] | 53.2 % [48.8, 57.4] | +12.8 points [+7.2, +18.6] | 30.6 % [26.4, 34.8] |
| 6 or 7 | 30 | 62.3 % [56.3, 68.7] | 49.7 % [43.3, 55.7] | -12.7 points [-20.3, -4.7] | 32.3 % [26.7, 38.0] |
| 8 to 10 | 19 | 71.1 % [63.7, 78.4] | 59.5 % [54.2, 64.7] | -11.6 points [-20.0, -3.7] | 35.3 % [27.9, 42.1] |

With each further success of ten, the lead of exploring in every other decision changes by -5.3 points [-7.1, -3.6], and
it is gone at 5.7 of ten [5.0, 6.6]. If the two halves of the plain retries change places, one sorting and the other one
being compared, the answers are -3.7 points [-5.2, -2.3] and 5.4 of ten [4.3, 6.7]. The reason is that exploring has a
success rate of its own, which hardly depends on the failure, while that of the policy alone does.

This matters when every failure is to be rescued at least once. Within three tries, plain retries rescue
81.9 % [78.5, 85.2] of the failures and exploring in every other decision 88.3 % [85.5, 90.8]; within ten tries it is
97.6 % [95.6, 99.2] and all of them. Whether a policy also learns more from such rescues was tested later, on a CPU: see
[below](#afterwards-on-a-cpu).

**Why did three ideas from other papers not help?** These numbers were also computed after the study.

*A rescue borrowed from another failure (question 3).* It does not matter how alike the two moments are. In every group,
the borrowed noise works about as often as new noise at the same moments. The first group is the one of the rule:

| Distance between the two moments | moments | borrowed noise | new noise there |
|---|---|---|---|
| below 1.48 | 34 | 35.8 % [24.2, 46.4] | 33.1 % [26.0, 40.2] |
| 1.48 to 2 | 40 | 36.3 % [22.9, 51.3] | 34.7 % [24.5, 46.1] |
| 2 to 2.6 | 26 | 29.1 % [14.8, 44.3] | 35.1 % [24.5, 45.1] |
| 2.6 and more | 20 | 27.2 % [14.9, 41.0] | 24.4 % [17.3, 32.4] |

The moments themselves are worth knowing. At all 120 of them, the policy alone succeeds in 14.4 % [10.8, 18.1] of the
tries.

*Rescues of policy and scorer as training data (questions 8 and 12).* They work more often, but they solve nearly the same
failures, so the new policy learns from nearly the same scenes:

| Failures solved by | Transport, ten tries | Square, 20 tries |
|---|---|---|
| the policy alone | 124 of 131 | 92 of 110 |
| policy and scorer | 129 of 131 | 97 of 110 |
| both | 123 | 87 |
| only policy and scorer | 6 | 10 |
| only the policy alone | 1 | 5 |

The scorer did choose, however, and the choice made no difference for the new policy. On Transport, its scores for the ten
candidates differ by more than 0.01 in 7.7 % of all decisions, which is about seven times in an attempt. To see how well the
motions of the training data had been chosen at these moments, 100 retries of each kind were taken from those that the
policies learned from, and 100 that failed. At every decision, the policy sampled ten new candidates, and the scorer ranked
the motion that had been made among them (`verifier_choices.csv`). By chance, 18 % of the motions are in the best tenth:

| Where the scores differ by more than 0.01 | share of the decisions | motion in the best tenth | in the worst tenth |
|---|---|---|---|
| plain retries that worked | 8.7 % [7.5, 9.9] | 19.0 % [16.1, 21.9] | 16.7 % [13.5, 20.1] |
| plain retries that failed | 10.5 % [9.1, 11.9] | 17.5 % [14.9, 20.0] | 18.1 % [16.0, 20.4] |
| retries with the scorer that worked | 8.9 % [7.7, 10.1] | 75.3 % [71.5, 79.1] | 0 % |
| retries with the scorer that failed | 8.3 % [7.0, 9.6] | 76.8 % [74.0, 79.4] | 0 % |

So one policy learned from motions that the scorer had chosen, and the other one from motions as they came, and both became
equally good. What the two sets of training data have in common are the failures that were solved. This is why the main
README says that a policy learns from having a success where it failed before, and hardly from how well each motion in it was
chosen. The scores are those of the scorer itself, so this is not an independent judgement of the motions.

The scorer also judges the situation much more than the motion. If the segments of its validation episodes exchange their
motions with segments in similar situations, its AUC on Square falls from 0.908 to 0.903. If they exchange them with any
other segment, it falls to 0.887 (`verifier_check.csv`).

*Credit for the good parts of failures (question 13).* A value near zero means that the attempt is lost. It still moves up
and down by a very small amount, and every small rise is marked as good. Of all segments of failed attempts,
70.2 % [63.8, 75.9] begin with a value below 0.02. Of these, 37.8 % [35.7, 39.8] are marked as good, and they make up
61.6 % [54.1, 68.0] of all good marks. The second version ignores small changes and thus most of these marks. Then
61.3 % [58.0, 64.7] of the good marks lie in the first eight seconds, where the value cannot tell yet how the attempt will
end. `value_example.csv` shows one attempt.

**Do practised scenes flatter the gain?** SOE's public code scores every policy on the same 100 scenes on which it
practises. We did the same, and also tested on 200 scenes that no policy had practised. This comparison was made after the study, too:

| Gain of one round | on the 100 practised scenes | the same minus the gain on new scenes |
|---|---|---|
| Square, SOE | +16.5 points [+11.5, +21.8] | +9.5 points [+3.7, +15.3] |
| Square, plain diffusion policy | +0.8 points [-3.8, +5.3] | -0.6 points [-5.6, +4.3] |
| Transport, SOE | +17.5 points [+10.8, +24.3] | +1.3 points [-6.3, +9.0] |
| Transport, plain diffusion policy | +14.0 points [+7.5, +20.3] | +2.7 points [-4.5, +9.7] |

On Square, more than half of SOE's gain is gone in new scenes.

## Afterwards, on a CPU

Three more experiments need no GPU and can be repeated by anybody, with `scripts/improve_square.py`,
`scripts/explain_square.py` and `scripts/practise_exploring.py`. The task is Square again, with RoboMimic's 200
demonstrations by one skilled person. The policy is smaller, sees positions, and learns with flow matching, a close
relative of diffusion.

One repetition: a first policy learns from 30 demonstrations and acts in the scenes in which the other 170 begin. It
tries every failure again, up to ten times. For each scene that it rescues there are now two solutions, its own and the
person's. One new policy learns from its own ones, one from the person's; the scenes, their number and everything else
are the same. All are tested in 300 new scenes. There are ten repetitions, each with other demonstrations, other scenes
and other trainings, and the intervals (Student's t) are made over these ten. So they cover the luck of training, too.

| Question | Rule fixed beforehand | Met? | What came out |
|---|---|---|---|
| What is a success of its own worth, compared with a person's in the same scene? | The person's teach more if the difference in test success surely lies above zero. | yes | With the person's, 79.1 % [75.4, 82.8] of the test scenes are solved, with its own 65.8 % [62.1, 69.6], and before 58.3 % [53.8, 62.8]. The person's are ahead by +13.3 points [+8.8, +17.7]. One round with its own successes, about 50, brings +7.5 points [+5.9, +9.1]. |
| When is exploring worth it? Every failure gets five new tries in each of three ways. It is *hard* if none of the ten retries before had worked. | On hard failures, exploring in every other plan is surely better than the policy itself. | yes | On hard failures (237 of 738), 13.0 % [7.5, 18.5] of the tries work, and 4.2 % [2.1, 6.3] of the policy's own: +8.8 points [+2.6, +15.0]. On all failures it stays open, +3.6 points [-0.4, +7.6]. Exploring in every plan is worse there than the policy itself, -8.8 points [-13.2, -4.5]. |
| What does practice change? Each policy tries 100 of the test scenes five more times. | It makes a policy surer if surely more scenes are always solved, and more able if surely fewer are never solved. | surer: yes; more able: open | After its own successes, +6.2 points [+0.6, +11.8] more scenes are always solved, while those never solved change by -3.7 points [-8.0, +0.6]. The person's solutions do both: +15.6 points [+9.2, +22.0] and -13.0 points [-18.5, -7.5]. |
| Does a policy improve more if it explores in its retries? It tries the same failures again, as often, but explores in every other plan, beginning with the first. A new policy learns from what worked. | It improves more if the difference in test success surely lies above zero, and less if it surely lies below. | yes, more | After exploring, 69.4 % [65.0, 73.8] of the test scenes are solved, after plain retries 66.0 % [62.9, 69.2]: +3.4 points [+0.5, +6.2]. One round brings +11.1 points [+7.6, +14.6] instead of +7.7 points [+5.4, +10.0]. |

The second question was asked after a hint: when the first four repetitions of the first experiment were done, one try
with exploring had saved 13 of their 82 hard failures. All tries that count here were made afterwards. The last question
was asked when two of the ten repetitions of the check were done. The 30 demonstrations and the length of the training
were chosen before the ten repetitions, by looking at the first policy only.

**Where is the border here?** Sorted by the first of the ten earlier retries that had worked, a finer split that was made
afterwards, the failures show the same as on Transport:

| First retry that had worked | failures | the policy itself | exploring in every other plan | the difference | exploring in every plan |
|---|---|---|---|---|---|
| none | 237 | 4.2 % [2.1, 6.3] | 13.0 % [7.5, 18.5] | +8.8 points [+2.6, +15.0] | 10.7 % [4.4, 17.0] |
| the 4th to 10th | 136 | 24.5 % [21.8, 27.2] | 31.7 % [22.2, 41.3] | +7.2 points [-0.7, +15.1] | 20.3 % [14.3, 26.4] |
| the 2nd or 3rd | 151 | 39.2 % [32.8, 45.6] | 44.8 % [39.1, 50.5] | +5.6 points [-2.1, +13.2] | 25.5 % [20.1, 31.0] |
| the first | 214 | 56.7 % [52.8, 60.6] | 50.9 % [43.4, 58.5] | -5.7 points [-12.3, +0.8] | 31.9 % [24.6, 39.2] |

The lead changes sides where about half of the policy's own tries work, as on Transport.

**What do the lessons do to the plans?** At the first moment of a test scene, ten plans of the first policy lie 6.17 mm
[5.89, 6.45] apart. After its own successes it is 5.31 mm [4.99, 5.63], after the person's solutions 7.57 mm [7.20, 7.94]. So the
policy's own lessons make it narrower, and lessons from outside make it wider.

**What does exploring add to practice?** This goes beyond the rule. Within ten tries, exploring in every other plan rescues
75.6 % [69.8, 81.4] of the failures, and the policy by itself 68.8 % [63.2, 74.5], a difference of +6.8 points [+0.1, +13.5].
After learning from these rescues, 17.2 % [12.8, 21.6] of the test scenes are solved in none of two tries, instead of
21.9 % [19.5, 24.3]: -4.7 points [-7.4, -2.0]. Those solved in both tries hardly differ, +2.1 points [-1.2, +5.4]. So plain
retries make the policy surer, and exploring opens scenes to it that it could not solve before. The policy that had explored
was ahead in eight of the ten repetitions.

## The tables

All tables are plain CSV files with one header line. `trials` counts attempts, `successes` those that succeeded, and
`env_steps` the simulator steps they took together. Practice and test scenes are numbered separately.

### `reproduction.csv` (8,000 rows)

Do the published methods work here? Test episodes before and after one round of self-improvement.

| Column | Meaning |
|---|---|
| `task` | `square` or `transport` |
| `method` | `SOE`, `SIME` or `DP` (plain diffusion policy: retries without exploration). SIME starts from the same policy as DP, so its round 0 is DP's. |
| `round` | 0 before, 1 after one round |
| `seed` | training seed |
| `scene` | test scene, 0 to 199 |
| `trials`, `successes` | episodes on this scene |

### `practised_scenes.csv` (4,000 rows)

The same policies on the 100 scenes on which they practise, one episode each.

| Column | Meaning |
|---|---|
| `task`, `method`, `round`, `seed` | as in `reproduction.csv`: `SOE`, `SIME` or `DP`; for `SIME`, only round 1, because its round 0 is that of `DP` |
| `scene` | practised scene, 0 to 99 |
| `trials`, `successes` | the episode |

### `failures.csv` (144 rows)

Question 1. One row per failed practice episode: 83 on Square and 61 on Transport, from 100 practice scenes each.

| Column | Meaning |
|---|---|
| `task`, `scene` | which failed episode |
| `horizon` | time limit in steps |
| `point_of_no_return` | the step from which the episode is lost; 0 means from the start |
| `time_limited` | 1 if fewer steps were left at that point than a typical success needs (132 on Square, 404 on Transport), so that time may be the reason |

### `measured.csv` (1,677 rows)

Question 1, and the clock in question 5. How a failed episode fades: at each measured step the simulator was put back to
that moment and the policy went on with fresh noise. The measured steps are 40 (Square) or 60 (Transport) apart, and 20
apart around the point of no return.

| Column | Meaning |
|---|---|
| `task`, `scene` | which failed episode |
| `step` | the moment the attempts start from |
| `trials`, `successes` | 8 attempts with fresh noise; 16 or 32 where 8 could not tell whether the rate is above or below 20 % |

### `middle_retries.csv` (1,608 rows)

Question 1. Different ways to retry, from step 0 and from up to four moments around the point of no return.

| Column | Meaning |
|---|---|
| `task`, `scene`, `step` | failed episode and moment |
| `position` | `start` (step 0), `before` (one or two measuring distances before the point of no return), `after` (at that point or one distance later) |
| `arm` | `fresh_noise`, `one_chunk` (only the first chunk is perturbed), `to_the_end` (every chunk is perturbed), `fresh_noise_again` (repeated later with new random numbers, because the first ones were also used to find the point of no return) |
| `trials`, `successes`, `env_steps` | attempts from this moment |

### `stored_rescues.csv` (668 rows)

Question 2, and the comparison for questions 3 and 4. Every moment after step 0 at which one perturbed chunk had worked:
its first one or two rescues were tried again.

| Column | Meaning |
|---|---|
| `task`, `scene`, `step`, `position` | failed episode and moment, `before` or `after` its point of no return, as in `middle_retries.csv` |
| `arm` | `replay` (the stored actions of that chunk), `same_latent_noise` (the stored noise, new sampling), `fresh_perturbation` (a new random perturbation) |
| `rescue` | which stored rescue, 1 or 2; 0 for fresh perturbations |
| `trials`, `successes`, `env_steps` | attempts from this moment |

### `borrowed_rescues.csv` (120 rows)

Question 3, Transport. At the same moments, the rescue of the most similar moment of another failure. Compare with the
rows of `stored_rescues.csv` for the same `scene` and `step`.

| Column | Meaning |
|---|---|
| `scene`, `step`, `position` | the moment that borrows, `before` or `after` the point of no return |
| `from_scene`, `from_step` | the moment the rescue comes from |
| `distance` | how different the two moments look to the policy. Below 1.480 they count as alike: that is the median change within five steps of one episode, fixed before any borrowed rescue was tried. |
| `trials`, `successes` | attempts with the borrowed latent noise |

### `rescue_scores.csv` (6,232 rows)

Question 4, Transport. One row per random perturbation, scored by networks that never saw this failed episode (five-fold
cross-validation over episodes).

| Column | Meaning |
|---|---|
| `scene`, `step` | the state; scores are only compared within one state |
| `kind` | where the attempt comes from: `first` (question 1), `fresh` (question 2), `borrowed` (question 3), `borrowed_other` (question 3 with another way to measure likeness) |
| `success` | 1 if the attempt succeeded |
| `score_a` | scorer A: sees the state and the actions |
| `score_b` | scorer B: sees the state and the perturbed latent |
| `score_a_ranking`, `score_b_ranking` | the same networks trained to rank instead of to predict; reported, but not part of the rule |
| `score_a_shuffled`, `score_b_shuffled` | control: trained with shuffled outcomes, should be at 0.5 |

### `guessed_steps.csv` (61 rows)

Question 5, Transport. The point of no return of every failed episode and three guesses, each made without this episode.

| Column | Meaning |
|---|---|
| `scene` | the failed episode |
| `point_of_no_return` | as in `failures.csv` |
| `guess_from_time` | the clock alone: the median of the training episodes |
| `guess_learned` | a network that sees what a real robot has: the policy's features, the time, and how much its proposals differ |
| `guess_from_true_state` | the same with the true state of the simulator instead |

### `transport_tests.csv` (1,000 rows)

Questions 6 to 8. Test episodes on Transport.

| Column | Meaning |
|---|---|
| `policy` | `base` (300 demonstrations), `picked` (the same policy, the scorer picks 1 of 10), `teacher_retries` (retrained with 379 rescues of policy and scorer), `own_retries` (with 328 rescues of the policy alone), `teacher_retries_328` (with 328 random ones of the 379) |
| `scene`, `trials`, `successes` | test scene and its 5 episodes |

### `transport_retries.csv` (2,227 rows)

Questions 7 and 8. The 131 failures on 300 practice scenes, each retried 10 times from the start in 17 ways.

| Column | Meaning |
|---|---|
| `arm` | the way to retry, see below |
| `scene`, `trials`, `successes` | the failure and its 10 tries |
| `successes_first_5` | successes among the first five tries; those of `policy` and `teacher` became training data in question 8 |
| `env_steps` | simulator steps of all 10 tries |

The ways, by how every decision of the retry is made:

- `policy`, `policy_again`: plain retries, and ten more to sort the failures into unlucky, hard and never saved
- `teacher`: the scorer picks one of ten of the policy's own candidates
- `teacher_1500_episodes`, `teacher_3000_episodes`, `teacher_6000_episodes`: the same with a scorer trained on fewer episodes than 12,000
- `perturbed`, `perturbed_gently`, `path_only`: always SOE's exploration path, with noise of scale 2 (as published), 0.7 or none
- `every_other`, `every_other_gently`, `every_other_path_only`: the same in every other decision, the policy itself in between
- `half_at_random`: noise of scale 2 in half of the decisions, drawn at random
- `picks_from_10_own`, `picks_from_10_perturbed`, `picks_from_5_own_5_perturbed`: a second scorer, trained also on explored episodes, picks one of ten; SOE's candidates have noise of scale 0.7
- `random_from_5_own_5_perturbed`: chance picks one of the same ten

### `square_tests.csv` (7,600 rows)

Questions 12 and 13. Test episodes on Square.

| Column | Meaning |
|---|---|
| `policy` | `base`; `round_1`, `round_2`, `round_3` (after that many rounds of practice); `plain_retries` (round 1 without a scorer); `credit_1`, `credit_2` (question 13) |
| `demonstrations` | 60, 144 or 300 |
| `epochs` | length of the training; 350 unless the effect of the length was measured |
| `picked_by` | `none` for the policy alone, else the scorer that picks 1 of 10: `scorer_0` was trained on episodes of the base policy; `scorer_1`, `scorer_2` and `scorer_3` on those of the policy after round 1, 2 and 3 |
| `seed` | training seed |
| `group` | 1: the five episodes behind every comparison. 2: five more with other random numbers, used to sort the scenes into hard (0 or 1 success), medium (2 or 3) and easy (4 or 5). Sorting and comparing with the same episodes would make every new policy look better on hard scenes. |
| `scene`, `trials`, `successes` | test scene and its episodes |

### `square_retries.csv` (626 rows)

Question 12. The failures on 300 new practice scenes in each round, retried from the start.

| Column | Meaning |
|---|---|
| `round` | the round of practice they belong to: 1, 2 or 3 |
| `arm` | `policy` (plain retries), `teacher` (policy and scorer), `teacher_old_scorer` (round 3 only: the scorer of the round before) |
| `scene`, `trials`, `successes` | the failure and its tries: 20, or 10 for the policy alone in round 3 |
| `successes_first_10` | successes among the first ten tries |
| `first_success` | number of the first try that succeeded, 0 if none did; this try became training data |
| `steps_to_first_success` | simulator steps up to and including that try, or of all tries if none succeeded |
| `env_steps` | simulator steps of all tries |

### `square_rounds.csv` (3 rows)

Question 12. What each round of practice cost and gave.

| Column | Meaning |
|---|---|
| `round` | 1, 2 or 3 |
| `scorer_episodes`, `scorer_successes`, `scorer_steps` | the policy's own episodes for training the scorer, their successes and simulator steps |
| `practice_scenes`, `practice_failures`, `practice_steps` | new practice scenes, failures among them, simulator steps |
| `rescued`, `retry_steps` | failures rescued within 20 tries by policy and scorer, and the simulator steps until the first success |

### `square_scorer_scenes.csv` (6,048 rows)

Question 12. The policy on the scorer's scenes, one episode each, training seed 233: many more scenes than the test has,
so that small gains show.

| Column | Meaning |
|---|---|
| `scene` | scene of the scorer, 0 to 6047 |
| `base`, `round_1`, `round_2`, `round_3` | 1 if the policy of that round succeeded |

### `candidate_spread.csv` (2,821 rows)

Questions 6, 7 and 12. How different the 10 candidates of a policy are, in states of demonstrations it was not
trained on.

| Column | Meaning |
|---|---|
| `task` | `square` or `transport` |
| `policy` | on Transport `base_20_demonstrations` (questions 1 to 5) and `base_300_demonstrations` (questions 6 to 8); on Square as in `square_tests.csv`, with 60 demonstrations |
| `seed`, `demonstration`, `step` | training seed and state |
| `own_mm` | standard deviation of the hand's target position over 10 proposals, averaged over the steps played, the arms and x, y, z |
| `perturbed_mm` | the same for 10 proposals with SOE's perturbation; empty on Square, whose policies do not have it |

### `value_by_step.csv` (4,745 rows)

Question 13. Does the scorer, used as a value model, see during an attempt how it will end? Computed over the 20 plain
retries of each failure of round 1, among those still running at that step.

| Column | Meaning |
|---|---|
| `step`, `scene` | step of the attempts and practice scene; only scenes with both outcomes |
| `later_successes`, `later_failures` | attempts still running that later succeed or fail |
| `auc` | AUC of the value within this scene |

### `credited_segments.csv` (655 rows)

Question 13. The attempts of the plain retries of round 1, up to the first success of each failure, cut into segments of
8 steps. A segment is good or bad depending on how the value changes over it. The policy learns from all segments with
their label and is asked for good ones at test time.

| Column | Meaning |
|---|---|
| `scene`, `attempt` | practice scene and number of the try, from 0 |
| `success` | 1 if the attempt succeeded |
| `segments` | number of segments |
| `good_credit_1` | segments over which the value rises; all others are bad (policy `credit_1`) |
| `good_credit_2`, `bad_credit_2` | segments over which it rises or falls by more than 0.015, twice its noise; all others are unknown (policy `credit_2`) |
| `low_value`, `good_credit_1_low_value` | segments that begin with a value below 0.02, and how many of them are good for `credit_1` |
| `good_credit_2_early` | segments that are good for `credit_2` and begin in the first 160 steps, which are eight seconds |

### `value_example.csv` (63 rows)

Question 13. One failed attempt of `credited_segments.csv`, segment by segment, as an example of how the marks come about.

| Column | Meaning |
|---|---|
| `scene`, `attempt` | the attempt |
| `step` | first step of the segment |
| `value` | value at that step |
| `good_credit_1` | 1 if the value rises over the segment, so that `credit_1` learns it as good |

### `verifier_choices.csv` (400 rows)

Question 8. How well were the motions chosen in the retries that the policies on Transport learned from? For 100 attempts of
each kind, the scorer ranks the motion that was made at every decision among ten new candidates of the policy.

| Column | Meaning |
|---|---|
| `arm` | `policy` for plain retries, `teacher` for retries with the scorer |
| `scene`, `attempt` | practice scene and number of the try, 0 to 4 |
| `success` | 1 if the attempt succeeded |
| `decisions` | number of decisions in the attempt |
| `matter` | those in which the scores of the ten candidates differ by more than 0.01; the other columns count only these |
| `rank_sum` | sum of the ranks of the motions that were made, from 0 (the worst) to 1 (the best) |
| `best`, `worst` | number of motions with a rank of 0.9 and more, and of 0.1 and less |

### `verifier_check.csv` (6 rows)

Questions 6 and 12. Does a scorer look at the motion or only at the situation? Each scorer judges the segments of its own
validation episodes three times: as they are, and with the motions exchanged between segments.

| Column | Meaning |
|---|---|
| `task` | `square` or `transport` |
| `policy` | on Square `base`, `round_1`, `round_2` and `round_3`; on Transport `base_20_demonstrations` |
| `scorer` | the scorer that was trained on episodes of this policy |
| `segments` | number of segments it judges |
| `auc` | AUC of its predictions with the motions that were really made |
| `auc_swapped_alike` | the same with motions exchanged between similar situations: one of 500 groups of alike states, and the same 100 steps of the episode |
| `auc_swapped_any` | the same with motions exchanged between any two segments |

### `cpu_tests.csv` (9,000 rows)

The first experiment on a CPU: each policy in each of the 300 new test scenes, one try.

| Column | Meaning |
|---|---|
| `repetition` | 0 to 9 |
| `policy` | `before` (30 demonstrations), `own` (and its own successes), `shown` (and a person's in the same scenes) |
| `scene`, `success` | test scene, and 1 if the try succeeded |

### `cpu_failures.csv` (738 rows)

All three experiments on a CPU: every failure of the first policy in the 170 practised scenes.

| Column | Meaning |
|---|---|
| `repetition`, `failure` | which one |
| `tries` | the number of the retry that rescued it, 1 to 10, or 0 if none did |
| `explored` | 1 if one more try succeeded that explored in every plan |
| `own_steps`, `shown_steps` | length of the policy's own solution and of the person's; empty if the scene was not rescued |
| `own_grasps`, `shown_grasps` | how often the gripper closes in them |
| `itself`, `every_plan`, `every_second_plan` | successes among five new tries: by the policy itself, exploring in every plan, and in every other one |
| `exploring_tries` | like `tries`, for ten other retries that explore in every other plan, beginning with the first |
| `exploring_steps`, `exploring_grasps` | length of the solution that was found like this, and how often the gripper closes in it; empty if there is none |

### `cpu_scenes.csv` (3,000 rows)

The second experiment on a CPU: each policy in 100 of the test scenes.

| Column | Meaning |
|---|---|
| `repetition`, `policy`, `scene` | as in `cpu_tests.csv`: `before`, `own` or `shown` |
| `successes`, `trials` | five more tries in this scene |

### `cpu_plans.csv` (50 rows)

How different ten plans for the same moment are, at the start of an episode. Measured as in `candidate_spread.csv`.

| Column | Meaning |
|---|---|
| `repetition`, `policy` | as in `cpu_tests.csv`: `before`, `own` or `shown`; `exploring` is the policy `before` with SOE's exploration |
| `at_the_start_of` | `failures` or `test scenes` |
| `apart_mm` | the median over these states |

### `cpu_explored.csv` (6,000 rows)

The third experiment on a CPU: practice by itself and practice with exploring, in the 300 new test scenes.

| Column | Meaning |
|---|---|
| `repetition` | 0 to 9 |
| `policy` | `own`, the same policy as in `cpu_tests.csv`, and `explored`, which has learned from the retries that explored |
| `scene` | test scene |
| `successes`, `trials` | two more tries in this scene |

### `cpu_moments.csv` (1,080 rows)

The failures behind the demo of our idea: 54 failed attempts of the policy `before` of two repetitions, in the first 60
test scenes. Each attempt is put back to each of its 20 seconds.

| Column | Meaning |
|---|---|
| `repetition`, `scene`, `second` | which failed attempt, and to which second it is put back |
| `alone` | successes among ten tries of the policy from there |
| `changed` | successes among ten tries that explore for one second and then leave the rest to the policy |

### `quoted.csv` (15 rows)

Numbers copied from the notes of the study, because the data behind them were not kept or are too large.

| Column | Meaning |
|---|---|
| `number` | `auc_past_the_point_of_no_return` (question 5), `candidate_spread_by_epoch` (question 12, policy with 144 demonstrations), `examples_for_the_scorer` and `auc_on_held_out_scenes` ([the scorer](#how-the-scorer-is-built)), or `decisions_with_scores_apart` (question 8: in how many decisions the scores of ten candidates differ by more than 0.01) |
| `setting` | which model or policy, or how long the policy was trained |
| `value`, `unit` | the number. The spread is the distance of the candidates from their average, the median over 20 states. |

## How the intervals are made

- **Bootstrap.** The scenes, or the failed episodes, are drawn again with replacement 10,000 times with a fixed seed.
  All attempts on one scene stay together, and two policies are always compared on the same scenes. For retries from
  the middle, the differences are averaged within a failed episode first, so that every failure counts once.
- **Student's t.** For the experiments on a CPU, over their ten repetitions.
- **Wilson.** For the share of failures that can be saved or are lost midway, and for the pooled attempts of question 1.
  Attempts from one failure are not independent, so the intervals of the pooled attempts are a little too narrow; the
  rules rest on the bootstrap.

## Read with care

- **Luck of training.** The intervals cover the choice of scenes and the randomness of episodes. They do not cover the
  luck of training a policy. Only the reproduction (4), questions 12 and 13 (3) and the experiments on a CPU (10) use
  several training seeds; `results.json` lists the seeds of every round.
- **A small gain in round 2.** On the 200 test scenes it is not sure: +2.0 points [-0.6, +4.6]. On the scorer's 6,048
  scenes it is small but sure: +2.1 points [+0.8, +3.4]. Round 3 brings nothing sure on either: +0.4 points [-1.7, +2.5]
  on the test scenes and +0.2 points [-1.0, +1.5] on the scorer's.
- **Tries per failure.** `rescued_within` averages over the order of the 20 recorded tries, so with 20 tries it is the
  plain count: 92 of 110 for the policy alone and 97 of 110 with its scorer. `rescued_within_projected` instead takes
  the measured rate of each failure and computes 1 - (1 - rate)^tries. That is a little too low, by up to three
  failures.
- **Two measures of spread.** `candidate_spread.csv` holds a standard deviation along each axis, `quoted.csv` a distance
  in space, which is larger: for the base policy with 60 demonstrations they are 2.49 mm and 4.2 mm. Compare numbers
  within one table only.
- **Good segments.** 87 % of the segments called good by the first rule come from failed attempts, but so do 91 % of all
  segments, because failures are longer and more frequent.

## `results.json`

One entry per topic: `reproduction`, `practised_scenes`, `saved_from_the_middle`, `skill_or_luck`, `transfer`,
`which_rescue`, `when_to_step_in`, `picking`, `first_loop`, `exploring`, `practice`, `scorer_and_motion`, `value_credit`,
`surer`, and for the
CPU `yardstick`, `explained` and `repaired`. Every number has the same fields:

```json
{"what": "gain from picking", "value": 11.3, "unit": "points", "table": "transport_tests.csv", "low": 7.3, "high": 15.4}
```

`low` and `high` are the 95 % interval; plain counts have none. Shares are in percent and differences in points.
`value_credit.auc_curve` holds the whole curve of the value model, step by step, and `scenes_solved_in_0_to_5_tries` the
share of the scenes that a policy solves in none, one, ... all of its five tries. `yardstick` also has the success in
`each` of the ten repetitions.
