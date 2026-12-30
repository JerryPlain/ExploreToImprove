# The study: tables and numbers

What makes a robot policy improve from its own failures? We asked this step by step with simulated robots, and wrote
down the outcome of every attempt. This folder holds those outcomes as small tables. One script recomputes every number
from them, with its 95 % interval:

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

**Whose policies these are.** The policies with images in the reproduction and in questions 1 to 5 are those of SOE
(Jin et al., [SOE: Sample-Efficient Robot Policy Self-Improvement via On-Manifold
Exploration](https://arxiv.org/abs/2509.19292)) in its public configuration. The low-dimensional ones, and the image
policies of questions 6 to 8, follow UF-OPS (Attarian et al., [Update-Free On-Policy Steering via
Verifiers](https://arxiv.org/abs/2603.10282)), which also is where the learned scorer comes from. Their training code is
not part of this repository; the tables are.

## Words used below

| Word | Meaning |
|---|---|
| scene | One starting position of all objects. |
| chunk | The actions the policy plays before it looks again: 20 or 8 steps. |
| fresh noise | The policy goes on by itself, only with new random numbers. |
| perturbation | SOE's way to explore: random *latent noise* (scale 2) is added to the policy's inner description of the situation, which is then turned into actions. |
| point of no return | The first measured step from which fresh noise surely succeeds in fewer than 20 % of the attempts, there and at every later measured step. |
| scorer | A small network, trained on the policy's own episodes, that predicts success from the state and the proposed actions. |
| picking | At every decision the policy proposes 10 candidates and the scorer picks the one with the best score. |
| plain retries | The policy retries its failures by itself, without a scorer. |
| AUC | The chance that a random success gets a higher score than a random failure. 0.5 is guessing, 1 is perfect. |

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

Question 8 also had side experiments that are not in these tables. In short: without a scorer, no gentler use of SOE's
perturbation was surely better than plain retries, and a scorer that could also pick SOE's candidates did no better than
one that picked among the policy's own.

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

### `transport_retries.csv` (524 rows)

Questions 7 and 8. The 131 failures on 300 practice scenes, each retried 10 times from the start in four ways.

| Column | Meaning |
|---|---|
| `arm` | `policy` (plain retries), `policy_again` (ten more), `perturbed` (SOE's perturbation in every chunk), `teacher` (policy and scorer) |
| `scene`, `trials`, `successes` | the failure and its 10 tries |
| `successes_first_5` | successes among the first five tries; these became training data in question 8 |
| `env_steps` | simulator steps of all 10 tries |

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

### `quoted.csv` (9 rows)

Numbers copied from the notes of the study, because the data behind them were not kept.

| Column | Meaning |
|---|---|
| `number` | `auc_past_the_point_of_no_return` (question 5) or `candidate_spread_by_epoch` (question 12, policy with 144 demonstrations) |
| `setting` | which model, or how long the policy was trained |
| `value`, `unit` | the number. This spread is the distance of the candidates from their average, the median over 20 states. |

## How the intervals are made

- **Bootstrap.** The scenes, or the failed episodes, are drawn again with replacement 10,000 times with a fixed seed.
  All attempts on one scene stay together, and two policies are always compared on the same scenes. For retries from
  the middle, the differences are averaged within a failed episode first, so that every failure counts once.
- **Wilson.** For the share of failures that can be saved or are lost midway, and for the pooled attempts of question 1.
  Attempts from one failure are not independent, so the intervals of the pooled attempts are a little too narrow; the
  rules rest on the bootstrap.

## Read with care

- **Luck of training.** The intervals cover the choice of scenes and the randomness of episodes. They do not cover the
  luck of training a policy. Only the reproduction (4) and questions 12 and 13 (3) use several training seeds;
  `results.json` lists the seeds of every round.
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

One entry per topic: `reproduction`, `saved_from_the_middle`, `skill_or_luck`, `transfer`, `which_rescue`,
`when_to_step_in`, `picking`, `first_loop`, `practice`, `value_credit` and `surer`. Every number has the same fields:

```json
{"what": "gain from picking", "value": 11.3, "unit": "points", "table": "transport_tests.csv", "low": 7.3, "high": 15.4}
```

`low` and `high` are the 95 % interval; plain counts have none. Shares are in percent and differences in points.
`value_credit.auc_curve` holds the whole curve of the value model, step by step, and `scenes_solved_in_0_to_5_tries` the
share of the scenes that a policy solves in none, one, ... all of its five tries.
