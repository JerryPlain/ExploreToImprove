<div align="center">

# ExploreToImprove

**Targeted Exploration for Robot Policy Self-Improvement**

[![Python](https://img.shields.io/badge/python-3.10%20to%203.12-3776AB?logo=python&logoColor=white)](#getting-started)
[![Tasks](https://img.shields.io/badge/tasks-RoboMimic-6f42c1)](https://robomimic.github.io)
[![Policy](https://img.shields.io/badge/policy-diffusion%20%7C%20flow%20matching-d98e04)](#background-soe)
[![Tests](https://github.com/JerryPlain/ExploreToImprove/actions/workflows/ci.yml/badge.svg)](https://github.com/JerryPlain/ExploreToImprove/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**[Demo page](https://jerryplain.github.io/ExploreToImprove/)** · **[Explained video, 9 min](https://jerryplain.github.io/ExploreToImprove/#video)** · **[Study in detail](study/README.md)** · **[Code of the large experiments](study/code/README.md)**

<a href="https://jerryplain.github.io/ExploreToImprove/"><img src="docs/assets/film.webp" width="100%" alt="Ten simulated robots try to put a square nut on a peg in the same scene. At the start two of them succeed, after the first round of practice six, after the second round all ten, and after the third round eight. Then one failed attempt is shown. New tries from its first seconds mostly work, and from second 7 on none of them does. If the robot changes only this second, eight of ten tries work."></a>

</div>

A robot policy is usually trained on demonstrations, which a person records by steering the robot through the task. After the training it still fails in some scenes, and the usual remedy is to record more demonstrations. In this project the policy practises by itself instead. It tries the task in new scenes, retries the ones where it failed, and is then trained again on the attempts that worked.

We ran three rounds of this on the task *Square*, in which a robot arm puts a square nut on a peg. The success rate in new test scenes rose from 59 % to 71, 73 and 74 %, without any new demonstration. On *Transport*, where two arms hand over a hammer, one round raised it from 54 to 69 %.

Most of the gain came from the first round, and the rest of the project follows from this. We examined how a failed scene should be retried so that the policy learns more from it, and when it is worth exploring. We tried an idea of our own, which goes back to the moment in which an attempt went wrong and changes only that second. And we tested three ideas from other papers for learning more from the same attempts.

Both tasks come from the [RoboMimic](https://robomimic.github.io) benchmark, and all experiments run in simulation.

## Overview

<p align="center"><img src="docs/assets/overview.png" width="100%" alt="Overview of the method. The upper row shows one round of self-improvement in five pictures. 1, learn from a person: the robot arm carries a nut to a peg, and the way of the nut is drawn in violet. 2, practise: twelve robots in different scenes, eight succeed and four fail. 3, try again: a failed scene is tried again ten times. 4, keep what worked: the training data grows from 60 demonstrations to 157, 235 and 293 episodes. 5, train again: the success rate rises from 59 to 71, 73 and 74 per cent. An arrow leads from the last step back to the second. The lower half shows three ways to try again on the same task: plain retries, whose ways are nearly the same and mostly fail; exploration with SOE, whose ways differ more; and our idea, in which the robot goes back into the failed attempt and only one second is changed."/></p>

The upper row shows one round of self-improvement on Square. A person records 60 demonstrations, and a diffusion policy is trained on them. This policy practises in 300 new scenes, in which the nut lies in different places, and fails in 110 of them. Each of these scenes is set up again, and the policy gets up to 20 more tries. In this way, 97 of the 110 scenes are solved. The successful retries are added to the demonstrations, and a new policy is trained from scratch on all of these episodes. It then starts the next round.

How much the policy can learn is decided in the third step, because a retry only teaches something new if it is different from the failure. The lower half of the figure shows the three ways to retry that we compared:

- **(a) Plain retry.** A diffusion policy starts from random numbers. With new random numbers it moves a little differently, and sometimes this is enough.
- **(b) Exploration.** [SOE](https://arxiv.org/abs/2509.19292), a published method, adds noise inside the policy, so that the tries differ more. We used it as our starting point and examined when it helps.
- **(c) Our idea.** We go back to the second in which the failure was decided, let the robot explore for this one second, and leave the rest of the attempt to the policy.

### From one experiment to the next

| | What we did | What we saw | What followed from it |
|:---:|---|---|---|
| 1 | The policy practises for [three rounds](#three-rounds-of-self-improvement). | The success rate rises from 59 to 71 %, and then only to 73 and 74 %. The policy's motions have become so similar that there is less and less to learn from its retries. | The retries have to differ more from the failure. |
| 2 | We add [exploration with SOE](#background-soe) to the retries. | The tries differ more, but the exploration also disturbs motions that would have worked. | We have to find out where exploration is worth it. |
| 3 | We compare exploration in [easy and hard scenes](#when-exploration-helps). | In the hardest scenes, 48 instead of 33 % of the retries work, and in the easiest ones 59 instead of 71 %. | The robot should explore only where the policy is stuck. The same should hold within one attempt. |
| 4 | [Our idea](#our-idea-go-back-to-the-mistake-and-change-one-second): the robot goes back to the second of the mistake and explores only there. | This rescues 48 of 66 failures, and the policy alone rescues 14. Finding the second takes about 200 tries for each failure. | It would be cheaper to learn more from the attempts that one already has. |
| 5 | We test [three ideas from other papers](#three-ideas-that-did-not-help) for this. | A memory of rescues, a verifier that chooses the motions, and marks for the good parts of failures do not make the policy better. | What the policy needs are complete successes in scenes where it has failed. |

## Three rounds of self-improvement

| Square | Start | Round 1 | Round 2 | Round 3 |
|---|:---:|:---:|:---:|:---:|
| failures in 300 new practice scenes | | 110 | 89 | 76 |
| of these, solved in a retry | | 97 | 78 | 58 |
| episodes in the training data | 60 | 157 | 235 | 293 |
| **success rate in 200 test scenes** | **59 %** | **71 %** | **73 %** | **74 %** |
| 95 % confidence interval | 55–64 % | 67–75 % | 69–77 % | 69–78 % |

<p align="center"><img src="docs/assets/rounds.png" width="100%" alt="Three rounds of self-improvement on Square. (a) The success rate in new test scenes rises from 59 to 71, 73 and 74 per cent. (b) The share of the scenes that are always solved in five attempts grows from 22 to 44, 51 and 53 per cent, while the share that is never solved stays between 10 and 12 per cent. (c) Ten motions sampled for the same situation lie 2.5 mm apart before the first round and 1.5, 1.1 and 1.0 mm after the rounds."/></p>

<sub>The policy never practises in the test scenes. The numbers after a round are averages over three trainings. In these rounds, a second network (a *verifier*, see [below](#choosing-the-motions-with-a-verifier)) helped to choose the motions of the retries. Without it, the first round leads to 69 %. On Transport, the policy started from 300 demonstrations and retried without a verifier.</sub>

Most of the gain comes from the first round, and parts (b) and (c) of the figure show why. The policy learns to repeat what has worked before, so scenes that it solved only now and then are afterwards solved almost every time. The scenes that it never solves do not become fewer, because it has nothing to learn from there. At the same time, the motions that it samples for one and the same situation become more and more similar. Its retries then differ less from the failures, and there is less to learn from them.

To learn more from a failure, the retries have to differ more from it. This is the purpose of exploration.

## Background: SOE

[SOE](https://arxiv.org/abs/2509.19292) (Jin et al., 2025) is a published method for this problem, and our project started from it. It deals with policies that were trained on very few demonstrations and therefore do almost the same thing every time. After 20 demonstrations on Transport, ten motions sampled for the same situation differ by only 0.4 mm. If such a policy fails in a scene, it mostly fails in the retries as well, and there is nothing to learn from.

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

SOE explores in every failed scene and in every step. The next experiments examine whether it should.

## When exploration helps

The noise of SOE lets the robot try something new, but it also disturbs motions that would have worked without it. We therefore compared retries with and without exploration on the same failures. The policies had been trained on more data than in the section before, 300 demonstrations on Transport and 30 on Square. The Square part uses a small policy that runs on a CPU, so that everybody can repeat it.

<p align="center"><img src="docs/assets/explore.png" width="100%" alt="When exploration helps. (a) Share of the retries that work, from the hardest failures on the left to the easiest on the right. On Transport, plain retries reach 33, 40, 62 and 71 per cent, exploration in every other step 48, 53, 50 and 59. On Square the lines cross in the same way. (b) All failures on Transport together: plain retries 48 per cent, exploration in every step 31, the same without noise 34, exploration in every other step 52."/></p>

**Exploration helps in hard scenes and does harm in easy ones.** In the figure, the failures are sorted by how often plain retries solve them. On the hardest failures on Transport, 33 % of the plain retries work, and 48 % of the retries with exploration. On the easiest failures it is the other way round, with 71 and 59 %. The two lines cross where about half of the plain retries work. We found this only after the experiment, so we tested it again on Square with new tries and a rule that was fixed beforehand. There, too, exploration helps in the hard scenes and not in the easy ones. In scenes where ten plain retries had all failed, 4 % of further plain retries worked, and 13 % of the retries with exploration.

**The robot should explore in every other step.** With exploration in every step, only 31 % of all retries on Transport worked, compared with 48 % of the plain retries. The noise is not the reason, because the result is almost as low without it. The reason is the second network. While it is switched on, the policy works with features that were compressed to 16 numbers and restored again, and the small errors of this add up over the attempt. If the exploration is switched on only in every other step, this does not happen.

**The policy also learns more from it.** On Square, we ran one round with plain retries and one round with exploration in every other step, for the same failures and with the same number of tries. This was repeated ten times with different demonstrations, scenes and trainings. With exploration, one round raised the success rate by 11.1 points on average, and with plain retries by 7.7 points. The difference of 3.4 points has a 95 % confidence interval from 0.5 to 6.2.

<p align="center"><img src="docs/assets/learn.png" width="100%" alt="One round with plain retries and one round with exploration in every other step, on Square. (a) After ten retries, 69 per cent of the failures are solved with plain retries and 76 per cent with exploration. (b) The success rate rises from 58 to 66 per cent with plain retries and to 69 per cent with exploration. Every repetition is drawn as a line. (c) Scenes that are never solved in two attempts: 22 per cent after plain retries and 17 per cent after exploration."/></p>

So exploration is worth it where the policy is stuck, and it costs something wherever the policy already knows what to do. We expected the same within a single attempt, and this led to our own idea.

## Our idea: go back to the mistake and change one second

### Motivation

Large parts of a failed attempt are usually fine. The robot moves to the nut, picks it up and carries it to the peg. Only one part goes wrong, for example the grasp, and because of it the nut does not get onto the peg at the end. If the robot tries again from the beginning and explores all the time, as in SOE, it has to repeat all the parts that already worked, and the exploration can spoil them.

If the mistake is limited to one moment, the repair should be, too. So we go back to this moment, let the robot explore for one second, and then leave the rest of the attempt to the policy. The parts before the mistake stay as they were, and we also learn in which second the attempt was decided.

### Finding the second

A mistake is often made long before one can see it. We therefore find it by trying. In the simulator, the complete state of the robot and the objects can be saved at every step and restored later. For each failed attempt we do the following:

1. We put the robot back to one moment of the failed attempt after the other.
2. From each of these moments, the policy finishes the attempt by itself, without exploration. This is repeated many times with new random numbers.
3. We count how many of these tries work. As long as some of them do, the attempt can still be saved. From some second on, almost none of them work, no matter how often the policy tries. By then the mistake has been made. We call this second the *point of no return*.

<p align="center"><img src="docs/assets/moment.png" width="100%" alt="Our idea on one failure. (a) Four pictures of the failed attempt: the hand grips the nut, carries it, sets it down on the edge of the peg, and the nut tips over. Below, a bar for each of the 20 seconds shows how many of ten new tries work from there: 8, 9, 9, 8, 6, 6 and 3 from the seconds 0 to 6, and none from second 7 on. With one changed second at second 7, 8 of ten tries work. (b) Failures that were decided on the way and could be rescued from there on: on Square 2 of 17 when the policy tries again and 10 with one changed second, on Transport 12 and 38 of 49, together 14 and 48 of 66."/></p>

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

Finding the second needs a simulator and many tries, on average 171 for each failure on Square and 252 on Transport. We used it to understand the failures, and not as a cheaper way to collect training data. Whether a policy improves more if it is trained on rescues with one changed second has not been tested yet.

Since these tries are expensive, we also looked for ways to learn more from the attempts that are already there.

## Three ideas that did not help

A round of practice leaves hundreds of attempts behind, and only the successful retries are used for the training. Recent papers suggest three ways to get more out of them. A rescue can be stored and used again in other scenes, a network can learn from all attempts which motions succeed, and the good parts of failed attempts can be learned as well. We tested a simple version of each. None of them made the policy better, and for each one we looked for the reason.

<p align="center"><img src="docs/assets/tried.png" width="100%" alt="Three ideas from other papers, each with how it works, the result and the reason. (a) Storing a rescue as a skill: the situation and the noise that worked are kept in a memory, and in another failure the noise of the most similar situation is used for one second. In the same state it works in 54 instead of 33 per cent of the tries, in a similar state of another failure in 36 instead of 33. How similar the two situations are makes no difference. (b) Choosing the motions with a verifier: the policy samples ten motions and the verifier picks the best one. More retries work, 56 instead of 48 per cent, but the policy trained on them is not better. After ten tries, nearly the same failures are solved. In the decisions in which the scores differ, 75 per cent of the motions are among the best with the verifier and 19 per cent in plain retries. (c) Credit for the good parts of failed attempts: parts in which the predicted success rises count as good. The success rate falls from 69 to 63 and 61 per cent, because 62 per cent of the good parts come from attempts that were already lost."/></p>

### Storing a rescue as a skill

*The idea.* If one changed second has rescued a failure, it could be stored and used again in similar situations, like a small skill. Two recent methods work with such a memory. [Retrieve-then-Steer](https://arxiv.org/abs/2605.10094) stores motions that have worked and steers the policy towards them when the scene looks similar. [Rewind-IL](https://arxiv.org/abs/2604.16683) stores states in which everything was still fine and returns to them after a failure.

*What we did.* We collected 120 moments on Transport, from 54 failures, in which one second of exploration had led to success. For each of them we stored the situation and the noise. The situation is described as the policy itself sees it, by the mean and the spread of the 16 numbers of SOE. When the robot was stuck in another failure, we looked up the most similar situation in the memory, used its noise for one second and let the policy do the rest. For comparison, the robot explored at the same moment with new random noise.

*The result.* In exactly the same state, the stored noise works much more often than new noise, in 54 instead of 33 % of the tries on Transport and in 74 instead of 40 % on Square. A rescue is therefore not just luck. In a similar state of another failure, however, it works in 36 % of the tries and new noise in 33 %, which is no measurable difference.

*Why it did not help.* The noise is not a motion. It only says how the robot should deviate from what the policy would do at that moment. Whether this deviation is the right one depends on small details, for example on which side of the handle the fingers are, and two situations that look the same to the policy can need opposite corrections. Two measurements fit this explanation. It made no difference how similar the two situations were. And a network that we trained on 14,904 recorded tries could not predict which noise would work in a new failure. It was right in 53 % of the comparisons, where guessing gives 50 %.

*Conclusion.* It is worth knowing at which moment to explore, because at these moments new exploration works in 33 % of the tries and the policy alone in 14 %. The noise itself is not worth storing. A rescue should be used as a complete successful attempt in the training data.

### Choosing the motions with a verifier

*The idea.* A verifier is a small network that looks at the situation and at a planned motion and predicts whether the attempt will succeed. The robot can then compare several motions and carry out the most promising one. [UF-OPS](https://arxiv.org/abs/2603.10282) trains such a network on the policy's own attempts and steers the robot with it while it acts. We hoped that retries chosen in this way would also be better training data.

<p align="center"><img src="docs/assets/verifier.png" width="100%" alt="The verifier. (a) What it learns from: the policy acts once in each of 6,048 new scenes. Every 0.4 seconds of an attempt give one example, with the situation, the planned motion and the time. If the attempt succeeds, all its examples get the label 1, otherwise 0. (b) How it is built: the situation, 46 numbers, and the motion, 160 numbers, each pass through two layers of 64 units. Together with 64 numbers for the time they are joined to 192 numbers, followed by layers of 128 and 64 units and a sigmoid, which gives the probability of success. (c) How it is used: the policy samples ten motions, the verifier scores them, and the robot carries out 0.4 seconds of the best one. In 92 per cent of the decisions on Transport and 64 per cent on Square the ten scores differ by less than 0.01."/></p>

*How the verifier is built.* We followed the classifier of UF-OPS. Before it can judge anything, it needs attempts to learn from, so the policy first acted once in each of 6,048 new scenes on Square and 12,000 on Transport. The policy plans a new motion every 0.4 seconds, and each of these decisions is one example, which gives 268,944 examples on Square. An example consists of three inputs:

- the *situation*, which is what the policy sees. On Square these are the positions of the nut, the hand and the fingers in the last two steps, together 46 numbers. On Transport, the verifier gets the output of the policy's own image encoder.
- the *motion* that the policy has planned, which is the pose of the hand and the opening of the fingers in the next 16 steps, together 160 numbers.
- the *time* that has passed since the start of the attempt.

The label $y$ is 1 if this attempt succeeded in the end, and otherwise 0. All examples of one attempt have the same label, so nobody tells the verifier in which second an attempt went wrong.

Situation and motion first pass through two small layers each. The results are joined with the time, and two more layers turn them into one number $p$ between 0 and 1, the predicted probability that the attempt will succeed. The network is trained with the usual loss for such a yes-or-no question, the cross-entropy. A second term, also from UF-OPS, keeps successful and failed examples apart in the last hidden layer. The formula is in part (b) of the figure. In scenes that were not used for the training, the verifier tells successes from failures well, with an AUC of 0.91 on Square and 0.85 on Transport (0.5 is guessing and 1 is perfect).

*How we used it.* In every decision of a retry, the policy sampled ten motions for the same situation. The verifier scored them, the robot carried out the first 0.4 seconds of the best one, and then the choice was made again. The policy itself was not changed for this. The successful retries were added to the training data, as before.

*The result.* The retries worked more often, 56 instead of 48 % on Transport. But the policy that was trained on them was not measurably better than the one trained on plain retries, with 71 compared with 69 % on Square and 70 compared with 69 % on Transport.

*Why it did not help.* There are two reasons:

1. The retries with the verifier solved nearly the same failures. If the policy may try each failure ten times, it solves most of them by itself. On Transport, plain retries solved 124 of the 131 failures and retries with the verifier 129, and 123 of them were the same. The new policy therefore learned from nearly the same scenes.
2. Better-chosen motions did not teach the policy more. On Transport, the scores of the ten motions differ by more than 0.01 in only 8 % of the decisions, which is about seven times in an attempt. We looked at these decisions in the retries that the policies had learned from. With the verifier, the robot had made one of the best motions in 75 % of them, and in the plain retries in 19 %. The scores are the verifier's own, so this is not an independent judgement. Still, the two sets of training data were clearly different in this respect, and both policies became equally good.

The ten scores are so similar because the verifier mostly judges the situation and hardly the motion. Its training data contain only one motion for each situation, so it cannot learn which of two motions is the better one. We checked this on Square by giving it the motion of another, similar situation, and it still judged nearly as well as before (AUC 0.90 instead of 0.91).

*Conclusion.* A verifier is useful while the robot is doing the task. There the success rate rose by 7 points on Square and by 11 on Transport, probably because small advantages add up over the many steps of an attempt. For collecting training data it was not worth the effort. It has to be trained first, which took seven times as many simulator steps as all plain retries, and we would rather use these steps for retries in more scenes.

### Credit for the good parts of failed attempts

*The idea.* A failed attempt is normally thrown away, although large parts of it may have been right. [RECAP](https://arxiv.org/abs/2511.14759), the method behind π*₀.₆, keeps these parts. A value function estimates at every moment how likely the task is to succeed. Where this value rises, the part of the attempt is marked as good, otherwise as bad. The policy learns from everything, together with the mark, and is later asked for good motions. [CFGRL](https://arxiv.org/abs/2505.23458) does the same for diffusion and flow matching policies.

*What we did.* We took the 655 plain retries of the first round on Square, of which 563 had failed, and cut them into parts of 0.4 seconds. The verifier from the section above served as the value function, because it is good at judging situations. The new policy learned from all parts with their marks and was asked for good ones in the test.

*The result.* The success rate was 63 %, compared with 69 % for the policy that had learned only from the successful retries. In a second version, a part only counted as good or bad if the value changed clearly. This led to 61 %.

*Why it did not help.* Part (c) of the figure shows one failed attempt. After 6.4 seconds the value has dropped to zero, and the attempt is lost. The robot goes on for another 19 seconds, the value still moves up and down a little by chance, and 17 of these 47 parts are marked as good. Altogether, 62 % of all good marks belong to attempts that were already lost. The second version removes most of these marks. But then most of the remaining ones lie in the first eight seconds, when the value cannot tell yet how an attempt will end. After five seconds, it is right in only 63 % of the comparisons between a later success and a later failure.

*Conclusion.* We would train only on complete attempts that have succeeded, because there the outcome is certain. Marks for single parts need a value function that is reliable at every moment, and this can be checked beforehand, by looking at how well it separates later successes from later failures at each second.

### What the three ideas have in common

All three start from attempts that the policy has already made, and none of them led to successes in scenes that had not been solved before. The stored noise did not solve new failures, the verifier solved nearly the same ones as plain retries, and the marks added parts of attempts that had failed.

What did help was different in exactly this point. The first successes in the failed scenes brought 10 to 15 points. Exploration solved more of these scenes, 76 instead of 69 % with the small policy on Square, and there the policy gained 11.1 instead of 7.7 points. From this we conclude that a policy gets better from complete successes in scenes where it has failed, and that it matters little how carefully one chooses among its own motions.

## Compared with demonstrations

If successes in failed scenes are what counts, a person could provide them as well, by demonstrating the task in these scenes. We measured how much this brings, on Square with the small policy. Training on about 50 of its own successful retries raised the success rate from 58 to 66 %. With a person's demonstrations of the same 50 scenes, it rose to 79 %.

The scenes and the number of successes are the same in both cases, so the difference comes from the motions. In its own successes, the policy sees motions that it already makes now and then, and it becomes surer of them. The person shows it something that it would not have done by itself. The person's demonstrations are also shorter, 151 instead of 190 steps on average, and in 23 % of its own successes the policy closes the gripper more than once, which a person hardly ever does. We have not tested which of these differences matters most.

Practising thus gives a little more than a third of the improvement, and nobody has to steer the robot for it. Exploration goes a step in the same direction, because it leads to successes that the policy alone finds only rarely. The table compares the changes that we tried by what they add for the policy:

| Where the successes come from | What is new for the policy | Gain over plain retries | 95 % interval |
|---|---|:---:|:---:|
| a verifier chooses among the policy's motions | almost nothing | +2.2 on Square<br>+1.0 on Transport | −1.7 to +5.9<br>−3.2 to +5.2 |
| exploration in every other step | more failures are solved, 76 instead of 69 % | +3.4 | +0.5 to +6.2 |
| a person demonstrates the same scenes | motions that it would not have made by itself | +13.3 | +8.8 to +17.7 |

<sub>In points of success in new test scenes. The last two rows come from the small policy on Square.</sub>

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
| *Three ideas from other papers* | | | |
| The noise of a rescue in the same state, compared with new noise | Square | **+39.6** | +29.0 to +50.5 |
|  | Transport | **+21.0** | +15.8 to +26.4 |
| The same noise in a similar state of another failure, compared with new noise | Transport | +0.2 | −11.5 to +12.5 |
| Training on retries with a verifier, compared with plain retries | Square | +2.2 | −1.7 to +5.9 |
|  | Transport | +1.0 | −3.2 to +5.2 |
| The verifier while the robot acts, compared with the policy alone | Square | **+7.2** | +3.0 to +11.3 |
|  | Transport | **+11.3** | +7.3 to +15.4 |
| Training also on the good parts of failures, compared with plain retries | Square | **−6.0** | −9.5 to −2.6 |

Bold: the whole 95 % interval lies on one side of zero. Every difference is first computed for each scene or failure and then averaged, so it can differ from the difference between two percentages in the text.

</details>

## Insights

Taken together, the experiments say that **a policy gets better from complete successes in scenes where it has failed, and that choosing more carefully among its own motions hardly helps.** This is what we would do in the next project, and why:

1. **Use the tries to solve more failures, instead of choosing better motions.** With a verifier, the retries contained far more of the policy's best motions, 75 instead of 19 % in the decisions in which it made a difference. They solved nearly the same failures, though, and the new policy was equally good. With exploration, more failures were solved (76 instead of 69 %), and the policy gained more (11.1 instead of 7.7 points). We would therefore retry every failure up to ten times, add every success to the training data, and spend the remaining time on new scenes.
2. **Measure after every round how similar the policy's motions have become.** A policy that learns from its own successes becomes surer of what it already does, and this uses up what it can learn from. On Square, ten motions for the same situation were 2.5 mm apart at the start and 1.0 mm after three rounds. In the same time, the share of scenes that it always solves rose from 22 to 53 %, but the share that it never solves stayed between 10 and 12 %. When this happens, another round of the same kind brings little (0.4 points in our third round). The policy then needs exploration in the unsolved scenes, or a few demonstrations of them.
3. **Explore only where the policy is stuck, and only briefly.** Ten plain retries show in which scenes this is the case. In the hardest scenes, exploration in every other step raised the share of successful retries from 33 to 48 %, and in the easiest ones it lowered it from 71 to 59 %. In a simulator one can also find the second in which an attempt was decided. One second of exploration at this point rescued 48 of 66 failures, compared with 14 by the policy alone, and exploring until the end of the attempt was not better.
4. **Try it out instead of predicting it, wherever a state can be restored.** We replaced tries by a prediction several times, and it was never good enough. The noise that had rescued one failure did not work better than new noise in a similar one, and a network could not tell beforehand which noise would work (53 % right, where guessing gives 50 %). Another network was to name the second of the mistake, and it was further off than a rule that only looks at the clock. Of the parts that a value function called good, 62 % came from attempts that were already lost. Small differences of position decide between success and failure, and the networks did not see them.
5. **Test a verifier within one situation before relying on it.** Ours was good at telling successes from failures (AUC 0.91), but this came mostly from the situation. To find out, one can exchange the motions between similar situations in the test data. If the verifier is still as good as before, it does not look at the motion. While the robot was doing the task, it was useful all the same and raised the success rate by 7 to 11 points.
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
