# R3 findings (chapters 7 post-training, 8 reasoning-and-rl-for-llms, 9 evaluation)
Read: 100 of 100 questions, in the shuffled order.

All three chapters' `test_solutions.py` pass (98 tests). I re-derived the printed numbers by hand or in my own scratch
scripts (`c1.py` in my scratch directory). Every arithmetic result I checked matches, except where noted below.

## iq:iv2:post-training:31  [severity: wrong]
Where: answer paragraph 1 (last sentence)
Claim: "A KL coefficient tuned against the noisy model's scale corresponds to a weaker penalty, in terms of the true reward, than it appears."
Problem: The direction is backwards, and it contradicts the next paragraph. Noise shrinks the reward's scale by about
2.46 (3 / 1.217). Write r_noisy ≈ r_true / 2.46. Then E[r_noisy] − β KL = (1/2.46)(E[r_true] − 2.46 β KL). In units of
the true reward, β therefore acts as a penalty of about 2.5 β per nat, which is *stronger* than it appears. Paragraph 3
says the same thing correctly: "If the noise is cleaned up later, the same β penalises much less in effect, and the policy
moves further". That can only hold if the noisy model's β was the stronger penalty.
Fix: "A KL coefficient tuned against the noisy model is, in units of the true reward, about 2.5 times stronger than it
looks, so the policy is held closer to the reference than intended. Clean the labels and the same β becomes a weaker
penalty."

## iq:iv2:evaluation:25  [severity: wrong]
Where: answer paragraph 3
Claim: "the specificity, estimated from 100 items with a standard error of 3.6 points, is the main source. Doubling the audit of bad answers narrows the interval more than doubling the graded set."
Problem: The largest source of uncertainty is the sensitivity, not the specificity. With t = (m + c − 1)/(s + c − 1),
the derivatives are ∂t/∂s = −(m + c − 1)/(s + c − 1)² = −0.859 and ∂t/∂c = (s − m)/(s + c − 1)² = 0.39. So a point of error
in s moves t more than twice as much as a point in c. The variance contributions are s 3.5e-4, c 1.9e-4 and m 1.6e-4
(total sd 0.0266, consistent with the printed width of 10.6). I re-ran the seeded parametric bootstrap with 200,000 draws.
The base width is 10.6 points. Doubling the graded set gives 10.0, doubling the bad-answer audit 9.8, and doubling the
**good**-answer audit 9.2. The quoted comparison is technically true, but it points the reader at the wrong half of the
audit.
Fix: "The sensitivity, though better estimated (SE 2.2 points), is the main source, because the correction is more than
twice as sensitive to it (0.86 against 0.39). Doubling the audit of good answers narrows the interval most, to about 9.2
points, against 9.8 for doubling the bad-answer audit and 10.0 for doubling the graded set."

## iq:iv2:reasoning-and-rl-for-llms:21  [severity: misleading]
Where: answer paragraph 1
Claim: "the listing rate goes from 4.7 % to 94.8 % ... The verifier's reward goes from 0.34 to 0.80, and the true accuracy from 0.29 to 0.004."
Problem: 94.8 % is the policy's listing probability at the last update. The figures 0.80 and 0.004 are the sample means
of that one batch of 512 replies (`exploit_toy`, `out[-1]`), and they are noisy. At a listing rate of 94.8 %, the expected
verifier reward is 0.052 × 0.314 + 0.948 × 0.8 = 0.775, and the true accuracy is 0.052 × 0.3 = 0.016. The batch saw 2
right answers where 8 were expected. The two updates before it give 0.78/0.020 and 0.78/0.010. A reader who checks
0.948 against 0.004 finds that they disagree by a factor of four.
Fix: Report the expected values at the final policy (reward 0.77, true accuracy 0.016), or a mean over the last ~10
updates, and say which one is printed.

## iq:iv2:evaluation:14  [severity: misleading]
Where: answer paragraph 3, last sentence
Claim: "so the clean subset may not be clean: its score is an upper bound on the clean performance."
Problem: Missed paraphrases inflate the subset's score, but only relative to that subset's own clean performance. The
same answer has just argued that the flagged items tend to be the famous, easy ones. That makes the unflagged subset
harder than the benchmark as a whole, which biases the 80 % *downwards* as an estimate of the model's clean performance
on the benchmark. The two biases point in opposite directions, so 80 % is not a bound on anything a reader would call
"the clean performance".
Fix: "...so the clean subset may not be clean, which inflates its score, while its selection towards harder items
deflates it as an estimate for the whole benchmark: the 80 % is neither an upper nor a lower bound, and the clean-model
comparison above is what settles it."

## iq:iv2:reasoning-and-rl-for-llms:5  [severity: ambiguous]
Where: question; answer paragraph 2
Claim: "The standard deviation here is the population one"
Problem: The stem says only "divided by the group's standard deviation". A strong candidate may well use the sample
(Bessel) standard deviation. It is the default of `torch.Tensor.std`, which common GRPO implementations call on the
grouped rewards. For 1, 0, 0, 0 that gives 1.5 and −0.5 instead of 1.73 and −0.58, so the answer marks a defensible
reading wrong. The same choice runs through iq:iv2:reasoning-and-rl-for-llms:23. There it changes 3.87 / −0.26 to
3.75 / −0.25, and changes the sums of absolute advantages.
Fix: Say "the group's population standard deviation" in the stems of q5 (and q23). Or add one sentence to the answer:
"with the sample standard deviation (ddof 1), as `torch.std` computes by default, the advantages are 1.5 and −0.5".

## iq:iv2:evaluation:32  [severity: ambiguous]
Where: question; answer paragraph 2
Claim: "A one-sided threshold at 2 standard errors has a false-alarm rate of P(Z > 2) = 0.023"
Problem: "falls more than 2 standard errors below the previous release" most naturally means 2 standard errors of a
release's score. Both releases are measured with noise, though, so the difference has a standard error √2 times larger.
Under that reading, a false block happens with probability P(Z > 1.41) = 7.9 % per week, and with 98.6 % over 52 weeks.
A one-standard-error drop is caught 24 % of the time. The answer silently assumes the standard error of the difference.
Weekly comparisons against the previous release also share a score, so they are not independent, which
1 − 0.977^52 assumes.
Fix: Write "2 standard errors of the week-to-week difference" in the stem. Or give both readings, and note that adjacent
comparisons are correlated.

## iq:iv2:reasoning-and-rl-for-llms:22  [severity: ambiguous]
Where: question
Claim: "keep those a learned checker accepts, and return one of them at random"
Problem: The stem never says what is returned when no sample is accepted. The answer counts that case as a failure,
which gives 0.090 at k = 1. A system that falls back to returning a sample gets 0.100 at k = 1 and slightly more at every
k: it adds 0.865^k × 0.0116. A strong candidate could read it either way.
Fix: Add "(if none is accepted, the system returns nothing, and that counts as wrong)" to the stem.

## iq:iv2:evaluation:23  [severity: incomplete]
Where: answer paragraph 1
Claim: "you need about (1.96 × 0.5 / 0.043)² = 518 independent battles."
Problem: At n = 518, the *expected* interval just touches one half, so a real experiment excludes one half only about
50 % of the time. An interviewer will expect the power caveat. With 80 % power the count is
((1.96 + 0.84) × 0.5 / 0.0431)² ≈ 1,060 battles. (Also, the printed expression with 0.043 evaluates to 519. The 518 comes
from 0.0431.)
Fix: Add: "That n gives only even odds of excluding one half; for an 80 % chance, about 1,060 battles."

## iq:iv2:post-training:32  [severity: incomplete]
Where: answer paragraph 1
Claim: "Expect the model to imitate about a 5 % error rate ... the loss rewards matching the wrong answers as much as the right ones."
Problem: This holds for errors that are systematic (predictable from the input), or when the model samples at
temperature 1. Random, scattered wrong answers are a different case. The model cannot predict which wrong answer goes
with which input, so the mass it puts on each wrong answer is diffuse, and greedy or low-temperature decoding mostly
returns the right one. Robustness to random label noise is the caveat an interviewer will raise. Paragraph 3 mentions
"errors that are consistent", but it does not qualify the 5 % headline.
Fix: Add: "about 5 % when sampling at temperature 1 or when the errors are systematic; scattered random errors are
partly averaged away under greedy decoding, consistent errors are not."

## iq:iv2:reasoning-and-rl-for-llms:21  [severity: ambiguous]
Where: question
Claim: "Under REINFORCE with group-relative advantages over 100 updates, what happens..."
Problem: The trajectory, and the "slow for 40 updates, then fast" shape, depend on the learning rate (0.5), the group
size (16), the prompts per update (32) and the logit parameterisation, and the stem gives none of them. A candidate cannot
reproduce or sanity-check the printed numbers. iq:iv2:post-training:24 has the same gap: it leaves out β = 0.1, the
learning rate 0.5 and the 200 SGD steps. So does iq:iv2:evaluation:24, whose passage difficulty sd is 1, edge mean 0.2
and sd 1 on the logit scale, and item sd 0.5.
Fix: State the simulation's parameters in each stem, or in one sentence of the answer.

## iq:iv2:evaluation:19  [severity: minor]
Where: answer paragraph 1
Claim: "ln 0.05 / ln 0.999 = 2 981"
Problem: ln 0.05 / ln 0.999 = 2,994. The 2,981 comes from r = 0.99^0.1 = 0.998995, not from 0.999.
Fix: "ln 0.05 / ln 0.99^{0.1} = 2 981" (or keep 0.999 and print 2 994).

## iq:iv2:post-training:22  [severity: minor]
Where: answer paragraph 2
Claim: "The KL formula follows from the distribution of the chosen reply's rank, and holds for any continuous score."
Problem: log n − (n − 1)/n is the KL between replies only when no reply has non-negligible probability, that is, when
there are no atoms or ties. For a language model's discrete replies, where some replies repeat, it is an upper bound on
the actual KL (this has been shown in the best-of-n literature). The comparison at "the same KL" in the answer inherits
that bound.
Fix: "...holds exactly when replies are effectively never repeated; otherwise it is an upper bound on the true KL."

## iq:iv2:post-training:19  [severity: minor]
Where: answer paragraph 1
Claim: "The reverse choice samples one mode well and never the other."
Problem: The single-mode student puts 0.05 on the second token, so it samples the teacher's second mode 5 % of the time
(against the teacher's 45 %). "Never" is false as stated.
Fix: "...samples one mode well and the other rarely (5 % against the teacher's 45 %)."

## iq:iv2:evaluation:34  [severity: minor]
Where: answer paragraphs 1–3
Claim: "About 25 000 items on 8 to 10 suites ... scored on both checkpoints on the same items and 3 templates each"; "About 12 000 comparisons, both orders ... with 2 judge calls each"
Problem: The answer never says what one unit of the "50,000 graded items" budget counts. If it counts gradings, the
suites alone take 25,000 × 2 checkpoints × 3 templates = 150,000, and the judged comparisons 12,000 × 2 orders × 2 calls
= 48,000. That is several times the budget. The "half / a quarter" split works only if a unit is a distinct item,
whatever the number of checkpoints, templates and calls. A reader cannot tell whether the plan fits.
Fix: State the unit ("an item counts once whatever the checkpoints, templates and judge calls"). Or size the suites in
gradings so the total is 50,000.

No finding: iq:iv2:post-training:12, iq:iv2:evaluation:12, iq:iv2:post-training:7, iq:iv2:evaluation:33,
iq:iv2:post-training:21, iq:iv2:post-training:24 (numbers; parameters noted under reasoning:21),
iq:iv2:reasoning-and-rl-for-llms:12, iq:iv2:reasoning-and-rl-for-llms:13, iq:iv2:post-training:28, iq:iv2:post-training:9,
iq:iv2:evaluation:18, iq:iv2:evaluation:31, iq:iv2:reasoning-and-rl-for-llms:30, iq:iv2:post-training:27,
iq:iv2:reasoning-and-rl-for-llms:23 (see reasoning:5), iq:iv2:reasoning-and-rl-for-llms:1, iq:iv2:post-training:11,
iq:iv2:evaluation:8, iq:iv2:evaluation:10, iq:iv2:post-training:26, iq:iv2:post-training:4,
iq:iv2:reasoning-and-rl-for-llms:20, iq:iv2:reasoning-and-rl-for-llms:17, iq:iv2:post-training:2, iq:iv2:evaluation:15,
iq:iv2:evaluation:21, iq:iv2:reasoning-and-rl-for-llms:27, iq:iv2:reasoning-and-rl-for-llms:4, iq:iv2:post-training:34,
iq:iv2:reasoning-and-rl-for-llms:6, iq:iv2:evaluation:27, iq:iv2:reasoning-and-rl-for-llms:7,
iq:iv2:reasoning-and-rl-for-llms:3, iq:iv2:evaluation:13, iq:iv2:evaluation:11, iq:iv2:post-training:10,
iq:iv2:evaluation:1, iq:iv2:evaluation:28, iq:iv2:post-training:25, iq:iv2:post-training:35,
iq:iv2:post-training:14, iq:iv2:post-training:1, iq:iv2:evaluation:22, iq:iv2:evaluation:20, iq:iv2:post-training:13,
iq:iv2:post-training:23, iq:iv2:evaluation:6, iq:iv2:reasoning-and-rl-for-llms:29, iq:iv2:evaluation:26,
iq:iv2:post-training:30, iq:iv2:evaluation:17, iq:iv2:post-training:15, iq:iv2:reasoning-and-rl-for-llms:26,
iq:iv2:post-training:29, iq:iv2:reasoning-and-rl-for-llms:24, iq:iv2:reasoning-and-rl-for-llms:9, iq:iv2:evaluation:9,
iq:iv2:evaluation:7, iq:iv2:reasoning-and-rl-for-llms:2, iq:iv2:evaluation:16, iq:iv2:reasoning-and-rl-for-llms:25,
iq:iv2:post-training:6, iq:iv2:evaluation:2, iq:iv2:reasoning-and-rl-for-llms:18,
iq:iv2:reasoning-and-rl-for-llms:11, iq:iv2:reasoning-and-rl-for-llms:10, iq:iv2:post-training:17,
iq:iv2:reasoning-and-rl-for-llms:8, iq:iv2:post-training:5, iq:iv2:reasoning-and-rl-for-llms:14, iq:iv2:post-training:20,
iq:iv2:reasoning-and-rl-for-llms:19, iq:iv2:evaluation:3, iq:iv2:evaluation:4, iq:iv2:post-training:16,
iq:iv2:evaluation:35, iq:iv2:post-training:8, iq:iv2:post-training:18, iq:iv2:evaluation:5,
iq:iv2:reasoning-and-rl-for-llms:15, iq:iv2:reasoning-and-rl-for-llms:16, iq:iv2:post-training:33,
iq:iv2:reasoning-and-rl-for-llms:28, iq:iv2:evaluation:29, iq:iv2:post-training:3, iq:iv2:evaluation:30
