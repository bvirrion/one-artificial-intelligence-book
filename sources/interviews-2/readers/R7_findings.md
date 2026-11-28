# R7 findings (chapters 21 paper-discussion, 22 project-deep-dive, 23 research-judgement, 24 behaviour-and-collaboration, 25 safety-and-mission-views)
Read: 110 of 110 questions, in the shuffled order.

Checks run in my scratch directory, not in the repo: the chapter scripts `iv_papers.py` and `iv_judgement.py` imported read-only,
every figure CSV of ch. 21 and 23, pages 95–97 of `build/one_ai_book_21_interviews_2.pdf` rendered at 130 dpi, a brute-force
search for rj:25, a dynamic program for rj:15, and a roofline with KV-cache traffic for pdd:21. No web page was fetched. Ch. 25
citations were checked against the chapter's ledger `sources/interviews-2/25-safety-and-mission-views.md` and what I know
of the papers.

## iq:iv2:paper-discussion:12  [severity: wrong]
Where: answer paragraph 3
Claim: "measure at $10^{20}$, where the two hypotheses differ by a tenth of a nat"
Problem: At $10^{20}$ the paper's fit predicts $a C^{-b} = 0.033$ nats (`e_fit.csv`: 0.0330325) and the crossing model predicts
$1000 \times 10^{-4} - 0.1 = 0.000$. So they differ by 0.033 nats, a third of what is printed. They differ by 0.053 at $10^{21}$
and 0.067 at $10^{22}$, and the gap does not reach 0.1 inside the plotted range. Since the runs are single seeds, a 0.03-nat
difference is the real difficulty, and it is the point the paragraph should make.
Fix: "measure at $10^{20}$, where the fit predicts a gain of 0.033 nats and the crossing model predicts none: a difference of
three hundredths of a nat, so it needs a few seeds per arm."

## iq:iv2:project-deep-dive:21  [severity: misleading]
Where: answer paragraphs 1–2 (the "42 times less" figure)
Claim: "at a batch of 256, about 35\,700 tokens a second, 1.6 cents per million, 42 times less"
Problem: The roofline counts only the weights. Each decode step also reads every sequence's KV cache, and at batch 256 that
traffic is larger than the weights. Take a 7B model with grouped-query attention (32 layers, 8 KV heads of 128, bf16): that is
131 kB per token. At a 1,000-token context, batch 256 reads 33.5 GB of cache a step, on top of the 14 GB of weights. The step
is then 15.9 ms and still memory-bound, not 7.2 ms compute-bound. That gives about 16,000 tokens/s and 3.4 cents per million,
about 19 times less than at batch 4, not 42. At a 500-token context it is about 2.2 cents and 29 times less. With full
multi-head attention, the cache (0.5 MB per token, 134 GB) does not fit at all. The caveat paragraph mentions only whether the
cache *fits*, not that reading it moves the bend. This is exactly what an inference interviewer asks next.
Fix: Add the KV read to the step time: $t = (14\,\text{GB} + B \cdot \text{ctx} \cdot \text{kv bytes})/3\,\text{TB/s}$ against
the compute time. State that at batch 256 and 1k context the saving is about 20 times, not 42, and that the cache makes the
large-batch end memory-bound again.

## iq:iv2:research-judgement:8  [severity: misleading]
Where: answer paragraphs 1–2
Claim: "Almost never by chance ... the chance that they agree within 0.0001 is about 0.0002"
Problem: The calculation treats the score as continuous. Most "points" scores are counts on a finite eval set, so they move in
steps of $100/N$. With $N = 2\,000$ items, the 0.42-point spread of a difference is about 8.4 items. Two runs then land on the
same count, and so agree "to four decimal places", with probability about $1/(8.4\sqrt{2\pi}) \approx 5\,\%$. With
$N = 500$ it is about 19 %. The conclusion still holds: check that the change was applied. But the probability is wrong by two
orders of magnitude for the usual case, and the stem does not say the metric is continuous.
Fix: Add: "if the score is an accuracy on N items, it moves in steps of 100/N points, and equality has probability about
step/(0.42·√(2π)): around 5 % on 2,000 items. Then compare per-item outputs or the loss, which is continuous, before concluding."
Alternatively, make the stem say the metric is a mean loss.

## iq:iv2:safety-and-mission-views:7  [severity: misleading]
Where: answer paragraph 2 (and the same citation in iq:iv2:safety-and-mission-views:4, paragraph 2)
Claim: "Caballero et al.\ (2023) showed, on the other side, that a sharp break beyond the largest fitted point cannot be
extrapolated even in principle."
Problem: The ledger row F7 records what the paper says: "a sufficiently sharp break beyond the largest fitting point cannot
*currently* be extrapolated (sec. 6)". That is a stated limitation of their functional form, not something they showed, and
not an in-principle impossibility. The paper's main result is that broken power laws extrapolate many non-monotonic and sharp
transitions better than earlier forms, which cuts partly the other way in the forecasting debate. In sm:4 the same citation is
listed as "evidence of limits" on scaling paying off. A break that cannot be forecast can go up as well as down, so it is
evidence about forecastability, not about limits.
Fix: sm:7: "Caballero et al. (2023), whose broken power laws extrapolate many sharp transitions, note as a limitation that a
sufficiently sharp break beyond the largest fitted point cannot currently be extrapolated." sm:4: move the citation out of
the limits list, or present it as "and neither side can rule out a break beyond the data (Caballero et al., 2023)".

## iq:iv2:paper-discussion:3  [severity: misleading]
Where: answer paragraph 3
Claim: "It is polite, specific and cheap to answer, since six small runs cost little next to the paper's main runs."
Problem: The method's sweep is at full size. Its best point, 2.300, is the headline result (`b_sweep.csv` at $3\times10^{-4}$),
so each sweep run is a full 1-billion-parameter, 20-billion-token run. Sweeping the baseline costs six main-size runs: the
same price the authors already paid for their own sweep, and three times the paper's two headline runs. It is not "little".
Fix: "It is fair to ask, since it costs the same six runs the authors already spent sweeping their own method."

## iq:iv2:paper-discussion:8  [severity: ambiguous]
Where: question
Claim (stem): "with its best rate a little higher"
Problem: The answer's 0.026 needs the baseline's best rate to be exactly $4\times10^{-4}$, which the stem never gives. Only
the loss at $10^{-4}$ (2.465) and the curvature are fixed, and the result is very sensitive to the optimum. I recomputed with
`b_loss`, solving for the floor from 2.465 and taking the best of the six swept rates. The surviving gain is +0.074 at an
optimum of $3\times10^{-4}$, +0.048 at $3.5\times10^{-4}$, +0.026 at $4\times10^{-4}$, +0.001 at $4.5\times10^{-4}$ and
−0.028 at $5\times10^{-4}$. "A little higher" therefore covers everything from "half the gain survives" to "the baseline wins".
Fix: Put "with its best rate at $4 \times 10^{-4}$" in the stem. Or add a sentence to the answer saying the answer swings from
+0.07 to below zero as the assumed optimum moves from $3$ to $5\times10^{-4}$, which is itself the point: an untuned baseline
leaves the claim undetermined.

## iq:iv2:paper-discussion:16  [severity: incomplete]
Where: answer paragraph 1
Claim: "the 95\,\% interval is $4.2 \pm 4.30 \times 0.79/\sqrt 3$, from 2.3 to 6.2\,\%, which excludes zero"
Problem: Paper F has three seeds per arm, but each saving is computed against a single baseline number (15,222). The interval
therefore contains only the curriculum arm's spread. The baseline's own seed-to-seed spread is shared by all three savings and
is missing. A panellist who says "three seeds is too few" will ask exactly this. If the baseline seeds spread as much as the
curriculum's, the standard error of the difference is $0.79\sqrt{2/3}$ rather than $0.79/\sqrt3$. The interval then widens by
$\sqrt2$, to about 4.2 ± 2.8 with Welch's degrees of freedom (still clear of zero, but the answer should show it).
Fix: Add: "This treats the baseline's 15,222 as exact. With the baseline's three seeds spreading as much, the interval widens by
about √2, and still excludes zero; the table should print the baseline seeds too."

## iq:iv2:paper-discussion:15  [severity: incomplete]
Where: answer paragraph 1
Claim: "Change your mind if ... the end-of-training saving at 3 billion is under 1\,\%", with "two seeds each"
Problem: The chapter's own pd:19 shows that two seeds per arm detect only savings above about 2.2 points. So the stop rule
written here cannot be met by the experiment it budgets. A reader who sees both answers finds that the plan contradicts the
kill-criterion lesson.
Fix: Use a criterion the budget can test, or say so: "... under 1 % — which two seeds cannot resolve, so the 3-billion runs
measure the earlier target, where the effect is large, and report the end-of-training saving with its interval (see
question 19)."

## iq:iv2:project-deep-dive:10  [severity: incomplete]
Where: answer paragraph 1
Claim: "the best of 20 equal draws sits on average 1.87 standard errors above the truth"
Problem: The 20 configurations were all scored on the *same* 500 items, so their scores are correlated: similar
configurations get the same items right. The 1.87-standard-error figure is for independent draws. With correlation $\rho$
between configurations, only the independent part of each score is selected on, and the bias falls to about
$1.87 \times 1.8 \times \sqrt{1-\rho}$. So 3.3 points is an upper bound. Any interviewer who asks how the configurations
differ will raise this.
Fix: Add one sentence: "This assumes the twenty scores are independent; scored on the same items and differing only in
hyperparameters, they are correlated, and the bias is smaller, about $3.3\sqrt{1-\rho}$; 3.3 is the ceiling."

## iq:iv2:project-deep-dive:19  [severity: incomplete]
Where: answer paragraphs 1 and 3
Claim: the list of what the measurement should have done (discard warm-up, interleave, median, bootstrap interval, hardware
and sizes)
Problem: For a GPU kernel, the first thing an interviewer checks is that the timing waits for the kernel to finish. Launches are
asynchronous, so a host timer without a device synchronisation, or without device events, measures only the launch. The answer
does not mention this. It also leaves out the cache state between calls (a warm L2 flatters a small kernel), which matters as
much as warm-up for a 1.8× claim.
Fix: Add: "time with device events or synchronise before reading the clock, and state whether caches were flushed between
calls".

## iq:iv2:research-judgement:16  [severity: incomplete]
Where: answer paragraphs 1–3
Claim: "Keep the tokenizer change, then choose between the other two"
Problem: The tokenizer change has one month left. After one month its people are free, so the choice with two teams is mostly
about *order*, not about which project to stop. One plan: team 1 on retrieval for 3 months; team 2 on the tokenizer for 1
month, then long context for 4. That plan finishes all three by month 5, at the cost of delaying long context. A strong
candidate points this out, and the answer's per-month ranking never uses it.
Fix: Add: "Since the tokenizer frees its team after a month, 'stop' may only mean 'defer': the question becomes whether long
context's value survives a one-month delay."

## iq:iv2:paper-discussion:7  [severity: minor]
Where: answer paragraph 1
Claim: "losses as large as the wins: 1.9 points on code and 3.3 on reading, against gains of 1.0 to 2.8"
Problem: From the table, the six gains are 2.8 (math), 1.1 (logic), 1.0 (science), 1.6 (trivia), 0.7 (planning) and 0.2
(units). They range from 0.2 to 2.8, and four of the six are 1.1 or less.
Fix: "against gains of 0.2 to 2.8, four of them a point or less".

## iq:iv2:paper-discussion:10  [severity: minor]
Where: answer paragraph 2
Claim: "the method's line sits well above the baseline's from 2019 to 2023 and below it from 2024"
Problem: The rendered figure (page 96) and `c_years.csv` show 2020 with the method at 56.4 % and the baseline at 61.8 %:
the method is *below* in 2020. In 2021 it is above by only 7 points.
Fix: "sits above the baseline's in four of the five years before 2024 (all but 2020), and below it in every year from 2024".

## iq:iv2:paper-discussion:1  [severity: minor]
Where: question (Paper A figure)
Claim: table "math 56.8 / 59.6"; the chart beside it is "math accuracy, %" against step, ending at step 10,000
Problem: The chart's end points are 55.8 (baseline) and 58.8 (warm start) (`a_curve.csv` at 10,000, and visible on page 95).
They do not match the table's 56.8 and 59.6 for the same final checkpoint. `a_curve` multiplies by $1-e^{-4} = 0.982$, so the
curve never reaches the final value. A careful reader takes the mismatch for a planted flaw that no answer discusses.
Fix: Make the curve end at the table's values (for example `final / (1 - exp(-10000/tau))` as the amplitude). Or caption it
"accuracy on a 100-item validation subset".

## iq:iv2:paper-discussion:19  [severity: minor]
Where: answer paragraphs 1–2
Claim: "with the seed spread of 0.79 points measured at 1 billion, they detect only savings above about 2.2 points"
Problem: Two unstated assumptions carry the whole answer.
(a) The 0.79 spread was measured at the 2.90 target, but the kill criterion is at the end-of-training target. In the paper's
own simulation (`steps_to(2.80, ...)` for the three seed shifts) the spread there is 0.24 points, not 0.79. In real runs it
could be larger, because the curves are flat near the end.
(b) With two seeds per arm the variance is estimated from 2 degrees of freedom, so the normal multiplier 2.8 is far too
optimistic. A t-based detectable effect is several times larger.
Fix: Name both assumptions: "assuming the end-of-training spread equals the 0.79 measured at 2.90, and with a known variance;
estimated from two seeds, the detectable effect is larger still".

## iq:iv2:paper-discussion:18  [severity: minor]
Where: answer paragraphs 1–2
Claim: "the end-of-training saving of 1.2\,\% ... about 0.6 million dollars" and "$0.0125 \times 50 = 0.62$"
Problem: The text says 1.2 % but the arithmetic uses 1.25 %. 1.2 % of 50 million is 0.60 million.
Fix: Use one figure: "1.25 % ... $0.0125 \times 50 = 0.62$ million" (pd:14 rounds the same quantity to 1.2).

## iq:iv2:project-deep-dive:4  [severity: minor]
Where: answer paragraph 1
Claim: "71\,\% of 500 held-out questions, against 64\,\% for keyword search, with an interval of about 3 points either side"
Problem: As written, the interval attaches to the 71 %. The accuracy's 95 % interval on 500 items is
$\pm 1.96\sqrt{0.71 \cdot 0.29/500} = \pm 4.0$ points. The ±3.3 in pdd:25 is the paired interval of the *gain*, which needs
the 15 % disagreement rate.
Fix: "... a gain of 7 points with a paired interval of about 3 points either side".

## iq:iv2:research-judgement:20  [severity: minor]
Where: answer paragraphs 1–2
Claim: "the proxy's ranking correlates with the full ranking at 0.57 on average, picks the true best recipe 39\,\% of the time"
Problem: All three numbers come from a simulation the candidate cannot see. The answer does not read the chart in front of
the candidate. From `proxy.csv`, the chart's own Spearman correlation is 0.30. Also, in this draw the proxy *does* pick the
winner, recipe 2, which is first in both rankings. A candidate who reads the figure will say both things and may be confused
by an answer that does not.
Fix: Add: "On the chart itself the rank correlation is about 0.3, though the proxy happens to pick the winner (recipe 2); over
many such draws ..."

## iq:iv2:safety-and-mission-views:4  [severity: minor]
Where: answer paragraph 1
Claim: "Trends that have held over many orders of magnitude are the strongest prior anyone has."
Problem: This sentence is in the book's own voice and gives a weight to one side. The limits paragraph has no matching
sentence, and the chapter promises to take no side. (The Caballero citation in paragraph 2 is covered under sm:7 above.)
Fix: Attribute it: "Those who expect scaling to continue argue that trends holding over many orders of magnitude are the
strongest prior available."

No finding: iq:iv2:project-deep-dive:23, iq:iv2:behaviour-and-collaboration:6, iq:iv2:safety-and-mission-views:13, iq:iv2:project-deep-dive:5,
iq:iv2:behaviour-and-collaboration:8, iq:iv2:behaviour-and-collaboration:9, iq:iv2:research-judgement:14,
iq:iv2:behaviour-and-collaboration:7, iq:iv2:behaviour-and-collaboration:5,
iq:iv2:research-judgement:24, iq:iv2:safety-and-mission-views:9, iq:iv2:paper-discussion:4,
iq:iv2:safety-and-mission-views:12, iq:iv2:paper-discussion:2, iq:iv2:research-judgement:13, iq:iv2:paper-discussion:13,
iq:iv2:project-deep-dive:11, iq:iv2:behaviour-and-collaboration:11, iq:iv2:research-judgement:5, iq:iv2:project-deep-dive:3,
iq:iv2:research-judgement:22, iq:iv2:research-judgement:6, iq:iv2:research-judgement:4, iq:iv2:behaviour-and-collaboration:3,
iq:iv2:paper-discussion:11, iq:iv2:project-deep-dive:25, iq:iv2:behaviour-and-collaboration:2,
iq:iv2:behaviour-and-collaboration:20, iq:iv2:paper-discussion:20, iq:iv2:research-judgement:23, iq:iv2:project-deep-dive:2,
iq:iv2:project-deep-dive:6, iq:iv2:behaviour-and-collaboration:21, iq:iv2:safety-and-mission-views:14,
iq:iv2:behaviour-and-collaboration:14, iq:iv2:research-judgement:9, iq:iv2:paper-discussion:9, iq:iv2:project-deep-dive:24,
iq:iv2:safety-and-mission-views:5, iq:iv2:paper-discussion:5,
iq:iv2:project-deep-dive:17, iq:iv2:behaviour-and-collaboration:4, iq:iv2:paper-discussion:14,
iq:iv2:safety-and-mission-views:8, iq:iv2:research-judgement:2, iq:iv2:research-judgement:1,
iq:iv2:project-deep-dive:15, iq:iv2:project-deep-dive:13, iq:iv2:research-judgement:18, iq:iv2:project-deep-dive:1,
iq:iv2:safety-and-mission-views:10, iq:iv2:behaviour-and-collaboration:25, iq:iv2:safety-and-mission-views:3,
iq:iv2:safety-and-mission-views:6, iq:iv2:behaviour-and-collaboration:13, iq:iv2:research-judgement:11,
iq:iv2:project-deep-dive:8, iq:iv2:safety-and-mission-views:11, iq:iv2:project-deep-dive:22, iq:iv2:paper-discussion:17,
iq:iv2:behaviour-and-collaboration:10, iq:iv2:research-judgement:19, iq:iv2:research-judgement:10,
iq:iv2:behaviour-and-collaboration:22, iq:iv2:behaviour-and-collaboration:12, iq:iv2:behaviour-and-collaboration:1,
iq:iv2:behaviour-and-collaboration:24, iq:iv2:research-judgement:7, iq:iv2:safety-and-mission-views:1,
iq:iv2:project-deep-dive:7, iq:iv2:research-judgement:12, iq:iv2:research-judgement:3,
iq:iv2:behaviour-and-collaboration:23, iq:iv2:research-judgement:25, iq:iv2:project-deep-dive:20,
iq:iv2:research-judgement:15, iq:iv2:behaviour-and-collaboration:18, iq:iv2:project-deep-dive:18,
iq:iv2:behaviour-and-collaboration:15, iq:iv2:behaviour-and-collaboration:17, iq:iv2:safety-and-mission-views:2,
iq:iv2:project-deep-dive:9, iq:iv2:safety-and-mission-views:15, iq:iv2:research-judgement:17,
iq:iv2:behaviour-and-collaboration:19, iq:iv2:project-deep-dive:12, iq:iv2:project-deep-dive:16,
iq:iv2:paper-discussion:6, iq:iv2:research-judgement:21, iq:iv2:behaviour-and-collaboration:16, iq:iv2:project-deep-dive:14.

Ch. 24: none of the 25 answers invents a story. Each gives a plan plus an illustration with [blanks], and I found no advice that
would mislead a candidate. Ch. 25: no firm is named (the NTIA is a government agency). The Hubinger, Greenblatt, Schoen,
Kapoor, NTIA, Kwa, Sevilla, Villalobos, Thompson, Wei and Schaeffer claims match the ledger rows and the papers as I know
them. The only overstatement is the Caballero one above.
