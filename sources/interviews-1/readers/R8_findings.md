# R8 findings (chapters 28 Recommendation and Ranking, 29 Timed Test 1, 30 Timed Test 2)
Read: 50 of 50 questions, in the shuffled order.

Checks run: the three chapters' tests pass (`pytest`, 50 passed). I re-derived every number by hand or with my own scripts in
the scratch directory (`c1.py`, `c2.py`, `c3.py`). Timed-test section budgets: TT1 A is 8 questions in 25 min, B is 7 in 35;
TT2 A is 7 in 25, B is 8 in 35. All are tight, but each question can be done in its time, given the stated "set up what
you cannot finish" rule. No page was fetched.

## iq:iv1:recommendation-and-ranking:16  [severity: wrong]
Where: answer paragraph 4 (second fix)
Claim: "weight each pair by the inverse of the probability that both results were looked at"
Problem: The pairs the stem defines (clicked below, unclicked above) all point the same way. A positive weight cannot
create a pair in the other direction, so reweighting them leaves the training signal one-sided. Pairs taken both ways
(clicked against any unclicked result) do not work with this weight either. Under the position-based model with
independent clicks, P(i clicked, j not) / (theta_i theta_j) = r(1 - theta_j r)/theta_j. The reverse pair gets
r(1 - theta_i r)/theta_i. These are unequal when theta_i != theta_j, and they favour pairs against a deep result.
Fix: "or weight each clicked result by the inverse of its position's look probability and compare it with every other
shown result, above and below, as in propensity-weighted ranking (Joachims et al. 2017). Reweighting skip-above pairs alone
cannot work, because no pair ever points the other way."

## iq:iv1:timed-test-1:8  [severity: misleading]
Where: answer paragraph 4
Claim: "Standard errors computed on the filled column are too small, because the filled values are treated as data."
Problem: This is true for the feature's mean and variance. It is not true for the slope of the target on the feature,
which is what the question asks about. After mean filling, the slope estimate is exactly the complete-case slope, because
filled rows add zero to both S_xy and S_xx. Its true SE is sqrt(0.75/(0.8n)) = sqrt(0.9375/n). OLS on the filled column
reports sqrt(s^2/S_xx), with s^2 = 0.8*0.75 + 0.2*1 = 0.8, which is sqrt(1/n): slightly too large, not too small. I
simulated 2000 runs of n = 2000 (rho = 0.5, 20 % MCAR). The empirical sd of the slope was 0.0221, and the mean reported
SE 0.0224.
Fix: "The standard error of the feature's mean is too small, because the filled values are counted as data. The
regression slope's reported standard error is not too small here; it is slightly too large, because the filled rows add
residual variance but no information."

## iq:iv1:recommendation-and-ranking:17  [severity: misleading]
Where: answer paragraph 1 ("nearly the same") and paragraph 2 (mechanism)
Claim: "If the frozen estimate is below 5 %, the worse item keeps winning forever. So lock-in is close to the probability
that 100 impressions at 6 % give 4 or fewer clicks: 0.277."
Problem: The near-equality 0.29 against 0.277 is largely a coincidence of two errors in opposite directions.
(a) The better item freezes low only if the worse item starts ahead. P(better <= 4 clicks and worse ahead) = 0.21
exactly, not 0.277.
(b) Many lock-ins start with the better item ahead. It is shown, its estimate dips below the worse one's, and it is then
frozen.
I split 4000 runs (seed 0) by the better item's initial clicks c_b. Runs with c_b >= 5, which are not "below 5 %", lock
in 33 % (c_b = 5), 17 % (6), 10 % (7) and 5 % (8) of the time. They make up about 0.11 of the 0.31 total lock-in rate.
Runs with c_b <= 4 lock in only about 73 % of the time. A reader would wrongly conclude that the initial draw alone
decides lock-in.
The seed-0 figures also sit at the low end of the spread. Seeds 1 to 3 give lock-in rates of 30.2, 29.4 and 29.7 %
(clicks 1139, 1140, 1139). With pseudo-counts they give 9.95, 9.95 and 9.7 %, against the quoted 9 %.
Fix: "The two numbers are close, but only partly for the reason suggested. A low first estimate for the better item
causes lock-in only if the worse item starts ahead (probability 0.21). Another tenth of the runs lock in later, when the
better item's estimate dips below the worse one's and is then frozen." Quote the rates as about 30 % and about 10 %.

## iq:iv1:recommendation-and-ranking:1  [severity: misleading]
Where: \iqwrong, and question
Claim: "Normalising by the gain of the ideal order of the whole collection when the cut-off is 5, or by the list's own
order."
Problem: The standard IDCG@5 (Järvelin and Kekäläinen, trec_eval) is the DCG@5 of the ideal ordering of all judged
documents for the query, which is "the ideal order of the whole collection", truncated at 5. Listing that as the classic
wrong answer is misleading. The real mistakes are leaving out the cut-off in the ideal sum, or normalising by the
retrieved list only, which inflates nDCG when relevant documents were missed. The stem also does not say that no other
document in the collection is relevant, and the answer's ideal of 10.82 assumes exactly that.
Fix: In the stem, add "assume no other document is relevant", or "normalise by the best order of these five". Make the
\iqwrong "Computing the ideal gain without the cut-off at 5, or from the list's own order (which hides relevant documents
the ranker missed)."

## iq:iv1:recommendation-and-ranking:15  [severity: ambiguous]
Where: question (last sentence) and answer paragraph 3
Claim: "what relevance would a model with a fixed look-probability per position, fitted on the first order, then assign"
Problem: A position-based model fitted on a single fixed order cannot be identified. Position 2 only ever shows the
relevance-0.4 item, so any theta_2 and r with theta_2 * r = 0.2 fits equally well. The answer silently takes theta_2 = 0.5,
the cascade reach under the first order. A strong candidate would say that the fit is underdetermined.
Fix: In the stem, say "a model that assumes each position is looked at with the probability measured under the first
order (1, 0.5, 0.3)".

## iq:iv1:timed-test-1:2  [severity: minor]
Where: question (last part) and answer paragraph 3
Claim: "Counting ``free'' twice pushes it to 0.943."
Problem: The stem does not say whether the double count applies to the "free"-only message or to the two-word message.
For the two-word message, the odds are 2/3 x 25 x 1/3 = 5.56, a probability of 0.847. The answer silently takes the
first reading.
Fix: In the stem, write "What happens if a bug counts "free" twice in a message that contains only "free"?" Or give both
numbers.

## iq:iv1:recommendation-and-ranking:7  [severity: minor]
Where: question (last part) and answer paragraph 1
Claim: "the corrected estimate of the denominator is right on average, but almost every sample misses that item"
Problem: Two small gaps.
(a) The stem does not say that the logit-15 item is a negative, not the positive. If it were the positive, it would be
in every denominator and nothing would be missed.
(b) The stem asks about the log denominator, and the answer's "right on average" is true only of the denominator. The
log estimate is biased low on average, 0.999*(-1.45) + 0.001*(6.64) = -1.44. That bias is what the loss sees, and it
should be stated.
Fix: In the stem, say "one negative item has logit 15". Add to the answer: "so the log of the estimate is biased low, by
about 1.44 on average (Jensen)."

## iq:iv1:recommendation-and-ranking:10  [severity: minor]
Where: question and answer paragraph 2
Claim: "what share of the user--item pairs is observed?" / "The observed share is ... 0.26"
Problem: The stem says that a user rates an item "they have used". The 26 % is a share of the used pairs; it is a share
of all user-item pairs only if every user has used every item. Also, "Four in five observed ratings are 4 or 5" is
1.0/1.3 = 0.77.
Fix: In the stem, write "what share of the pairs a user has used is observed?", and in the answer "About three in four
(77 %) observed ratings are 4 or 5".

No finding: iq:iv1:timed-test-1:14, iq:iv1:timed-test-1:9, iq:iv1:timed-test-1:3, iq:iv1:recommendation-and-ranking:14,
iq:iv1:timed-test-2:4, iq:iv1:timed-test-1:7, iq:iv1:timed-test-2:9, iq:iv1:timed-test-1:15, iq:iv1:recommendation-and-ranking:18,
iq:iv1:timed-test-2:3, iq:iv1:timed-test-2:12, iq:iv1:timed-test-2:13, iq:iv1:recommendation-and-ranking:3,
iq:iv1:recommendation-and-ranking:2, iq:iv1:timed-test-2:8, iq:iv1:timed-test-2:2, iq:iv1:timed-test-1:11, iq:iv1:timed-test-1:4,
iq:iv1:recommendation-and-ranking:12, iq:iv1:recommendation-and-ranking:19, iq:iv1:recommendation-and-ranking:6,
iq:iv1:timed-test-2:10, iq:iv1:timed-test-2:11, iq:iv1:timed-test-2:5, iq:iv1:timed-test-1:6, iq:iv1:timed-test-1:13,
iq:iv1:recommendation-and-ranking:11, iq:iv1:recommendation-and-ranking:5, iq:iv1:timed-test-2:15, iq:iv1:timed-test-1:10,
iq:iv1:timed-test-1:5, iq:iv1:timed-test-2:1, iq:iv1:recommendation-and-ranking:13, iq:iv1:recommendation-and-ranking:8,
iq:iv1:recommendation-and-ranking:9, iq:iv1:timed-test-1:12, iq:iv1:timed-test-1:1, iq:iv1:recommendation-and-ranking:20,
iq:iv1:timed-test-2:7, iq:iv1:recommendation-and-ranking:4, iq:iv1:timed-test-2:6, iq:iv1:timed-test-2:14
