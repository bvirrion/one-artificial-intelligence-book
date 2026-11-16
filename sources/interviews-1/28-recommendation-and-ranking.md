# 28. Recommendation and Ranking --- brief and source ledger

## Brief

- **Kind.** questions: 20, 10 pp
- **Hook.** Recommenders by their parts: retrieval and two towers with sampling bias, ranking metrics by hand, position bias and its correction, and the feedback loops a recommender makes. Written last, after Book 15.
- **Sections.** Retrieval: two towers, sampled softmax and the log-Q correction, cold start (5); Ranking and metrics: nDCG and MRR by hand, pointwise against pairwise losses, calibration for ads (6); Bias: position bias, inverse propensity weighting, selection in implicit feedback (5); Feedback loops and exploration: popularity loops, exploration's cost, offline against online (4).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B15.14; B15.15; B15.16; B15.17; B15.18; B15.19; B15.20; B11.3.
- **Listing arc.** stars 6/8/5/1; tags MLE, DS, applied; big tech, applied AI; keep clear of the interviewq boxes of Book 15 ch. 14-21, read once Book 15 has landed
- **Data.** exact metric values; a seeded click simulator for position bias and its correction
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number in the answers is derived in the answer and asserted in
`code/interviews-1/28-recommendation-and-ranking/tests/test_solutions.py`: graded gains and binary metrics on the
stated lists, catalogue and factorisation sizes, position bias by hand, the downsampling correction (with a seeded
check), the uniformly sampled denominator, pairwise gradients and swap values, the variance of reweighted clicks
(seeded), ratings missing by value, the exploration budget, the Polya urn (Beta tails and a seeded urn), rank-2
approximations of the identity, the cascade, skip-above pairs (seeded), greedy lock-in over 2,000 seeded runs, the
inner-product-to-distance augmentation, delayed labels (seeded), and a position-based click model fitted by EM on
five seeded logs. No paper, named model or published result is cited. Written before Book 15 landed (ch. 14-21 still
placeholders): the questions avoid the listing steps, staged failures and weekend-problem angles of B15.14-21 (random
against time splits, positives-only factorisation, in-batch negatives and the popularity-based logit shift, the
candidate-recall ceiling, swap experiments and clipped IPW, auctions and GSP, nightly-retraining loops, IPS without
support), and the bandit questions of this book's ch. 22; the box and originality checks must be rerun once Book 15
is written.
