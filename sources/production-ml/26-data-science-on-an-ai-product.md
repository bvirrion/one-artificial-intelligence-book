# 26. Data Science on an AI Product --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** The shop's support assistant gets a new model. Thumbs-up rate rises four points, conversations get shorter, and the share of customers whose problem is solved falls. The thumbs measured how pleasant the replies were; shorter conversations meant customers gave up. Each number was right, and the dashboard was wrong.
- **Sections.** An AI product's metrics; Usage, retention and cohorts; Quality on sampled traffic; Ratio metrics; An experiment on a model change; Novelty and learning; When the proxy and the goal diverge.
- **Defines.** retention cohort; ratio metric; delta method; novelty effect; heterogeneous treatment effect.
- **Uses (defined elsewhere).** A/B test, overall evaluation criterion, guardrail metric, randomisation unit, sample-ratio mismatch, CUPED (ch. 22); proxy metric, impact metric (B16 ch. 27); production eval, traffic sample, online signal, implicit feedback (B11 ch. 10); grader (B9 ch. 16); Goodhart's law, reward hacking (B9 ch. 10); assistant (B9 ch. 5); clustered standard error (B11 ch. 2); average treatment effect (ch. 23).
- **Listing arc.** s01_product: a support product: Book 9's cached assistants (lab.assistant) answer generated customer problems; simulated customers (programs) rate, retry or leave; s02_usage: daily active users, sessions per user, messages per session over 8 weeks; s03_cohorts: weekly retention cohorts; a launch week cohort against later ones; s04_quality: quality on a traffic sample graded by program (problem solved); s05_ratio: thumbs-up per message as a ratio metric: the naive variance against the delta method; s06_experiment: old against new assistant by user, 4 weeks, through lab.expsim; s07_divergence: thumbs up, conversation length down, solved rate down: the proxy and the goal diverge; s08_novelty: the new model's effect by week: a novelty bump that fades; s09_segments: effect by customer segment: positive for one, negative for another; s10_decision: the decision rule written before the test, applied
- **Staged failures.** wrong: per-message variance for a per-user randomised test (the delta method's reason); wrong: shipping on a proxy (thumbs) that moves opposite to the goal (solved rate); wrong: reading the first week of a test with a novelty effect
- **Figures.** chart: weekly retention curves by cohort; chart: weekly treatment effect on thumbs and on solved rate, with intervals; chart: share of proxy-based ship decisions that lose on the goal, against proxy-goal correlation
- **Lab components.** none new: lab.expsim (ch. 22), lab.assistant (Book 9, cached, loaded only)
- **Data.** Book 9's cached assistants (lab.assistant, loaded, never trained here); generated customers and problems; no download
- **Weekend problem.** The dashboard was wrong: from the proxy's and the goal's effects and their correlation across users, to the named result, the share of experiments in a simulated portfolio where shipping on the proxy loses on the goal, as the proxy's correlation with the goal falls. Interview angles: metrics for an AI product; ratio metrics; novelty.
- **Facts to verify.** Deng, Knoblich and Lu 2018, 'Applying the delta method in metric analytics: a practical guide with novel ideas', KDD, as stated; dated: a public company write-up on measuring an AI assistant product in production, with a ledger row, or none (EXCLUDED)

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Deng, Knoblich and Lu, "Applying the Delta Method in Metric Analytics: A Practical Guide with Novel Ideas", Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 2018, pp. 233-242 | Crossref | https://doi.org/10.1145/3219819.3219919 | 2026-11-15 | Crossref metadata (title, authors, proceedings, pages, 2018) | the paragraph after the delta-method definition, omsources |
| F2 | Abstract: "Motivated by four real-life examples in metric development and analytics for large-scale A/B testing, we provide a practical guide to applying the Delta method, one of the most important tools from the classic statistics literature" | arXiv API record of 1803.06336 (abstract) | https://arxiv.org/abs/1803.06336 | 2026-11-15 | abstract, quoted | the paragraph after the delta-method definition (one quote) |

EXCLUDED: the brief's optional dated box (a public company write-up on measuring an AI assistant in production). None was searched for; the chapter has no dated box and names no firm. Every other number is measured on the simulated product (`steps/product.py`): the two versions' solve rates are measured on Book 9's cached assistants (lab.assistant, loaded, never trained here) with lab.tasks' program grader; everything the customers do is generated.

## Changed from the brief

- Hook: the brief's "thumbs up four points" became the measured +5.9 points (0.610 to 0.668), with conversations shorter (1.169 to 1.109 replies) and the share solved down 5.0 points (0.909 to 0.860).
- A helper `steps/product.py` (solve rates from the cached assistants; the simulated customers; per-user sums; the delta-method ratio), three excerpts printed. The "new version" is Book 9's three-turn run (turns=3, cached), which solves less on four of the six task families; its warmer tone and the tone's three effects (thumbs, giving up, coming back) are simulator parameters, stated in print as assumptions. No cold training: both runs were warm in `.lab-cache` (base d82f16544a6c, turns=3 4b561ce4d0da).
- Eleven steps, all new files (each is a separate analysis of the same simulated product): s07 replays the test with one cause at a time (a simulator-only decomposition) and finds that giving up after a warm reply raises the thumbs rate by 3.5 points by removing failed retries from the denominator; s11 (added) makes the third figure, the portfolio curve, with arccos(rho)/pi beside it.
- The segment effect is less crisp than the brief's "positive for one, negative for another": shoppers +0.152 [+0.008, +0.295], sellers -0.062 [-0.205, +0.080]; the prose says "probably hurts". A second test (exercise 8) gives shoppers +0.093, p 0.199: the winner's curse.
- s04 finds a selection bias the brief did not ask for: rated conversations are 3 points worse than the traffic because longer (failing) conversations get more ratings.
- The planned exercise on analysing only users active during the test (post-treatment selection) found no sample-ratio mismatch in this simulator (12,817 vs 12,733) and was replaced by a power exercise (exercise 5).
- Weekend problem: the named result is "the proxy's wrong-ship rate", arccos(rho)/pi, derived in Part I and checked on 40 simulated model changes (rho = 0.55, 8 of 25 proxy wins lose on the goal: 0.32).
- No paper file (the outline marks none); no dated box.
