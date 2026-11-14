# 22. Project: How Seeds Flip a Conclusion --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** A published-style table: method B beats method A on three benchmarks, one seed each, the best of a small tuning budget. We rebuild the comparison with every source of variance under our control and ask when the conclusion reverses: with how many seeds, which test draw, what tuning budget, and how often.
- **Sections.** The claim and the acceptance test; Rebuilding the comparison; Seeds; Test draws; Tuning budgets; How often the conclusion reverses; The corrected claim; What this project does not show.
- **Defines.** reversal rate.
- **Uses (defined elsewhere).** every term of ch. 17-21; paired test, statistical power, Holm's method (ch. 2); benchmark, test-retest reliability (ch. 4); lab.evalstats (lab stint).
- **Listing arc.** s01_claim: the original table: B beats A on three tasks (digits, wine, a lab.reasoning addition task); s02_rebuild: both methods, every seed, every tuning setting, every test draw: a cached grid; s03_seeds: reversal rate against seeds per method; s04_draws: reversal rate against test-set size and draw; s05_budget: reversal rate against tuning budget, equal and unequal; s06_all: all sources at once: the share of published-style tables that would say B, A or nothing; s07_corrected: the claim that survives, with intervals and its conditions; s08_acceptance: the acceptance test: the corrected claim holds on a fresh grid of seeds and draws
- **Staged failures.** wrong: one seed and an unequal budget: the original claim (its reversal rate measured); wrong: averaging over seeds but not test draws: a too-narrow interval; wrong: a corrected claim that is still tuned on the same draws (the acceptance step catches it)
- **Figures.** chart: reversal rate against seeds, three tasks; chart: reversal rate surface over seeds and tuning budget; chart: the original and corrected tables side by side as intervals
- **Data.** digits MLP (scikit-learn's bundled table, no download) and lab.reasoning addition models; every sweep cached; scikit-learn's wine table
- **Weekend problem.** When the conclusion flips: from the grid to the named result, the reversal rate of a published-style comparison as a function of seeds, test size and tuning budget, and the smallest design whose reversal rate is under 5%. Interview angles: a paper shows a one-point gain on one seed; how would you check it; what would you ask for.
- **Facts to verify.** Nothing new beyond ch. 17-21 ledgers

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Bouthillier, Delaunay, Bronzi and others, "Accounting for Variance in Machine Learning Benchmarks", arXiv:2103.03098 (2021-03-01), Proceedings of Machine Learning and Systems 3 (MLSys 2021). Abstract: variance "over sources of variation such as data sampling, data augmentation, parameter initialization, and hyperparameters choices"; "variance due to data sampling, parameter initialization and hyperparameter choice impact markedly the results"; "adding more sources of variation to an imperfect estimator approaches better the ideal estimator at a 51 times reduction in compute cost". Sec. 4.1 (PDF): "We recommend to conclude that algorithm A is better than B on a given task if the result is both statistically significant and meaningful"; significance "(P(A > B) - CImin > 0.5)", meaningfulness "(P(A > B) + CImax > gamma)", with percentile bootstrap intervals; Sec. 4.2 compares this "probability of outperforming" with average differences | arXiv abstract and PDF | https://arxiv.org/abs/2103.03098 | 2026-11-14 | quoted text, abstract and Sec. 4 | sec:ev:project-how-seeds-flip-a-conclusion:often, omsources |

## Notes

- Evidence tier stated in the chapter: real runs. `steps/grid.py`: method A = plain cross-entropy, method B = label smoothing 0.1, otherwise identical; digits (ch. 17 split: 1,100/300/397; MLP hidden 64, AdamW, 30 epochs, batch 32, 10 % warm-up then cosine), wine (`sklearn.datasets.load_wine`, bundled, no download; shuffled with seed 0 into 90/30/58, standardised on training rows; same MLP, 60 epochs, batch 16), two-digit addition (lab.reasoning data and lab.pocket model, T=16, 800 updates, batch 32, data seed fixed at 100, 100 validation and 300 test unordered held-out pairs, greedy answers graded by lab.reasoning.grade_add). Four learning rates per task, 20 seeds per cell: 480 runs; 80 fresh runs (seeds 20-29) at the rates chosen by s08. Cached in `cache_dir()/ev22` by setting, seed and the source of table/sums/classify/add.
- The training loop for addition is a copy of lab.reasoning.fit with label smoothing added (lab is frozen and has no smoothing option); the data, tokeniser, model, answering and grading are lab's.
- DEVIATION: the brief's s01 hook ("B beats A on three benchmarks") is illustrative; the measured seed-0 table has B ahead on digits (+0.50) and addition (+83.33) and a tie on wine. The chapter opens with the measured table.
- DEVIATION: the reference (full grid) can only decide digits (+1.05 [+0.15, +2.10]); wine (+0.09) and addition (-0.50, seed sd 30 points: bimodal learning at 800 updates) are undecided. The chapter defines the reversal rate as meaningful only when the reference excludes zero and reports wine and addition as "neither". A 1,500-update pilot for addition (6 seeds) was still bimodal (31 to 100 %), so the grid stayed at 800 updates; the grid was raised from 10 to 20 seeds after the 10-seed pilot showed undecided references.
- Test-set resampling is a bootstrap of the pool (with replacement); "test sets twice the pool" in the weekend problem extrapolate beyond the data, as the solution says.
- Validation ties (wine validation is saturated) go to the first rate tried; stated in `tuned`'s docstring.
- The acceptance test uses fresh seeds and the same test pool (no fresh items exist); the chapter says what it cannot catch.
- No dated box; no timings quoted.
