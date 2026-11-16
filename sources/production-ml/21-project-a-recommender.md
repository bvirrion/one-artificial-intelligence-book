# 21. Project: A Recommender --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** We build the shop's recommender end to end: two-tower candidates, a LambdaMART ranker, an offline evaluation on a time split, and a simulated launch. The acceptance test: the system beats the popularity baseline offline and in simulation, by more than the noise of either, and we state what the offline number failed to predict.
- **Sections.** The goal and the acceptance test; Stage 1: data and splits; Stage 2: candidates; Stage 3: the ranker; Stage 4: offline evaluation; Stage 5: a simulated launch; Stage 6: offline against online; What the model cannot do.
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** collaborative filtering, matrix factorisation, popularity baseline, leave-last-out split, cold-start problem (ch. 14); two-tower model, candidate generation, sampling-bias correction (ch. 15); LambdaMART, normalised discounted cumulative gain, position bias (of clicks), inverse propensity weighting (ch. 16); feedback loop, inverse propensity scoring (ch. 20); mean reciprocal rank (ch. 18); recall at k (B5 ch. 5); paired test, statistical power (B11 ch. 2); bootstrap (B1 ch. 21).
- **Listing arc.** s01_acceptance: the test first: offline and simulated gains over popularity, each beyond its interval; s02_data: the dataset (MovieLens ml-latest-small if approved, else the generated catalogue): a time split by user, with what each split may see; s03_candidates: two-tower with logQ: recall at 200 of the held-out item; s04_ranker: LambdaMART over candidate features (tower score, popularity, recency, user history counts); s05_offline: recall at 10, nDCG at 10, MRR, with bootstrap intervals; against popularity and ALS; s06_simulator: a semi-synthetic user model fitted to the data (MF as ground truth) to simulate a launch; s07_launch: 14 simulated days, popularity against the system, clicks and true utility; s08_gap: the offline gain against the simulated gain: they disagree in size, and why; s09_cannot: what the system cannot do: new users, new items, the tail (measured)
- **Staged failures.** wrong: the ranker trained on candidates that included the held-out item (a leak through candidate generation); wrong: offline gains measured on items the old policy chose (exposure bias): the simulated launch shrinks them; crashes: a user in the test split with no history row (the cold-start path missing)
- **Figures.** schematic: the whole recommender: candidates, ranker, offline evaluation, simulator; chart: offline metrics with intervals for popularity, ALS, two-tower and the full system; chart: simulated clicks and true utility over 14 days for popularity and the system
- **Data.** MovieLens ml-latest-small (DATA TO APPROVE: GroupLens, research-use licence) or, until approved and as the fallback, lab.recsim's generated catalogue; nothing is downloaded before the user's yes
- **Weekend problem.** Offline is not online: from the offline and simulated gains and their intervals, to the named result, the ratio of simulated to offline gain and a stated reason for its size, with the number of simulated users needed to see it. Interview angles: design a recommender; why offline metrics mislead.
- **Facts to verify.** Harper and Konstan 2015, 'The MovieLens datasets: history and context', ACM TiiS (the citation its licence asks for), if the dataset is approved; MovieLens ml-latest-small README: its usage licence (research use, acknowledgement, redistribution under the same conditions, no commercial use without permission) and its contents (100,836 ratings, 610 users, 9,742 movies, 1996-2018); 'a development dataset, not appropriate for shared research results'

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | MovieLens ml-latest-small: 100,836 ratings and 3,683 tag applications across 9,742 movies by 610 users, March 29, 1996 to September 24, 2018; generated September 26, 2018; a development dataset, "not an appropriate dataset for shared research results" | GroupLens, ml-latest-small README.txt (inside the archive) | https://files.grouplens.org/datasets/movielens/ml-latest-small.zip | 2026-11-14 | README lines 4 and 10, read from the downloaded archive (approved by the user 2026-11-14) | data section, omsources |
| F2 | Usage licence: research use; no endorsement; acknowledge Harper and Konstan 2015; redistribution under the same conditions; no commercial use without permission | same README, "Usage License" | https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html | 2026-11-14 | README section "Usage License" | data section, data/production-ml/LICENSES.md |
| F3 | Citation: F. Maxwell Harper and Joseph A. Konstan, "The MovieLens Datasets: History and Context", ACM TiiS 5(4):19:1-19:19, 2015, doi 10.1145/2827872 | same README, "Citation" | https://doi.org/10.1145/2827872 | 2026-11-14 | README section "Citation" | omsources |

EXCLUDED: none. Every other number in the chapter is measured on the cached MovieLens copy or the simulator fitted to it, and printed by a step or exercise.

## Changed from the brief

- Ten steps, not nine: the crash for a user with no history (s09_cannot) and its fix with the measured blind spots (s10_cold) are two steps, so the crash's traceback is a captured output. s09 grows from s05, not from s08.
- The candidates are the union of ALS's and the two towers' top 200 (314.5 a user), not the towers alone: the towers' recall at 200 (0.375) is below ALS's (0.460), and the union holds 0.531 of the test ratings.
- The leak failure is measured as the brief says in spirit, with a precise mechanism: the ranker's training candidates come from candidate models fitted on the training and validation ratings, the ranker's own labels (recall at 10 on the test 0.0600 against 0.0715).
- The exposure-bias failure became "the offline lift used as the launch's forecast": the offline lift of 95 % predicts 30.3 clicks a user, the launch gives 25.2. The simulator also turned out to favour its own model class (ALS correlates 0.94 with it, the towers -0.07), and the chapter says so plainly; ALS beats the system in simulation.
- A popularity fallback for users with no history is added in s10 (2 against 9 of 500 test movies for 100 new users).
- The named result of the problem is "the offline-to-online ratio".
