# 14. Collaborative Filtering --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** The shop's 'recommended for you' row, built by matrix factorisation, loses to a list of the twenty best sellers. The factorisation is not wrong: it was evaluated on a random split of the clicks, and it treated every unclicked item as disliked.
- **Sections.** Users, items and a matrix; A baseline that is hard to beat; Matrix factorisation; Implicit feedback; Evaluating honestly; Cold starts.
- **Defines.** collaborative filtering; user-item matrix; matrix factorisation; alternating least squares; confidence weight; popularity baseline; cold-start problem; leave-last-out split.
- **Uses (defined elsewhere).** implicit feedback (B11 ch. 10, recalled in its wording); low-rank approximation, singular value decomposition (B1 ch. 7); L2 penalty, ridge regression (B2 ch. 8); recall at k (B5 ch. 5); embedding layer (B3 ch. 18); cosine similarity (B1); stochastic gradients (B1 ch. 26); time-based split (ch. 1); cold start (B10 ch. 14, another sense: a server starting).
- **Listing arc.** s01_catalogue: lab.recsim: 5,000 users, 2,000 items, a power-law popularity, latent tastes; a log of views and purchases; s02_matrix: the user-item matrix: shape, density, items with no interactions; s03_popular: popularity baseline: recall at 20 on a leave-last-out split; s04_random_split: the same metric on a random split: every method looks better, the ranking changes; s05_svd: truncated SVD of the 0/1 matrix as a first factorisation; s06_sgd: matrix factorisation by SGD on observed pairs only: it predicts 1 everywhere (no negatives); s07_negatives: missing as weak negatives: confidence weights (Hu et al.); s08_als: alternating least squares for weighted MF: each half-step a ridge regression; s09_compare: popularity, SVD, ALS on recall at 20, and on the simulator's true utility; s10_cold_user: a new user: popularity, then after three clicks a fold-in by one ridge solve; s11_cold_item: a new item: no row in the factors; content features as a bridge
- **Staged failures.** wrong: a random split lets a user's later clicks train the model that predicts their earlier ones; nolearn: MF on observed positives only: everything is predicted liked; wrong: a model that beats popularity offline and recommends only popular items (checked against true utility)
- **Paper files.** Hu, Koren and Volinsky 2008, Collaborative Filtering for Implicit Feedback
- **Figures.** chart: item popularity on log-log axes (the power law of the generated catalogue); chart: recall at k for popularity, SVD and ALS, leave-last-out against random split; chart: recall of a cold user against the number of clicks seen
- **Lab components.** lab/recsim.py and lab/rankmetrics.py: written at the start of this chapter, frozen at capture
- **Data.** the generated catalogue and users of lab.recsim (seeded; ground-truth utilities known only to the simulator)
- **Weekend problem.** The popularity wall: from the share of interactions taken by the top items and a model's recall, to the named result, the recall a personalised model must exceed to beat the popularity baseline at k, as a function of the popularity skew. Interview angles: implicit against explicit feedback; cold starts.
- **Facts to verify.** paper: Hu, Koren and Volinsky 2008, 'Collaborative filtering for implicit feedback datasets', ICDM; Koren, Bell and Volinsky 2009, 'Matrix factorization techniques for recommender systems', IEEE Computer, as stated; dated: the Netflix Prize's published facts (prize, threshold, dates) from a primary source, if used

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Hu, Koren and Volinsky, "Collaborative Filtering for Implicit Feedback Datasets", 2008 Eighth IEEE International Conference on Data Mining (ICDM), Pisa, 15-19 Dec 2008, pp. 263-272, DOI 10.1109/ICDM.2008.22 | Crossref metadata | https://api.crossref.org/works/10.1109/ICDM.2008.22 | 2026-11-15 | title, authors, container title, event, pages | pap:pml:collaborative-filtering:hu, omsources |
| F2 | "we lack substantial evidence on which products consumer dislike"; "treating the data as indication of positive and negative preference associated with vastly varying confidence levels"; used "within a recommender system for television shows" | the paper's PDF (author's site) | http://yifanhu.net/PUB/cf.pdf | 2026-11-15 | abstract, quoted | paperfile problem, key idea, what mattered |
| F3 | c_ui = 1 + alpha r_ui; "In our experiments, setting alpha = 40 was found to produce good results." | same PDF | http://yifanhu.net/PUB/cf.pdf | 2026-11-15 | sec. 4, quoted | def confidence weight, paperfile key idea, exercise 4 |
| F4 | x_u = (Y^T C^u Y + lambda I)^-1 Y^T C^u p(u); Y^T C^u Y = Y^T Y + Y^T (C^u - I) Y; recomputation of x_u in O(f^2 n_u + f^3); "the total running time is O(f^2 N + f^3 m)"; "A typical number of sweeps is 10." | same PDF | http://yifanhu.net/PUB/cf.pdf | 2026-11-15 | sec. 4, quoted | def ALS, sec implicit, paperfile derivation |

EXCLUDED: the Netflix Prize (not used); Koren, Bell and Volinsky 2009 (not cited; nothing in the chapter depends on it); any real shop's recommendation figures.

## Changed from the brief

- Order of the listing arc: the random split comes after the models (s08), so that it can be shown changing their comparison; s04 is the truncated SVD, s05 the SGD factorisation on observed pairs only (the nolearn failure), s06 the weighted loss with confidence weights, s07 ALS, s09 the comparison on the simulator's true utility (grows from s07), s10-s11 the cold starts.
- s08's measured effect of the random split: it does not reorder the three models; it lifts the personalised ones (SVD 19.43 -> 21.72, ALS 24.60 -> 26.10) and lowers popularity (18.12 -> 17.52), so the SVD's lead over the baseline grows from 1.3 to 4.2 points. The failure is written that way.
- Third staged failure: the model that beats popularity offline while recommending only popular items is ALS with 2 factors (recall 22.19 vs 18.12, every item in the top 100, utility 0.1672 vs 0.2559). The oracle's recall (12.02 %) is printed: the log's recall rewards popularity.
- s11 cold item: the content bridge is the category's mean of the item factors; in the generated shop it ranks users as well as an item's own row (0.592 against 0.571), which the chapter says comes from the generator. Chapter 15's item tower is named as the learned bridge.
- lab.recsim: TASTE_WEIGHT 2.5, power-law exponent 0.8 and BUY_A -3.0 were chosen on prototypes so that ALS beats popularity on recall (about +36 %) and the log is popularity-heavy (top 10 % of items 58 % of views); recorded in the module's constants.

