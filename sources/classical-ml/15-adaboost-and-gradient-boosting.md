# 15. AdaBoost and Gradient Boosting --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** Stumps that ask one question each, barely better than a coin, reach near-perfect accuracy when each new one studies the mistakes of the last. Flip a tenth of the labels, and the same algorithm spends most of its attention on the liars. Then a sign error: gradient boosting's loss climbs, step by step, in a tidy curve.
- **Sections.** Weak learners; AdaBoost; Why it works, and when it breaks; Boosting by residuals; Boosting as gradient descent; Shrinkage and stopping.
- **Defines.** boosting; weak learner; decision stump; AdaBoost; exponential loss; gradient boosting; pseudo-residual; shrinkage; early stopping.
- **Uses (defined elsewhere).** Book 1 ch. 25: gradient descent; Book 1 ch. 15: gradient check; ch. 7: log-loss; ch. 13: regression tree; ch. 14: ensemble; forward pointer: early stopping for networks (Book 3 ch. 13).
- **Listing arc.** s01 new file: a stump on a weighted table; s02 add AdaBoost on 5 points, by hand, with weights printed at each round; s03 add 200 rounds on a synthetic table; error curves; training reaches 0 and does test keep falling? Print, do not assert; s04 derive alpha from the exponential loss (in text) and check numerically that it is the minimiser; s05 flip 10 percent of labels (failure below): print the weight held by flipped rows per round; s06 new file: regression stumps on residuals; squared loss; s07 logistic loss: pseudo-residuals; a check by finite differences; s08 flip the sign of the residual (failure below); s09 learning rate 1, 0.3, 0.1 and 0.03 against rounds; s10 learning rate 2 (failure below); s11 add early stopping on validation, with the best round reported; stopped on the test set is a defect; s12 subsampling rows: stochastic gradient boosting; s13 scikit-learn's GradientBoosting, same settings, close agreement
- **Staged failures.** wrong: AdaBoost with noisy labels: weight concentrates on flipped rows, test error rises while training looks fine; nolearn: wrong sign on pseudo-residuals: the loss rises each round; nolearn: learning rate too high: oscillating or diverging loss
- **Paper files.** Freund and Schapire, 1997, A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting. Reproduction: its training error bound, product of 2 sqrt(eps(1 - eps)), measured against the real curve; Friedman, 2001, Greedy Function Approximation: A Gradient Boosting Machine. Reproduction: least-squares and logistic versions; shrinkage effect. Superseded by second-order versions (ch. 16)
- **Figures.** AdaBoost train and test error, with the bound; weight share of flipped rows against round; boundary after 1, 10 and 100 stumps; test loss against rounds for four learning rates
- **Lab components.** none
- **Data.** synthetic; bundled load_breast_cancer
- **Weekend problem.** The weak learner's bound. Named result: rounds needed for zero training error from a weak-learning edge gamma, exp(-2 gamma^2 T) n < 1, against what the run took.
- **Facts to verify.** Freund and Schapire 1997: published version, open via ScienceDirect or a mirror; check (403 from script on 2026-11-05); Friedman 2001: Annals of Statistics, PDF on the author's site or Project Euclid; script fetch failed 2026-11-05, try alternative; Schapire et al. 1998 margins; Long and Servedio 2010: random noise defeats convex boosters; Mason et al. 1999

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Freund and Schapire, JCSS 55(1) 119-139, 1997: AdaBoost needs no prior knowledge of the weak hypotheses' accuracies (unlike earlier boosters); Hedge on-line allocation; the "dual" reduction in which strategies correspond to examples; Fig. 2 with labels {0,1}, beta = eps/(1-eps), vote log(1/beta); Thm 6 bound 2^T prod sqrt(eps(1-eps)); intro bound exp(-2 sum gamma^2); footnote: after the update h_t has error exactly 1/2 | authors' copy (dated 1996, footnote gives the JCSS reference); Crossref record | http://www.schapire.net/papers/FreundSc95.pdf ; https://api.crossref.org/works/10.1006/jcss.1997.1504 | 2026-11-05 | read in full text (pdftotext) | paper file, sections AdaBoost and Why it works |
| F2 | Friedman, Greedy function approximation: a gradient boosting machine, Annals of Statistics 29(5) 1189-1232, 2001 | Crossref record | https://api.crossref.org/works/10.1214/aos/1013203451 | 2026-11-05 | metadata only: the author's site failed a certificate check, the publisher's page returned an empty body; not read | paper file (marked not read), omsources |
| F3 | make_friedman1: y = 10 sin(pi x0 x1) + 20 (x2 - 0.5)^2 + 10 x3 + 5 x4 + noise N(0,1); ten columns, five used | scikit-learn docs | https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman1.html | 2026-11-05 | page read | Boosting by residuals |
| F4 | GradientBoostingRegressor (1.7.2 docstring): learning_rate shrinks each tree's contribution; subsample < 1 is stochastic gradient boosting, "leads to a reduction of variance and an increase in bias"; init predicts the mean for squared error; criterion squared_error available | scikit-learn docs and installed docstring | https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html | 2026-11-05 | page and docstring read | s13, subsampling |
| F5 | User guide: shrinkage credited to [Friedman2001]; small learning rates favour better test error; stochastic gradient boosting credited to [Friedman2002], rows drawn without replacement, typical subsample 0.5; for absolute error the leaf is reset to the median of its samples | scikit-learn user guide, ensembles | https://scikit-learn.org/stable/modules/ensemble.html | 2026-11-05 | page read | Shrinkage and stopping; Friedman paper file; exercise 5 |

## What the steps changed

- All data generated (the disc; make_friedman1) or bundled (load_breast_cancer). Label noise is planted (80 of 1000 flipped) and said to be.
- The disc stump error is 0.393, not near 0.5: a stump on a disc is weak but not that weak. The hook says 39 percent.
- AdaBoost's test error on the disc kept falling to 400 rounds (0.025); with noise it bottoms at 50 rounds (0.062) and rises to 0.084.
- The wrong-sign failure starts from round 1 at 0.68 (below ln 2: the constant start is already better than a coin); the brief's "rises from ln 2" was dropped.
- Validation and test stopping rounds nearly coincide (307 against 302); the text says the defect is invisible in the number, not that it changes it.
- Scikit-learn's booster matches ours to 1e-9 for 192 rounds, then a near-tie split differs; test errors agree to three decimals.
- The Newton leaf (exercise 6) is presented as an idea of ch. 16, not attributed to Friedman 2001, which was not read.
- Exercise 4: the log-loss booster's pull share on flipped rows rises to 0.31, close to AdaBoost's 0.32; the solution says the share does not explain the test difference, and that the comparison changes two things (loss and step).
- Long and Servedio 2010, Schapire et al. 1998 (margins) and Mason et al. 1999 from the brief's list were not used: no claim in the chapter depends on them.
