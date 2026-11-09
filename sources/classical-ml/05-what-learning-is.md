# 5. What Learning Is --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** A curve through ten noisy points passes through every one of them: training error zero, to machine precision. On a thousand new points from the same source, its error is far beyond that of a straight line. Nothing in the fit warned us. Learning is about the second number.
- **Sections.** Fitting is not the goal; Train, validation and test; Capacity, on a sine curve; How the choice itself overfits; The assumptions behind the split.
- **Defines.** supervised learning; feature; label; training set; validation set; test set; training error; test error; generalisation; overfitting; underfitting; capacity; hyperparameter; test-set reuse; i.i.d. assumption.
- **Uses (defined elsewhere).** Book 1 ch. 5: least squares; Book 1 ch. 16 and 17: sampling, expectation; forward pointer: double descent (Book 3 ch. 27) complicates the U-shaped curve drawn here.
- **Listing arc.** s01 new file: 10 points from a noisy sine; s02 add np.polyfit degree 1, training error; s03 degrees 3 and 9: training error reaches zero; s04 add 1000 fresh points: test error; s05 new file: degrees 0 to 15 table, train and test; s06 add a validation split; choose the degree; s07 repeat over 200 datasets: distribution of the chosen degree; s08 degree 9 at n = 10, 100, 1000: the gap closes with data; s09 degree 25 (failure below: the rank warning, and a fit that is numerically wrong); s10 new file: sorted x with an unshuffled split (failure below); s11 new file: 1000 random models on pure-noise labels; pick the best by test score; score it on fresh data (failure below); s12 a lookup-table learner: zero training error by memorising; random labels too
- **Staged failures.** crashes or wrong as it behaves: np.polyfit's RankWarning at high degree, read literally; wrong: an unshuffled split of sorted data turns interpolation into extrapolation; wrong: test set used to choose among many models, a 60-odd percent score on coin flips
- **Figures.** fits at degree 1, 3, 9 with the true sine; train and test error against degree, log axis; histogram of chosen degree over 200 datasets; test-score inflation against number of candidates
- **Lab components.** none
- **Data.** synthetic
- **Weekend problem.** The fortune teller. Picking the best of M random predictors on n test points. Named result: the reuse inflation, measured for M up to 10^4 against a simple formula of order sqrt(ln M / n), which ch. 28 later proves.
- **Facts to verify.** none needed beyond further reading: Hastie, Tibshirani, Friedman, The Elements of Statistical Learning, freely published by the authors; verify; Dwork et al. 2015 reusable holdout, optional

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

## Ledger

| # | Claim | Source | URL | Accessed | Evidence | Used in |
|---|---|---|---|---|---|---|
| F1 | Dwork, Feldman, Hardt, Pitassi, Reingold and Roth propose a practical method for reusing a holdout set to validate hypotheses, avoiding overfitting from repeated adaptive use | arXiv abstract page of the NeurIPS 2015 version | https://arxiv.org/abs/1506.02629 | 2026-11-05 | abstract read; paper body not read | end of the section on choosing |
| F2 | The Science version: The reusable holdout, Science 349, 636-638, 7 August 2015, same six authors | Crossref record 10.1126/science.aaa9375 | https://api.crossref.org/works/10.1126/science.aaa9375 | 2026-11-05 | metadata only; article not read | omsources |

## What the steps changed

- Hook: the brief says degree 9's error is far beyond the line's; the seed-0 draw says 0.61 against 0.44, not far. Kept the seed, and printed the median over 100 datasets, about 59,000, to say the first draw was lucky.
- Added a Chebyshev step as the fix to the rank warning: degree 29 goes from 0.0138 to 0, so the failure is proved rather than announced.
- Section order: capacity before validation; the choosing section is last, since it leads to the weekend problem.
- EXCLUDED: The Elements of Statistical Learning: the host returned only a frameset and no PDF to curl, the 50/25/25 split could not be read in the original, so it is not cited and no split ratio is attributed.
