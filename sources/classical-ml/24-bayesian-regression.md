# 24. Bayesian Regression --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** Two fits of a line to five points give the same forecast at x = 10. One says 3.1, plain. The other says 3.1, plus or minus 4. Without changing the fit, we can find out whose error bars are honest, by counting how often they hold across thousands of simulated datasets.
- **Sections.** A distribution over lines; The posterior in closed form; Predictions with uncertainty; Two kinds of uncertainty; When the model is wrong; Learning the prior.
- **Defines.** Bayesian linear regression; posterior predictive distribution; aleatoric uncertainty; epistemic uncertainty; empirical Bayes.
- **Uses (defined elsewhere).** Book 1 ch. 18: conditional distribution of a Gaussian, Cholesky factor; Book 1 ch. 19: prior, posterior, conjugate prior, credible interval; Book 1 ch. 21: MAP; ch. 6: linear regression, basis expansion; ch. 8: ridge; ch. 21: evidence.
- **Listing arc.** s01 new file: five points from a line; lines sampled from the prior; s02 add the posterior in closed form; s03 feed points one at a time: same result as all at once (test); s04 sample lines from the posterior; s05 add predictive mean and variance at any x; s06 new file: coverage across 2000 simulated datasets at near and far x; holds at 90 percent; s07 drop the weight uncertainty (failure below); s08 wrong noise variance (failure below); s09 MAP equals ridge (test); s10 evidence over a grid of noise and prior scale; empirical Bayes; s11 truth is curved, model is a line (failure below); polynomial basis; s12 a very tight prior (failure below); s13 the generated rental table of ch. 6 (copied generator, same split): intervals against ch. 6's; s14 explicit inverse against Cholesky, on an ill-conditioned basis, with error measured
- **Staged failures.** wrong: noise-only intervals: fine near the data, coverage collapses far from it; wrong: a noise variance that is too small: intervals too narrow by the same factor everywhere; wrong: a misspecified model grows more confident with more data; nolearn: a tight prior in the wrong place: data cannot move it within this sample size
- **Figures.** prior and posterior lines side by side; predictive band with two kinds of uncertainty stacked; coverage against x for two methods; evidence surface over two scales
- **Lab components.** none
- **Data.** Synthetic; the generated rental-count table of ch. 6, re-derived in this chapter.
- **Weekend problem.** How far can you trust a line. Named result: predictive variance grows as x squared away from the data, proved for one feature; the x at which epistemic overtakes aleatoric, formula and simulation.
- **Facts to verify.** MacKay 1992 evidence framework; Kendall and Gal 2017, arXiv:1703.04977, for the two uncertainty terms; Bishop 2006, Pattern Recognition and Machine Learning, as further reading

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | MacKay, Bayesian interpolation, Neural Computation 4(3):415-447, 1992: regularising constants set by examining their posterior; alternative priors and bases compared by their evidence; Occam's razor automatically embodied | Caltech authors repository record (author's institution) | https://authors.library.caltech.edu/13792 | 2026-11-06 | abstract read (paraphrase and two short quotes) | Learning the prior; omsources |
| F2 | Kendall and Gal, What uncertainties do we need in Bayesian deep learning for computer vision?, NeurIPS 2017, arXiv:1703.04977: aleatoric uncertainty captures noise inherent in the observations; epistemic uncertainty accounts for uncertainty in the model and can be explained away given enough data | arXiv abstract | https://arxiv.org/abs/1703.04977 | 2026-11-06 | abstract read | Two kinds of uncertainty; omsources |
| F3 | Bishop, Pattern Recognition and Machine Learning, Springer, 2006, chapter 3; available as a free PDF from the author's employer | Microsoft Research publication page | https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/ | 2026-11-06 | publication page read; the book itself not read for this chapter | omsources |

## EXCLUDED

- Bike-share day.csv (UCI): removed by the data ruling of 2026-11-05; s13 uses the generated rental table of ch. 6.

## What the steps changed

- The hook in the brief said both fits give the same forecast at x = 10. They do not: least squares 1.70, the posterior mean 2.05 (prior shrinkage). The hook was rewritten from the outputs.
- The first curved truth (0.08 x^2) was too gentle: coverage at x = 2 stayed at 0.90. Curvature 0.25 and coverage at x = 0, an end of the data, show the failure (0.80 to 0.60 as n grows from 5 to 5,000).
- Unknown noise (exercise 8): a conjugate prior with a = b = 1 dominated five points and over-covered (0.99); replaced by the flat prior on the weights and log sigma, whose Student-t predictive is exact (0.905 against plug-in 0.805).
- Rentals: the overall coverage 0.913 hides the planted heteroscedastic noise (0.967 / 0.967 / 0.803 by third).
