# 21. Estimation --- brief and source ledger

## Brief

- **Kind.** lesson (16 pp)
- **Hook.** np.var on five numbers from a distribution of variance 1 averages 0.80, however many times you repeat it. The default is not a bug: it is a maximum likelihood estimate, and it is biased.
- **Sections.** The likelihood; Maximum likelihood; Bias; When the maximum is a bad answer; MAP; Least squares as likelihood; Error bars; Confidence intervals; The bootstrap; When the bootstrap fails.
- **Defines.** estimator; bias; consistent estimator; maximum likelihood estimate; log-likelihood; maximum a posteriori estimate; sampling distribution; confidence interval; bootstrap.
- **Uses (defined elsewhere).** prior, posterior (ch. 19); standard error (ch. 20); ridge, regularisation (Book 2 ch. 8, a pointer at MAP); linear regression (Book 2 ch. 6, a pointer); hypothesis tests (Book 11 ch. 2, a pointer: none are taught here); bagging (Book 2 ch. 14, a pointer).
- **Listing arc.** s01 the likelihood of flips on a grid; its peak is at k/n; s02 log-likelihood; the maximum by calculus; a numeric check; s03 Gaussian mean and variance; scipy.optimize.minimize agrees; s04 bias: var with ddof=0 averages 0.80 at n = 5 (trial 0.801); ddof=1; the proof by expectations; s05 zero counts: maximum likelihood says the unseen is impossible; s06 MAP as maximum likelihood plus a log prior; add-one from Beta; a Gaussian prior gives a squared penalty, with a pointer to Book 2 ch. 8; s07 least squares is maximum likelihood under Gaussian noise (derivation; ch. 5's line); s08 the sampling distribution: repeat the experiment and print the spread; s09 a z-interval and its coverage, n = 10 and 50; s10 small n: t against z, coverage measured; s11 what 95 per cent means: frequency across experiments, not a chance about this one interval; s12 the bootstrap for the standard error of a median; s13 percentile intervals for a mean of 50 uniforms cover 0.926 (trial, 500 trials): near but below 0.95; s14 the maximum of 50 uniforms: coverage 0.0 (trial), since the upper end can never reach the true bound; s15 dependent data: an autoregressive series with independent resampling gives intervals far too narrow; a block bootstrap repairs much of it; Laptop: 500 trials of 500 resamples took 0.2 s in the trial; the chapter stays in seconds
- **Staged failures.** wrong: a biased variance by default; wrong: zero probability for the unseen; wrong: a z-interval at small n; wrong: a bootstrap of the maximum never covers; wrong: resampling dependent data independently
- **Figures.** chart: likelihood of a coin, sharpening with n; chart: coverage against n for z and t; chart: bootstrap distribution for the mean and for the maximum; chart: 100 intervals, the missed ones in red
- **Data.** Synthetic.
- **Weekend problem.** Is it really better? A model scores 0.86 on 1000 test examples. Named result: the rule of the root: 1000 examples give about +-3 points at 50 per cent; normal and bootstrap intervals compared; what size of test set a 1-point claim needs. Tests of significance stay in Book 11 ch. 2.
- **Facts to verify.** Efron 1979 (Annals of Statistics); Fisher 1922 for the name; Bickel and Freedman 1981, or a text, for the failure at extremes

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Fisher's 1922 paper defines the likelihood of a parameter value as proportional to the probability of the observed data under it, and proposes the method of maximum likelihood | R. A. Fisher, "On the Mathematical Foundations of Theoretical Statistics", Phil. Trans. R. Soc. London A 222 (1922), 309-368, JSTOR scan | https://lies.mat.uc.cl/wp-content/uploads/2020/12/Fisher1922.pdf | 2026-11-05 | Cover: "Vol. 222 (1922), pp. 309-368"; "Likelihood.-The likelihood that any parameter (or set of parameters) should have any assigned value (or set of values) is proportional to the probability that if this were so, the totality of observations should be that observed."; "Such a method is, I believe, provided by the Method of Maximum Likelihood"; "The method of maximum likelihood consists simply in choosing that set of values for the parameters which makes this quantity a maximum" | omsources |
| F2 | Efron introduced the bootstrap in 1979, in The Annals of Statistics 7(1), 1-26 | B. Efron, "Bootstrap Methods: Another Look at the Jackknife", Ann. Statist. 7 (1979), 1-26 (1977 Rietz Lecture), JSTOR scan | https://sites.stat.washington.edu/courses/stat527/s13/readings/ann_stat1979.pdf | 2026-11-05 | "The Annals of Statistics, Vol. 7, No. 1. (Jan., 1979), pp. 1-26"; abstract: "A general method, called the "bootstrap," is introduced, and shown to work satisfactorily on a variety of estimation problems." Section 3 estimates the variance of the sample median | bootstrap section, omsources |
| F3 | Bickel and Freedman (1981) showed the bootstrap valid in many situations and gave counter-examples where it fails | P. J. Bickel, D. A. Freedman, "Some Asymptotic Theory for the Bootstrap", Ann. Statist. 9(6) (1981), 1196-1217; Crossref record with the abstract | https://api.crossref.org/works/10.1214/aos/1176345637 | 2026-11-05 | Abstract: "Efron's "bootstrap" method of distribution approximation is shown to be asymptotically valid in a large number of situations ... Some counter-examples are also given, to show that the approximation does not always succeed." The paper itself was not readable (Project Euclid refused the download) | "When the bootstrap fails", omsources |

## EXCLUDED

- That Bickel and Freedman's counter-examples include the maximum of uniforms: a later write-up says so, but the paper wasn't read. The chapter says only that they gave counter-examples, and demonstrates the maximum itself.
- The history of the $t$ distribution ("Student", 1908): not read, so not told; the chapter names only `scipy.stats.t`.

## Not from a source

- Every sample is generated by a seeded step or exercise; the die's probabilities, the line's coefficients and the test-set counts (860, 870, 40 disagreements) are invented and the problem says the examples are treated as independent.
- $E[S] = (n - 1)\sigma^2$ is proved in the text; $\operatorname{Var}(S) = 2(n - 1)\sigma^4$ for Gaussian samples is given in exercise 7 without proof.

## What the experiments changed

- The brief's trial numbers were leads: np.var at n = 5 averages 0.7981 with this seed; percentile coverage 0.933 (1 000 experiments) against the trial's 0.926 (500).
- With seed 5 the die showed face 6 once; seed 2 is used, and the text says that 30 rolls miss face 6 with probability 0.55, so this is the common case.
- The weekend problem's coverages were first simulated and landed 3 standard errors from the exact value; they are now exact binomial sums, and the bootstrap's percentile interval with endless resamples is computed from binomial quantiles.
- The correlation exercise's sample came out at r = 0.72 against a truth of 0.6; the solution uses that to show what the bootstrap can't fix.
