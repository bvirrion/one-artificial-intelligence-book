# 20. Limit Theorems and Monte Carlo --- brief and source ledger

## Brief

- **Kind.** lesson (15 pp)
- **Hook.** A proposal distribution a little too narrow gives an estimate of 0.47 with a standard error of 0.08. The true value is 1. Nothing in the output warns you, unless you know which number to look at.
- **Sections.** Averages settle; How fast: one over root N; When they do not; The central limit theorem; Integrals as averages; Why many dimensions favour sampling; Rare events; Importance sampling and how it fools you.
- **Defines.** law of large numbers; Chebyshev's inequality; standard error; central limit theorem; Monte Carlo estimate; importance sampling; proposal distribution; importance weight; effective sample size.
- **Uses (defined elsewhere).** MCMC (Book 2 ch. 25, a pointer); Hoeffding's inequality (proposed owner Book 2 ch. 28; not stated here); off-policy estimation (Book 4, a pointer).
- **Listing arc.** s01 the running mean of coin flips; s02 error against N with slope -1/2 on a chart; Var(mean) = sigma^2/N derived. Ch. 16's measurement gets its reason; s03 Chebyshev, the weak law from it, and how loose the bound is at one N; s04 Cauchy: the mean never settles (trial at 1e2, 1e4, 1e5, 1e6: -0.37, -0.16, 0.73, 0.32); s05 sums of uniforms and of exponentials at n = 1, 2, 5, 30 against the Gaussian; s06 skew slows it: how large n must be for exponentials, measured by a coverage or distance number. Stated as measured, the theorem as admitted, with a pointer to One Math Book; s07 Monte Carlo area of a quarter circle and its error bar; s08 the volume of a unit ball in d = 10: grid against sampling at equal cost; where a grid wins (d = 1, 2) as well; s09 a rare event: P(Z > 4) by plain sampling with 1e5 draws has about three hits (trial 3e-5, truth 3.17e-5); s10 shift the proposal to mean 4 (trial 3.18e-5 with standard error 2.1e-7); s11 too narrow: E[x^2] under N(0, 1) with a proposal of standard deviation 0.3 gives 0.47 +- 0.08, and with 0.1 gives 0.035 +- 0.014 (trial). A wider 2.0 gives 0.9995 +- 0.002; s12 effective sample size: 376 of 100 000 and 39 of 100 000 (trial). The number to look at, and its own limits; s13 self-normalised weights for an unknown constant; their small bias, measured; s14 coverage of a CLT interval: over many runs, does 95 per cent cover 95 per cent?; Laptop: all in seconds, 1e6 samples at most
- **Staged failures.** nolearn: Cauchy has no mean to find; wrong: a too-narrow proposal with a small reported error; wrong: plain Monte Carlo on a rare event reports 0 with error 0 at small N
- **Figures.** chart: running means, Gaussian against Cauchy; chart: error against N, log-log; chart: CLT panels with bars on bin centres; chart: proposal against target, and weights
- **Data.** Synthetic.
- **Weekend problem.** One failure in a million. Named result: the variance reduction factor, samples needed by plain sampling over samples with a good proposal, derived and measured for a tail event, with a second proposal that makes it worse.
- **Facts to verify.** Metropolis and Ulam 1949 (JASA) for the name; Kish's effective sample size formula and its usual attribution; Owen's Monte Carlo text online as a reference for the diagnostic's limits

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Metropolis and Ulam published "The Monte Carlo Method" in the Journal of the American Statistical Association 44 (1949), 335-341 | N. Metropolis, S. Ulam, "The Monte Carlo Method", JASA 44 no. 247 (Sep. 1949), JSTOR scan | https://wucj.lab.westlake.edu.cn/Others/MetropolisUlam49.pdf | 2026-11-05 | JSTOR cover page: "The Monte Carlo Method / Nicholas Metropolis; S. Ulam / Journal of the American Statistical Association, Vol. 44, No. 247. (Sep., 1949), pp. 335-341"; first page "Los Alamos Laboratory". The paper itself says nothing of a casino, so the chapter doesn't either | s07 text, omsources |
| F2 | The effective sample size (sum w)^2 / sum w^2; a small value signals trouble and a large one does not prove the method worked, since a region may be missed by every sample | A. B. Owen, Monte Carlo Theory, Methods and Examples, ch. 9 "Importance sampling", eq. (9.13) and §9.3 | https://artowen.su.domains/mc/Ch-var-is.pdf | 2026-11-05 | "Setting Var(S_w) = sigma^2/n_e and solving for n_e yields the effective sample size (9.13)"; "Effective sample sizes are imperfect diagnostics. When they are too small then we have a sign that the importance sampling weights are problematic. When they are large we still cannot conclude that importance sampling has worked. It remains possible that some important region was missed by all of X1, ..., Xn." | s12 text, definition, omsources |

## EXCLUDED

- Kish's name for the effective sample size formula: the brief asks for "its usual attribution", but Owen's chapter 9 (text searched) never names Kish, and no other source was read. The chapter names no inventor.
- The casino as the origin of the name: not in the 1949 paper; the usual story comes from later recollections not read here.

## Not from a source

- Every sample is generated by a seeded step; no data.
- The rare-event threshold t = 4.7534 is chosen so that P(Z > t) = 1e-6, computed in `exercises/rare_tail.py`.

## What the experiments changed

- The brief's trial numbers (0.47 +- 0.08, ESS 376) were leads; the steps give 0.40 +- 0.04 and ESS 886 with their seeds, and the text quotes those.
- s08 at d = 1 was trivial and was replaced by d = 3, where sampling already wins.
- A single seeded run of the weekend problem's rare_tail at the best shift landed 3.5 standard errors off; rather than pick a seed, the problem reports statistics over 200 runs per proposal.
- The self-normalised bias at n = 1000 was below its own noise, so it was dropped and every bias is printed with its standard error.
