# 23. Causal Inference --- brief and source ledger

## Brief

- **Kind.** lesson, 16 pp
- **Hook.** The shop ran a free-delivery promotion in the regions that asked for it. Orders rose 18 % there and 6 % elsewhere. The promotion did not cause 18 %, and probably not 12 % either: the regions that asked were the ones already growing. No experiment was run, and none can be now.
- **Sections.** What a causal question is; Potential outcomes; Confounding and adjustment; Propensity scores; Difference in differences; When trends are not parallel; Instruments; What none of this can do.
- **Defines.** potential outcome; average treatment effect; propensity score; difference-in-differences; parallel trends; instrumental variable; Wald estimator.
- **Uses (defined elsewhere).** confounder (B11 ch. 20); A/B test, randomisation unit (ch. 22); linear regression (B2 ch. 6); logistic regression (B2 ch. 7); inverse propensity weighting (ch. 16, here for treatments); importance weight (B1 ch. 20); bootstrap, confidence interval (B1 ch. 21); clustered standard error (B11 ch. 2); ablation study (B4, another sense of causal claim).
- **Listing arc.** s01_promotion: lab.shopworld's promotion scenario: regions opt in by their own growth (the knob printed); s02_naive: treated minus untreated growth: the naive effect; s03_truth: the simulator's true effect, known only because the world is generated; s04_adjust: regression on observed confounders (region size, past growth): closer; s05_propensity: propensity scores and inverse propensity weighting of regions; s06_did: difference-in-differences on weekly orders: the estimate and its interval; s07_pretrends: an event-study plot: pre-period differences near zero; s08_not_parallel: a variant where treated regions were accelerating: DiD biased, pre-trends show it; s09_nudge: a randomised e-mail nudge to use a new feature: the nudge as an instrument; s10_wald: the Wald estimator of the feature's effect on spend, against the naive users-vs-non-users gap; s11_weak: a nudge that barely moves usage: a weak instrument's wild estimates; s12_limits: an unobserved confounder: every method here gives a confident wrong answer
- **Staged failures.** wrong: comparing opt-in regions with the rest (selection on growth); wrong: difference-in-differences when trends were not parallel; wrong: a weak instrument: an estimate with an interval wide enough to include anything
- **Paper files.** Card and Krueger 1994, Minimum Wages and Employment
- **Figures.** chart: weekly orders of treated and untreated regions around the promotion; chart: event-study coefficients with intervals, parallel and accelerating variants; chart: each estimator's bias against the strength of selection
- **Data.** the generated shop (lab.shopworld, seeded; said in print to be generated); no download; the promotion and nudge scenarios of lab.shopworld
- **Weekend problem.** Is it the promotion: from the simulated regions, to the named result, the bias of each estimator (naive, adjusted, weighted, DiD) against the known truth, as a function of how strongly opting in tracked growth. Interview angles: DiD and its assumption; instruments; when you cannot run an experiment.
- **Facts to verify.** paper: Card and Krueger 1994, 'Minimum wages and employment: a case study of the fast-food industry in New Jersey and Pennsylvania', AER (or its NBER working paper 4509 if the journal is not reachable); Rosenbaum and Rubin 1983, 'The central role of the propensity score in observational studies for causal effects', Biometrika, as stated; Angrist, Imbens and Rubin 1996, 'Identification of causal effects using instrumental variables', JASA, as stated

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Card and Krueger, "Minimum Wages and Employment: A Case Study of the Fast-Food Industry in New Jersey and Pennsylvania", American Economic Review 84(4), 1994, pp. 772-793 | RePEc/EconPapers record (handle RePEc:aea:aecrev:v:84:y:1994:i:4:p:772-93) | https://econpapers.repec.org/RePEc:aea:aecrev:v:84:y:1994:i:4:p:772-93 | 2026-11-15 | the handle encodes volume, year, issue and pages; search results agree | paperfile title, omsources |
| F2 | NBER working paper 4509, October 1993: "On April 1, 1992 New Jersey's minimum wage increased from $4.25 to $5.05 per hour"; 410 fast-food restaurants surveyed in New Jersey and eastern Pennsylvania; "Relative to stores in Pennsylvania, fast food restaurants in New Jersey increased employment by 13 percent"; "Our empirical findings challenge the prediction that a rise in the minimum reduces employment" | NBER abstract page; Crossref record doi 10.3386/w4509 | https://www.nber.org/papers/w4509 | 2026-11-15 | abstract, quoted | paperfile (key idea, derivation, what mattered), omsources |
| F3 | Card and Krueger reply, American Economic Review 90(5), 2000, pp. 1397-1420 | Crossref | https://doi.org/10.1257/aer.90.5.1397 | 2026-11-15 | Crossref metadata | paperfile (what superseded it), omsources |
| F4 | Neumark and Wascher, "The Effect of New Jersey's Minimum Wage Increase on Fast-Food Employment: A Re-Evaluation Using Payroll Records", NBER working paper 5224, 1995 | Crossref | https://doi.org/10.3386/w5224 | 2026-11-15 | Crossref metadata | paperfile (what superseded it), omsources |
| F5 | Rosenbaum and Rubin, "The central role of the propensity score in observational studies for causal effects", Biometrika 70(1), 1983, pp. 41-55 | Crossref | https://doi.org/10.1093/biomet/70.1.41 | 2026-11-15 | Crossref metadata | omsources (propensity score section, as stated) |
| F6 | Angrist, Imbens and Rubin, "Identification of Causal Effects Using Instrumental Variables", JASA 91(434), 1996, pp. 444-455 | Crossref | https://doi.org/10.1080/01621459.1996.10476902 | 2026-11-15 | Crossref metadata | omsources (instruments, compliers, as stated) |

EXCLUDED: none. The "first-stage F above 10" is given as a common rule of thumb, not attributed. Every other number is measured on lab.shopworld's generated promotion and nudge scenarios and printed by a step or exercise.

## Changed from the brief

- Markets, not regions: lab.shopworld's promotion_panel (frozen) has 40 markets; the hook uses the measured +11.6 % and -3.2 % (and 8.3 % true), not the invented 18 % and 6 %.
- In this scenario selection on growth makes trends non-parallel by construction, so the plain difference in differences is itself the naive estimate (+0.137 against 0.080). The DiD failure is therefore staged on the main world (s06's event study shows a straight pre-trend), and s07 adds departures from each market's own trend; the accelerating variant (s09) is the brief's "unobserved confounder: every method confidently wrong" (s12_limits merged into s09).
- s08 sweeps the strength of selection over 20 worlds (the third figure); the brief's s07 "pre-trends near zero" is the coin-flip row of that sweep.
- Weighting uses past growth only, with a light penalty (C = 100): with 40 markets, an unpenalised fit separates some bootstrap resamples and gives no interval (exercise 4).
- The instrument steps are s10 (the nudge), s11 (Wald, bootstrap interval) and s12 (100 trials, strong and weak nudge, residual-based interval).
- steps/promo.py gathers the four estimators and the event study for s08, s09 and the exercises; it is described, not printed.
- Named result of the problem: "the trend bias of a before-and-after comparison".
