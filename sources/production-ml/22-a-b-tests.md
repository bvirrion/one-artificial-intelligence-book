# 22. A/B Tests --- brief and source ledger

## Brief

- **Kind.** lesson, 16 pp
- **Hook.** A new checkout page wins by 2 % on Monday, by 0.4 % on Wednesday, and loses on Friday. The team that stopped on Monday shipped a win that was never there. A second test shows a real win, and its control group is 3 % smaller than its treatment group, because a bot filter ran after the split: every number it reports is suspect.
- **Sections.** An experiment on users; Assigning users; The metric and its noise; Power for revenue; Peeking; Tests you may look at; Sample-ratio mismatch; Less noise from the past.
- **Defines.** A/B test; randomisation unit; overall evaluation criterion; guardrail metric; peeking; sample-ratio mismatch; sequential test; CUPED.
- **Uses (defined elsewhere).** hypothesis test, null hypothesis, p-value, significance level, statistical power, minimum detectable effect, paired test, permutation test, multiple comparisons, family-wise error rate, Holm's method, clustered standard error (B11 ch. 2); pre-registration, control condition (B11 ch. 17); confidence interval, bootstrap (B1 ch. 21); central limit theorem (B1 ch. 20); canary rollout (B10 ch. 17); interleaving (ch. 16); linear regression (B2 ch. 6); proxy metric, impact metric (B16 ch. 27).
- **Listing arc.** s01_users: lab.expsim: users arriving over 14 days; conversion and revenue per user; s02_assign: assignment by hashing user id with an experiment salt: balanced and stable; s03_aa: an A/A test, 1,000 times: the false-positive rate at 0.05; s04_revenue: revenue per user is heavy-tailed: its standard error and the users a 1 % lift needs; s05_unit: randomise by session, analyse by user: intervals too narrow (clustered error, B11 ch. 2); s06_peeking: daily looks, stop at p < 0.05: the A/A false-positive rate rises (measured); s07_sequential: an always-valid test (mixture SPRT): looks allowed, the rate held, power cost printed; s08_srm: a bot filter applied after assignment: 3 % fewer users in control; the chi-square SRM check; s09_srm_effect: the biased estimate the SRM test was warning about; s10_cuped: CUPED with pre-period spend: the variance reduction and the users saved; s11_guardrails: an OEC with guardrails (latency, refunds): a win that breaks a guardrail; s12_report: the experiment report: pre-registered metric, SRM check, intervals, decision
- **Staged failures.** wrong: peeking daily and stopping at the first p < 0.05; wrong: sample-ratio mismatch from a filter after assignment; the lift is real-looking and biased; wrong: randomising sessions and analysing users as independent: intervals too narrow
- **Paper files.** Johari et al. 2017, Always-Valid Inference for A/B Tests
- **Figures.** chart: running p-value of an A/A test over 14 days, with the 0.05 line; chart: false-positive rate against number of looks, naive and sequential; chart: the users a 1 % lift needs, with and without CUPED
- **Lab components.** lab/expsim.py: written at the start of this chapter, frozen at capture
- **Data.** lab.expsim on the generated shop's traffic (seeded); no download
- **Weekend problem.** The price of looking: from the number of looks and the always-valid boundary, to the named result, the false-positive rate of naive peeking against the number of looks (measured and against the known limit), and the sample size the sequential test costs at fixed power. Interview angles: peeking; SRM; power for revenue.
- **Facts to verify.** paper: Johari, Koomen, Pekelis and Walsh 2017, 'Peeking at A/B tests: why it matters, and what to do about it', KDD (and the 2022 Operations Research version); Deng, Xu, Kohavi and Walker 2013, 'Improving the sensitivity of online controlled experiments by utilizing pre-experiment data', WSDM (CUPED); Fabijan et al. 2019, 'Diagnosing sample ratio mismatch in online controlled experiments', KDD: the reported frequency of SRM, as stated; Kohavi, Tang and Xu 2020, 'Trustworthy online controlled experiments' (book): OEC and guardrails, as stated; a dated box for any count of experiments a company reports

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Johari, Koomen, Pekelis and Walsh, "Peeking at A/B Tests: Why it matters, and what to do about it", KDD 2017, pp. 1517-1525 | Crossref record of the DOI | https://doi.org/10.1145/3097983.3097992 | 2026-11-15 | Crossref metadata: title, authors, proceedings, pages | paperfile, omsources |
| F2 | Always valid p-values and confidence intervals; fixed-horizon inferences "wholly unreliable if users endogenously choose samples sizes by continuously monitoring their tests" | Johari, Pekelis and Walsh, "Always Valid Inference: Bringing Sequential Analysis to A/B Testing", arXiv 1512.04922 v3 (2019-07-16) | https://arxiv.org/abs/1512.04922 | 2026-11-15 | abstract, quoted | paperfile (problem, key idea), omsources |
| F3 | The mSPRT: a mixture over alternatives of likelihood ratios, rejecting above 1/alpha; for two normal streams, pair differences N(theta, 2 sigma^2) and a normal mixture with a closed form | same arXiv paper, full text | https://arxiv.org/pdf/1512.04922 | 2026-11-15 | sections on the mSPRT and two-stream p-values, read with pdftotext | paperfile (derivation), the formula for Lambda_n, lab/expsim.py |
| F4 | "Since January 2015, these two-stream p-values ... implemented in a large scale platform serving thousands of clients" | same arXiv paper, full text | https://arxiv.org/pdf/1512.04922 | 2026-11-15 | introduction, quoted | paperfile (what actually mattered) |
| F5 | Deng, Xu, Kohavi and Walker, "Improving the sensitivity of online controlled experiments by utilizing pre-experiment data", WSDM 2013, pp. 123-132 (CUPED) | Crossref record of the DOI | https://doi.org/10.1145/2433396.2433413 | 2026-11-15 | Crossref metadata | CUPED definition, omsources |
| F6 | Fabijan et al., "Diagnosing Sample Ratio Mismatch in Online Controlled Experiments: A Taxonomy and Rules of Thumb for Practitioners", KDD 2019; data from four software companies | Crossref record of the DOI; dblp | https://doi.org/10.1145/3292500.3330722 | 2026-11-15 | Crossref metadata; abstract | omsources |

EXCLUDED: the frequency of SRM in one company's experiments (a figure of "about 6 %" is widely quoted for Microsoft) could not be read in a primary source within the search budget, so the chapter gives no frequency and has no dated box. Kohavi, Tang and Xu's book (2020) was not read; the OEC and guardrail definitions are written from the chapter's own runs and not attributed to it. The 2022 Operations Research version of Johari et al. was not checked; the chapter cites the KDD paper and the arXiv version only.

Every other number in the chapter is measured on lab.expsim's generated traffic and printed by a step or exercise; the chapter says SIMULATED in its figure captions.

## Changed from the brief

- Hook: the measured A/A test aa-0 (p = 0.036 on day 6, 0.105 on day 14) replaces the invented "2 % on Monday"; the SRM imbalance is 5.5 %, from the broken bot filter, not 3 %.
- s05 randomises users and analyses sessions as independent (the brief had "randomise by session, analyse by user"); this is the common real mistake, and it gives 0.199 false positives against 0.046 clustered.
- A ninth section, "Guardrails and the report", holds s11 and s12; the brief listed eight sections.
- The third figure plots the users an arm needs against the lift to detect (1 to 10 %), plain and CUPED, rather than one bar at 1 %.
- The bot filter is broken by the new page (it catches no bot in the treatment), so the SRM flips the sign of the estimate (-2.2 % against a true +3.8 %).
- The sequential test is the normal-mixture mSPRT with tau = 0.01; exercise 7 sweeps tau.
- The problem works on a standard random walk (exercises/price_of_looking.py) as well as the shop, so the limits in the number of looks can be measured; the named result is "the price of looking".
