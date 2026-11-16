# 13. Project: Inject Drift and Catch It --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** We attack our own service from chapter 6 with twelve faults: three kinds of shift, four upstream bugs, a stale store, a fraud ring, a bot burst, a slow dependency and one change that should not alarm. Each detector of chapters 7 and 8 gets a score: how soon it fires, how often it fires for nothing, and what it misses.
- **Sections.** The goal and the acceptance test; Stage 1: a fault campaign; Stage 2: the detectors; Stage 3: detection delay; Stage 4: false alarms; Stage 5: the misses; Stage 6: the cheapest sufficient set; What this does not prove.
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** prediction service (ch. 6); covariate, label and concept shift, population stability index, classifier two-sample test, black-box shift estimation (ch. 7); production monitoring, reference window, proxy label, alert precision (ch. 8); feature parity check (ch. 3); data validation (ch. 4); detection delay, alert fatigue (B8 ch. 20); fault-injection test (B8 ch. 24); false discovery rate (B11 ch. 2); lab.shopservice (ch. 6), lab.driftdetect (ch. 7).
- **Listing arc.** s01_acceptance: the test: every harmful fault detected within its budget, the harmless one never paged, at most one false page a week on clean weeks; s02_campaign: twelve faults on a seeded calendar, each with its start day and strength (printed); s03_run: the service replays 120 days with the campaign; logs and monitors recorded; s04_detectors: schema, parity, PSI, KS with Holm, classifier two-sample, BBSE, proxy-label rate, matured AUC; s05_delay: detection delay per fault and detector (a table); s06_false: false pages per clean week per detector, from 20 clean seeds; s07_misses: what nobody caught, and why (the concept shift until labels mature); s08_set: the smallest detector set that passes the acceptance test (greedy over the table); s09_seeds: the set re-checked on fresh seeds: does it still pass
- **Staged failures.** wrong: a detector tuned on the campaign it is scored on (the result shrinks on fresh seeds); wrong: the harmless change pages someone at 3 a.m. (covariate shift in an ignored feature); wrong: a missed concept shift that only matured labels see, a month late
- **Figures.** schematic: the campaign calendar, faults as bars over 120 days; chart: detection delay by fault and detector (heat map from the CSV); chart: false pages per week against mean delay, one point per detector set
- **Data.** the generated shop (lab.shopworld, seeded; said in print to be generated); no download
- **Weekend problem.** Minutes to detect: from per-detector delays and false-page rates on the campaign, to the named result, the detection-delay curve of the chosen set against its false-page budget, and the expected loss of the fraud ring before it is seen. Interview angles: design the monitoring for a model with late labels.
- **Facts to verify.** none: everything is measured here on planted faults; the chapter says plainly what such a campaign does not prove about real incidents

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Rabanser, Günnemann and Lipton, "Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift", NeurIPS 2019: "We focus on several datasets and various perturbations to both covariates and label distributions with varying magnitudes and fractions of data affected" (title and venue verified for ch. 7, row F2 there) | arXiv abstract page | https://arxiv.org/abs/1810.11953 | 2026-11-15 | abstract, quoted | sec limits, omsources |
| F2 | Lipton, Wang and Smola, "Detecting and Correcting for Label Shift with Black Box Predictors", ICML 2018 (verified for ch. 7, row F1 there) | arXiv abstract page | https://arxiv.org/abs/1802.03916 | 2026-11-15 | abstract, read for ch. 7 | omsources |

Every number is measured on the generated shop. The only external facts are the two papers' titles, venues and the kind of study of F1, verified for ch. 7. The chapter names no firm and no regulation.

EXCLUDED: any claim about how often real fraud models meet these faults, how long real labels take to mature, or what real on-call teams accept as a false-page budget; the budgets are the chapter's own policy and are said to be.

## Changed from the brief

- s04: the per-input tests use the Bonferroni correction (the smallest p-value times the number of tests, which is the first step of Holm's procedure and the only step that matters for "does any test reject"), not the full Holm procedure.
- s04: the classifier two-sample test compares each week with the four weeks before it, not with the fixed reference days: against a fixed reference it fired on most clean weeks, because the accounts and cards age. The per-input tests keep the fixed reference, and the chapter measures what that costs (13.2 % of clean days).
- s04: the coupon is monitored (added to NUM) so that the harmless change can page at all; s08 adds psi_used, the PSI of the inputs with at least 1 % of the model's gain (every input but coupon and region), as the fix of the second staged failure.
- s06: six clean seeds (103 weeks), not 20, for the step's runtime (about 50 s). s09 uses six more (11-16) and a new campaign seed (14).
- First staged failure, "a detector tuned on the campaign it is scored on": reframed as "a detection credited that chance would have made". The first campaign credits the per-input tests with the concept shift at 6 days and the matured AUC with the label shift at day 0; on fresh seeds the matured AUC never sees the label shift and the tests move to 12 days. The chance rule (s07, a catch within b days counts only if the detector fires that early by itself less than 10 % of the time) and the fresh campaign (s09) are the fixes. Tuning the bbse band to 2.75 on the first campaign did carry over (concept 8 days on fresh seeds, PASS), and the chapter says so.
- Third staged failure: the concept shift is seen by matured labels after 31 days (38 on fresh seeds) and by bbse after 16 at a band of 3, 10 at 2.75; bbse fires because fewer blocks read as fewer frauds, not because it sees the concept. On fresh seeds bbse at 3 misses it.
- s07 found a defect of the detector itself, kept in print: the KS test returns NaN on a null column, the comparison `p < 0.01` is then false, and the tests stay silent on 56 days of the null-feature fault.
- Weekend problem: the brief's "expected loss of the fraud ring before it is seen" became the loss of the concept shift, since the model blocks every one of the ring's 136 orders (Part III says so and asks why the ring should be detected anyway). The named result is *the detection-delay curve*, as briefed.
- Exercise 3 (parity_sample) reports 20 draws of the sample: a single draw at 20 orders a day missed a 40 % fault on one day, a 0.13 % event, which would have taught the wrong lesson.
- Figures as briefed; the heat map has ten columns (psi_used included) and the sets chart has the 127 sets of the seven detectors quiet on the harmless change.
