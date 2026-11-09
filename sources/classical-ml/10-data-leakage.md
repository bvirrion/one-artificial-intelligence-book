# 10. Data Leakage --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** Four models, four good scores: an R-squared of 0.999, an accuracy of 0.99, an AUC of 0.95, and an AUC of 0.9 on pure random numbers. All four pipelines ran without an error. Each number is wrong, in its own way, and we stage them one at a time.
- **Sections.** A score too good to be true; Target leakage; Temporal leakage; Group leakage; Leakage through preprocessing; An audit you can run.
- **Defines.** data leakage; target leakage; temporal leakage; group leakage; preprocessing leakage; pipeline; adversarial validation.
- **Uses (defined elsewhere).** Book 5 ch. 7: leak (the general notion, recalled in its wording; that chapter is later in reading order, so state it in a clause); ch. 5: splits; ch. 7: feature scaling; ch. 9: cross-validation; forward pointers: point-in-time correctness and feature stores (Book 15 ch. 2), contamination (Book 11 ch. 5, Book 6 ch. 8), training-serving skew (Book 15 ch. 3); library gradient boosting, used here as a black box, is taught in ch. 15.
- **Listing arc.** s01 new file: hourly bike data, honest features, random split: R-squared; s02 add casual and registered (failure below): they sum to the target; s03 add a scan: score each feature alone against the target; the leak stands out; s04 next hour's count as a feature (failure below), random split; s05 replace by a split in time: the honest number; drop year and see what it was doing; s06 new file: gas sensor batches, random split (failure below), then the first batches against the last; s07 group k-fold by batch; the spread across groups; s08 new file: 5000 random features, select the top 20 on all rows, then CV (failure below); s09 Pipeline: selection inside each fold; back to chance; s10 scaler fitted on all rows: measure it. Phase A expects a small effect: say so, and do not stage it as a disaster; s11 new file: bank marketing with and without duration (failure below), quoting the data documentation's warning; s12 duplicate rows across a split, measured; s13 new file: leak_audit(X, y, split): single-feature scan, label permutation (must fall to chance), train-against-test classifier, duplicates. tests/ runs it on each leaky pipeline and must flag it, and on honest ones
- **Staged failures.** wrong: target leakage: two columns that add up to the target; wrong: temporal leakage: the future beside the past, with a random split; wrong: group leakage: sensor batches on both sides of the split; wrong: preprocessing leakage: selected on all rows, 0.9 on random numbers; wrong: a field known only after the outcome, documented by the data's own authors
- **Figures.** each pipeline's reported score beside its honest score, bars; gas sensor score across batch distance; random split and time split, schematic of what sees what; inflation against number of noise features selected from
- **Lab components.** none
- **Data.** Generated tables, seeded, with planted defects and said to be generated: a rental-count table with `casual` and `registered` columns that sum to the target and a next-hour column; a campaign table with a planted leak (call duration known only afterwards); a sensor table with batches that drift. No download.
- **Weekend problem.** Four audits. Four anonymised reports with their score tables. Named result: for each, the leak's class and the honest score, and the gap in points; a scorecard with one number per class.
- **Facts to verify.** Kaufman, Rosset, Perlich 2012, Leakage in data mining; Ambroise and McLachlan 2002 on selection bias; Kapoor and Narayanan 2023 on leakage and reproducibility, arXiv:2207.07048; UCI Bank Marketing's documented warning about duration, quoted from bank-additional-names.txt; Vergara et al. 2012 for gas sensor drift; Phase A probe: bike R-squared 0.944 honest, 0.9993 with target parts, 0.968 with next hour, 0.907 in time; gas logistic 0.988 random, 0.607 first five batches to last five; bank AUC 0.95 with duration, 0.80 without, 0.71 in time

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Kaufman, Rosset, Perlich and Stitelman, Leakage in data mining, ACM TKDD 6(4), 2012 | Crossref record | https://api.crossref.org/works/10.1145/2382577.2382579 | 2026-11-05 | metadata only; paper not read | omsources |
| F2 | Ambroise and McLachlan 2002: test or LOO error without allowance for selection is biased when gene selection is not inside each CV stage | PubMed abstract 11983868 | https://pubmed.ncbi.nlm.nih.gov/11983868/ | 2026-11-05 | abstract read | closing note; omsources |
| F3 | Kapoor and Narayanan: errors found in 17 fields, affecting 329 papers | arXiv abstract | https://arxiv.org/abs/2207.07048 | 2026-11-05 | abstract read | closing note; omsources |
| F4 | Duration ``is not known before a call is performed'' and afterwards y ``is obviously known'' | UCI Bank Marketing page, variable table | https://archive.ics.uci.edu/dataset/222/bank+marketing | 2026-11-05 | page text read; no data fetched | section Two more routes; omsources |

## What the steps changed

- All tables are generated, with planted leaks (user data ruling). The rental target-parts R^2 is 0.996, not the probe's 0.9993; next-hour 0.930; honest time-split 0.649; call length 0.943 against 0.594.
- The sensor table has a planted class mix per batch; drift alone gave a smaller gap.
- Selected-first on noise gives 0.947. Inside folds averages 0.526 over ten tables, the single seed printed 0.412 (scatter).
- The scaler's leak is zero for a linear model by affine invariance, printed and proved in exercise 6.
- `leak_audit` does not flag the sensors' random split: the group gap is 0.018 under its 0.05 threshold. Not tuned; the chapter says so, and tests assert that row stays silent. It also misses reports A and B of the weekend problem, and raises a false shift flag on D. The brief expected every leaky pipeline flagged; the chapter reports what happened instead.
