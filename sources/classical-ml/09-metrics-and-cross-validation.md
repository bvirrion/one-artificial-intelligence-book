# 9. Metrics and Cross-Validation --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** A fault detector scores 99.5 percent accuracy. Its code is one line: it always says there is no fault. Two pages later a real model with a fine ROC curve flags 100 machines, and only 8 are faulty, because faults are rare.
- **Sections.** Accuracy and the confusion matrix; Precision, recall and the threshold; ROC and precision-recall; Class imbalance; Cross-validation; Splitting honestly when you also tune.
- **Defines.** confusion matrix; accuracy; precision; recall; F1 score; decision threshold; ROC curve; AUC; precision-recall curve; class imbalance; cross-validation; stratified split; nested cross-validation.
- **Uses (defined elsewhere).** Book 1 ch. 19: base rates, Bayes' rule; ch. 5: validation and test sets; ch. 7: logistic regression; forward pointers: hypothesis testing (Book 11 ch. 2), metrics for language models (Book 11 ch. 3), online tests (Book 15 ch. 22).
- **Listing arc.** s01 new file: an imbalanced synthetic table; the always-no predictor and its accuracy; s02 add logistic regression and a confusion matrix, built by hand; s03 add precision, recall, F1; s04 sweep the threshold; print a table; s05 ROC by hand; AUC as a rank statistic, which a test checks: equal to the fraction of correctly ordered pairs; s06 same model at prevalence 50, 5 and 0.5 percent: ROC stays, PR moves; s07 new file: k-fold from scratch on the breast-cancer table; mean and spread; s08 a 200-row rare-class table without stratification (failure below); s09 stratify; s10 oversample before splitting (failure below); s11 new file: noise features, tune by CV and report the same CV (failure below); s12 add nested CV; the gap against grid size; s13 pick the threshold on the test set (failure below); s14 scikit-learn's cross_val_score and roc_auc_score must agree
- **Staged failures.** crashes: a fold with no positives: roc_auc_score raises its one-class error; wrong: oversampling before the split puts copies on both sides; wrong: tuned and reported on the same folds: above chance on pure noise; wrong: threshold chosen on the test set
- **Figures.** ROC and PR at three prevalences; precision, recall and F1 against threshold; non-nested against nested estimate as grid size grows, on noise; k-fold schematic
- **Lab components.** none
- **Data.** synthetic; scikit-learn bundled load_breast_cancer
- **Weekend problem.** The factory that cried wolf. Costs for false alarms and missed faults. Named result: precision at prevalence pi for fixed sensitivity and specificity, a formula, and the prevalence where a positive is a coin flip.
- **Facts to verify.** Varma and Simon 2006: bias of non-nested CV; Davis and Goadrich 2006; Saito and Rehmsmeier 2015 on PR and ROC; Kohavi 1995 on k-fold; scikit-learn error text comes from a real run

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Fawcett, An introduction to ROC analysis, Pattern Recognition Letters 27(8), 861-874, 2006 | Crossref record | https://api.crossref.org/works/10.1016/j.patrec.2005.10.010 | 2026-11-05 | metadata only; paper not read | omsources |
| F2 | Stone, Cross-Validatory Choice and Assessment of Statistical Predictions, JRSS B 36(2), 111-133, 1974 | Crossref record | https://api.crossref.org/works/10.1111/j.2517-6161.1974.tb00994.x | 2026-11-05 | metadata only; paper not read | omsources |
| F3 | Varma and Simon 2006: CV error of a CV-tuned classifier is substantially biased on null data; nested CV is close to the error on independent test data | PubMed abstract 16504092 | https://pubmed.ncbi.nlm.nih.gov/16504092/ | 2026-11-05 | abstract read | section on tuning; omsources |

## What the steps changed

- `roc_auc_score` on a fold with no positive returns `nan` with a warning in this version, it does not raise. So s08's failure marker is `wrong`, not `crashes`, and the prose says so.
- The brief's 100 machines and 8 faults became the printed 146 and 14 at threshold 0.1.
- The tuned estimate on coin flips is carried by a centroid learner on feature subsets, to stay fast. It climbs like $\sqrt{\ln M}$, not linearly in $\log M$.
