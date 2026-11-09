# 14. Bagging and Random Forests --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** A hundred trees, each no better than the one we started with, and each trained on a damaged copy of the data, beat it by ten points when they vote. No tree improved. So where did the accuracy come from?
- **Sections.** Averaging as a variance machine; Bagging; Decorrelating with feature subsampling; Out-of-bag error; Importances that mislead; What a forest cannot do.
- **Defines.** ensemble; bagging; random forest; feature subsampling; out-of-bag error; impurity importance; permutation importance.
- **Uses (defined elsewhere).** Book 1 ch. 21: bootstrap; ch. 8: bias, variance; ch. 13: decision tree, impurity; ch. 10: group leakage.
- **Listing arc.** s01 new file: one deep tree on a noisy synthetic table; test score, with scikit-learn's tree from now on; s02 bootstrap sampling: unique share measured against 1 - 1/e; s03 add the bagging loop and the error curve; s04 new file: identical-variance predictors with chosen correlation: the variance formula proved in the text and measured; s05 max_features sweep: mean tree accuracy falls, correlation falls, forest improves. Print all three; s06 out-of-bag estimate from scratch against 5-fold CV; s07 out-of-bag on grouped data (failure below); s08 impurity importance with a random high-cardinality column added (failure below); s09 permutation importance on held-out data; s10 a copied feature (failure below): importance halves between the twins; s11 bagging stumps: high bias, no help; s12 forest regression outside the training range (failure below); s13 scikit-learn's RandomForestClassifier against our loop; time per tree in MEASURED.txt
- **Staged failures.** wrong: out-of-bag error on grouped rows is as rosy as a random split; wrong: impurity importance ranks a random column among the top; wrong: importance reads low for a key feature, because a twin shares it; wrong: a forest predicts flat beyond the data, confident, with no warning
- **Paper files.** Breiman, 2001, Random Forests. Reproduction: measure strength s and correlation rho on a small table, and compute its bound rho(1 - s^2)/s^2; state how loose it is. Superseded: for accuracy on tables, by boosting (ch. 15 to 18). Still the robust first model
- **Figures.** test and out-of-bag error against number of trees, with single-tree line; tree accuracy, correlation and forest accuracy against max_features; importances with the noise column, two methods; forest against linear model beyond the range
- **Lab components.** none
- **Data.** Synthetic; bundled load_breast_cancer; a generated sensor table with drifting batches for s07, said to be generated.
- **Weekend problem.** The committee of mediocre experts. Named result: the correlation floor: with rho = some measured value, the variance never falls below rho sigma^2, however many trees. Measure the number of trees past which more buy under a tenth of a point.
- **Facts to verify.** Breiman 1996 Bagging; Breiman 2001 (PDF at stat.berkeley.edu reachable, checked 2026-11-05): the bound, its exact form; Strobl et al. 2007 on importance bias; Hooker and Mentch 2019/2021 on permutation with correlated features

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Breiman, Random Forests, Machine Learning 45(1) 5-32, 2001: Def. 1.1; Thm 1.2 (convergence, no overfitting as trees are added); strength, mean correlation and Thm 2.3 bound rho(1-s^2)/s^2, "likely to be loose"; with replacement in sec. 3.1, "without replacement" in the introduction; OOB about one third left out; Forest-RI "not overly sensitive to the value of F" | the paper, author's department copy; Crossref record | https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf ; https://api.crossref.org/works/10.1023/A:1010933404324 | 2026-11-05 | read in full text (pdftotext) | paper file, sections Bagging, Decorrelating |
| F2 | Breiman, Bagging predictors, Machine Learning 24(2) 123-140, 1996 | Crossref record | https://api.crossref.org/works/10.1023/A:1018054314350 | 2026-11-05 | metadata only | omsources |
| F3 | Strobl, Boulesteix, Zeileis, Hothorn 2007: importance measures unreliable when predictors vary in scale or number of categories; mechanisms: biased variable selection and bootstrap with replacement | PubMed abstract, PMID 17254353; Crossref | https://pubmed.ncbi.nlm.nih.gov/17254353/ | 2026-11-05 | abstract read | failure on impurity importance |
| F4 | Hooker, Mentch, Zhou 2021, Statistics and Computing 31, 82: permute-and-predict misleads with dependent features, forces extrapolation; recommends refitting after muting features | arXiv abstract 1905.03151; Crossref | https://arxiv.org/abs/1905.03151 | 2026-11-05 | abstract read | failure on the twin |
| F5 | scikit-learn RandomForestClassifier: max_features default sqrt; n_estimators 100; bootstrap True; oob_score | scikit-learn docs | https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html | 2026-11-05 | page read | definition of random forest |
| F6 | scikit-learn user guide: impurity importance biased towards high-cardinality features; correlated features lower permutation importance of both; breast cancer example | scikit-learn docs, permutation importance | https://scikit-learn.org/stable/modules/permutation_importance.html | 2026-11-05 | page read | importance failures |

## What the steps changed

- All tables generated (make_classification; a sensor table with planted batch offsets and fault rates; a known-effect table for importances; a line with noise). No bundled table needed.
- Feature subsampling barely moves the forest on this table (0.822 to 0.848); trees weaken as correlation falls. Reported as is, with Breiman's own "not overly sensitive".
- Breast cancer's strong columns kept the noise column low in impurity importance (rank 29 of 32), so the importance failures moved to a generated table with known effects.
- The twin halves impurity importance only roughly (0.398 to 0.243 + 0.244) and cuts permutation importance to a third.
- Bagged stumps with feature subsampling gain (0.697 to 0.755): the vote becomes a sum of one-column rules.
- Weekend: rho across training sets is 0.020, far below the correct-answer correlation of s05 (0.249); different quantities, and the solution says so. 74 trees reach a tenth of a point of 100, while the variance formula asks 490 to near its floor.
