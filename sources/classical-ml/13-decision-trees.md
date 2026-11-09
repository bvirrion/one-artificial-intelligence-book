# 13. Decision Trees --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** Thirty lines of Python grow a tree that classifies its training set perfectly. It does the same with shuffled labels. Add a column of row numbers, and that column becomes its favourite question. Everything that makes trees useful comes from stopping them.
- **Sections.** One good question; Impurity: Gini, entropy and variance; Growing the tree; Watching it overfit; Pruning; What a tree cannot draw.
- **Defines.** decision tree; Gini impurity; information gain; variance reduction; cost-complexity pruning; gain ratio.
- **Uses (defined elsewhere).** Book 1 ch. 23: entropy; Book 1 ch. 24: mutual information (information gain is an estimate of it); ch. 5: overfitting, capacity; ch. 9: validation.
- **Listing arc.** s01 new file: entropy and Gini from counts; s02 add the best threshold on one feature, by a sorted sweep; s03 add recursion and an indented printout, on the wine table; s04 add predict; accuracy; s05 a table with two identical rows and different labels (failure below); the stopping rule; s06 depth sweep: train and test; s07 shuffled labels: 100 percent on training, chance on test; s08 new file: a row-number column (failure below); gain ratio as the historical fix, and honest about what it does here; s09 variance reduction for a regression tree on one feature; a staircase prediction; s10 remove a single row; print both trees: instability; s11 cost-complexity pruning from scratch; alpha chosen on validation; s12 a rotated boundary: tree size against angle; s13 scikit-learn's DecisionTreeClassifier: same first splits, or say why not; s14 cost of naive split search against the sorted sweep, counted in comparisons
- **Staged failures.** crashes: identical inputs with different labels: RecursionError without a stopping rule; wrong: a row-number column wins all splits: perfect on training, chance on test
- **Figures.** a real tree drawn in TikZ from the printed splits; Gini and entropy curves on a two-class split; train and test accuracy against depth; staircase on a rotated boundary
- **Lab components.** none
- **Data.** scikit-learn bundled load_wine and load_breast_cancer (UCI, CC BY 4.0)
- **Weekend problem.** The ID trap. Named result: a unique-ID column's information gain equals the whole label entropy, proved and measured, with the size of the gap between it and the best real feature on a real table.
- **Facts to verify.** Breiman, Friedman, Olshen, Stone 1984 CART; Quinlan 1986 ID3 and 1993 C4.5 (gain ratio); scikit-learn's pruning documentation

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Breiman, Friedman, Olshen and Stone, Classification and Regression Trees (Wadsworth 1984; Routledge reissue) | Crossref record of the reissue | https://api.crossref.org/works/10.1201/9781315139470 | 2026-11-05 | metadata only; book not read | omsources |
| F2 | Quinlan, Induction of decision trees, Machine Learning 1, 81-106, 1986 | Crossref record | https://api.crossref.org/works/10.1007/BF00116251 | 2026-11-05 | metadata only; publisher PDF behind a wall (HTML returned); not read | omsources |
| F3 | The gain ratio was proposed by Quinlan (1986) against the bias of information gain towards many-valued attributes (credit-card-number example) | Wikipedia, Information gain ratio | https://en.wikipedia.org/wiki/Information_gain_ratio | 2026-11-05 | secondary account read | section Many values, much gain |
| F4 | ID3 developed in 1986 by Quinlan; C4.5 removed the restriction to categorical features; scikit-learn uses an optimised CART and does not support categorical variables | scikit-learn user guide, Decision Trees | https://scikit-learn.org/stable/modules/tree.html | 2026-11-05 | page read | section Many values, much gain |
| F5 | Minimal cost-complexity pruning: R(T) is traditionally the misclassification rate; scikit-learn uses the total sample-weighted impurity of the terminal nodes; alpha_eff = (R(t) - R(T_t))/(abs(T) - 1) | scikit-learn user guide, Decision Trees | https://scikit-learn.org/stable/modules/tree.html | 2026-11-05 | page read | section Pruning |
| F6 | Features are always randomly permuted at each split, and when several splits give the same improvement one is chosen at random | scikit-learn, DecisionTreeClassifier, random_state | https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html | 2026-11-05 | page read | s13 discussion |
| F7 | G = 2N times the mutual information (natural log), approximately chi-squared with the degrees of freedom of the chi-squared test | Wikipedia, G-test | https://en.wikipedia.org/wiki/G-test | 2026-11-05 | page read | weekend problem |
| F8 | Degrees of freedom of the test of independence: (r - 1)(c - 1) | Wikipedia, Pearson's chi-squared test | https://en.wikipedia.org/wiki/Pearson%27s_chi-squared_test | 2026-11-05 | page read | weekend problem |

## What the steps changed

- Data: wine and breast cancer, bundled with scikit-learn; the rotated boundaries, the sine and the chequerboards are generated. Pruning's table has one training label in ten flipped, planted and said in the text, because on the clean table the pruned tree equals the unpruned one on test (0.921 both).
- The row-number trap needs one branch per value (ID3 style): under binary thresholds our grower never used the customer number (13 questions, 0 on it). The chapter bins the columns and shows both.
- Removing one row changed the first two thresholds only slightly (106.10 to 106.20); the step counts shapes of the first three levels and prediction changes instead.
- Our tree and scikit-learn's part where two questions tie exactly (Gini gain 0.5000 and 0.4444); scikit-learn against itself with another seed agrees no better.
- The staged RecursionError is bounded by Python's recursion limit, printed before the call.
- Main-session verification, 2026-11-06: s05's captured traceback said `[Previous line repeated 988 more times]` and a rerun said 987 (the depth depends on the caller's stack), so the output was not byte-stable. The step now catches `RecursionError` and prints the depth to the hundred and the rows left in the deepest call (2). Also found: the first thirty wines are all class 0, so "thirty distinct wines grow fine" was a single leaf; and a median split loops on distinct rows too, whenever the median equals the column's maximum. The step now takes every sixth wine (30 wines, 10/12/8 of the three kinds, depth 7) and splits at the middle of the range, which always separates distinct rows.
- Not read: Breiman et al. 1984 and Quinlan 1986 (publisher wall); the gain ratio's origin comes from a secondary account.
