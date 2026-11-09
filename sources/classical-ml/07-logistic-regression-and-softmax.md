# 7. Logistic Regression and Softmax --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** A classifier written from scratch runs a thousand steps of gradient descent on a real table, then its loss sits still, or goes to NaN. Divide each column by its spread, change nothing else, and it converges in fifty. Book 1 told us why: this is a conditioning problem you can fix with one line.
- **Sections.** From a score to a probability; The loss and its gradient; Decision boundaries; Feature scaling; More than two classes; What a linear model cannot do.
- **Defines.** logistic regression; sigmoid; logit; decision boundary; feature scaling; softmax; softmax regression.
- **Uses (defined elsewhere).** Book 1 ch. 23: cross-entropy; Book 1 ch. 25: gradient descent, conditioning; Book 1 ch. 26: minibatch, epoch; Book 1 ch. 7: condition number; Book 1 ch. 27: convexity; Book 1 ch. 15: gradient check; Book 1 ch. 21: maximum likelihood; ch. 6: one-hot encoding; forward pointer: numerically stable log-softmax (Book 3 ch. 8).
- **Listing arc.** s01 new file: 2D blobs, sigmoid, a prediction with random weights; s02 add the log-loss; s03 add the gradient and check it by finite differences; s04 add gradient descent; print the loss and the boundary's line; s05 new file: the breast-cancer table raw (failure below); s06 add standardisation, with mean and scale taken from the training split only; compare steps to converge and the condition number; s07 new file: separable data (failure below): the weight norm grows without end; s08 add the softmax on digits, shapes printed; train by minibatches; s09 naive softmax with large scores (failure below); subtract the maximum; s10 confusion by digit (recall in ch. 9), weights as 8 by 8 images; s11 show that adding a constant to all scores changes nothing; s12 XOR (failure below); add a product feature; s13 scikit-learn's LogisticRegression with no penalty must agree within tolerance
- **Staged failures.** nolearn: unscaled features: overflow or a loss that does not move; wrong: separable data: loss tends to 0, confidence to 1, the weights diverge; nolearn: naive softmax with large scores gives nan; nolearn: XOR, accuracy stuck at chance with a linear boundary
- **Figures.** boundary and probability field on 2D data; loss curves scaled and unscaled, log axis; softmax weights as ten small images; XOR before and after the product feature
- **Lab components.** none
- **Data.** scikit-learn bundled load_breast_cancer and load_digits (UCI, CC BY 4.0), no download
- **Weekend problem.** The scaling dividend. Named result: the condition number of the Hessian before and after standardisation, and the ratio of steps to reach a target loss, compared with what Book 1 ch. 25 predicts from it.
- **Facts to verify.** scikit-learn dataset documentation for both tables: provenance; load_digits is a subset of UCI optdigits, confirm; Cox 1958 reference, optional

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | load_breast_cancer: 569 instances, 30 numeric attributes; a copy of UCI Breast Cancer Wisconsin (Diagnostic); creators Wolberg, Street, Mangasarian | scikit-learn toy datasets page | https://scikit-learn.org/stable/datasets/toy_dataset.html | 2026-11-05 | page read | feature scaling; omsources |
| F2 | load_digits: 1797 instances, 8 by 8 pixels, range 0 to 16, a copy of the test set of UCI handwritten digits; creator Alpaydin | scikit-learn toy datasets page | https://scikit-learn.org/stable/datasets/toy_dataset.html | 2026-11-05 | page read | softmax; omsources |
| F3 | The way to cite scikit-learn: Pedregosa et al., JMLR 12, 2825-2830, 2011 | scikit-learn about page | https://scikit-learn.org/stable/about.html | 2026-11-05 | page read | omsources |

## What the steps changed

- Hook: the raw table gives nan at step 1 rather than a flat loss; the hook says what printed.
- s13: the brief wanted agreement with the library. The scaled cancer table is separable, so no agreement exists there. Agreement is on the clouds; the table's disagreement is reported and explained.
- Weekend: steps divided by kappa is 10.7 to 11.0 over six scales, and the dividend at s = 20 is 9,114 in steps and 9,388 in kappa.
- Cox 1958 left out: not read, not needed.
