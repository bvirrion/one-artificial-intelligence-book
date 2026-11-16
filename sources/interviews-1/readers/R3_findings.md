# R3 findings (chapters 8 Supervised Basics, 9 Leakage and Evaluation, 10 Trees and Ensembles)
Read: 75 of 75 questions, in the shuffled order.

Checked against `.venv`: scikit-learn 1.7.2, xgboost 3.2.0, lightgbm 4.7.0, shap 0.49.1. The three chapters' `test_solutions.py`
pass (73 tests). Every printed number was re-derived by hand or with a scratch script; the findings below are the
places where a statement, not a test, is at fault.

## iq:iv1:supervised-basics:22  [severity: wrong]
Where: \iqwrong
Claim: "Concluding that the classifier is systematically wrong and should be inverted. Inverted, it would also score 0\,\% under leave-one-out."
Problem: The inverted classifier predicts the minority class of its training data. If you hold out a positive, the training data have 49 positives and 50 negatives, so it predicts positive and is right. If you hold out a negative, it predicts negative and is right again. Under leave-one-out it scores 100 %, not 0 %. A scratch check (100 folds, the inverted majority rule) gives 1.0. The real point is that the inverted model looks perfect under leave-one-out but is still at chance on new data.
Fix: "Inverted, it would score 100 % under leave-one-out and still be at chance on new data: leave-one-out is measuring an artefact of removing the held-out row, not the classifier."

## iq:iv1:supervised-basics:14  [severity: wrong]
Where: answer paragraph 1 (the lasso sentence)
Claim: "A Laplace prior, with density proportional to $e^{-|w_j|/b}$, gives the lasso with $\lambda = \sigma^2/b$."
Problem: The negative log-posterior is $\|y - Xw\|^2/(2\sigma^2) + \|w\|_1/b$. The answer puts ridge in the form $\|y - Xw\|^2 + \lambda\|w\|^2$, which means multiplying by $2\sigma^2$. Done the same way here, that gives $\|y - Xw\|^2 + (2\sigma^2/b)\|w\|_1$, so $\lambda = 2\sigma^2/b$. The value $\sigma^2/b$ holds only for the halved objective $\tfrac12\|y - Xw\|^2 + \lambda\|w\|_1$ (the one used in question 26), and the answer does not say which form it means. As written it is off by a factor of 2.
Fix: "...gives the lasso $\|y - Xw\|^2 + \lambda\|w\|_1$ with $\lambda = 2\sigma^2/b$ (or $\lambda = \sigma^2/b$ for the objective $\tfrac12\|y - Xw\|^2 + \lambda\|w\|_1$)."

## iq:iv1:trees-and-ensembles:10  [severity: misleading]
Where: \iqwrong
Claim: "Using the plain gradient as the leaf value, $0.8$. That is the first-order step of classic gradient boosting; XGBoost and LightGBM take the Newton step."
Problem: Classic gradient boosting for the log loss (Friedman's LK_TreeBoost, 2001) and scikit-learn's `GradientBoostingClassifier` already set each leaf by a one-step Newton update, $\sum r/\sum p(1 - p)$. Only the tree's structure is fitted to the first-order pseudo-residuals. A scratch check in scikit-learn 1.7.2: 10 positives at $p = 0.2$ in one leaf, `learning_rate=1`, one stump. The decision function goes from $\ln 0.25$ to $3.6137 = \ln 0.25 + 5$, which is the Newton value, not $\ln 0.25 + 0.8$. So the contrast "classic GB is first order, XGBoost/LightGBM are Newton" is false for the leaf values.
Fix: "That is the pseudo-residual the tree's structure is fitted to, not its leaf value: Friedman's log-loss boosting, scikit-learn's GradientBoostingClassifier, XGBoost and LightGBM all set the leaf by the Newton step $\sum r/\sum p(1 - p)$ (XGBoost and LightGBM also use the Hessian to choose the splits)."

## iq:iv1:leakage-and-evaluation:8  [severity: misleading]
Where: answer paragraph 1 (last sentence) and paragraph 3
Claim: "Their difference may reflect agreement with the wrong labels as much as being right." / "A model that has memorised some of the mislabelled training examples can even score higher on a test set with correlated label errors"
Problem: The stem says the label errors are independent of the input. A model's predictions then cannot agree with the wrong test labels more often than chance. The measured accuracy is exactly $0.04 + 0.92a$ in expectation for every model, so the ranking is kept, and a 0.4-point measured gap means about a 0.43-point true gap. The candidate is wronged twice. The concern the answer raises (correlated label errors) is ruled out by the stem. And the expected computation is missing: inverting the formula gives true accuracies of $(0.955 - 0.04)/0.92 \approx 99.46\,\%$ and $(0.959 - 0.04)/0.92 \approx 99.89\,\%$. Under the stem's assumptions, the only reasons the difference may not be real are sampling noise (the \iqwrong's one standard error) and, in practice, label noise that is not independent.
Fix: Add the inversion. Both models are above 99 % true accuracy, and in expectation the gap scales by $1/0.92$. Say that under independent noise the order is preserved and only the sampling error stands in the way. Then say that if the noise is not independent (for example, systematic mislabelling of hard items), a model can gain by agreeing with the errors.

## iq:iv1:trees-and-ensembles:15  [severity: ambiguous]
Where: question; answer paragraph 2
Claim: "with both features symmetric around 0" / "The best additive model is therefore constant, and boosting stumps cannot improve on it."
Problem: (1) The stem never says the features are independent, yet the answer needs that ("each feature on its own is independent of the label"). If $x_1$ and $x_2$ are positively correlated, $P(y = 1 \mid x_1 > 0) = P(x_2 > 0 \mid x_1 > 0) > 0.5$, and stumps beat chance. (2) "The best additive model is constant" is true for the loss boosting minimises (log or squared loss): with independent features the gradient at the constant is zero along every stump, and the loss is convex. It is not true for accuracy. The additive classifier $\mathbb 1[x_1 > 0] + \mathbb 1[x_2 > 0] > 1.5$ gets three quadrants of four right, 75 %. A reader who asks "what accuracy *can* stumps reach" gets 50 %, which is the answer for boosting but not for the model class.
Fix: Stem: "both features independent and symmetric around 0". Answer: "The loss-minimising additive model is the constant, so boosting stumps on log or squared loss stays at 50 %. A thresholded sum of stumps could in principle reach 75 % (the AND of two half-planes), but no stump lowers the loss from the constant, so boosting never moves towards it."

## iq:iv1:leakage-and-evaluation:19  [severity: ambiguous]
Where: question
Claim: "contain 100 pairs of exact duplicates, so 200 items are copies of 100 others"
Problem: "200 items are copies of 100 others" reads as 100 originals plus 200 copies, 300 items in all, or each original appearing three times. That contradicts "100 pairs". The answer uses 900 distinct items, 100 of them appearing twice, which is the "pairs" reading. A candidate who takes the second clause literally gets a different effective size: with 100 items each appearing three times, $(1000)^2/(700 + 100 \times 9) = 625$.
Fix: "...100 pairs of exact duplicates: 200 of the items are only 100 distinct ones."

## iq:iv1:trees-and-ensembles:11  [severity: minor]
Where: answer paragraphs 1–2
Claim: "Permutation importance measures the increase in error ... the error rises by the full $1.67$."
Problem: The simulation uses `sklearn.inspection.permutation_importance` with the default scorer. For a `RandomForestRegressor` that is $R^2$, so $1.67$ is a drop in $R^2$, not a rise in error. With $\operatorname{Var} y = 1.25$ it is an MSE rise of about $2.1$. A reader who knows the scale of errors on this target is misled, and a drop of more than 1 only makes sense on the $R^2$ scale.
Fix: "...the held-out $R^2$ falls by the full $1.67$ (scikit-learn's default score for a regressor)". The stem could also say "an $R^2$ permutation importance of about 1.67".

## iq:iv1:trees-and-ensembles:6  [severity: minor]
Where: answer paragraph 1; \iqwrong
Claim: "The vote is $\alpha = \tfrac12\ln(0.8/0.2) = \ln 2$ ... multiplied by $e^{\alpha} = 2$, and correct ones by $e^{-\alpha} = 0.5$." / "The update moves both"
Problem: This is one of two standard conventions. AdaBoost.M1 as given in ESL, and scikit-learn's `AdaBoostClassifier` in 1.7.2 (SAMME; `algorithm` is deprecated), use $\alpha = \ln((1 - \varepsilon)/\varepsilon) = \ln 4$. They multiply only the misclassified weights, by $e^{\alpha} = 4$, and leave the correct ones alone. A candidate who answers "vote $\ln 4$, misclassified $\times 4$, correct $\times 1$" is right, and the share is again exactly $1/2$. The \iqwrong ("the update moves both") would wrongly mark that answer down.
Fix: State the convention: "With the exponential-loss convention $\alpha = \tfrac12\ln(\cdot)$ ... In the AdaBoost.M1/SAMME form used by scikit-learn, the vote is $\ln 4$ and only the misclassified weights are multiplied, by 4. The votes differ by a factor of 2 that cancels in the sign, and the share is again $1/2$." Reword the \iqwrong as "doubling the misclassified weights and leaving the others, a share of 1/3".

## iq:iv1:leakage-and-evaluation:17  [severity: minor]
Where: answer paragraph 1
Claim: "the score of about $0.54$ is what the weak disease signal supports. A logistic regression shows a much smaller gap ... because it cannot memorise patients."
Problem: (1) In the simulation, a new patient's scan has coordinate 0 distributed as $N(1.5\,\text{lab}, 4.25)$. The best rule therefore reaches $\Phi(0.75/\sqrt{4.25}) \approx 0.642$. The signal supports about $0.64$; $0.54$ is what 1-NN extracts from it in 20 noisy dimensions, and the grouped logistic regression already does better (0.57). (2) The logistic regression scores $0.66$ under the scan split, above the $0.64$ any model can reach on new patients. So it does exploit the patient leak partly, which is plausible with 20 coefficients and 160 training patients. "Cannot memorise" overstates it. Paragraph 3 ("benefits less") has it right.
Fix: "...about $0.54$, which is what 1-NN can extract from the weak disease signal (the best possible on a new patient is about $0.64$)". And: "...a much smaller gap ... because it has far less capacity to memorise patients, though its scan-split score above $0.64$ shows it still leaks a little."

## iq:iv1:supervised-basics:15  [severity: minor]
Where: answer paragraphs 1 and 3 (lasso part)
Claim: "The lasso gives any split of a combined coefficient between the copies, with no reason to prefer one."
Problem: The stem asks what coefficients the lasso gives. The answer never says what the combined coefficient is: the same as the one-copy lasso solution, because $|w_1| + |w_2| = |s|$ for same-sign splits leaves the problem in $s$ unchanged. It also never says that the duplication leaves the lasso's penalty unchanged, which is the contrast with ridge the question is after. The stem gives no lasso $\lambda$, so the answer can only state this relation.
Fix: Add "the sum $w_1 + w_2$ equals the one-copy lasso coefficient, so, unlike ridge, the lasso's effective penalty is unchanged; only the split is undetermined."

## iq:iv1:supervised-basics:2  [severity: minor]
Where: answer paragraph 1
Claim: "One large error moves the root mean squared error almost twice as much as the mean absolute error"
Problem: The mean absolute error moves by $4.8 - 2.8 = 2.0$ and the root mean squared error by $8.99 - 4.56 = 4.43$, a ratio of 2.2. That is more than twice, not almost twice.
Fix: "more than twice as much (4.43 against 2.0)".

## iq:iv1:supervised-basics:10  [severity: minor]
Where: answer paragraph 3
Claim: "Ties count one half. And with three items per class the AUC can take only ten values, from 0 to 1 in steps of $1/9$"
Problem: The sentence just before says ties count one half. With ties allowed, the AUC takes values in steps of $1/18$, 19 values in all. Ten values holds only for untied scores.
Fix: "with three items per class and no ties, the AUC can take only ten values..."

## iq:iv1:supervised-basics:12  [severity: minor]
Where: answer paragraph 2
Claim: "the poor F1 on the 10-item class pulls it down by a third"
Problem: Without the rare class the macro average would be $0.85$; with it, it is $0.633$. That is a fall of $0.217$, or 25 %, not a third. The 10-item class has a third of the vote, which is probably what was meant.
Fix: "...gets a third of the vote, and its poor F1 pulls the average down from $0.85$ to $0.633$."

## iq:iv1:supervised-basics:24  [severity: minor]
Where: answer paragraph 2
Claim: "Each pair of training sets shares three fifths of its rows"
Problem: Two 5-fold training sets of 800 rows share 600 rows. That is three quarters of each training set's rows, and three fifths of the whole data. "Three fifths of its rows" reads as the former and is wrong there.
Fix: "Each pair of training sets shares 600 rows, three quarters of each."

## iq:iv1:trees-and-ensembles:18  [severity: minor]
Where: \iqfollow
Claim: "Would a held-out permutation importance computed on the training rows fix this?"
Problem: "Held-out ... computed on the training rows" contradicts itself, so the reader cannot tell what is being asked. The answer makes clear the question meant "a permutation importance computed on the training rows".
Fix: "Would a permutation importance computed on the training rows fix this?"

## iq:iv1:trees-and-ensembles:16  [severity: minor]
Where: \iqwrong
Claim: "Using one-hot encoding and assuming the tree can still find any grouping. It can, but only through many successive splits, each isolating one level."
Problem: The text labelled as the wrong answer is then called true ("It can"). The reader cannot tell what the mistake is.
Fix: "Assuming one-hot encoding lets the tree find the best grouping in one split. It can only isolate one level per split, so a grouping needs many splits, each a weak, greedy step that may never be taken."

No finding: iq:iv1:trees-and-ensembles:23, iq:iv1:trees-and-ensembles:13, iq:iv1:trees-and-ensembles:22, iq:iv1:supervised-basics:1, iq:iv1:supervised-basics:28, iq:iv1:trees-and-ensembles:9, iq:iv1:supervised-basics:26, iq:iv1:supervised-basics:16, iq:iv1:trees-and-ensembles:2, iq:iv1:trees-and-ensembles:12, iq:iv1:supervised-basics:9, iq:iv1:supervised-basics:13, iq:iv1:leakage-and-evaluation:13, iq:iv1:supervised-basics:20, iq:iv1:supervised-basics:3, iq:iv1:trees-and-ensembles:14, iq:iv1:trees-and-ensembles:5, iq:iv1:supervised-basics:17, iq:iv1:supervised-basics:18, iq:iv1:supervised-basics:8, iq:iv1:trees-and-ensembles:17, iq:iv1:leakage-and-evaluation:10, iq:iv1:leakage-and-evaluation:3, iq:iv1:trees-and-ensembles:24, iq:iv1:leakage-and-evaluation:18, iq:iv1:leakage-and-evaluation:15, iq:iv1:leakage-and-evaluation:12, iq:iv1:trees-and-ensembles:1, iq:iv1:leakage-and-evaluation:11, iq:iv1:leakage-and-evaluation:7, iq:iv1:supervised-basics:29, iq:iv1:leakage-and-evaluation:20, iq:iv1:trees-and-ensembles:3, iq:iv1:supervised-basics:27, iq:iv1:supervised-basics:30, iq:iv1:trees-and-ensembles:19, iq:iv1:supervised-basics:4, iq:iv1:leakage-and-evaluation:14, iq:iv1:trees-and-ensembles:20, iq:iv1:leakage-and-evaluation:2, iq:iv1:supervised-basics:5, iq:iv1:supervised-basics:19, iq:iv1:supervised-basics:11, iq:iv1:supervised-basics:23, iq:iv1:trees-and-ensembles:7, iq:iv1:supervised-basics:6, iq:iv1:trees-and-ensembles:4, iq:iv1:supervised-basics:21, iq:iv1:leakage-and-evaluation:9, iq:iv1:leakage-and-evaluation:16, iq:iv1:leakage-and-evaluation:6, iq:iv1:leakage-and-evaluation:5, iq:iv1:trees-and-ensembles:21, iq:iv1:leakage-and-evaluation:1, iq:iv1:supervised-basics:7, iq:iv1:supervised-basics:25, iq:iv1:leakage-and-evaluation:4, iq:iv1:trees-and-ensembles:8, iq:iv1:trees-and-ensembles:25
