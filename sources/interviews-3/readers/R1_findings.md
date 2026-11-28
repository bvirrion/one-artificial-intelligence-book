# R1 findings (chapters 1 how-to-practise, 2 implement-classical-ml)
Read: 40 of 40 questions, in the shuffled order, plus chapter 1 read whole.
Tests: `pytest -q tests` in code/interviews-3/02-implement-classical-ml: 44 passed; `-m reference`: 2 passed.
Also ran from the repository root as chapter 1 prints it: 44 passed.
Probes are in /tmp/claude-1000/-home-bvirrion-repositories-one-course/65d3bfc3-dd14-4859-bb14-6dd3e1a50cc0/scratchpad/readers-b22/R1/.

## iq:iv3:implement-classical-ml:2  [severity: wrong]
Where: answer paragraph 2
Claim: "A NaN centre then wins no point at the next step, because every comparison with NaN is false"
Problem: NumPy's `argmin` propagates NaN. It returns the index of the first NaN, so a NaN centre wins every point, not none.
Probe with the chapter's own `assign`: `X=[[0,0],[1,1],[5,5]]`, `C=[[0,0],[nan,nan],[5,5]]` gives labels `[1, 1, 1]` and distances `[nan, nan, nan]`. Also `np.argmin([1.0, nan, 0.5]) == 1` (NumPy 2.2.6).
Fix: "A NaN centre then makes every distance to it NaN, and `argmin` returns the first NaN it meets. So the empty cluster wins every point at the next step, every centre but one becomes NaN or stale, and the inertia is NaN."

## iq:iv3:implement-classical-ml:4  [severity: wrong]
Where: answer paragraph 4
Claim: "Even at $z = 30.4$, computing $1 - \sigma(z)$ by subtraction loses about three digits"
Problem: This is backwards: about three digits are kept, and about 13 are lost.
- `1 - expit(30.4) = 6.2617e-14` against `expit(-30.4) = 6.2726e-14`, a relative error of 1.74e-3, so 2.76 correct digits.
- The test itself asserts a relative error above 1e-3, which means three digits or fewer are right.
Fix: "Even at $z = 30.4$, computing $1 - \sigma(z)$ by subtraction keeps only about three correct digits (relative error near $2 \times 10^{-3}$)."

## iq:iv3:implement-classical-ml:32  [severity: wrong]
Where: answer paragraph 3 (the colleague's version)
Claim: "It adds that stump again and again, which converges to one stump's prediction and never models anything else. In the test its training error stays more than twice as high as boosting's after 60 rounds."
Problem: The version that fits `y` every round does not converge, it diverges.
- Every round adds `lr * s(x)`, where `s` is the same stump fitted to `y` (its leaf values are means of `y`, not of a residual). So `F_m = ybar + m * lr * s(x)` grows linearly without bound, and it passes one stump's prediction after `1/lr` rounds.
- On the test's data, the training MSE of that version is 1.97 after 5 rounds, 2.36 after 10, 6.0 after 20, 58.6 after 60 and 723 after 200. Boosting reaches 0.44 after 60 rounds and `var(y)` is 2.53.
- "More than twice as high" is true but far understated: the error is 130 times boosting's and rising.
Fix: "It adds `lr` times the same stump every round, so after $m$ rounds it predicts $\bar y + m\,\eta\, s(x)$. That passes the stump's own prediction after $1/\eta$ rounds and then diverges: in the test its training MSE is 58.6 after 60 rounds, against 0.44 for boosting." If the test should show divergence, it could assert that the MSE grows with the number of rounds.

## iq:iv3:implement-classical-ml:35  [severity: wrong]
Where: answer paragraph 1 ("the gap between the third and fourth eigenvalues sets the number of passes") and paragraph 5 ("the ratio is about $(0.5/2)^2 = 1/16$ and it converges in 23 passes")
Problem: The stopping rule measures how far each vector moves, `abs(V_new - V).max()`. Each vector converges at a rate of about $\max_{i \le k} \lambda_{i+1}/\lambda_i$, not at $\lambda_{k+1}/\lambda_k$. The rate $\lambda_{k+1}/\lambda_k$ is the rate of the subspace only.
- With standard deviations 5, 3, 2 the ratios are 0.36 ($\lambda_2/\lambda_1$) and 0.44 ($\lambda_3/\lambda_2$). The sample eigenvalues 25.9, 9.3, 3.8, 0.45 give 0.36, 0.40 and 0.12.
- Measured ratio of successive moves at pass 10 to 11: 0.361, 0.375 and 0.402 for the three vectors. That is not 1/16.
- A rate of 1/16 would reach $10^{-10}$ in about 8 passes. A rate of about 0.4 needs about 25, which matches the observed 23.
- The second case (124 passes) is set by $\lambda_4/\lambda_3$, a sample ratio of 0.84, because there that ratio is the largest one.
Also, paragraph 2 says "Each pass costs two products, $O(ndk)$, here $3 \times 10^7$ multiplications". But $ndk = 10^3 \cdot 10^4 \cdot 3 = 3 \times 10^7$ is the cost of one product, so the pass costs $6 \times 10^7$.
Fix: "The subspace converges at $\lambda_{k+1}/\lambda_k$ per pass. Each vector, which is what the stopping rule measures, converges at the slowest of $\lambda_2/\lambda_1, \dots, \lambda_{k+1}/\lambda_k$. In the test, the gaps among the top three (ratios about 0.36 and 0.40) set the 23 passes, not $\lambda_4/\lambda_3 \approx 0.12$. Raising the fourth standard deviation to 1.9 makes $\lambda_4/\lambda_3 \approx 0.84$ the slowest ratio, hence 124 passes." Say $6 \times 10^7$ multiplications per pass.

## iq:iv3:implement-classical-ml:37  [severity: misleading]
Where: answer paragraph 2
Claim: "a fixed \texttt{tol} of $10^{-4}$ is tiny for data in kilometres and huge for data in millimetres"
Problem: This is reversed.
- The same data in millimetres has coordinates $10^6$ times larger than in kilometres, and squared shifts $10^{12}$ times larger.
- A centre shift of one metre is $10^{-6}$ km² (below $10^{-4}$, so the loop stops) but $10^{6}$ mm² (far above it).
- So a fixed tol is huge (loose) for data in kilometres and tiny (strict) for data in millimetres.
Fix: "is huge for data in kilometres and tiny for data in millimetres".

## iq:iv3:implement-classical-ml:39  [severity: misleading]
Where: answer paragraph 1 ("So compare the leaves' weighted training impurity"), paragraph 2 ("Both trees fit the training data equally well"), and paragraph 4 (purity test)
Problem 1: Once a tie between features is broken differently, the subtrees below differ. Greedy growth then gives no guarantee that the final training impurity is equal, so the recommended comparison is not an invariant beyond the tie node.
- Probe (scratch `p39.py`): with the test's data at depth 10 and `min_samples_leaf=1`, the chapter's tree has leaf-weighted training Gini 0.013275.
- scikit-learn with `random_state=0` or `1` also gives 0.013275, but `random_state=2` gives 0.017025, and 81 leaves against 80 for the others.
- The test asserts the impurity only at depth 3 or less, where it happens to hold.
Problem 2: The paragraph on the purity test says that without it "the split search runs on pure nodes, finds no gain and stops anyway". The chapter's `best_split` has no gain check. On a pure node it returns a zero-gain split whenever two distinct values allow one: `best_split([1,2,3,4], [1,1,1,1], 2, 1)` returns `(1.5, 0.0)`. So without the purity test the code would split every pure node down to the depth limit, whatever `min_leaf` is.
Fix: "Both trees are greedy-optimal at each node, but after a differently broken tie their subtrees, and even their training impurity, can differ (at depth 10 the test data give 0.0133 against 0.0170 for one library seed). So compare exactly where ties cannot occur (shallow trees, continuous data), and elsewhere compare the agreement rate and the held-out accuracy." Also: "without it, `best_split` returns a zero-gain split of a pure node, and the tree keeps splitting pure nodes to the depth limit."

## iq:iv3:implement-classical-ml:21  [severity: misleading]
Where: answer paragraph 3
Claim: "With $\sigma^2 = 0$, a query equal to the class's constant gives $0/0$, and any other value gives $-\infty$: the class is ruled out by one feature, whatever the others say."
Problem: The quadratic term alone gives $-\infty$. The full log-density also has $-\tfrac12\log(2\pi\sigma^2) = +\infty$, so the sum is $+\infty - \infty = $ NaN for every query.
- Probe: `-0.5*np.log(2*np.pi*0.0) - (x-5.0)**2/(2*0.0)` gives `nan` for x = 5 and for x = 4.
- In the listing's `gnb_log_proba`, `np.log(2*pi*var).sum(1)` is $-\infty$ and `z2` is $+\infty$ or NaN, so `joint` is NaN. The class is not "ruled out": a NaN joint poisons the normalisation, and `argmax` returns the NaN class. Paragraph 1 ("$\pm\infty$ or NaN") is closer to the truth.
- Paragraph 3 also says "features measured in metres and in millimetres get the same treatment". The floor is $10^{-9}$ times the largest variance of any feature, so it is invariant to rescaling the whole data set, not to mixing units across features.
Fix: "With $\sigma^2 = 0$, the log-density is $+\infty - \infty$ or $0/0$: NaN for every query, which then turns every posterior of that row into NaN. In the limit, the class is ruled out for any other value, and certain for the constant." And: "makes it independent of the units the data set is measured in".

## iq:iv3:implement-classical-ml:1  [severity: incomplete]
Where: answer paragraph 1
Claim: "The expansion needs $n \times k$ values, 0.8\,GB"
Problem: The question asks what the candidate's code allocates. The printed line `(X * X).sum(1)[:, None] - 2.0 * X @ C.T + (C * C).sum(1)` holds two $n \times k$ temporaries at once, plus `2.0 * X` and `X * X`, each $n \times d$.
- Measured with `tracemalloc` at $n = 10^5$, $k = 100$, $d = 64$: the peak is 161 MB, against 80 MB for one $n \times k$ array.
- At the question's sizes that is about 1.6 GB plus 0.5 GB for `2.0 * X`. It is still 25 times less than 51.2 GB, so the point stands, but the number is off by two.
Fix: "The result is $n \times k$ (0.8 GB), and the expression briefly holds two such arrays, about 1.6 GB at peak. Writing `X @ (-2 * C.T)` and adding in place (`d2 += ...`) brings it down to one."

## iq:iv3:implement-classical-ml:28  [severity: incomplete]
Where: answer paragraph 3
Claim: "a chunk of 1,024 rows against $10^6$ points is ... about 8.2 GB ...; chunks of 128 take about 1 GB"
Problem: Line 15 of the listing (`sqrt(maximum(sq - 2*Q@X.T + sq, 0))`) holds about three chunk-by-$n$ arrays at once.
- Measured with `tracemalloc` at $n = 20{,}000$ and chunk 1,024: the peak is 493 MB, against 164 MB for one array.
- At $n = 10^6$, a chunk of 128 therefore peaks near 3 GB, not 1 GB, and a chunk of 1,024 near 25 GB.
- Minor test weakness: the "wrong" check for the $n_c$ denominator is the tautology `sum/n < sum/(n-1)`. It never runs the wrong silhouette against `silhouette_samples`.
Fix: State the peak, about three chunk-by-$n$ arrays, so chunks of 128 take about 3 GB. Or compute $D$ in place to make 1 GB true.

## iq:iv3:implement-classical-ml:38  [severity: minor]
Where: answer paragraph 3
Claim: "Without the maximum shift, a logit of 1{,}000 overflows to infinity and the log-softmax returns NaN"
Problem: For `Z = [[1000, 0]]`, the unshifted `Z - log(sum(exp(Z)))` is `[-inf, -inf]`, not NaN, because `log(inf) = inf` and finite minus infinity is $-\infty$. The NaN appears in the softmax, `exp(Z)/sum` = `[nan, 0]`, or later in the loss. The test asserts only `not isfinite`.
Fix: "the log-softmax returns $-\infty$ for every class (and the softmax itself returns NaN)".

## iq:iv3:implement-classical-ml:26  [severity: minor]
Where: answer paragraph 3
Claim: "without it, pandas infers one, and a file mixing \texttt{03/04} styles can be read differently row by row"
Problem: Row-by-row inference was the behaviour before pandas 2.0. In the `.venv` (pandas 2.3.3), `to_datetime` infers one format from the first value and applies it to every row.
- `['03/04/2026', '13/04/2026']` raises "doesn't match format %m/%d/%Y".
- `['03/04/2026', '04/05/2026']` is silently read month first.
- The real risks today are an error, or a whole column read in the wrong day/month order.
Fix: "without it, pandas guesses one format from the first value: a day-first file can be read month-first without a word, or fail on the first day above 12."

## iq:iv3:implement-classical-ml:15  [severity: minor]
Where: answer paragraphs 2 and 3, \iqfollow
Problem 1: Paragraph 2 says the curvature bound $\tfrac14\lambda_{\max} + \lambda$ "is about 1 here". On the test's data, $\lambda_{\max}([1, X]^{\mathsf T}[1, X]/n) = 1.09$, so the bound is $0.27 + 0.1 = 0.37$. The limit on $\eta$ is then about 5, not 2. The conclusion ($\eta = 0.5$ is safe) is unchanged.
Problem 2: Paragraph 3 says "the stopping rule never fires" without the penalty on separable data. The follow-up says "The gradient is zero only at the optimum". On separable data with no penalty, the gradient tends to 0 (about like $1/t$) although no optimum exists. So a gradient-norm rule does eventually fire, at a meaningless point, and the follow-up's reason is false in exactly that case.
Fix: "is about 0.4 here, so $\eta = 0.5$ is far below the limit of $2/0.4 = 5$". And: "the gradient only creeps towards 0 while the weights grow, so the rule fires very late, at weights that mean nothing".

## iq:iv3:implement-classical-ml:27  [severity: minor]
Where: answer paragraph 1
Claim: "its new value is the old value plus the batch's sum minus the batch count times the old value, all divided by the new total count"
Problem: As written, "all divided by" reads as $(c + S - n_b c)/(s + n_b)$, which is wrong. The listing and paragraph 2 have $c + (S - n_b c)/(s + n_b)$.
Fix: "its new value is the old value plus (the batch's sum minus the batch count times the old value) divided by the new total count".

## iq:iv3:implement-classical-ml:14  [severity: minor]
Where: \iqwrong
Claim: "Appending a column of ones and adding $\sqrt\lambda$ to all diagonal entries, intercept included."
Problem: This mixes the two formulations. In the normal equations the penalty adds $\lambda$, not $\sqrt\lambda$, to the diagonal of $A^{\mathsf T}A$. In the augmented system it stacks $\sqrt\lambda\, I$ under $A$. Read literally, adding $\sqrt\lambda$ to a diagonal is a different, wrong penalty.
Fix: "Appending a column of ones and stacking $\sqrt\lambda\, I$ under all of it (or adding $\lambda$ to every diagonal entry of $A^{\mathsf T}A$), intercept included."

## ch:iv3:how-to-practise  [severity: ambiguous]
Where: chapter 1, "Stars and tags" and "A plan", against the preface's star times
Claim: "the stars give a target time, which here includes writing the code: a one-star question is a function of a few lines, and a four-star question is a whole round"; and in the plan, "do two full rounds of four-star questions in one sitting".
Problem: The preface of this book (copied from Books 20 and 21, where answers are spoken) gives ★ "two or three minutes" and ★★★★ "fifteen or more".
- A whole round is 45 to 60 minutes, by the chapter's own dated box ("approximately 45 minutes", implementing 20 to 25). So "a four-star question is a whole round" contradicts "fifteen or more".
- Two or three minutes to write, run and test a ★ answer such as Q8, Q9 or Q10 (multinomial NB with a test, k-NN with a tie rule, a pandas load with four options) is not a realistic target.
- A reader told to time each question "against its stars" gets two incompatible scales.
Fix: Give this book's own star times in the preface, including writing the code (for example ★ about 5 min, ★★ about 10, ★★★ about 20, ★★★★ 30 to 45, a round). Or drop "a whole round" from chapter 1.

## ch:iv3:how-to-practise  [severity: minor]
Where: chapter 1, "How to use this book", paragraph 2
Claim: "A test checks each answer against a slower version or an independent one, on the question's own case and on random cases, and checks that the classic wrong version fails it."
Problem: In chapter 2, two tests have no wrong version at all:
- `test_q37` checks restarts and duplicates, but no mutant.
- `test_q39` compares with scikit-learn, but no mutant.
Two more mutant checks do not run the wrong version through the check: `test_q28` (an inequality between two divisions) and `test_q36` (a hand-built fold array, not a function). The claim "each answer" is therefore not true of chapter 2.
Fix: Add a mutant to `test_q37` (for example, `tol` not scaled, or no final assignment, then inconsistent labels and inertia) and to `test_q39` (for example, a split without the tie mask, or `<` in place of `<=`). Or soften the sentence to "most answers".

No finding: iq:iv3:implement-classical-ml:3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 22, 23, 24, 25, 29, 30, 31, 33, 34, 36, 40.
Chapter 1 otherwise checked and sound:
- the counts it quotes (60 debugging questions; Book 20 chapter 21 is "Debugging by Symptom");
- Part II as chapters 2 to 5;
- JAX used in chapter 3;
- the pytest command from the root, which runs;
- $\ln C$ at initialisation;
- a single key, whose attention output equals its value.
