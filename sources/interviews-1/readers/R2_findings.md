# R2 findings (chapters 5 Statistics, 6 Information Theory, 7 Optimisation)
Read: 75 of 75 questions, in the shuffled order.

Every number in these three chapters was re-derived, by hand or with my own scripts in the scratch directory
(`opt.py`, `it.py`, `st.py`, run with `.venv/bin/python`, OMP_NUM_THREADS=1). Information Theory is clean. The defects
below are mostly in Optimisation.

## iq:iv1:statistics:14  [severity: wrong]
Where: \iqwrong
Claim: "Applying Holm's thresholds without stopping at the first failure, which would accept $0.2$ against $0.05$."
Problem: Holm's fifth threshold is $0.05/(m-k+1) = 0.05/1 = 0.05$, and $0.2 > 0.05$, so $0.2$ fails whether or not you
stop. Dropping the stopping rule here still gives 3 rejections ($0.03 > 0.025$ fails, $0.2 > 0.05$ fails), so the stated
wrong answer gives the right count, and the stated reason is false.
Fix: Pick a classic wrong answer that really is wrong for these p-values. One option: "Comparing every $p$-value with its
Benjamini--Hochberg threshold and calling that Holm" (that gives 4). Another: "Using Holm's thresholds in the wrong order,
the largest $p$ against $0.01$" (that gives 0 rejections, since $0.2 > 0.01$ fails first). Or drop the stopping-rule
example, or rebuild it on a set where a later $p$-value passes after a failure, e.g. $0.03$ against $0.025$ fails and a
later $0.04 \le 0.05$ would pass.

## iq:iv1:optimisation:25  [severity: misleading]
Where: answer paragraph 4
Claim: "A run on $\operatorname{diag}(1, 100)$ from $(1, 1)$ needs 95 steps rather than 69, ... gradient descent needs 709."
Problem: The answer's first paragraph says plain gradient descent at its best step needs 691 steps for a $10^6$
reduction, and on this quadratic that count is exact: both coordinates shrink by exactly $99/101$ per step. The run gives
709 only because the test stops at $\|w\| < 10^{-6}$ from $\|w_0\| = \sqrt2$, which is a reduction by
$\sqrt2 \times 10^6$. My run (`opt.py`) with the stop at $\sqrt2 \times 10^{-6}$ gives GD 691 and heavy ball 93. So the
709 is a different target, presented next to 691 with no explanation. A reader will look for a reason GD is slower in
practice, and there is none. The heavy-ball 95 has the same $\sqrt2$ inflation; the double-root effect accounts for
93 against 69.
Fix: Measure the reduction relative to $\|w_0\|$: "needs 93 steps rather than 69, because at the boundary the roots
coincide ...; gradient descent needs exactly 691". Or keep 95 and 709 and say they are for $\|w\| < 10^{-6}$ from
$\|w_0\| = \sqrt 2$.

## iq:iv1:optimisation:12  [severity: misleading]
Where: answer paragraph 2
Claim: "subtracting $\tau = (1.7 - 1)/3 \approx 0.233$ from all three would leave the last one negative, so it is set to 0. Recomputing over the remaining two gives $\tau = 0.1$"
Problem: With $\tau = 0.233$ the middle coordinate also goes negative: $0.2 - 0.233 = -0.033$. A reader who applies the
stated rule ("set negative results to 0" and recompute) zeroes both and gets $(1, 0, 0)$, which is wrong. The method that
works sorts the coordinates and keeps the largest $k$ for which $v_{(k)} - \tau_k > 0$, or drops only the most negative
coordinate and then recomputes. The text hides the very step that decides the answer.
Fix: "would leave both $0.2$ and $-0.5$ negative. Drop only the smallest coordinate and recompute: over the top two,
$\tau = 0.1$, and $0.2 - 0.1 > 0$ keeps the middle one. In general, sort and take the largest $k$ with
$v_{(k)} > \tau_k = (\sum_{i \le k} v_{(i)} - 1)/k$."

## iq:iv1:optimisation:17  [severity: misleading]
Where: answer paragraph 1
Claim: "A step size that decreases over time, or reporting the best iterate seen, would fix it."
Problem: With the fixed step $0.3$, the best iterate is $0.1$ for ever, so reporting it does not make the run converge.
Paragraph 3 says so itself: a fixed step only gets within about one step. Tracking the best iterate is what you
combine with decaying steps, because the subgradient method is not a descent method. It is not an alternative to them.
Fix: "A step size that decreases over time fixes it; since the iterates need not decrease monotonically, one also reports
the best iterate seen."

## iq:iv1:optimisation:16  [severity: ambiguous]
Where: answer paragraph 1 (headline), question
Claim: "The constraint $|w| \le 2$ gives the same answer, and its multiplier is $0.5$, the same as $\lambda$."
Problem: The stem writes the constraint as $|w| \le r$. For that constraint, $g(w) = w - 2 \le 0$ on the active side,
stationarity $(w - 3) + \mu = 0$ gives $\mu = 1$ ($= \lambda r$). The value $0.5$ only holds for the form
$\tfrac12(w^2 - r^2) \le 0$, which the answer picks in paragraph 2. A candidate who answers 1 for the constraint as
written is right, but the headline marks them wrong.
Fix: Say in the headline that the multiplier depends on how the constraint is written: $\mu = \lambda = 0.5$ for
$\tfrac12(w^2 - 4) \le 0$ (the form that matches the $\tfrac{\lambda}{2}w^2$ penalty), and $\mu = \lambda r = 1$ for
$|w| - 2 \le 0$. Or change the stem to ask for the constraint $w^2 \le r^2$ / $\tfrac12 w^2 \le \tfrac12 r^2$.

## iq:iv1:optimisation:11  [severity: ambiguous]
Where: answer paragraph 1; \iqfollow
Claim: "With the Lagrangian $\|w\|^2 - \lambda(w^\top x - 1)$ the multiplier is $\lambda = 2/9$." / follow-up: "The solution moves to a vertex: all weight on one of the coordinates with value 2, giving $w = (0, 1/2, 0)$"
Problem: (1) The stem asks for the smallest Euclidean norm, and the multiplier's value depends on the objective chosen:
$\|w\|^2$ gives $2/9$, $\tfrac12\|w\|^2$ gives $1/9$ and $\|w\|$ gives $1/3$. The answer does state its convention, but a
candidate with a different one gets a different number and no sign that it is also right. (2) In the L1 follow-up, two
coordinates tie at $|x_i| = 2$. Every $w = (0, a, b)$ with $a, b \ge 0$, $a + b = 1/2$ has $\|w\|_1 = 1/2$, so the
minimiser is a whole edge, not a unique vertex.
Fix: (1) Add: "with $\tfrac12\|w\|^2$ it is $1/9$; the value depends on the scaling of the objective, its meaning (the
sensitivity) does not". (2) "Any $w$ with weight only on the two coordinates of value 2, $w_2 + w_3 = 1/2$, $w \ge 0$:
here the tie makes the solution set an edge. With a unique largest $|x_i|$ it would be a single vertex, which is the
sparsity effect."

## iq:iv1:optimisation:18  [severity: incomplete]
Where: \iqfollow; answer paragraphs 1 and 3
Claim: follow-up "Why does the condition number change along the valley?" answered with "at $(-1, 1)$ its large eigenvalue is again about 1000, but the direction of the valley turns" / "With the step $0.002$, the slow direction contracts by ..."
Problem: (1) The follow-up answer never says why the condition number changes. At $(-1, 1)$ the eigenvalues are exactly
those at $(1, 1)$: the test asserts this, and the answer's "again about 1000" says the same. On the valley floor
$y = x^2$, the Hessian is $\begin{pmatrix}2 + 800x^2 & -400x\\ -400x & 200\end{pmatrix}$, with determinant 400 for every
$x$ and trace $202 + 800x^2$. So the condition number is 100 at $(0, 0)$, about 402 at $x = 0.5$ and 2508 at
$x = \pm 1$ (my `opt.py`). That variation is the answer, and it is missing. (2) Paragraph 3 computes the slow-direction
contraction at the step $0.002$, but $2/1001.6 = 0.0019968$, so $0.002$ is just above the stability limit:
$|1 - 0.002 \times 1001.6| = 1.0032$.
Fix: (1) "On the valley floor the determinant stays 400 while the trace is $202 + 800x^2$, so the condition number rises
from 100 at the origin to about 2500 at $x = \pm 1$; the valley's direction turns too, so no fixed preconditioner fits
everywhere." (2) Use "a step just below $0.002$, say $0.00199$". The count stays about 17,000 (17,300 at the limit).

## iq:iv1:statistics:29  [severity: incomplete]
Where: answer paragraph 3; answer as a whole
Claim: "$\sigma^2\tau^2/(\sigma^2 + \tau^2) = 0.0021 \times 0.58 \approx 0.00122$: a reduction by the factor $0.42$."
Problem: (1) The error is multiplied by $0.58$, a reduction of 42 %. "A reduction by the factor 0.42" reads as
"multiplied by 0.42". (2) A key caveat an interviewer would expect is missing. The stem's $0.0021$ is the binomial variance
at $0.70$ ($0.7 \times 0.3/100$). A task measured at $0.85$ has sampling variance near
$0.85 \times 0.15/100 \approx 0.0013$, so with per-task variances it shrinks less:
$0.0029/(0.0029 + 0.0013) \approx 0.69$, giving about $0.80$ rather than $0.787$. The answer treats the noise as
equal across tasks without saying so.
Fix: (1) "an error 0.58 times as large, a reduction of 42 %". (2) Add a sentence: "This uses the common $\sigma^2$ the
stem gives; with binomial noise a task near $0.85$ is measured more precisely ($\approx 0.0013$) and shrinks a little
less, to about $0.80$."

## iq:iv1:optimisation:24  [severity: minor]
Where: answer paragraph 1
Claim: "any fixed step below $2/5 = 0.4$ is stable, and $1/5 = 0.2$ guarantees a decrease at every step."
Problem: For an $L$-smooth convex function, every step $\eta < 2/L$ guarantees a decrease at every step:
$f(w - \eta g) \le f(w) - \eta(1 - L\eta/2)\|g\|^2$. The step $1/L$ is the one that maximises that guaranteed decrease.
The sentence suggests that steps between $0.2$ and $0.4$ may not decrease the loss.
Fix: "any fixed step below $2/5 = 0.4$ decreases the loss at every step, and $1/5 = 0.2$ gives the largest guaranteed
decrease per step."

## iq:iv1:statistics:5  [severity: minor]
Where: answer paragraph 3
Claim: "Its excess kurtosis is $-1.2/12 = -0.1$, so its tails are thinner than normal throughout."
Problem: The kurtosis value is right, but "throughout" is false. A simulation of $4 \times 10^6$ sums (`st.py`) gives
$P(|S| > 1) = 0.3214$ against the normal $0.3173$, and $P(|S| > 1.5) = 0.1349$ against $0.1336$: the shoulders are
slightly heavier. The tails are thinner only from about 2 standard deviations out ($0.0447$ against $0.0455$ at 2,
$0.0020$ against $0.0027$ at 3).
Fix: "so its tails are thinner than normal beyond about two standard deviations".

## iq:iv1:statistics:21  [severity: minor]
Where: answer paragraph 4
Claim: "AIC charges 2 per parameter, so it prefers the larger model only if the log-likelihood rises by more than 2 ...; BIC charges $\frac12\ln n$ per parameter"
Problem: The two penalties are quoted on different scales. AIC's 2 per parameter is on the $-2\ell$ scale (1 per parameter
on the log-likelihood). BIC's $\tfrac12\ln n$ is on the log-likelihood scale ($\ln n$ on the $-2\ell$ scale). The
conclusions are right: a rise of more than 2 for AIC, and $2 \times 3.45 = 6.9 > 3.2$ for BIC. But a reader who takes
"2 per parameter" on the log-likelihood scale, as the BIC sentence invites, would want a rise above 4.
Fix: Quote both on the log-likelihood scale: "AIC charges 1 per parameter of log-likelihood, so the larger model needs a
rise of more than 2 ...; BIC charges $\tfrac12\ln n \approx 3.45$ per parameter, 6.9 for two, at $n = 1000$".

## iq:iv1:statistics:2  [severity: minor]
Where: \iqwrong
Claim: "comparing it with another model's $0.40$ on another 20 puzzles. The difference is half a standard error."
Problem: The relevant standard error is that of the difference of two independent rates,
$\sqrt{0.107^2 + 0.110^2} \approx 0.153$, so the gap of $0.05$ is about a third of a standard error. "Half" uses the
single-rate SE ($0.05/0.107 \approx 0.47$), the very mistake that statistics:10 warns against.
Fix: "The difference is about a third of its standard error ($0.05/0.15$)."

## iq:iv1:statistics:9  [severity: minor]
Where: \iqwrong
Claim: "Using twice the sample mean, $2\bar x$, which is unbiased but has a much larger variance"
Problem: $2\bar x$ is unbiased, so it answers "give an unbiased estimate" correctly. It is inefficient, not wrong. And
the stem gives only the maximum, so $\bar x$ cannot be computed from "the same data" at all, which is the stronger
reason not to use it.
Fix: "Using twice the sample mean, $2\bar x$: it is unbiased but cannot be computed from the maximum alone, and even with
the full sample its variance $\theta^2/(3n)$ is far above the $\theta^2/(n(n + 2))$ of $\frac{n + 1}{n}M$."

No finding: iq:iv1:optimisation:1, iq:iv1:optimisation:2, iq:iv1:optimisation:3, iq:iv1:optimisation:4, iq:iv1:optimisation:5, iq:iv1:optimisation:6, iq:iv1:optimisation:7, iq:iv1:optimisation:8, iq:iv1:optimisation:9, iq:iv1:optimisation:10, iq:iv1:optimisation:13, iq:iv1:optimisation:14, iq:iv1:optimisation:15, iq:iv1:optimisation:19, iq:iv1:optimisation:20, iq:iv1:optimisation:21, iq:iv1:optimisation:22, iq:iv1:optimisation:23, iq:iv1:information-theory:1, iq:iv1:information-theory:2, iq:iv1:information-theory:3, iq:iv1:information-theory:4, iq:iv1:information-theory:5, iq:iv1:information-theory:6, iq:iv1:information-theory:7, iq:iv1:information-theory:8, iq:iv1:information-theory:9, iq:iv1:information-theory:10, iq:iv1:information-theory:11, iq:iv1:information-theory:12, iq:iv1:information-theory:13, iq:iv1:information-theory:14, iq:iv1:information-theory:15, iq:iv1:information-theory:16, iq:iv1:information-theory:17, iq:iv1:information-theory:18, iq:iv1:information-theory:19, iq:iv1:information-theory:20, iq:iv1:statistics:1, iq:iv1:statistics:3, iq:iv1:statistics:4, iq:iv1:statistics:6, iq:iv1:statistics:7, iq:iv1:statistics:8, iq:iv1:statistics:10, iq:iv1:statistics:11, iq:iv1:statistics:12, iq:iv1:statistics:13, iq:iv1:statistics:15, iq:iv1:statistics:16, iq:iv1:statistics:17, iq:iv1:statistics:18, iq:iv1:statistics:19, iq:iv1:statistics:20, iq:iv1:statistics:22, iq:iv1:statistics:23, iq:iv1:statistics:24, iq:iv1:statistics:25, iq:iv1:statistics:26, iq:iv1:statistics:27, iq:iv1:statistics:28, iq:iv1:statistics:30
