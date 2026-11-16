# R1 findings (chapters 2 Linear Algebra, 3 Calculus and Matrix Calculus, 4 Probability)
Read: 90 of 90 questions, in the shuffled order.

Checks were run with my own scripts in the scratch directory (`.venv/bin/python`, torch 2.14.0+cpu, numpy 2.2.6,
scipy). No web page was fetched.

## iq:iv1:calculus-and-matrix-calculus:17  [severity: wrong]
Where: answer paragraph 4
Claim: "started slightly off the line $x = -y$, it leaves along the negative-curvature direction"
Problem: The line $x = -y$ is the negative-curvature eigendirection $(1, -1)$ itself. Gradient descent is
$x_{k+1} = (I - \eta H)x_k$: the component along $(1, 1)$ (eigenvalue 6) shrinks by $1 - 6\eta$, and the component along
$(1, -1)$ (eigenvalue $-2$) grows by $1 + 2\eta$. So the start that converges to the saddle is the line $x = y$ (the
stable manifold). A start *on* $x = -y$ escapes too, fastest of all.
Fix: "started anywhere off the line $x = y$, it leaves along the negative-curvature direction $(1, -1)$, its component
there growing by $1 + 2\eta$ per step."

## iq:iv1:probability:5  [severity: wrong]
Where: answer paragraph 3
Claim: "The last stage, waiting for the one missing face, costs 6 rolls on average, as much as the first three stages together."
Problem: The first three stages cost $6/6 + 6/5 + 6/4 = 3.7$ rolls, not 6. The first four cost $3.7 + 2 = 5.7$.
Fix: "costs 6 rolls on average, more than the first four stages together (5.7)."

## iq:iv1:probability:31  [severity: incomplete]
Where: answer paragraphs 1 and 3 (against the question)
Claim: "If copies come in clusters of ten near-identical documents, but the share of copied documents is still 0.1\,\%, the number does not change."
Problem: The stem asks two things: how many checks give a 95 % chance, and what you can say after 1000 checks find
nothing. It says nothing about clusters. The summary paragraph, and the whole of paragraph 3, answer a clustering
question that is not asked. That looks like a leftover from an older stem. The question's actual second part is
answered only in the `\iqfollow` (the 0.3 % upper bound) and, partly, in the `\iqwrong` (the 37 % chance of missing).
A reader checking the summary finds no answer to the second part. The numbers are correct: 2994.2, so 2995;
$1 - 0.05^{1/1000} = 0.00299$; $0.999^{1000} = 0.368$.
Fix: Replace the summary's second sentence with the answer to part 2: "With 1000 checks and none found, a 95 %
upper bound on the share is about $3/1000 = 0.3\,\%$ (rule of three). A true share of 0.1 % gives zero hits 37 % of
the time, so the clean result does not rule it out." Then either drop the clustering paragraph or add the clustering
case to the stem. The follow-up then needs a new question, or can stay as a cross-check.

## iq:iv1:calculus-and-matrix-calculus:21  [severity: incomplete]
Where: answer paragraph 4 (Newton's method)
Claim: "the curvature, which vanishes along with $1 - p$, gives Newton's method nothing to stand on"
Problem: The question asks what this means for Newton's method, and the answer stays vague. It also suggests the wrong
failure. Here the gradient and the curvature vanish at the same rate, so the Newton step $-g/H = (1 - p)/(p(1 - p)) = 1/p$
stays about 1. Newton never blows up. It climbs about one unit of $w$ per iteration forever and never converges, which
is linear growth, much faster than gradient descent's log growth. In float64, once $w \gtrsim 37$, $\sigma(w)$ rounds to
1, so $g$ and $H$ are both exactly 0 and a naive step is $0/0 = $ nan. In several dimensions the Hessian
$X^{\mathsf T}SX$ becomes numerically singular, and IRLS solvers stop with a perfect-separation warning.
Fix: "For Newton, the step $-g/H = 1/p \approx 1$: the iterates march off to infinity about one unit per step and never
converge. Once $1 - p$ underflows, $g$ and $H$ are both 0 and the step is nan. In several dimensions $X^{\mathsf T}SX$
becomes numerically singular. Solvers detect separation, or add an L2 penalty."

## iq:iv1:probability:24  [severity: misleading]
Where: `\iqwrong`, and answer paragraph 3
Claim: "Using a proposal that is too wide or too far, such as a normal at 8. ... the variance can be worse than plain Monte Carlo's." / "their weights are all small and similar"
Problem: (1) For a shifted unit normal at $\mu$, one weighted sample has second moment $e^{\mu^2}P(Z > 4 + \mu)$. The
relative variance per sample is 4.51 at $\mu = 4$, 31.8 at $\mu = 6$ and $1.10 \times 10^{4}$ at $\mu = 8$. Plain Monte
Carlo gives $(1 - p)/p = 3.16 \times 10^{4}$. So the named example, a normal at 8, is about 2400 times worse than the
proposal at 4 but still about 3 times *better* than plain Monte Carlo. Plain is beaten up to $\mu \approx 8.6$, and at
$\mu = 9$ the ratio is $9.2 \times 10^5$. "Too wide" is also not the classic danger. A wider proposal is the safe,
defensive choice. The danger is a proposal whose tail is lighter than the target's over the event (too narrow), whose
weights can have infinite variance. (2) Over the event, $w = e^{8 - 4x}$ changes by a factor $e^4 \approx 55$ between
$x = 4$ and $x = 5$, so the weights are bounded (by $e^{-8}$) but not "similar".
Fix: Use a normal at 9 or more as the example, or say "a normal at 8 already has 2400 times the variance of the one at
4". Replace "too wide" with "too narrow (lighter tails than the target)". In paragraph 3, say "their weights are all
below $e^{-8}$" instead of "small and similar".

## iq:iv1:probability:17  [severity: misleading]
Where: `\iqwrong`
Claim: "Expecting cosines near $\frac12$ ``on average'', as for random vectors in two dimensions."
Problem: In two dimensions the cosine of a uniform angle has mean 0, and its absolute value has mean
$2/\pi \approx 0.637$. A simulation of $10^6$ angles gives 0.0005 and 0.6366. Nothing about random 2-D vectors gives
$\frac12$, so the wrong answer is attributed to a fact that is itself false.
Fix: "Expecting the typical $|\cos|$ to be large, about $2/\pi \approx 0.64$ as for random directions in the plane.
Dimension changes the picture completely."

## iq:iv1:calculus-and-matrix-calculus:3  [severity: misleading]
Where: `\iqwrong`
Claim: "Using the first term only, $\log(1.1) \approx 0.1$, and then claiming an error of order $x^2$ while stating it as $x$. Say which terms you kept."
Problem: With the first term only, the error really is of order $x^2$ ($x^2/2 = 0.005$; true error $0.0047$), so the
described claim is not wrong. "While stating it as $x$" has no clear meaning. A reader cannot tell what the mistake is.
Fix: Name a real classic error. For example: "Taking the error to be exactly the next term, $3.33 \times 10^{-4}$. The
first omitted term gives the order and the sign, and the following term, $-x^4/4$, still shifts it by 8 %." Or:
"Using $\log_{10}$, which gives $0.0414$: in machine learning, $\log$ is natural."

## iq:iv1:linear-algebra:27  [severity: minor]
Where: `\iqwrong`
Claim: "Taking the square roots of the eigenvalues of $A$ itself, 3 and 5."
Problem: The eigenvalues of the triangular $A$ are 3 and 5. The classic mistake is to give 3 and 5 as the singular
values, not to take their square roots ($\sqrt3, \sqrt5$). As written, the sentence reads as if the wrong answer were
$\sqrt3$ and $\sqrt5$, or as if 3 and 5 were the square roots.
Fix: "Giving the eigenvalues of $A$ itself, 3 and 5, as its singular values."

## iq:iv1:calculus-and-matrix-calculus:15  [severity: minor]
Where: `\iqwrong`
Claim: "below about $10^{-8}$ in float64 the check fails everywhere"
Problem: At $h = 10^{-8}$ the central-difference rounding error on a loss of order 1 is about
$\varepsilon|f|/h \approx 2 \times 10^{-8}$. That passes the usual tolerances: `torch.autograd.gradcheck` uses
atol $10^{-5}$ and rtol $10^{-3}$, and hand-written checks typically use $10^{-5}$ to $10^{-7}$. The error is worse than
at the optimum, $h \approx \varepsilon^{1/3} \approx 6 \times 10^{-6}$, but it is not failing everywhere. A check fails
everywhere only around $h \lesssim 10^{-11}$ to $10^{-12}$.
Fix: "and below about $10^{-8}$ the rounding error, about $10^{-16}/h$, overtakes the truncation error and grows as $h$
shrinks, until the check fails everywhere."

## iq:iv1:linear-algebra:22  [severity: minor]
Where: answer paragraph 4 (parenthesis)
Claim: "(Adam's very first step is the sign of the gradient, which is still rank 1.)"
Problem: This holds for a single-example gradient: $\operatorname{sign}(gx^{\mathsf T}) = \operatorname{sign}(g)\operatorname{sign}(x)^{\mathsf T}$.
But the paragraph sits after the batch case. For a batch of 32, the sign of a rank-32 matrix $G^{\mathsf T}X$ is
generally full rank. A reader may carry the rank-1 claim over to the realistic batch step.
Fix: "(For a single example, Adam's first step, the sign of $gx^{\mathsf T}$, is still rank 1; for a batch, the sign of a
rank-32 matrix is generally full rank.)"

No finding: iq:iv1:calculus-and-matrix-calculus:18, iq:iv1:linear-algebra:2, iq:iv1:calculus-and-matrix-calculus:2,
iq:iv1:probability:14, iq:iv1:probability:22, iq:iv1:linear-algebra:15, iq:iv1:calculus-and-matrix-calculus:13,
iq:iv1:probability:29, iq:iv1:calculus-and-matrix-calculus:24, iq:iv1:probability:18, iq:iv1:probability:7,
iq:iv1:probability:21, iq:iv1:linear-algebra:17, iq:iv1:probability:2, iq:iv1:linear-algebra:19,
iq:iv1:linear-algebra:30, iq:iv1:linear-algebra:5, iq:iv1:probability:1, iq:iv1:calculus-and-matrix-calculus:23,
iq:iv1:calculus-and-matrix-calculus:25, iq:iv1:probability:16, iq:iv1:calculus-and-matrix-calculus:7,
iq:iv1:linear-algebra:26, iq:iv1:linear-algebra:9, iq:iv1:calculus-and-matrix-calculus:22, iq:iv1:linear-algebra:10,
iq:iv1:probability:34, iq:iv1:calculus-and-matrix-calculus:4, iq:iv1:linear-algebra:16, iq:iv1:linear-algebra:8,
iq:iv1:probability:4, iq:iv1:probability:10, iq:iv1:calculus-and-matrix-calculus:8, iq:iv1:linear-algebra:29,
iq:iv1:calculus-and-matrix-calculus:12, iq:iv1:probability:27, iq:iv1:linear-algebra:7, iq:iv1:linear-algebra:14,
iq:iv1:probability:25, iq:iv1:probability:28, iq:iv1:probability:35, iq:iv1:calculus-and-matrix-calculus:19,
iq:iv1:calculus-and-matrix-calculus:20, iq:iv1:probability:19, iq:iv1:calculus-and-matrix-calculus:6,
iq:iv1:probability:8, iq:iv1:linear-algebra:1, iq:iv1:linear-algebra:28, iq:iv1:calculus-and-matrix-calculus:10,
iq:iv1:linear-algebra:3, iq:iv1:calculus-and-matrix-calculus:5, iq:iv1:linear-algebra:12,
iq:iv1:calculus-and-matrix-calculus:11, iq:iv1:probability:33, iq:iv1:probability:20, iq:iv1:linear-algebra:18,
iq:iv1:probability:13, iq:iv1:calculus-and-matrix-calculus:14, iq:iv1:probability:11, iq:iv1:probability:32,
iq:iv1:probability:9, iq:iv1:probability:15, iq:iv1:linear-algebra:11, iq:iv1:linear-algebra:20,
iq:iv1:linear-algebra:24, iq:iv1:probability:12, iq:iv1:calculus-and-matrix-calculus:1, iq:iv1:linear-algebra:6,
iq:iv1:linear-algebra:13, iq:iv1:linear-algebra:25, iq:iv1:probability:26, iq:iv1:probability:3,
iq:iv1:linear-algebra:23, iq:iv1:calculus-and-matrix-calculus:16, iq:iv1:linear-algebra:21, iq:iv1:probability:23,
iq:iv1:probability:30, iq:iv1:probability:6, iq:iv1:linear-algebra:4, iq:iv1:calculus-and-matrix-calculus:9
