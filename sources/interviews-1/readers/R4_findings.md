# R4 findings (chapters 11 Unsupervised, 12 Bayesian and Calibration, 13 Backprop and Autodiff, 14 Initialisation and Normalisation)
Read: 90 of 90 questions, in the shuffled order.

Checks were run with my own scripts in the scratch directory (`.venv/bin/python`, torch 2.14.0+cpu, numpy 2.2.6,
scipy 1.15.3, scikit-learn 1.7.2; one thread, under the memory cap). The four chapters' `test_solutions.py` pass
(90 passed). No web page was fetched.

## iq:iv1:initialisation-and-normalisation:18  [severity: wrong]
Where: answer paragraphs 1 and 2
Claim: "The expected initial loss is about $11.57$ nats ... about $0.75$ nats above the uniform prediction" and "Jensen's inequality puts the expectation of the logarithm slightly below that, and a simulation gives $11.57$."
Problem: The expected loss is $11.64$, and the gap to $11.57$ is Monte Carlo noise, not Jensen. With $V = 50\,000$ the
log-sum-exp is tightly concentrated: the relative s.d. of $\sum_j e^{z_j}$ is $\sqrt{(e^{2s^2} - e^{s^2})/V}/e^{s^2/2}
\approx 0.009$, so the Jensen correction is about $0.009^2/2 \approx 4 \times 10^{-5}$. The test
(`test_q18`) averages only 200 rows, and the $-z_y$ term then has standard error $1.28/\sqrt{200} = 0.09$. Separating the
two terms on the test's own seed: mean log-sum-exp $= 11.638$ (s.d. across rows $0.008$), mean $-z_0 = -0.071$. Ten more
draws of 200 rows give $11.57$, $11.64$, $11.78$, $11.73$, $11.71$, $11.60$, $11.71$, $11.61$, $11.71$, $11.54$, with
mean $11.66$.
Fix: "The expected initial loss is about $\ln V + s^2/2 = 11.64$ nats, against $\ln 50\,000 \approx 10.82$: about
$0.82$ nats above the uniform prediction. With $50\,000$ logits the log-sum-exp barely fluctuates, so the Jensen
correction is negligible (about $10^{-4}$)." In the test, compute the mean of `logsumexp` alone (the $-z_y$ term has
mean exactly 0), or use many more rows.

## iq:iv1:backprop-and-autodiff:17  [severity: wrong]
Where: answer paragraph 4 (and \iqwrong)
Claim: "Writing `w = w - lr * w.grad` instead, without the block, gives a new tensor that is not a leaf, so it never collects gradients: training silently stops."
Problem: It does not stop silently. On the next step `w.grad` is the non-leaf's `.grad`, which is `None`, so
`lr * w.grad` raises. Ran in torch 2.14 (loss $(3w)^2$, three steps of `loss.backward(); w = w - 0.1 * w.grad`): step 0
runs; step 1 raises `TypeError: unsupported operand type(s) for *: 'float' and 'NoneType'`, and reading `.grad` of a
non-leaf also gives a UserWarning. Each step also chains the new `w` onto the old graph.
Fix: "... gives a new tensor that is not a leaf. On the next step its `.grad` is `None`, with a warning, and the update
fails with a `TypeError`. The original parameter, which the optimiser or the model still holds, is never updated again."

## iq:iv1:initialisation-and-normalisation:8  [severity: misleading]
Where: answer paragraph 3
Claim: "the backward one decays the same way: ... the first layer's gradients are a millionth of the last's. Training such a network from this initialisation is close to impossible without normalisation."
Problem: This is true of the gradients with respect to the activations, not the weights. A weight gradient is the outer
product of the layer's input, of mean square $\sim 2^{-(\ell-1)}$, and the backward signal, of mean square
$\sim 2^{-(L-\ell)}$. Their product is $\sim 2^{-(L-1)}$ at every layer, so all the weight gradients have the same scale.
Torch check (20 layers, width 512, std $1/\sqrt{512}$, batch 256, random linear readout): the weight-gradient rms at
layers 1, 5, 9, 13 and 17 is $1.51$, $1.34$, $1.46$, $1.36$ and $1.31 \times 10^{-2}$. The activation-gradient rms goes
from $1.35 \times 10^{-3}$ to $0.35$. A reader would conclude that the early layers stop learning, which is not true here.
The network is also positively homogeneous: with no biases it is exactly the Kaiming network times $2^{-10}$. So the
problem is a uniformly tiny scale (and a tiny output), not depth-dependent vanishing. "Close to impossible" is too strong.
Fix: "The backward signal at the activations decays the same way, by about $2^{-19}$ in mean square from the last layer
to the first. The weight gradients, which multiply it by the shrinking forward signal, come out the same size at every
layer, but all tiny. The network is the Kaiming one scaled down by $2^{-10}$, and SGD at a normal learning rate barely
moves it."

## iq:iv1:initialisation-and-normalisation:25  [severity: misleading]
Where: answer paragraph 4
Claim: "Above 1, a non-zero fixed point appears, and the signal stabilises; too far above, the gradient's per-layer factor exceeds 1 and the network becomes chaotic. This is the reasoning behind initialising $\tanh$ networks with a gain slightly above 1, close to that boundary."
Problem: With no biases, which is the stem's setting, the order-to-chaos boundary is at weight variance exactly $1/n$.
For every gain above 1, $\chi_1 = \sigma_w^2\,\mathbb E[\tanh'(\sqrt{q^*}z)^2] > 1$ at the non-zero fixed point, so there
is no ordered window "above 1 but not too far". I computed $q^*$ and $\chi_1$ by Gauss–Hermite quadrature:
$\sigma_w^2 = 1.05$ gives $q^* = 0.025$, $\chi_1 = 1.0008$; $1.2$ gives $0.107$, $1.009$; $1.5$ gives $0.287$,
$1.041$; $2$ gives $0.618$, $1.106$; $(5/3)^2$ gives $1.178$, $1.210$. Near 1 the network is only marginally chaotic,
which is the edge-of-chaos argument. It is also worth saying that PyTorch's recommended gain for tanh is $5/3$, which is
not "slightly above 1".
Fix: "Above 1, a non-zero fixed point appears and the forward signal stabilises, but with no biases the gradient's
per-layer factor $\chi_1$ is then above 1 for every gain, only slightly near 1 ($1.0008$ at $\sigma_w^2 = 1.05$, $1.21$
at PyTorch's tanh gain $5/3$). Gain 1 is the boundary itself, and gains just above it keep both signals nearly steady
for many layers."

## iq:iv1:initialisation-and-normalisation:23  [severity: misleading]
Where: answer paragraphs 1 and 2
Claim: "from about $8$ down to $7 \times 10^{-18}$ ... the matrix is effectively of low rank, with a condition number around $10^{18}$."
Problem: The smallest value is a float64 artefact. An SVD cannot resolve singular values below about
$\sigma_{\max}\cdot\epsilon \approx 8 \times 2.2 \times 10^{-16} \approx 2 \times 10^{-15}$, so $7 \times 10^{-18}$ is
rounding noise. The true spread is far wider. The smallest Lyapunov exponent of $\mathcal N(0, 1/n)$ products is
$\tfrac12(\ln(2/n) + \psi(1/2)) \approx -3.41$ per layer at $n = 256$, so after 50 layers the smallest singular value
is about $e^{-170} \approx 10^{-74}$. A QR-stabilised product (accumulating $\log|R_{ii}|$) gives a smallest
$\log_{10}$ of $-72.2$ and a median of $-7.5$, which agrees with the SVD's median ($2.7 \times 10^{-8}$). The median
and largest values are fine. The minimum and the condition number are not properties of the matrix.
Fix: "from about 8 down to below what float64 can resolve (the SVD reports $7 \times 10^{-18}$, which is rounding
noise; the true smallest is near $10^{-74}$), with a median near $3 \times 10^{-8}$ ... numerically singular." Drop
"condition number around $10^{18}$", or call it a lower bound set by float64.

## iq:iv1:backprop-and-autodiff:22  [severity: incomplete]
Where: answer paragraph 1 (first part of the question)
Claim: "the central difference ... by about $h^2/6 \approx 1.7 \times 10^{-9}$"
Problem: That is the truncation error only. It is the total error only in float64. The question then turns to float32,
and there, at $h = 10^{-4}$, rounding dominates both differences by orders of magnitude. Run:
float32 one-sided error $1.66 \times 10^{-4}$, central error $1.66 \times 10^{-4}$; float64 one-sided error
$5.00 \times 10^{-5}$, central error $1.67 \times 10^{-9}$. A reader may take the $1.7 \times 10^{-9}$ to hold for
whatever precision the check runs in.
Fix: Add: "These are truncation errors, the whole error in float64. In float32 at $h = 10^{-4}$ rounding adds about
$\epsilon/h \approx 10^{-3}$, and both differences came out about $1.7 \times 10^{-4}$ off."

## iq:iv1:initialisation-and-normalisation:23  [severity: minor]
Where: \iqfollow
Claim: "Random and far from 1 in general; the seeded run gave about $0.53$, and repeated inputs give a wide spread."
Problem: For a fixed input, each Gaussian layer multiplies the squared norm by an independent $\chi^2_{256}/256$, so
$\ln(\|Px\|/\|x\|)$ has mean $\approx -0.10$ and s.d. $\approx \sqrt{50 \times 2/256}/2 = 0.31$. In 2000 simulated
inputs the 5/25/50/75/95 % quantiles are $0.55$, $0.74$, $0.91$, $1.11$ and $1.50$. So the ratio is typically within a
factor of 1.5 of 1, and $0.53$ is near the low tail. That is the interesting contrast with the singular values: the
norm of a random input is roughly kept, because it lands on the few amplified directions.
Fix: "Of order 1 but random: the log of the ratio has standard deviation about $0.3$, so most inputs come out between
about $0.55$ and $1.5$ times their norm (the seeded one, $0.53$). The norm is kept roughly because the output lies almost
entirely along the few large singular directions."

## iq:iv1:unsupervised:15  [severity: minor]
Where: answer paragraph 2
Claim: "With a gap of 1, that is $0.03$ radians, about $1.8°$, which the simulation confirms."
Problem: The agreement comes from two errors that cancel. With variances 2 and 1, the sampled off-diagonal entry has
s.d. $\sqrt{\sigma_1^2\sigma_2^2/n} = \sqrt{2/1000} = 0.045$, not $0.03$. So the typical (rms) angle is about $2.6°$,
and the simulation's figure is a median: the median of $|N(0, 2.6°)|$ is $0.674 \times 2.6° \approx 1.7°$. My rerun
(500 data sets, seed 0) gave medians of $37.7°$ and $1.71°$, matching the answer's simulation numbers.
Fix: "With variances 2 and 1 the off-diagonal entry has standard deviation $\sqrt{2/1000} \approx 0.045$, so the angle is
typically about $0.045$ radians, $2.6°$ rms, with a median of $0.67 \times 2.6° \approx 1.7°$, as simulated."

## iq:iv1:bayesian-and-calibration:13  [severity: minor]
Where: answer paragraph 1
Claim: "its accuracy rises only half as fast as its confidence"
Problem: The fitted slope, stated in the next paragraph, is $0.4$: accuracy rises $0.12$ while confidence rises $0.3$.
That is less than half as fast, and "half" contradicts the $0.4$ given a few lines later.
Fix: "its accuracy rises only $0.4$ times as fast as its confidence."

## iq:iv1:bayesian-and-calibration:17  [severity: minor]
Where: \iqfollow
Claim: "its maximiser maps through the transformation, $\hat\theta = \ln(0.7/0.3)$."
Problem: This stem gives only the posterior $\mathrm{Beta}(9, 5)$, not the data or the prior. The value $0.7$ assumes
question 1's $\mathrm{Beta}(2, 2)$ prior with 7 of 10. Under a uniform prior the same posterior comes from 8 of 12, with an
MLE of $2/3$. A reader of this question alone cannot get $0.7$.
Fix: "... maps through the transformation: with question 1's data (7 of 10), $\hat\theta = \ln(0.7/0.3)$." Or state the
data in the stem.

## iq:iv1:bayesian-and-calibration:7  [severity: minor]
Where: answer paragraph 2
Claim: "so the three are ordered mode, median, mean, as in any right-skewed distribution."
Problem: The mode ≤ median ≤ mean order is not a general property of right-skewed distributions. It fails for some
discrete and some multimodal ones, a known textbook fallacy. It does hold for the beta with $1 < a < b$, which is all
that is needed here.
Fix: "so the three are ordered mode, median, mean, as for any beta distribution with $1 < a < b$."

## iq:iv1:bayesian-and-calibration:18  [severity: minor]
Where: answer paragraph 2
Claim: "a Cholesky factorisation, which costs $n^3/3$ multiply-adds"
Problem: Cholesky costs about $n^3/3$ floating-point operations, counting additions and multiplications separately,
which is about $n^3/6$ multiply-adds. The first paragraph's "$n^3/3 \approx 2.7 \times 10^{12}$ floating-point
operations" is right. Paragraph 2 then calls the same count multiply-adds, a factor of 2 off.
Fix: "which costs about $n^3/3$ floating-point operations".

## iq:iv1:initialisation-and-normalisation:9  [severity: minor]
Where: answer paragraph 3
Claim: "the factors of the two layers multiply to $0.4 \times 1.6 = 0.64$ forward and backward alike, so the distortions do not compound in opposite directions."
Problem: The arithmetic is right, but the framing suggests Xavier is benign in an expand-and-contract block. It
loses a factor $0.64$ in both directions per block, which compounds to $0.64^L$ over $L$ blocks. The follow-up then shows
that fan-in on each layer is exact forward and cancels backward ($4 \times 1/4$) over the block. Fan-in is strictly better
here, and the paragraph hides that.
Fix: "... multiply to $0.64$ forward and backward alike: both signals shrink by $0.64$ per block, which compounds with
depth, whereas fan-in on each layer keeps the forward signal exact and the backward one exact over the block."

## iq:iv1:initialisation-and-normalisation:15  [severity: minor]
Where: \iqwrong
Claim: "Freezing the statistics in training mode and assuming evaluation mode uses the same numbers. It does only if the running statistics are not updated by the training passes."
Problem: As written it says almost nothing: if the statistics are frozen, they are by definition not updated. The
classic mistake this points at is different. People "freeze" batch norm by setting `requires_grad=False` on $\gamma$
and $\beta$ and leave the module in training mode. It then still normalises with batch statistics and still updates its
running averages, so evaluation uses statistics that changed during fine-tuning.
Fix: "Freezing a batch norm by turning off gradients for its scale and shift. In training mode it still uses batch
statistics and still updates its running averages; only putting the module in evaluation mode freezes the statistics."

## iq:iv1:initialisation-and-normalisation:24  [severity: minor]
Where: answer paragraph 3
Claim: "the factor is slightly below 1 at each layer, so the gradient fades by a few hundredths over 20 layers."
Problem: The measured ratio is $0.043$: the gradient fades *to* a few hundredths, a factor of about 23. "By a few
hundredths" reads as a loss of about 3 %. The mechanism is also polynomial: per-layer factor
$\approx 1 - 2q_\ell \approx 1 - 1/\ell$, so the ratio is about $1/L$.
Fix: "so the gradient fades to a few hundredths over 20 layers ($0.043$): the per-layer factor is about $1 - 1/\ell$, so
the ratio falls roughly like one over the depth."

No finding: iq:iv1:bayesian-and-calibration:19, iq:iv1:initialisation-and-normalisation:14, iq:iv1:backprop-and-autodiff:25, iq:iv1:initialisation-and-normalisation:4, iq:iv1:unsupervised:11, iq:iv1:backprop-and-autodiff:21, iq:iv1:unsupervised:5, iq:iv1:bayesian-and-calibration:20, iq:iv1:bayesian-and-calibration:10, iq:iv1:initialisation-and-normalisation:13, iq:iv1:bayesian-and-calibration:6, iq:iv1:unsupervised:3, iq:iv1:unsupervised:18, iq:iv1:initialisation-and-normalisation:2, iq:iv1:initialisation-and-normalisation:17, iq:iv1:initialisation-and-normalisation:5, iq:iv1:unsupervised:12, iq:iv1:backprop-and-autodiff:16, iq:iv1:backprop-and-autodiff:7, iq:iv1:bayesian-and-calibration:5, iq:iv1:backprop-and-autodiff:19, iq:iv1:bayesian-and-calibration:14, iq:iv1:unsupervised:4, iq:iv1:unsupervised:1, iq:iv1:backprop-and-autodiff:2, iq:iv1:unsupervised:2, iq:iv1:bayesian-and-calibration:3, iq:iv1:initialisation-and-normalisation:12, iq:iv1:backprop-and-autodiff:15, iq:iv1:bayesian-and-calibration:4, iq:iv1:bayesian-and-calibration:11, iq:iv1:backprop-and-autodiff:23, iq:iv1:backprop-and-autodiff:14, iq:iv1:backprop-and-autodiff:4, iq:iv1:initialisation-and-normalisation:1, iq:iv1:initialisation-and-normalisation:20, iq:iv1:unsupervised:8, iq:iv1:backprop-and-autodiff:3, iq:iv1:backprop-and-autodiff:13, iq:iv1:backprop-and-autodiff:9, iq:iv1:unsupervised:10, iq:iv1:backprop-and-autodiff:24, iq:iv1:initialisation-and-normalisation:19, iq:iv1:initialisation-and-normalisation:16, iq:iv1:initialisation-and-normalisation:22, iq:iv1:unsupervised:16, iq:iv1:backprop-and-autodiff:11, iq:iv1:unsupervised:9, iq:iv1:bayesian-and-calibration:1, iq:iv1:backprop-and-autodiff:5, iq:iv1:bayesian-and-calibration:16, iq:iv1:initialisation-and-normalisation:6, iq:iv1:bayesian-and-calibration:12, iq:iv1:backprop-and-autodiff:8, iq:iv1:unsupervised:20, iq:iv1:backprop-and-autodiff:12, iq:iv1:backprop-and-autodiff:10, iq:iv1:bayesian-and-calibration:15, iq:iv1:initialisation-and-normalisation:3, iq:iv1:unsupervised:13, iq:iv1:initialisation-and-normalisation:11, iq:iv1:initialisation-and-normalisation:10, iq:iv1:bayesian-and-calibration:8, iq:iv1:unsupervised:14, iq:iv1:initialisation-and-normalisation:7, iq:iv1:backprop-and-autodiff:20, iq:iv1:backprop-and-autodiff:18, iq:iv1:unsupervised:19, iq:iv1:initialisation-and-normalisation:21, iq:iv1:unsupervised:17, iq:iv1:unsupervised:7, iq:iv1:backprop-and-autodiff:1, iq:iv1:bayesian-and-calibration:9, iq:iv1:unsupervised:6, iq:iv1:backprop-and-autodiff:6, iq:iv1:bayesian-and-calibration:2
