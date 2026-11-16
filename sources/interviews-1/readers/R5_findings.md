# R5 findings (chapters 15 Optimisers and Schedules, 16 Regularisation, 17 CNNs and RNNs, 18 Attention)
Read: 90 of 90 questions, in the shuffled order.

Checks were run with `.venv/bin/python` (torch 2.14.0+cpu, numpy 2.2.6), one thread, from scratch scripts outside the repo.

## iq:iv1:optimisers-and-schedules:11  [severity: wrong]
Where: answer paragraph 1 (and the end of paragraph 2)
Claim: "Adam's response to a single spike far larger than the history is bounded by $(1 - \beta_1)/\sqrt{1 - \beta_2} = 0.1/\sqrt{0.001} \approx 3.16$."
Problem: 3.16 is the limit as the spike goes to infinity. It is not a bound. The same paragraph computes 3.19 for a spike of 1000, which is above the stated "bound". For this history (both moments at 1), the update after a spike $G$ is $f(G) = (0.9 + 0.1G)/\sqrt{0.999 + 0.001G^2}$. Maximising it numerically gives a peak of 3.29 at $G \approx 111$, and $f(1000) = 3.19$. The update falls back towards 3.16 only as $G \to \infty$. Over an arbitrary history, the true worst case (Cauchy–Schwarz) is $\frac{1 - \beta_1}{\sqrt{1 - \beta_2}} / \sqrt{1 - \beta_1^2/\beta_2} \approx 7.3$. The third part of the stem ("What bounds Adam's response") is therefore answered with a false statement.
Fix: "As the spike grows, the update tends to $(1 - \beta_1)/\sqrt{1 - \beta_2} \approx 3.16$, whatever its size. With this history it never exceeds about 3.3 (the peak is at a spike of about 111). The ratio of a tenth of the spike to the square root of a thousandth of its square is what caps it." Alternatively, call 3.16 "the limit" and not "the bound".

## iq:iv1:cnns-and-rnns:17  [severity: wrong]
Where: \iqfollow 1
Claim: "About $1.7 \times 10^{-4}$, six times $0.9^{100}$ because $W$ is not normal"
Problem: The factor of 6 comes mostly from the readout vector, not from non-normality. The test's readout `ro` has standard-normal entries in 64 dimensions, so its norm is 8.85 for seed 0. I re-ran the test's `rnn_grad` with the readout normalised to unit norm: the linear gradient at $\rho = 0.9$, $T = 100$ is $0.71 \times 0.9^{100}$, not $6 \times 0.9^{100}$. Seeds 1 and 2 give 3.1 and 1.5 times $0.9^{100}$ with the raw readout, and 0.36 and 0.17 times with a unit readout. So the "six" is neither stable nor caused by non-normality. The main answer has the same unstated dependence: every gradient norm quoted scales with the readout's norm, and the stem does not say what the readout is.
Fix: In the stem or the first paragraph, state that the readout has standard-normal entries (norm about 8). Follow-up: "About $1.7 \times 10^{-4}$. That is six times $0.9^{100}$ mostly because the readout's norm is about 9; with a unit readout it is about $0.7 \times 0.9^{100}$. Either way it is far larger than the $\tanh$ network's."

## iq:iv1:optimisers-and-schedules:15  [severity: misleading]
Where: answer paragraphs 1–2
Claim: "it takes about 22 steps for the old part to fall below a tenth"
Problem: The measure answers a different question from "how fast does the step size follow the cut". Under a constant gradient, the old velocity is $10\eta g$ and the new steady step is $\eta g$. So after $k$ steps the step is $\eta g\,(1 + 9 \times 0.9^k)$. Once the old part has fallen to a tenth of itself, at $k = 22$, it still equals the whole new step: the step is 1.89 times its new value. The step comes within 10 % of its new value only at $k = 43$. A reader would conclude the cut is applied after about 22 steps, when the step is then still twice too large.
Fix: "The excess decays by $0.9$ per step, a time constant of 10 steps. After 22 steps the step is still about twice its new size, and it is within 10 % of it only after about 43 steps."

## iq:iv1:cnns-and-rnns:16  [severity: ambiguous]
Where: question
Claim: "On a constant input, what values does the output take"
Problem: The answer (and the test) assume a kernel of ones. The stem never says so. For a general kernel $(w_0, w_1, w_2)$ the interior alternates between $w_1$ and $w_0 + w_2$. For example, `conv_transpose1d` on ones with the kernel (0.2, 0.5, 0.3), stride 2 and padding 1 gives a constant 0.5: no checkerboard at all.
Fix: Add "with a kernel of ones" to the stem. Or answer in general: "it alternates between $w_1$ and $w_0 + w_2$, which differ for almost every kernel; with ones, 1 and 2".

## iq:iv1:attention:16  [severity: minor]
Where: answer paragraph 1
Claim: "42\,\% of the rows put more than $0.9$ on a single key" (with no scale); also "mean entropy falls to $0.69$ nats"
Problem: These numbers come from one seed, and they are at the top of their spread. I re-ran the same setup (256 standard-normal queries and keys of width 64, no scale) with seeds 0–4. The share of rows above 0.9 was 42, 37, 41, 29 and 39 %, and the mean entropy 0.69, 0.71, 0.70, 0.80 and 0.73 nats. The scaled numbers (5.04 nats, 0.046) are stable.
Fix: "about 40 % (29–42 % over seeds)", "mean entropy about 0.7 nats".

## iq:iv1:attention:21  [severity: minor]
Where: answer paragraph 1
Claim: "median $0.21$ without it, but 14\,\% of the unscaled rows have norms below $0.01$"
Problem: These are single-seed numbers. Over seeds 0–4 the unscaled median spectral norm was 0.215, 0.233, 0.204, 0.270 and 0.228, and the share below 0.01 was 14.5, 11.3, 12.5, 10.2 and 12.9 %. The scaled median, 0.036–0.038, is stable.
Fix: "median about 0.2, and 10–15 % of the unscaled rows below 0.01".

## iq:iv1:attention:13  [severity: minor]
Where: \iqfollow 1
Claim: "What ratio for a prompt of 1000 tokens followed by 1000 generated ones" / "About $(1001 + 2000) \times 1000/2 \approx 1.5 \times 10^6$ projections, against 2000."
Problem: The follow-up asks for a ratio, and the answer gives the two counts but never the ratio.
Fix: Append ": a ratio of about 750."

## iq:iv1:attention:18  [severity: minor]
Where: answer paragraph 3
Claim: "every one of the 50 steps would recompute $4.2 \times 10^8$ FLOPs, twenty times the score products of the whole output"
Problem: $4.2 \times 10^8 / 2.0 \times 10^7 \approx 20$ compares one step's recomputation with the score product $QK^{\mathsf T}$ alone. The answer itself says the weighted sum of values costs "the same again". So against the two "score products" (plural) it is $4.2 \times 10^8 / 4.1 \times 10^7 \approx 10$.
Fix: "twenty times the whole output's $QK^{\mathsf T}$ product, ten times both attention products".

## iq:iv1:optimisers-and-schedules:1  [severity: minor]
Where: \iqwrong
Claim: "Taking the window to be $\beta/(1 - \beta)$ and $1/\beta$ interchangeably"
Problem: $1/\beta$ is about 1 for $\beta = 0.999$, and no one would mistake it for a window. This looks like a typo for $1/(1 - \beta)$. Even then, swapping $\beta/(1 - \beta)$ for $1/(1 - \beta)$ is not a real error: they differ by 1 step, and the answer itself calls the window "about" $1/(1 - \beta)$.
Fix: Keep only the half-life/window confusion: "Confusing the half-life with the window. For $\beta = 0.999$, the window is 1000 and the half-life 693."

## iq:iv1:optimisers-and-schedules:16  [severity: minor]
Where: answer paragraph 3
Claim: "a decay that grows with the step, such as $\min(0.999, (1 + t)/(10 + t))$, which behaves like a plain mean at first"
Problem: A plain mean needs the decay $t/(t + 1)$. The schedule $(1 + t)/(10 + t)$ is much smaller at first: 0.1 at $t = 0$, 0.18 at $t = 1$ and 0.55 at $t = 10$, where a plain mean would use 0, 0.5 and 0.91. Its window is about $(10 + t)/9$ steps, roughly the last ninth of the run. So it is a short, growing window, not a plain mean.
Fix: "which averages over a window that grows with the step, about a ninth of the steps so far, before settling at 0.999". Or cite $t/(t + 1)$ for a true running mean.

## iq:iv1:optimisers-and-schedules:3  [severity: minor]
Where: answer paragraph 3
Claim: "The rate halves in the first half of the run ... most of the annealing happens in the second half"
Problem: In absolute terms the cosine is symmetric: it drops by $1.35 \times 10^{-4}$ in each half. The statement is true only in relative (log) terms: a factor of 1.8 in the first half against 5.5 in the second. A reader will likely read it as absolute.
Fix: "In absolute terms each half removes the same $1.35 \times 10^{-4}$. In relative terms the second half does most of it, a factor of 5.5 against 1.8."

## iq:iv1:cnns-and-rnns:12  [severity: minor]
Where: answer paragraph 3
Claim: "a block with the same input and output width and the same receptive field as a $3 \times 3$ layer costs about the same as one full $3 \times 3$ layer at a quarter of the width"
Problem: One $3 \times 3$ layer of 64 channels has 36,864 weights, and the bottleneck has 69,632, 1.9 times as many. The two $1 \times 1$ layers are almost half of the block, as the answer's own \iqwrong stresses.
Fix: "costs about twice one full $3 \times 3$ layer at a quarter of the width, and 17 times less than two at full width."

## iq:iv1:cnns-and-rnns:7  [severity: minor]
Where: \iqwrong
Claim: "Multiplying the kernel size by the largest dilation and answering 25 for the first stack"
Problem: Kernel size times largest dilation is $3 \times 8 = 24$, not 25. The single dilated kernel's span would be $2 \times 8 + 1 = 17$. The arithmetic of the "classic wrong answer" does not match its description.
Fix: "answering 24", or "taking the span of the last layer alone, $2 \times 8 + 1 = 17$".

No finding: iq:iv1:attention:19, iq:iv1:regularisation:3, iq:iv1:attention:12, iq:iv1:attention:25, iq:iv1:optimisers-and-schedules:20, iq:iv1:cnns-and-rnns:1, iq:iv1:cnns-and-rnns:5, iq:iv1:regularisation:8, iq:iv1:attention:20, iq:iv1:attention:7, iq:iv1:regularisation:2, iq:iv1:attention:5, iq:iv1:optimisers-and-schedules:22, iq:iv1:cnns-and-rnns:19, iq:iv1:attention:6, iq:iv1:attention:11, iq:iv1:attention:10, iq:iv1:optimisers-and-schedules:25, iq:iv1:regularisation:10, iq:iv1:regularisation:6, iq:iv1:cnns-and-rnns:2, iq:iv1:optimisers-and-schedules:6, iq:iv1:optimisers-and-schedules:5, iq:iv1:cnns-and-rnns:6, iq:iv1:optimisers-and-schedules:19, iq:iv1:optimisers-and-schedules:23, iq:iv1:regularisation:5, iq:iv1:cnns-and-rnns:10, iq:iv1:attention:30, iq:iv1:cnns-and-rnns:11, iq:iv1:optimisers-and-schedules:17, iq:iv1:optimisers-and-schedules:14, iq:iv1:optimisers-and-schedules:10, iq:iv1:regularisation:12, iq:iv1:cnns-and-rnns:9, iq:iv1:regularisation:1, iq:iv1:attention:9, iq:iv1:attention:17, iq:iv1:attention:28, iq:iv1:regularisation:4, iq:iv1:attention:27, iq:iv1:regularisation:13, iq:iv1:attention:1, iq:iv1:attention:15, iq:iv1:optimisers-and-schedules:8, iq:iv1:optimisers-and-schedules:2, iq:iv1:cnns-and-rnns:3, iq:iv1:regularisation:9, iq:iv1:optimisers-and-schedules:9, iq:iv1:attention:29, iq:iv1:optimisers-and-schedules:13, iq:iv1:cnns-and-rnns:20, iq:iv1:attention:22, iq:iv1:attention:2, iq:iv1:cnns-and-rnns:15, iq:iv1:cnns-and-rnns:4, iq:iv1:cnns-and-rnns:8, iq:iv1:cnns-and-rnns:18, iq:iv1:regularisation:11, iq:iv1:attention:14, iq:iv1:optimisers-and-schedules:12, iq:iv1:attention:4, iq:iv1:optimisers-and-schedules:24, iq:iv1:regularisation:15, iq:iv1:optimisers-and-schedules:4, iq:iv1:attention:23, iq:iv1:attention:24, iq:iv1:regularisation:14, iq:iv1:optimisers-and-schedules:18, iq:iv1:cnns-and-rnns:13, iq:iv1:attention:26, iq:iv1:cnns-and-rnns:14, iq:iv1:optimisers-and-schedules:21, iq:iv1:regularisation:7, iq:iv1:optimisers-and-schedules:7, iq:iv1:attention:8, iq:iv1:attention:3
