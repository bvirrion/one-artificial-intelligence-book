# R7 findings (chapters 24 Planning and Imitation, 25 Generative Models, 26 Vision and Audio, 27 Experiments and Causal Reasoning)
Read: 80 of 80 questions, in the shuffled order.

Every number in every answer was re-derived by hand or with my own scripts (scratch directory only), and the seeded
simulations were re-run over other seeds as well as the book's seed. No web page was fetched.

## iq:iv1:experiments-and-causal:25  [severity: misleading]
Where: answer, the list of spreads and paragraph 3
Claim: "normalised weighting: $1.04$ ($0.13$)"; "doubly robust estimator, outcome linear in $X$: $1.04$ ($0.14$)"; "the estimate swings between $0.78$ and $1.23$ across 90\,\% of seeds"
Problem: The two weighting-based estimators have a heavy left tail: rare seeds have an untreated user with large $X$, who gets a weight in the hundreds and a large outcome. Their standard deviation over 200 seeds is therefore one unstable draw, and seeds 0–199 happen to give the smallest of ten such blocks. I re-ran the test's own `estimates()` over seeds 0–1999:
- normalised weighting: mean $1.002$, sd $0.352$, 5/50/95 % points $0.664 / 1.056 / 1.226$, minimum $-8.87$. Over the ten blocks of 200 seeds, the sd runs from $0.13$ (the block quoted) to $0.74$ ($0.13, 0.26, 0.22, 0.20, 0.25, 0.44, 0.74, 0.19, 0.43, 0.19$) and the mean from $0.92$ to $1.04$.
- doubly robust, outcome linear in $X$: mean $1.000$, sd $0.382$, minimum $-10.1$; block sds from $0.14$ to $0.82$.
- clipped weighting ($1.334$, $0.048$), doubly robust with $e^X$ ($1.000$, $0.028$), naive and OLS are stable from block to block.

So the quoted "$1.04$" reads as a small bias, but it is block noise: the 2000-seed mean is $1.00$. The quoted spread of $0.13$ understates the typical spread by a factor of 2–3, and the 5 % point is $0.66$, not $0.78$. The median ($1.06$ on both scales) and the 95 % point are stable. The narrative of rare extreme runs is right; the numbers attached to it are not representative.
Fix: For the two estimators that use the raw weights, report the median and the 5–95 % range over many seeds (about $0.66$ to $1.23$, median $1.06$), not the mean and sd. Or say plainly that their sd is dominated by rare seeds and unstable: over 2000 seeds it is about $0.35$, with single runs as low as $-9$. Drop the implied bias of $0.04$, since the mean is $1.00$ over 2000 seeds.

## iq:iv1:planning-and-imitation:14  [severity: misleading]
Where: answer paragraphs 1 and 3, \iqfollow
Claim: "subtracting two keeps the planner inside the data and finds the true optimum to three decimals"; follow-up: "a heavier penalty barely moves the choice"
Problem: Every planner result comes from the single seed 0, but the answer states it as a general property of the two-spread penalty. I re-ran the test's own `ensemble()` construction over seeds 0–499. The share of seeds in which each planner's pick stays inside the data, $|x| \le 1$, is: mean $0.2\,\%$, mean minus one spread $13.6\,\%$, mean minus two spreads $40\,\%$, mean minus three spreads $62.6\,\%$. So in 60 % of seeds the two-spread planner still runs to the edge of the box, and seed 0 is one of the favourable 40 %. The ratio of spread to error at $x = 3$ is also wide: median $0.43$, 10–90 % range $0.18$ to $1.6$. Seed 0's $0.56$ ("underestimates by almost half") is a typical value, but in some seeds the spread overstates the error. One more convention matters here: the spread is `np.std` with `ddof=0` over five members, which is $\sqrt{4/5} = 0.894$ times the unbiased-variance version. That changes what "one spread" or "two spreads" means.
Fix: State that the planner results are for one seed. Add that over 500 seeds the two-spread planner stays inside the data only about 40 % of the time (three spreads: about 63 %), so the penalty weight that works is itself a random quantity. This strengthens the answer's own closing point, that the weight must be calibrated on held-out regions. Say that the spread is the population standard deviation of the five members.

## iq:iv1:generative-models:16  [severity: misleading]
Where: answer paragraph 3 and \iqwrong
Claim: "Attention costs depend on the token count, so the gain is in what each token has to carry and in the cheaper per-token layers." / \iqwrong "Counting tokens alone and concluding that latent diffusion saves no compute."
Problem: At equal token count and equal width, the two transformers' per-token layers cost the same. The QKV and output projections and the MLP scale with the model width, not with the patch's input size. The only difference is the patch-embedding and output projections, $768 \to d$ against $16 \to d$, which is negligible next to the blocks: about $0.9$M multiply-adds per token at $d = 1152$, against about $12d^2 \approx 16$M per block over 28 blocks. So with 256 tokens each, the latent denoiser saves essentially no compute, and it adds the autoencoder's cost. The real saving is indirect. A pixel model with $16 \times 16$ patches has to emit 768 numbers per token and does poorly, so a pixel model of comparable quality needs smaller patches, for example $8 \times 8$, which gives 1024 tokens and about 16 times the attention cost. The \iqwrong therefore labels as wrong a conclusion that is roughly true at the stated token counts.
Fix: "At equal token counts and width the two denoisers cost about the same per step. The gain is in quality: each latent token carries a 16-number, perceptually compressed patch, while a pixel model needs much smaller patches, and so many more tokens, to reach the same detail." Reword the \iqwrong, for example: "Concluding from equal token counts that pixel and latent diffusion are equally good at equal compute."

## iq:iv1:generative-models:14  [severity: ambiguous]
Where: question (last sentence) and answer paragraph 1
Claim: "Which of the three parameterisations is safest at very high noise" / "the velocity parameterisation is safest: recovering the clean value from a noise prediction divides by $\sqrt{\bar\alpha_t}$"
Problem: The stem names three targets, the clean value, the score and the velocity, and the network predicts the noise. The answer's argument is against the noise parameterisation, which is not one of the three. Among the three, a network that predicts the clean value directly is also safe at very high noise: it regresses towards the data mean and never divides by $\sqrt{\bar\alpha}$. The velocity tends to $-x_0$ there, as the answer itself says. The velocity's real advantage is that it is well scaled at both ends, at high noise like $x_0$ and at low noise like $\varepsilon$, while direct clean-value prediction is poor at low noise. A candidate who answers "clean value or velocity" is right, and the answer does not say so.
Fix: In the stem, say "of the noise, clean-value and velocity parameterisations". In the answer, say that noise prediction is the unsafe one at high noise, that clean-value and velocity prediction are both safe there, and that velocity is preferred because it also behaves well at low noise.

## iq:iv1:experiments-and-causal:13  [severity: minor]
Where: answer paragraphs 1 and 3
Claim: "Launching to everyone changes total sales by nothing: 100 before and 100 after." / "demand 100, sales 100"
Problem: Without the feature, expected demand is exactly the supply, 100, so the deterministic calculation sits on a knife edge. With random demand, Binomial(200, 0.5), the expected sales are $\mathbb E[\min(D, 100)] = 97.2$ (exact sum over the binomial). After the launch, demand is Binomial(200, 0.75) and sales are $100.0$. Launching therefore gains about $2.8$ sales, or $+2.9\,\%$, not nothing. The test's measured 60 against 40 is unaffected, since expected demand of 125 is far above 100.
Fix: "changes total sales by almost nothing: about 97 before (demand fluctuates around the supply of 100, so some weeks sell fewer) and 100 after, a gain of about 3 % against the 50 % the test reports."

## iq:iv1:vision-and-audio:11  [severity: minor]
Where: answer paragraph 1
Claim: "no anchor is positive and the object is trained as background"
Problem: That holds only if every anchor that is not positive is negative, which the stem does not say. Common assigners have a separate negative threshold. The RPN marks anchors negative below an IoU of $0.3$ and ignores those between $0.3$ and $0.7$, and it also makes each object's best anchor positive. RetinaNet ignores anchors between $0.4$ and $0.5$. With those rules, the four anchors at $0.391$ are ignored or made positive, not trained as background.
Fix: "no anchor is positive; if every non-positive anchor is a negative, the object is trained as background, and with an ignore band it simply contributes no positive at all."

## iq:iv1:generative-models:8  [severity: minor]
Where: answer paragraphs 1 and 2
Claim: "About $2.31$ nats, or $3.32$ bits"
Problem: $\tfrac12(0.01 + 4.60517) = 2.3076$ nats, and $2.3076/\ln 2 = 3.329$ bits, which rounds to $3.33$. The $3.32$ is $\log_2 10 = 3.322$, the value without the $0.01$ term.
Fix: "$2.31$ nats, or $3.33$ bits (about $\log_2 10 = 3.32$ if the small $0.01$ is dropped)".

## iq:iv1:planning-and-imitation:5  [severity: minor]
Where: answer paragraph 3
Claim: "it wins when $\eta_3 - \eta_1 > 0.9$, which happens in $8.4\,\%$ of the draws"
Problem: $8.4\,\%$ comes from the single seeded sample of 200,000 draws ($0.0835$). With $10^7$ draws I get $0.0833$, so the share to one decimal is $8.3\,\%$. The headline's "about 8 %" is fine.
Fix: "$8.3\,\%$", or "about 8 %" in both places.

## iq:iv1:vision-and-audio:15  [severity: minor]
Where: question, and answer paragraph 4
Claim: "noise of standard deviation 1, a signal-to-noise ratio of about $-3$ dB"
Problem: The stem never gives the sine's amplitude, but the noise levels 0, $0.1$ and 1, and the $-3$ dB, only mean something relative to it. The test uses amplitude 1, phase $0.7$ and an unpadded framing, which gives 97 frames.
Fix: Say "a unit-amplitude 1003 Hz sine" in the stem.

No finding: iq:iv1:generative-models:23, iq:iv1:planning-and-imitation:3, iq:iv1:generative-models:4, iq:iv1:planning-and-imitation:10, iq:iv1:planning-and-imitation:13, iq:iv1:vision-and-audio:13, iq:iv1:vision-and-audio:2, iq:iv1:generative-models:20, iq:iv1:planning-and-imitation:2, iq:iv1:experiments-and-causal:22, iq:iv1:experiments-and-causal:4, iq:iv1:generative-models:13, iq:iv1:generative-models:3, iq:iv1:vision-and-audio:5, iq:iv1:planning-and-imitation:11, iq:iv1:generative-models:17, iq:iv1:vision-and-audio:8, iq:iv1:generative-models:2, iq:iv1:vision-and-audio:7, iq:iv1:generative-models:10, iq:iv1:generative-models:18, iq:iv1:experiments-and-causal:8, iq:iv1:planning-and-imitation:1, iq:iv1:vision-and-audio:10, iq:iv1:experiments-and-causal:5, iq:iv1:generative-models:1, iq:iv1:generative-models:11, iq:iv1:generative-models:15, iq:iv1:experiments-and-causal:1, iq:iv1:experiments-and-causal:20, iq:iv1:vision-and-audio:9, iq:iv1:experiments-and-causal:11, iq:iv1:planning-and-imitation:4, iq:iv1:experiments-and-causal:16, iq:iv1:experiments-and-causal:3, iq:iv1:experiments-and-causal:14, iq:iv1:planning-and-imitation:15, iq:iv1:vision-and-audio:4, iq:iv1:generative-models:7, iq:iv1:generative-models:21, iq:iv1:planning-and-imitation:7, iq:iv1:experiments-and-causal:2, iq:iv1:generative-models:24, iq:iv1:vision-and-audio:6, iq:iv1:vision-and-audio:12, iq:iv1:planning-and-imitation:9, iq:iv1:generative-models:19, iq:iv1:experiments-and-causal:17, iq:iv1:generative-models:22, iq:iv1:experiments-and-causal:18, iq:iv1:planning-and-imitation:6, iq:iv1:vision-and-audio:1, iq:iv1:experiments-and-causal:12, iq:iv1:generative-models:9, iq:iv1:generative-models:12, iq:iv1:experiments-and-causal:24, iq:iv1:experiments-and-causal:19, iq:iv1:experiments-and-causal:10, iq:iv1:vision-and-audio:14, iq:iv1:vision-and-audio:3, iq:iv1:planning-and-imitation:8, iq:iv1:generative-models:25, iq:iv1:experiments-and-causal:21, iq:iv1:experiments-and-causal:6, iq:iv1:experiments-and-causal:23, iq:iv1:experiments-and-causal:9, iq:iv1:generative-models:6, iq:iv1:experiments-and-causal:7, iq:iv1:generative-models:5, iq:iv1:experiments-and-causal:15, iq:iv1:planning-and-imitation:12
