# R6 findings (chapters 19 Self-supervised, 20 Why It Works, 21 Debugging by Symptom, 22 Tabular RL, 23 Deep RL)
Read: 105 of 105 questions, in the shuffled order.

All five chapters' `test_solutions.py` pass under `.venv` (torch 2.14.0+cpu, numpy 2.2.6, scikit-learn 1.7.2, scipy 1.15.3):
105 passed. My own check scripts are in the scratch directory (`drl19.py`, `drl22.py`, `tab11.py`, `tab16.py`, `misc.py`).

## iq:iv1:self-supervised:7  [severity: wrong]
Where: answer paragraphs 1 and 2 (and the test `test_q7`)
Claim: "at least one with probability $1 - 0.999^{8190} \approx 0.9997$. With a batch of 256 ... at least one with probability $0.40$." / "The count of those that share the class is binomial, with mean $8190/1000$. The probability of none is $0.999^{8190}$"
Problem: The negatives come in pairs: the two views of another image share that image's class. The number of same-class negatives is 2 x Binomial(4095, 1/1000), not Binomial(8190, 1/1000). The means (8.19 and 0.51) are right, but the probability of none is $0.999^{4095} = e^{-4.097} = 0.0166$, not $0.999^{8190}$. At 256 it is $0.999^{255} = 0.775$. So P(at least one) is 0.983 at 4096 and 0.225 at 256, not 0.9997 and 0.40. The 256 figure is off by almost a factor of two. The answer's own sentence "Each negative is a view of another image" names the dependence and then ignores it.
Fix: "about 8.2 false negatives on average, in pairs, and at least one with probability $1 - 0.999^{4095} \approx 0.983$. With a batch of 256: $0.51$ on average, and at least one with probability $1 - 0.999^{255} \approx 0.23$." Paragraph 2: the count is twice a binomial over the 4095 other images, and the probability of none is $0.999^{4095} \approx e^{-4.1}$. Fix the test to match.

## iq:iv1:deep-rl:12  [severity: wrong]
Where: answer paragraph 1 (last sentence) and paragraph 3
Claim: "A shift that depends only on the state does not bias the gradient; one that changes with the time to the end does, if the actions' log-probabilities change with that time." / "If the policy's states encode time, or the episodes have a fixed length, actions late in an episode are pushed down systematically."
Problem: A shift that is a function of $t$ alone (fixed episode length) is a valid baseline. $\mathbb{E}[\nabla\ln\pi(a_t|s_t)\,f(t)] = f(t)\,\mathbb{E}_{s_t}\mathbb{E}_{a_t|s_t}[\nabla\ln\pi] = 0$, whether or not the policy sees the time. So with a fixed length the gradient is unbiased, only noisier. That holds by the answer's own first clause too: if states encode time, the shift is a function of the state. The shift biases the gradient only when it depends on the action, that is, when the time until termination depends on $a_t$. For example, an action that ends the episode gets the full $-10$ on its last error, while an action that continues gets $-0.1$. Then actions that end (or prolong) episodes are systematically favoured or penalised. "Pushed down systematically" is also false in expectation: each sampled action's log-probability gets pushed down, but the expectation over actions is zero.
Fix: "Far from the end, and wherever the episode's remaining length does not depend on the action, the shift acts as a baseline: no bias, more variance. It biases the gradient when the action changes when the episode ends. Terminating actions then see a $-10$ shift where continuing ones see $-0.1$ to $-1.68$, so the critic's offset makes ending the episode look about 8 to 10 units worse (better, for an underestimate)."

## iq:iv1:deep-rl:20  [severity: misleading]
Where: answer paragraph 3, last sentence
Claim: "A run that reports a divergence of $0.01$ with a clip fraction of $0.5$ has log-ratios far from normal: a few samples have moved a lot, which is worth inspecting."
Problem: The inference runs backwards. A few samples moving a lot gives a low clip fraction and a large divergence, since those samples dominate the mean of $-\ln r$. A clip fraction of 0.5 at a divergence of only 0.01 needs many samples just past the edges $\pm 0.2$ and almost none far out. The second-order estimate $\tfrac12\mathbb{E}[(\ln r)^2] \ge \tfrac12 \times 0.5 \times 0.18^2 \approx 0.008$ is barely compatible with 0.01. That is a light-tailed, bimodal spread, not a heavy-tailed one.
Fix: "...has log-ratios far from normal: many samples sit just outside the clip range and few far beyond it. A divergence well above the normal prediction with a low clip fraction is the sign of a few samples that moved a lot."

## iq:iv1:debugging-by-symptom:4  [severity: misleading]
Where: answer paragraph 1 and paragraph 3
Claim: "its ROC AUC is $0.5$: a constant score ranks no fraud above any legitimate transaction"
Problem: The stem says the predictions (labels) are "legitimate" for every input. It does not say the scores are constant. ROC AUC is computed from scores. A model whose scores are all below the 0.5 threshold can still rank fraud above legitimate transactions and have a high AUC. The answer itself lists "a threshold set too high" as a cause, and in that case the AUC would not be 0.5. That AUC and recall can disagree is the point an interviewer probes. The test computes the AUC from the hard 0/1 predictions, which is the only reading under which 0.5 is guaranteed.
Fix: "Recall is 0. The AUC is 0.5 if it is computed from the hard predictions, or if the score itself is constant (a collapsed output). If the scores still vary, the AUC can be high while recall is zero. That pattern points to the threshold, not the model, and is worth checking first."

## iq:iv1:why-it-works:10  [severity: misleading]
Where: answer paragraph 3
Claim: "With the penalty, the curve is almost flat from 50 features on and falls slowly with more features, so the second descent of the ridgeless curve is mostly the recovery from the peak, not a gain that more parameters bring by themselves."
Problem: The answer's own numbers contradict this. The penalised errors are 0.42, 0.41, 0.46, 0.42, 0.37, 0.24 from p = 50 to 1000, a 43 % drop, which is not "almost flat". The ridgeless curve ends at 0.25 at p = 1000, far below its best classical-side value of 0.62 at p = 50. So more parameters do bring a gain, under both curves. The peak recovery is only part of the second descent.
Fix: "With the penalty, the peak disappears and the error still falls with width, from 0.42 at 50 features to 0.24 at 1000. The ridgeless second descent combines the recovery from the peak with that real gain from more features; at 1000 features the ridgeless fit matches the penalised one."

## iq:iv1:debugging-by-symptom:1  [severity: incomplete]
Where: answer paragraphs 1 and 2
Claim: "A loss constant to four decimals cannot come from a model that learns slowly: any update would move the logits off zero. The usual causes are an optimiser holding other tensors ..."
Problem: The stem stresses "zero-initialised weights", and the classic fault behind exactly this symptom is zero initialisation of a network with a hidden layer. With all weights zero and tanh or ReLU units, every hidden weight gets a zero gradient, and so do the output weights (the hidden activations are 0). Only the output bias moves, and on balanced labels its gradient averages to nearly zero. I ran a seeded ReLU MLP 20-256-10, all parameters zeroed, SGD at 0.1, on balanced blobs: loss 2.3026 at step 0 and 2.3014 at step 100 (the label entropy 2.3012). To four decimals it hardly moves. So "any update would move the logits off zero" is false for that model. The seeded reproduction is a linear model, which hides the point.
Fix: Add as the first likely cause: "If the classifier has hidden layers, zero initialisation itself: symmetric units get identical, here zero, gradients, so only the output bias can learn, and on balanced classes it stays at $\ln 10$. Initialise randomly (only a linear softmax model may start at zero)." Restrict "any update would move the logits" to the linear case.

## iq:iv1:deep-rl:22  [severity: incomplete]
Where: answer paragraph 1 / paragraph 3
Claim: "With values that move together, every logged value climbs to about 142."
Problem: The stem asks "what does the greedy policy do?" for each case. The answer says it only for the table case. In the shared case, $Q(s, a) = Q(s, 0) + n_{s,a}$, so the greedy action is the arm with the largest draw. That draw is positive in all five states (maxima 1.04 to 1.96), so the greedy policy takes an unlogged action in every state. My run of the same seed gives greedy actions (6, 9, 1, 9, 7), with no state choosing the logged action. Separately, 142 is one seed: over 1000 seeds the fixed point $99\,\bar m$ spans 103 to 194 (5th to 95th percentile). The formula is the general answer.
Fix: Add: "and the greedy policy takes an unlogged action in every state, the one whose draw is largest". Optionally say that 142 depends on the draws through $99\,\bar m$.

## iq:iv1:deep-rl:19  [severity: incomplete]
Where: answer paragraphs 1 and 3
Claim: "The root-mean-square error is lowest near $\lambda = 0.5$, at $1.40$" / "The best $\lambda$ depends on how wrong the critic is against how noisy the rewards are"
Problem: The biases (1.627, 0.791) are one seeded draw of a critic error whose spread is as large as the numbers. The bias at $\lambda = 0$ is $\gamma e_1$ with $e_1 \sim \mathcal N(0, 2^2)$, a draw of standard deviation 1.98. The stem asks for the bias "as functions of $\lambda$", and the expected squared bias has a closed form the answer never gives: the coefficient of $e_j$ ($j \ge 1$) is $\gamma(1-\lambda)(\gamma\lambda)^{j-1}$, so $\mathbb{E}[B^2] = 4\gamma^2(1-\lambda)^2\sum_{j<50}(\gamma\lambda)^{2(j-1)} \approx 4\gamma^2(1-\lambda)^2/(1-\gamma^2\lambda^2)$. Over 2000 critic draws, the best $\lambda$ on a 0.05 grid ranges from 0 to 0.8 (5th to 95th percentile, median 0.45). The expected-RMSE minimum is at $\lambda \approx 0.6$ (1.59, against 2.22 at 0 and 5.64 at 1). "Near 0.5" is right for this draw but is not a property of the setting.
Fix: Give the general bias coefficient and the expected RMSE $\sqrt{(4\gamma^2(1-\lambda)^2 + 1)/(1-\gamma^2\lambda^2)}$ (finite-sum version), minimised near $\lambda = 0.6$, and say that a single critic draw can put the best $\lambda$ anywhere from 0 to about 0.8.

## iq:iv1:tabular-rl:15  [severity: ambiguous]
Where: question
Claim: "Three greedy routes go along the row just above the cliff, along the second row up, and along the top row. Solve exactly for the value at the start of each route's $\varepsilon$-greedy policy"
Problem: An $\varepsilon$-greedy policy needs a greedy action in every cell, including the 20-plus cells off the route that exploration reaches, and the exact values depend on them. The stem defines only the routes. The test's `route(row)` makes a specific choice: climb up to the row, come down when above it, go down in the last column. A candidate who returns to the route by moving right and then down, for example, gets different numbers. The off-grid rule (stay in place at cost 1) is also unstated.
Fix: Add to the stem: "Off the route, each policy's greedy action leads back to its row (up when below it, down when above it), and in the last column goes down; a move off the grid stays in place at a cost of 1."

## iq:iv1:debugging-by-symptom:3  [severity: ambiguous]
Where: question and answer paragraph 1
Claim: "With pixel values uniform on $[0, 255]$ and weights of variance $1/784$ ... After dividing by 255, the standard deviation is about $0.55$"
Problem: (1) The stem says "Xavier-scaled", which in common usage, `torch.nn.init.xavier_*` included, means variance $2/(\text{fan\_in} + \text{fan\_out})$. The answer uses $1/\text{fan\_in}$, and the stem gives no fan-out. With 256 outputs, as in the test, Glorot's variance is $2/1040$, which gives a standard deviation of 180, not 147. (2) The stem never says the pixels are uniform. Real 784-pixel images (MNIST-like) are mostly zero, with $\mathbb{E}[x^2]^{1/2} \approx 85$. (3) The answer mixes theory and the seeded draw: 147 is theory (seeded 141), but "about 0.55" after scaling is the seeded draw. The theoretical value is $\sqrt{1/3} = 0.577$.
Fix: State in the stem "weights of variance $1/784$" and "pixel values uniform on [0, 255]", and give "$1/\sqrt3 \approx 0.58$; the seeded draw gives 0.55".

## iq:iv1:deep-rl:21  [severity: ambiguous]
Where: question; answer paragraph 1 and paragraph 3
Claim: "takes 10 Adam steps at learning rate $0.1$" / "the share of runs stuck on a wrong arm" / "so one iteration moves each probability by a bounded factor"
Problem: The numbers depend on two choices the stem and answer never state: Adam is rebuilt at every iteration (the test creates a new optimiser inside the loop), and "stuck" means a wrong arm above probability 0.99. A candidate who keeps Adam's state across iterations would get different shares. Separately, "moves each probability by a bounded factor" is not guaranteed under Adam: deep-rl:25 shows Adam's momentum carrying ratios well past the clip. With 10 steps the factor here happens to stay near 1.2.
Fix: Stem: "a fresh Adam at each iteration"; answer: "stuck: a wrong arm above $0.99$ at the end"; and "the clip removes the incentive to move a probability by more than a factor of about $1.2$ per iteration; in these short runs it stays near that bound".

## iq:iv1:deep-rl:13  [severity: minor]
Where: answer paragraphs 2 and 3
Claim: "The first is negative whenever the ratios are above 1 on average, as here" / "half the samples no longer contribute a gradient"
Problem: (1) The mean of $-\ln r$ is negative when the mean log-ratio is positive (geometric mean above 1), not when the arithmetic mean of the ratios is above 1. For example, ratios 0.5 and 1.6 average 1.05, yet $-\overline{\ln r} = +0.11$. (2) The clip fraction counts every $|r - 1| > \epsilon$, but a clipped sample loses its gradient only when the clip binds on the side its advantage favours (for example $r = 0.7$ with $A > 0$ still contributes). Without the advantages, "no longer contribute" is an upper bound.
Fix: "negative whenever the log-ratios average above zero"; "up to half the samples no longer contribute a gradient, those whose ratio passed the clip in the direction of their advantage".

## iq:iv1:deep-rl:5  [severity: minor]
Where: answer paragraph 2, paragraph 3, \iqwrong
Claim: "A log-probability above zero for a density is not an error" / "Both gradients grow as $\sigma$ shrinks, like $1/\sigma^2$ for the mean" / \iqwrong "Treating a positive log-density as a bug."
Problem: The log-probability here is $-1.310$, negative, so the remark and the "classic wrong answer" are about the follow-up, not this question. "Both gradients grow as $\sigma$ shrinks" holds for this fixed action. For actions sampled from the policy, $a - \mu \sim \sigma$, the mean's gradient grows like $1/\sigma$ and the log-std gradient $z^2 - 1$ does not grow at all. That case is the one that matters for "policies that become nearly deterministic".
Fix: Move the positive-density remark to the follow-up. Say "for a fixed action; for sampled actions the mean's gradient grows like $1/\sigma$".

## iq:iv1:deep-rl:6  [severity: minor]
Where: answer paragraph 3
Claim: "The values here are close to those two ends because the critic is not far wrong: $A_0 = 1.442$ against $1.480$"
Problem: The values are close to the $\lambda = 1$ end only. The $\lambda = 0$ end gives $A_0 = 0.896$, far from 1.442.
Fix: "close to the $\lambda = 1$ end".

## iq:iv1:deep-rl:11  [severity: minor]
Where: answer paragraph 3
Claim: "This is what a rollout of 128 steps loses: for the advantage estimate, almost nothing"
Problem: That holds for the first step of the rollout. A step $k$ steps before the rollout's end keeps only weight $(\gamma\lambda)^{k}$ beyond the cut. The last ~17 steps (about 13 % of a 128-step rollout) have their sums truncated well within the effective horizon, and lean on the bootstrap value.
Fix: Add: "for steps near the start of the rollout; the last dozen or so steps have truncated sums and rely on the critic's value at the cut".

## iq:iv1:deep-rl:14  [severity: minor]
Where: answer paragraph 3
Claim: "The subtraction changes the estimate on a finite batch, though not its expectation, and it lowers the variance as any baseline does."
Problem: The batch mean includes the sample itself. With independent samples, $\mathbb{E}[\nabla\ln\pi(a_i)(A_i - \bar A)] = (1 - 1/n)\,\mathbb{E}[\nabla\ln\pi(a_i)A_i]$, which scales the expectation by $3/4$ at $n = 4$. The direction is kept, but the expectation changes. A leave-one-out mean is the unbiased version.
Fix: "...changes the expectation only by a factor $1 - 1/n$ (here $3/4$), since the mean includes the sample's own advantage; a leave-one-out mean avoids even that".

## iq:iv1:deep-rl:23  [severity: minor]
Where: answer paragraph 2, paragraph 3
Claim: "every step is weighted as if it were the first, which is the gradient of the undiscounted total" / "the undiscounted direction is often what is wanted"
Problem: That holds in this example only because the rewards depend only on the current, independent action. In general the estimator without $\gamma^t$ is neither the discounted nor the undiscounted gradient: it is not the gradient of any objective (Nota and Thomas, 2020). The text reads as a general statement.
Fix: "here, because each reward depends only on its own action, the sum is the gradient of the undiscounted total; in general the estimator is not the gradient of any objective".

## iq:iv1:tabular-rl:11  [severity: minor]
Where: answer paragraph 1
Claim: "root-mean-square error is $0.044$ at step size $0.05$ and $0.043$ at $0.1$; constant-step Monte Carlo reaches only $0.104$, at step sizes $0.01$ to $0.02$"
Problem: The grid is coarse enough to misreport both minima. With the test's own `random_walk` and 100 seeds: TD at 0.075 gives 0.033 (better than both quoted values), and MC at 0.015 gives 0.099. The conclusion stands. The best values are not those quoted, and the answer itself says each method should be shown at its best step size.
Fix: Add 0.075 to the TD grid and 0.015 to the MC grid, or write "about 0.03 to 0.04 near 0.05 to 0.1" and "about 0.10".

## iq:iv1:tabular-rl:17  [severity: minor]
Where: answer paragraph 1
Claim: "on a seeded eight-step episode, both sides equal $0.7749$"
Problem: The check uses $\lambda = 0.8$ and $\gamma = 0.9$ (see `test_q17`), not the question's $\lambda = 0.9$, and the answer does not say so. A reader who checks with $\lambda = 0.9$ cannot reproduce 0.7749.
Fix: "on a seeded eight-step episode with $\lambda = 0.8$ and $\gamma = 0.9$, ...".

## iq:iv1:debugging-by-symptom:13  [severity: minor]
Where: answer paragraph 1
Claim: "Multiplying the loss by $2^{16}$ ... one in a million becomes zero"
Problem: That is a single seeded count (1 zero in $10^6$). The expected share is $P(|g| < 2^{-25}/2^{16}) = 2\Phi(2^{-41}/10^{-7}) - 1 = 3.6 \times 10^{-6}$, about one in 280 000. The draw of 1 is in the lower tail of Poisson(3.6).
Fix: "a few in a million ($3.6 \times 10^{-6}$ expected; the seeded sample has one)".

## iq:iv1:debugging-by-symptom:14  [severity: minor]
Where: question vs answer paragraph 3
Claim: stem "its largest predicted probability never passes $0.232$"; answer "The model's own probabilities may look fine"
Problem: The model ends in a softmax, so its own predicted probabilities can approach 1. The 0.232 must be the softmax of those outputs, re-applied by whatever reads them. The stem calls it "predicted probability" without saying so, and the answer then says the model's probabilities look fine, which reads as a contradiction.
Fix: Stem: "the largest probability computed from its outputs by the loss's softmax never passes 0.232", or say in the answer that the 0.232 is a probability read after a second softmax.

## iq:iv1:debugging-by-symptom:15  [severity: minor]
Where: answer paragraph 1
Claim: "For standardised targets, the floor is $\mathbb{E}[y^2;\,y < 0] = 0.5$"
Problem: 0.5 needs a target distribution symmetric about its mean (the answer then assumes a normal). A standardised but skewed target gives a different floor. The stem says only "standardised".
Fix: "For a symmetric standardised target, such as a normal one, ..."

## iq:iv1:debugging-by-symptom:19  [severity: minor]
Where: answer paragraph 2
Claim: "The model now fits the multi-address users three times more heavily than the others"
Problem: Each such user has 4 rows against 1, so four times as heavily per user. "Three times more" is read by many as three times as much.
Fix: "four times as heavily".

## iq:iv1:debugging-by-symptom:22  [severity: minor]
Where: \iqfollow
Claim: "About $4.5 \times 0.02/127 \approx 7 \times 10^{-4}$, if the largest weight is near $4.5$ standard deviations."
Problem: For $4096 \times 1024 = 4.2$ million normal weights, the largest $|w|$ is about $5.2\sigma$ (median of the maximum). The answer's own paragraph 3 says "typical tensors have about 5". The step is then about $8 \times 10^{-4}$.
Fix: "About $5.2 \times 0.02/127 \approx 8 \times 10^{-4}$: the largest of 4.2 million normal weights is near $5.2$ standard deviations."

## iq:iv1:why-it-works:8  [severity: minor]
Where: answer paragraph 3
Claim: "it is cheaper to use one unit with a contribution of 2 than to spread it over many small ones only if their directions differ"
Problem: The sentence is garbled. Under $\sum_j|a_j|\|w_j\|$, splitting one unit's contribution over several units with the same direction costs exactly the same, because the penalty is additive and homogeneous. Units with different directions compute a different function, so the comparison does not apply. The sparsity comes from the $\ell_1$ form: among different-direction decompositions of a function, those with few units are cheaper.
Fix: "splitting a unit into several of the same direction costs the same, and among different ways of writing the function, the $\ell_1$-type penalty favours those with few active units".

## iq:iv1:why-it-works:4  [severity: minor]
Where: answer paragraph 4
Claim: "This is the solution that the infinite-width limit of a network trained with the squared loss converges to"
Problem: Only if the network's initial output is zero. At infinite width with standard initialisation, the trained network is $f_0(x) + k(x)^{\mathsf T}K^{-1}(y - f_0(X))$, where $f_0$ is a random Gaussian process. An interviewer would expect that caveat.
Fix: "...converges to, up to the network's initial function (exactly so if the output at initialisation is zero, e.g. with antisymmetric initialisation)".

## iq:iv1:self-supervised:13  [severity: minor]
Where: \iqfollow
Claim: "What does two-cluster uniformity become with a hundred equal orthogonal clusters?"
Problem: "two-cluster" is a slip. The question is about a hundred clusters, and the word makes the reader look for a two-cluster quantity. The answer, $\ln(0.01 + 0.99e^{-4}) \approx -3.57$, is right.
Fix: "What does the uniformity become with a hundred equal orthogonal clusters?"

No finding: iq:iv1:deep-rl:1, iq:iv1:deep-rl:2, iq:iv1:deep-rl:3, iq:iv1:deep-rl:4, iq:iv1:deep-rl:7, iq:iv1:deep-rl:8, iq:iv1:deep-rl:9, iq:iv1:deep-rl:10, iq:iv1:deep-rl:15, iq:iv1:deep-rl:16, iq:iv1:deep-rl:17, iq:iv1:deep-rl:18, iq:iv1:deep-rl:24, iq:iv1:deep-rl:25, iq:iv1:tabular-rl:1, iq:iv1:tabular-rl:2, iq:iv1:tabular-rl:3, iq:iv1:tabular-rl:4, iq:iv1:tabular-rl:5, iq:iv1:tabular-rl:6, iq:iv1:tabular-rl:7, iq:iv1:tabular-rl:8, iq:iv1:tabular-rl:9, iq:iv1:tabular-rl:10, iq:iv1:tabular-rl:12, iq:iv1:tabular-rl:13, iq:iv1:tabular-rl:14, iq:iv1:tabular-rl:16, iq:iv1:tabular-rl:18, iq:iv1:tabular-rl:19, iq:iv1:tabular-rl:20, iq:iv1:debugging-by-symptom:2, iq:iv1:debugging-by-symptom:5, iq:iv1:debugging-by-symptom:6, iq:iv1:debugging-by-symptom:7, iq:iv1:debugging-by-symptom:8, iq:iv1:debugging-by-symptom:9, iq:iv1:debugging-by-symptom:10, iq:iv1:debugging-by-symptom:11, iq:iv1:debugging-by-symptom:12, iq:iv1:debugging-by-symptom:16, iq:iv1:debugging-by-symptom:17, iq:iv1:debugging-by-symptom:18, iq:iv1:debugging-by-symptom:20, iq:iv1:debugging-by-symptom:21, iq:iv1:debugging-by-symptom:23, iq:iv1:debugging-by-symptom:24, iq:iv1:debugging-by-symptom:25, iq:iv1:debugging-by-symptom:26, iq:iv1:debugging-by-symptom:27, iq:iv1:debugging-by-symptom:28, iq:iv1:debugging-by-symptom:29, iq:iv1:debugging-by-symptom:30, iq:iv1:why-it-works:1, iq:iv1:why-it-works:2, iq:iv1:why-it-works:3, iq:iv1:why-it-works:5, iq:iv1:why-it-works:6, iq:iv1:why-it-works:7, iq:iv1:why-it-works:9, iq:iv1:why-it-works:11, iq:iv1:why-it-works:12, iq:iv1:why-it-works:13, iq:iv1:why-it-works:14, iq:iv1:why-it-works:15, iq:iv1:self-supervised:1, iq:iv1:self-supervised:2, iq:iv1:self-supervised:3, iq:iv1:self-supervised:4, iq:iv1:self-supervised:5, iq:iv1:self-supervised:6, iq:iv1:self-supervised:8, iq:iv1:self-supervised:9, iq:iv1:self-supervised:10, iq:iv1:self-supervised:11, iq:iv1:self-supervised:12, iq:iv1:self-supervised:14, iq:iv1:self-supervised:15
