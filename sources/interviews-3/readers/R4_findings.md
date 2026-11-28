# R4 findings (chapters 5 implement-rl-and-generative, 8 performance-coding)
Read: 60 of 60 questions, in the shuffled order.

Both chapters' tests pass (ch. 5: 32 passed; ch. 8 with `TRITON_INTERPRET=1`: 32 passed). Probes are in
`/tmp/claude-1000/-home-bvirrion-repositories-one-course/65d3bfc3-dd14-4859-bb14-6dd3e1a50cc0/scratchpad/readers-b22/R4/`
(`p1.py` to `p9.py`, plus the MCTS mutants in `m/`, `m2/` and `m3/`).

## iq:iv3:implement-rl-and-generative:5  [severity: wrong]
Where: answer paragraph 4
Claim: "The \texttt{where} is safe for gradients too. Its masked branch selects a constant, so the gradient of the masked entries is zero, and no NaN flows back."
Problem: This is the well-known `torch.where` gradient trap. The unselected branch `p * logp` is still differentiated:
`where` sends it an upstream gradient of 0, and `MulBackward` then forms `0 * logp = 0 * (-inf) = NaN` for `p`. That NaN
flows through `exp` and `log_softmax` into **every** logit of the row. Probe `p1.py`: logits `randn(2, 7)` with columns
4 to 6 set to `-inf`, then `entropy_from_logits(z).sum().backward()` gives `z.grad` = NaN in all 14 entries.
`torch.distributions.Categorical(logits=z).entropy()` gives finite gradients, with 0 on the masked actions (`p2.py`). The
test checks only forward values, never a gradient, so it cannot catch this. The next paragraph says one NaN in the entropy
bonus "ends a run", and that is exactly what this code does once the bonus is backpropagated through a masked row.
Fix: Make the logarithm safe before the product, e.g.
`logp = torch.log_softmax(logits, -1); p = logp.exp(); return -(p * torch.where(p > 0, logp, torch.zeros_like(logp))).sum(-1)`.
Another way is to clamp the logits at `torch.finfo.min`, as `Categorical` does. Probe `p2.py` shows the double `where`
gives gradients equal to `Categorical`'s. Add a gradient check on a masked row to `test_q6` (finite everywhere, 0 on
the masked actions). Reword the paragraph: a single `where` is not safe for gradients; the masked value must be made
finite inside the branch too.

## iq:iv3:implement-rl-and-generative:29  [severity: wrong]
Where: answer paragraph 1 (last sentence) and paragraph 3
Claim: "Dropping the noise term collapses each mode to a standard deviation below $0.2$." and "the samples pile up near the modes' centres"
Problem: Probe `p4.py` reruns the test's own no-noise loop (same seed, 3000 samples, exact two-mode denoiser). The share
of the small mode is **0.0**: every sample ends in the large mode, at one point, with standard deviation **0.00098**.
The sampler does not keep two narrower modes. It merges everything into one point of the large mode and loses the
small mode completely. The test checks only `std` of the left samples `< 0.2`, so it misses the main effect. The
sentence "which a test on means alone would never see" is also misleading, since the share statistic the answer has just
introduced shows the failure at once.
Fix: "Dropping the noise term sends every sample to the large mode: all 3000 land at essentially one point (standard
deviation 0.001), and the small mode gets none." In the test, assert that the share of the right mode is 0 (or below
0.03), as well as the collapsed spread.

## iq:iv3:performance-coding:5  [severity: wrong]
Where: answer paragraph 2 (and the stem's "how do you test ... that it allocated nothing")
Claim: "That nothing was allocated is checked by the storage addresses: every parameter and buffer keeps its \texttt{data\_ptr} across the steps."
Problem: An unchanged `data_ptr` shows that the update is in place. It does not show that no temporary was allocated. The
answer's own counter-example, `p.sub_(lr * b)`, allocates a parameter-sized temporary and keeps every `data_ptr`. Probe
`p6.py` runs the mutant `b.mul_(mu).add_(g + wd * p); p.sub_(lr * b)`, which allocates two temporaries per tensor, through
the test's exact checks: it passes (values equal to the reference, pointers unchanged). So the question's second test is
not written, and the classic mutant goes uncaught.
Fix: Measure allocations directly. Run the step under `torch.profiler.profile(activities=[CPU], profile_memory=True)`
and sum the positive `cpu_memory_usage` of `key_averages()`. Probe `p9.py` gives 24 bytes for the listing (scalar
bookkeeping) against 60,328 bytes for the mutant on a 500 x 30 parameter, so assert, say, under 1 % of the parameter
bytes. Keep the `data_ptr` check, but describe it as the in-place check. Also, the code agrees with
`torch.optim.SGD` on every step, not only the first: probe `p6.py` matches over 5 steps. The answer can say so.

## iq:iv3:implement-rl-and-generative:28  [severity: wrong]
Where: \iqwrong, and the test
Claim: "Negating the rollout result once too often. The search then plays the opponent's best moves, and loses every test position with a forced win."
Problem: This is false for the code and the test as written. Probe `p5.py` with mutant `m/iv_mcts_mut.py` flips the
rollout's sign: `else sign * 1.0` in place of `else -sign * 1.0` in `rollout`. That is "negating the rollout result once
too often". The mutant **passes all 12 test positions**, including the 7 with a forced win. With 3000 simulations on
tic-tac-toe, the tree reaches the terminal positions, whose value comes from `simulate`'s `-abs(g.winner())` and not
from rollouts, so the rollout's sign is never tested. Other sign errors are caught: flipping the terminal value (`m2`)
fails 12 of 12, and dropping the negation in the backup (`m3`) fails 8 of 12.
Fix: Name a mutant the test catches, e.g. "Returning the terminal result from the winner's view, `abs(winner)`, instead
of the player to move's: the search then plays for the opponent and misses every forced win (12 of 12 positions
wrong)". Also add a test of the rollout sign: `rollout` on a position one move from a forced win, averaged over many
calls, has the expected sign; or MCTS with few simulations (e.g. 50) from early positions, where rollouts decide.

## iq:iv3:implement-rl-and-generative:8  [severity: misleading]
Where: \iqwrong, and answer paragraph 4
Claim: "Solving with $\gamma = 1$ on a task where some policy never terminates. $I - P_\pi$ is then singular" / "Terminal cells in this model loop to themselves with reward 0, so their value is 0 and the matrix stays invertible for $\gamma < 1$."
Problem: In this model, terminal cells are absorbing self-loops (`P[s, :, s] = 1` in `lab/rl_envs.GridWorld.arrays`). So
at $\gamma = 1$ every terminal state's row of $I - P_\pi$ is exactly zero, and the matrix is singular **for every policy**,
including ones that always terminate. The condition "some policy never terminates" is therefore not what makes the
solve fail here. Separately, $I - \gamma P$ is invertible for every stochastic $P$ when $\gamma < 1$. The self-loops are
not what keeps it invertible, as "so ... stays invertible" implies.
Fix: \iqwrong: "Solving with $\gamma = 1$. With terminal states encoded as self-loops, $I - P_\pi$ has a zero row for each
of them and is singular for every policy. Solve over the non-terminal states only (their values with $V_{\text{term}} = 0$).
That system is singular only if the policy can loop forever." Paragraph 4: "Terminal cells loop to themselves with
reward 0, so their value is 0; for $\gamma < 1$, $I - \gamma P_\pi$ is invertible for any policy."

## iq:iv3:performance-coding:7  [severity: misleading]
Where: answer paragraph 3
Claim: "The cumulative-sum alternative, the difference of a prefix sum at the ends and the starts, also works and is the one to use for floats when the segments are long and the order of summation matters."
Problem: This advice is backwards. A difference of prefix sums subtracts two large running totals, so its rounding error
grows with the position in the array, not with the segment's length. Question 11 of this same chapter measures exactly
that loss (0.8 % in float32). `np.bincount(..., weights=...)` adds each segment's values in their original order, in
float64. It is the more accurate of the two, and it keeps the order of summation as well.
Fix: "The cumulative-sum alternative, the difference of a prefix sum at the ends and the starts, also works, but it
cancels large running totals: on long float arrays, keep the prefix sum in float64 (question 11) or prefer `bincount`,
which sums each segment directly."

## iq:iv3:performance-coding:23  [severity: misleading]
Where: \iqwrong
Claim: "Subtracting the maximum after loading with a fill of 0, then masking the exponentials. It fixes the sum but not the maximum, which is still at least 0."
Problem: Softmax is invariant to shifts, so subtracting a too-large "maximum" of 0 and masking the padded exponentials
gives the **right** answer for the question's own rows near $-20$. Probe `p7.py` builds that version on the test's rows,
`randn(4, 37) * 3 - 20`: maximum error against `torch.softmax` is 1.2e-7. It fails only when every real value is below
about $-87$ to $-104$ in float32: all exponentials underflow, and the row is 0/0 = NaN (probe: rows near $-120$ are all
NaN). As written, a reader takes it for the same bug as the fill of 0.
Fix: "... then masking the exponentials. The result is right while the row's values stay above about $-87$, but the
shift no longer protects against underflow: a row of values below that gives 0/0, NaN. The fill must be $-\infty$ so
that the maximum is the row's own."

## iq:iv3:performance-coding:3  [severity: misleading]
Where: answer paragraph 4
Claim: "\texttt{F.cross\_entropy} does it inside, without forming the log-probabilities of the whole vocabulary separately."
Problem: On CPU, `F.cross_entropy` dispatches to `aten::log_softmax` and then `aten::nll_loss`, so the full $N \times V$
log-probabilities are formed. Probe `p8.py` (profiler with `profile_memory=True`, 64 x 1000 logits): `aten::_log_softmax`
allocates 256,000 bytes, exactly $64 \times 1000 \times 4$.
Fix: "`F.cross_entropy` does the same gather inside, after its own `log_softmax`; it saves you writing it, not the
$N \times V$ buffer (fused kernels, such as question 28's, avoid that)."

## iq:iv3:performance-coding:4  [severity: ambiguous]
Where: question
Claim: "With a first call of 0.5\,s, two more warm-up calls, and 20 timed calls of 10\,ms of which one takes 400\,ms, what do the median, the mean, and a mean over the first 20 calls report?"
Problem: The third number cannot be worked out from the stem. It depends on how long the two warm-up calls take, and
whether the 400 ms call falls among the first 17 timed calls. The stem gives neither. The answer's 78 ms comes from the
test's hidden values: warm-ups of 0.30 and 0.20 s, and the hiccup as the 10th timed call. That gives
(0.5 + 0.3 + 0.2 + 0.16 + 0.4)/20 = 0.078. A candidate who assumes 10 ms warm-ups gets 54 ms (hiccup included) or 34.5 ms
(not included).
Fix: State them in the stem: "a first call of 0.5 s, two more warm-up calls of 0.3 s and 0.2 s, and 20 timed calls of
10 ms of which the tenth takes 400 ms".

## iq:iv3:performance-coding:29  [severity: ambiguous]
Where: question; answer paragraph 1
Claim: "with 2-token answers except a 60-token one in every four" / "the mean latency is 31.12 steps"
Problem: (1) The continuous-batching numbers depend on where the long request sits in each group of four, and the stem
does not say. Probe `p6.py` with `continuous(reqs, 4, 10_000)`: long request first in each four (the test's
`i % 4 == 0`) gives last finish 72 and mean 31.125; second gives 72 / 27.625; third 74 / 24.625; fourth 74 / 21.125.
The static numbers (240, 150) do not change. (2) The mean is exactly 498/16 = 31.125. Python's `round` prints 31.12,
but the book's text should give 31.125 (or 31.13).
Fix: In the stem: "with 2-token answers except a 60-token one at the head of every four (requests 0, 4, 8, 12)". In the
answer: "the mean latency is 31.125 steps".

## iq:iv3:performance-coding:20  [severity: ambiguous]
Where: question
Claim: "a fake clock that slows by 1\,\% per call on two identical functions. What ratio does each method report?"
Problem: The sequential ratio of 1.4297 depends on two things the stem leaves out. The drift is additive, with call $c$
costing $1 + 0.01c$ for $c$ starting at 1; it is not a compounding 1 % per call, which would give $1.01^{55} = 1.73$.
And the sequential baseline runs 55 calls of each function, whereas `compare(rounds=11, repeat=5)` makes 110 calls of
each. Without both, a candidate cannot reproduce 1.4297.
Fix: "a fake clock on which call $c$ costs $1 + 0.01c$ (the machine slows by 1 % of the base cost per call), with 11 ABBA
rounds of 5 calls per run, against 55 calls of a and then 55 of b".

## iq:iv3:performance-coding:30  [severity: incomplete]
Where: answer paragraph 3 ("When every block is in use, \texttt{acquire} raises"), and listing `iv_prefix_cache.py`
Claim: "Reference counts protect blocks in use ... When every block is in use, \texttt{acquire} raises rather than evicting a live request's cache"
Problem: `acquire` raises partway through a request without undoing the blocks it has already taken. The caller never
receives the block list, so it cannot release them, and their reference counts leak for good. Probe `p6.py`: in a
3-block cache holding `[1,2,3,4]` and `[1,2,5,6]`, `acquire([1,2,7,8])` raises `MemoryError`, but the shared block's count
is now 3. After both real requests are released it stays at 1, so that block can never be evicted. The test's failing
case, `acquire([7, 8])`, fails on its first block and so never exercises this path.
Fix: On failure, release the blocks acquired so far in this call (wrap the loop in `try`/`except MemoryError:
self.release(blocks); raise`); new blocks also need to be returned to the free list or unregistered. Or check capacity
before taking any reference. Add a test: a request that shares its first block and then fails leaves every count as it
was before.

## iq:iv3:performance-coding:21  [severity: incomplete]
Where: listing `iv_chunked_ce.py`, line 17
Claim: `loss -= np.log(z[rows, t]).sum()` (the log of the in-place softmax)
Problem: The loss is the logarithm of a rounded probability, the pattern that ch. 5 question 5 warns against. When a
target's probability underflows float32 (a logit gap above about 104), the loss is `inf`, while `F.cross_entropy` stays
finite. Probe `p7.py`: logits of 120 for class 0 and 0 elsewhere, target 1: `chunked_ce` returns `inf`, PyTorch 120.0.
The gradients stay right. A confidently wrong token is common in real training, and the answer presents this as the
memory-safe drop-in for PyTorch's loss.
Fix: Before exponentiating in place, take the target's shifted logit and the log-sum-exp, i.e. after
`z -= z.max(...)`: `zt = z[rows, t].copy()`; after `np.exp`, `lse = np.log(z.sum(1))`; `loss += (lse - zt).sum()`; then
normalise. Or say in the answer that the loss is computed from the probability and saturates.

## iq:iv3:implement-rl-and-generative:2  [severity: minor]
Where: answer paragraph 3
Claim: "differs at step 2, the end of the first, where it adds $0.9$ times the second episode's return"
Problem: Without a reset, the carried sum at step 3 is not the second episode's return. It is the second episode's
return plus the discounted third episode's. With the test's rewards, the second episode's return from step 3 is
$1 + 0.9 = 1.9$, but the carried value is $1 + 0.9(1 + 0.9 \cdot 0.9 \cdot 0.9 \cdot 0.9 \cdot 5) \approx 5.18$.
Fix: "where it adds $0.9$ times the return of everything after it, the second and third episodes chained".

## iq:iv3:implement-rl-and-generative:9  [severity: minor]
Where: answer paragraph 2
Claim: "leaves an error up to $\gamma/(1 - \gamma)$ times larger, ten times at $\gamma = 0.9$ and a hundred at $0.99$"
Problem: $\gamma/(1 - \gamma)$ is 9 at $\gamma = 0.9$ and 99 at $0.99$. The text names the exact factor and then gives
other numbers.
Fix: "nine times at $\gamma = 0.9$ and 99 times at $0.99$".

## iq:iv3:implement-rl-and-generative:10  [severity: minor]
Where: answer paragraph 2
Claim: "Cells that are often reached near the limit, the ones far from the goal under an exploring policy, get dragged down most, which is the pattern the test shows across the whole corridor."
Problem: The test checks only the maximum error (> 0.1) and the start cell (0.451). It shows no pattern across the
corridor, and the pattern is not as stated. Probe `p3.py`: $\max_a Q$ under the cut is (0.451, 0.529, 0.582, 0.675) against
the exact (0.656, 0.729, 0.81, 0.9). The deficits are 0.205, 0.200, 0.228 and 0.225, nearly uniform, and largest at
cells 2 and 3, not at the far end.
Fix: "Every cell before the goal is dragged down by about 0.2, since every cell is sometimes reached at the limit
under $\varepsilon = 0.5$; the test checks the largest deficit and the start cell's value." Or add an assertion on the
pattern, if one is intended.

## iq:iv3:implement-rl-and-generative:4  [severity: minor]
Where: answer paragraph 4
Claim: "Computing the schedule in float64 matters at the end of a long schedule, where $\bar\alpha$ is small and a float32 product loses relative precision."
Problem: The reason is backwards. Floating point is relative: a float32 cumulative product has relative error
$1.5 \times 10^{-7}$ at $k = 1000$ ($\bar\alpha \approx 4 \times 10^{-5}$, far from underflow). The precision is lost at the
**start**, in $1 - \bar\alpha_k$ when $\bar\alpha_k$ is close to 1: relative error $1.7 \times 10^{-4}$ at $k = 1$ and
$1.9 \times 10^{-5}$ at $k = 10$ (probe, float32 against float64 `cumprod`). That is the noise scale's square.
Fix: "Computing the schedule in float64 matters at the start of the schedule, where $\bar\alpha_k$ is close to 1 and
$1 - \bar\alpha_k$, the noise variance, loses most of its digits in float32."

## iq:iv3:performance-coding:11  [severity: minor]
Where: answer paragraph 2
Claim: "each addition of a value near 2 is rounded to a multiple of 0.125, and the difference of two such sums 100 steps apart carries an error of that order, divided by 100"
Problem: That mechanism predicts an error of about 0.00125, an order of magnitude below the 0.0157 the answer reports.
The window's sum carries all 100 roundings between its ends (each up to 0.0625, standard deviation about 0.036), so the
window mean's error has standard deviation about $0.036\sqrt{100}/100 \approx 0.0036$. The worst of the last windows
reaches about four of those, 0.0157.
Fix: "... the difference of two such sums 100 steps apart carries the 100 rounding errors made in between, each up to
0.0625; divided by 100, that is an error of about 0.004 typically and 0.016 at worst."

## iq:iv3:performance-coding:10  [severity: minor]
Where: answer paragraph 3
Claim: "Then the causal mask, which zeroes the upper triangle, hides the wrong half: each query attends to the keys after it."
Problem: A reader takes "attends to the keys after it" as a leak of the future, but the mutant stays causal. Output row
$i$ is $\sum_{j \le i} \operatorname{softmax}_j(q_j \cdot k_i)\, v_j$, which uses only positions $\le i$. Probe `p7.py`:
changing tokens 3 and 4 leaves the mutant's outputs 0 to 2 unchanged. The bug is wrong pairs and the wrong softmax
axis, not a leak, which is why the mutant can look harmless in a leakage test.
Fix: "the mask then keeps the scores $q_j \cdot k_i$ with $j \le i$, normalises them along the wrong axis and applies
them to $v_j$: the output is still causal, but every weight belongs to the wrong pair."

## iq:iv3:performance-coding:1  [severity: minor]
Where: answer paragraph 2 (and the listing's docstring)
Claim: "\texttt{bincount} does the same with a single counting pass, and is the faster of the two."
Problem: This is a speed claim that nothing in the chapter measures, which the chapter's own rule forbids ("every cost
is a count").
Fix: Drop "and is the faster of the two", or turn it into a count: "one pass over the flat indices with no per-element
dispatch".

## iq:iv3:performance-coding:14  [severity: minor]
Where: answer paragraph 2
Claim: "More importantly, if anything later calls \texttt{backward} on the total, or if \texttt{retain\_graph} was used, the saved activations of every step are kept too"
Problem: After each step's `loss.backward()` has freed its buffers, a later `backward` on the total raises "Trying to
backward through the graph a second time"; it does not keep anything alive. The case that really keeps every step's
activations is a loop that never calls `backward`, such as an evaluation loop run with gradients enabled, which is the
classic form of this leak. `retain_graph` is the other case.
Fix: "More importantly, if the loop never calls `backward` (an evaluation loop without `torch.no_grad()`), or if
`retain_graph=True` was used, the saved activations of every step are kept too."

## iq:iv3:implement-rl-and-generative (tests)  [severity: minor]
Where: `code/interviews-3/05-implement-rl-and-generative/tests/test_solutions.py`
Claim: `test_q3` ... `test_q8`
Problem: Test numbers do not match question numbers for questions 3 to 8: `test_q3` tests question 8 (policy
evaluation), `test_q4` question 3 (replay), `test_q5` question 4 (forward process), `test_q6` question 5 (entropy),
`test_q7` question 6 (GAN) and `test_q8` question 7 (VAE KL). Chapter 8 maps them one to one. A writer who fixes
question 5's gradient bug and edits `test_q5` would edit the wrong test.
Fix: Rename them so that `test_qN` tests question N.

No finding: iq:iv3:implement-rl-and-generative:1, 3, 6, 7, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 30; iq:iv3:performance-coding:2, 6, 8, 9, 12, 13, 15, 16, 17, 18, 19, 22, 24, 25, 26, 27, 28
