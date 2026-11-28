# R2 findings (chapter 3, implement-deep-learning)
Read: 40 of 40 questions, in the shuffled order.

Chapter tests: `OMP_NUM_THREADS=1 ... pytest -q tests` -> 43 passed (reference test included). Probes are in my
scratch directory (p1.py to p4.py); numpy 2.2.6, torch 2.14.0+cpu.

## iq:iv3:implement-deep-learning:12  [severity: wrong]
Where: answer paragraph 1
Claim: "row $i$ of the result subtracts the dot product of column $i$ instead of its own"
Problem: Without `keepdims`, `(g * s).sum(-1)` is the vector d of row dot products, d_j = <g_j, s_j>, and broadcasting
it as a row vector gives `wrong[i, j] = s[i, j] * (g[i, j] - d[j])`. So entry (i, j) subtracts the dot product of
*row j*. No column dot product is computed at all, and a row does not subtract a single wrong number: each column j
of the result uses row j's number. Probe on a random 5x5 batch: `np.allclose(wrong, s*(g - d[None, :]))` is True, and
`np.isclose(wrong, right)` is True on the diagonal only.
Fix: "the row sums have shape (5,), broadcasting lays them along the last axis, and entry (i, j) subtracts the dot
product of row j instead of row i: only the diagonal comes out right."

## iq:iv3:implement-deep-learning:36  [severity: wrong]
Where: answer paragraph 4
Claim: "two layers with identical weights receive identical gradients and stay identical"
Problem: This is the symmetry argument for identical *units within one layer*. It does not hold for two different
layers. Stacked layers that start with equal weight matrices get different gradients, because their inputs and their
upstream gradients differ (dW1 = x^T delta1, dW2 = h^T delta2). Probe in JAX: W1 = W2 drawn from one key, loss
mean((relu(x W1) W2)^2), and `jnp.allclose(grad[0], grad[1])` is False. Within a layer the draws are still i.i.d., so
key reuse breaks no symmetry. The real harm is that the layers start correlated (for equal shapes, identical), which is
not the independent initialisation the scheme assumes, and that it is irreproducible once shapes change.
Fix: Drop the "identical gradients ... stay identical" sentence. Say that reused keys make equal-shaped layers start
with the same matrix, and correlated ones otherwise, which is not the independent initialisation the variance argument
assumes. Then say that reuse is a correctness bug because it silently changes the model, not a style point.

## iq:iv3:implement-deep-learning:2  [severity: misleading]
Where: answer paragraph 3 (and the floor in the listing)
Claim: "When both values are $10^{-12}$ and $0$ ... the floor of $10^{-8}$ makes such pairs score near zero", and
"A correct gradient then scores near $10^{-8}$"
Problem: (a) With the listing's formula, 1e-12 against 0 scores |1e-12|/1e-8 = 1e-4: that is not near zero, and it is
10,000 times the score the answer gives for a correct gradient. (The test asserts only `< 1e-3`, and it uses x**4 at
0, where the central difference is exactly 0 by symmetry.) (b) More important, the float64 noise of a central
difference is about eps*|f|/(2h), roughly 1e-10 * |f|. A floor of 1e-8 is therefore too small whenever a true gradient
entry is 0 and |f| is not tiny. Probe: f(x) = 100 exp(x0 - c) - 100 (x0 - c) + sum(a sin x[1:]), with the exact
analytic gradient (0 in coordinate 0), at 200 random points. `grad_check` returns up to 1.0, a 100 % "error" for a
correct gradient. The answer's own rounding paragraph computes this noise (1e-16/1e-6) but never ties it to the floor.
Fix: State that the floor must exceed the finite-difference noise, of order eps*|f|/h (about 1e-10 |f| here). Either
scale it with |f|, or add an absolute tolerance (e.g. score |num - grad| / max(|num|, |grad|, atol) with atol ~1e-6).
Correct "near zero" to the actual 1e-4, or change the floor.

## iq:iv3:implement-deep-learning:9  [severity: misleading]
Where: \iqfollow
Claim: "For a single contraction NumPy hands it to BLAS when it can"
Problem: Not with the default `optimize=False`. Then `np.einsum` runs its own C loops (c_einsum). Only with `optimize`
set does it dispatch pairwise contractions to `tensordot`/BLAS. Probe with numpy 2.2.6, one thread, 400x400
`ij,jk->ik`: einsum default 9.3 ms, `optimize=True` 2.3 ms, `a @ b` 2.3 ms. With a multithreaded BLAS the gap is
larger.
Fix: "By default `einsum` uses its own loops, which are fine for elementwise-and-sum patterns like the diagonal. For a
matrix-product-shaped contraction, pass `optimize=True` (or use `@`/`tensordot`) to reach BLAS. With three or more
operands, `optimize` also chooses the order of the pairwise products, which can change the cost by orders of
magnitude."

## iq:iv3:implement-deep-learning:23  [severity: incomplete]
Where: answer paragraph 4 / listing `iv_batchnorm.py`
Claim: "With a batch of one row in training mode ... the unbiased correction divides by zero. PyTorch refuses: it
raises a ValueError"
Problem: The stem asks for running statistics that "stay identical to PyTorch's" and asks what happens with one row in
training. The listing does not refuse. `BatchNorm1d(3)(np.array([[1., 2., 3.]]))` returns zeros (beta), emits only a
RuntimeWarning, and leaves `running_var = [nan, nan, nan]`: the running estimate is silently poisoned for every later
evaluation. The test checks PyTorch's ValueError, but only the NumPy layer's *evaluation*-mode single row, so this
path is untested.
Fix: Add `if self.training and len(x) < 2: raise ValueError("Expected more than 1 value per channel when training")`
(or another explicit guard), say so in the answer, and test it.

## iq:iv3:implement-deep-learning:27  [severity: incomplete]
Where: listing `iv_tape.py` / answer paragraph 1
Claim: "reading it backwards visits each node after every node that uses it ... The backward pass is then four lines"
Problem: Each gradient is reset to the scalar 0.0. So a tape entry that is not an ancestor of `loss` calls its vjp on
the scalar 0.0, and the matmul vjp `0.0 @ b.value.T` raises. Probe: `h = matmul(x, W); loss = mean_square(relu(h));
other = matmul(x, W); grad(loss, [W])` gives `ValueError: matmul: Input operand 0 does not have enough dimensions`.
Recording a second output (a metric, a second head) before calling `grad` is ordinary use.
Fix: Skip entries whose output gradient is still the initial 0 (`if out.grad is None: continue`, starting grads at
None), or initialise each gradient with `np.zeros_like(value)`. Mention in the answer that entries off the loss's path
are skipped.

## iq:iv3:implement-deep-learning:13  [severity: minor]
Where: \iqfollow
Claim: "It is much slower than a buffered add."
Problem: This was true before NumPy 1.25, which rewrote `ufunc.at`. With the venv's numpy 2.2.6, 100,000 indices into a
(1000, 64) table take 0.028 s with `np.add.at` against 0.026 s with the buffered `G[idx] += g`.
Fix: "Before NumPy 1.25 it was much slower than a buffered add; it is now close. `np.bincount` per column or a one-hot
product remain alternatives."

## iq:iv3:implement-deep-learning:10  [severity: minor]
Where: \iqwrong
Claim: "it appears in `parameters()`, so a weight decay or an optimiser state may touch it"
Problem: PyTorch's built-in optimisers skip parameters whose `.grad` is None, so a `requires_grad=False` parameter is
neither decayed nor given state. Probe: SGD and AdamW with `weight_decay=0.5` leave it at [1, 1, 1]. The real hazards
of a frozen Parameter are elsewhere. Code that "unfreezes everything" (`for p in model.parameters():
p.requires_grad_(True)`) makes it trainable. It is counted as a parameter. And DDP broadcasts buffers
(`broadcast_buffers=True`) but not parameters after construction.
Fix: Replace the reason with one of those, e.g. "it appears in `parameters()`: an unfreeze loop makes it trainable,
parameter counts include it, and DDP's buffer broadcast skips it".

## iq:iv3:implement-deep-learning:24  [severity: minor]
Where: answer paragraph 4
Claim: "The column matrix is $k_h k_w$ times larger than the input."
Problem: That holds for stride 1 with "same" padding. With the stem's own stride of 2, the ratio is about
k_h k_w / s^2. Probe on (1, 3, 56, 56), k = 3, padding 1: 9.0 at stride 1, 2.25 at stride 2.
Fix: "about $k_h k_w / s^2$ times the input (nine times for a 3x3 kernel at stride 1)".

## iq:iv3:implement-deep-learning:15  [severity: minor]
Where: test (`test_q15`)
Claim: test comment "wrong: the ReLU mask taken from the layer's output after the next layer, i.e. from acts[i + 1]"
Problem: The block under that comment runs only the correct `mlp_loss_grads` and asserts that it matches autograd. No
wrong version is built or shown to fail, so the chapter's "each answer has a mutant" rule is not met here.
Fix: Write the off-by-one mask (`acts[i + 1]`, or the mask applied before `@ W.T`) inline and assert that it
disagrees with autograd.

## iq:iv3:implement-deep-learning:21  [severity: minor]
Where: answer paragraph 3, and test
Claim: "The `max(1, \ldots)` keeps a schedule with no decay phase from dividing by zero"
Problem: The cosine line is reached only when warmup <= step < total, so total - warmup >= 1 there, and the `max` can
never act. If total <= warmup, the function returns from the warmup or the floor branch first. The sentence describes
a protection that does not occur. Also, the mutant test `assert 3e-4 * 0 / 100 == 0.0` is a tautology: it never runs a
`step / warmup` schedule.
Fix: Drop the sentence (or the `max`). Make the mutant a real `lr_at` variant whose rate at step 0 is asserted to be 0
while the step-99 check fails.

## iq:iv3:implement-deep-learning:14  [severity: minor]
Where: test (`test_q14`)
Claim: test comment "wrong product rule (tangents multiplied) gives 0 for x * x at tangent 1"
Problem: Multiplying the tangents gives 1*1 = 1, as the answer's \iqwrong correctly says, not 0. The mutant is never
run either: the assertion checks only the correct class.
Fix: Correct the comment to "gives 1 instead of 6" and add the inline wrong `__mul__` with an assertion that it
fails.

## iq:iv3:implement-deep-learning:7  [severity: minor]
Where: question / answer paragraph 1
Claim: "without it, the mean is $1 - p = 0.7$"
Problem: The stem leaves p symbolic, and 0.7 appears from nowhere: p = 0.3 is the test's value, not the stem's.
Fix: "the mean is $1 - p$ (0.7 for p = 0.3)", or give p = 0.3 in the stem.

## iq:iv3:implement-deep-learning:37  [severity: minor]
Where: answer paragraph 3
Claim: "every output position contributes to the input pixel at $(i + s\,p, j + s\,q)$"
Problem: p and q are never defined. In a question about "a stride and a padding", p reads as the padding. The
coordinates are also those of the padded image, which is cropped afterwards.
Fix: "the output position $(u, v)$ contributes to the padded input pixel $(i + s u, j + s v)$".

## iq:iv3:implement-deep-learning:39  [severity: minor]
Where: answer paragraph 1
Claim: "With Adam at $10^{-3}$, batches of 32 and 30 epochs on 1000 training digits"
Problem: `np.array_split(perm, len(y) // batch)` makes 31 batches: 8 of 33 rows and 23 of 32. A reader who
reimplements with batches of exactly 32 (32 batches, the last of 8) will not get the quoted 0.97 / epoch 28 / 0.960.
Fix: "31 batches of 32 or 33 rows", or change the split to fixed batches of 32.

No finding: iq:iv3:implement-deep-learning:6, iq:iv3:implement-deep-learning:25, iq:iv3:implement-deep-learning:19,
iq:iv3:implement-deep-learning:33, iq:iv3:implement-deep-learning:35, iq:iv3:implement-deep-learning:11,
iq:iv3:implement-deep-learning:17, iq:iv3:implement-deep-learning:40, iq:iv3:implement-deep-learning:38,
iq:iv3:implement-deep-learning:4, iq:iv3:implement-deep-learning:1, iq:iv3:implement-deep-learning:26,
iq:iv3:implement-deep-learning:32, iq:iv3:implement-deep-learning:22, iq:iv3:implement-deep-learning:16,
iq:iv3:implement-deep-learning:29, iq:iv3:implement-deep-learning:8, iq:iv3:implement-deep-learning:20,
iq:iv3:implement-deep-learning:34, iq:iv3:implement-deep-learning:28, iq:iv3:implement-deep-learning:5,
iq:iv3:implement-deep-learning:30, iq:iv3:implement-deep-learning:18, iq:iv3:implement-deep-learning:31,
iq:iv3:implement-deep-learning:3
