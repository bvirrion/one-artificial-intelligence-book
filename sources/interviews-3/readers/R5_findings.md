# R5 findings (chapter 6, debug-ml-code)
Read: 60 of 60 questions, in the shuffled order.

Chapter tests: `OMP_NUM_THREADS=1 ... pytest -q tests` gives 63 passed. Every check fails on its `bug_*.py` and passes on
its `fix_*.py`, and every symptom in `SYMPTOMS` reproduces. My probes are in the scratch directory (`p1.py` to `p4.py`).

## iq:iv3:debug-ml-code:1  [severity: wrong]
Where: question; answer paragraph 2
Claim: stem "training loss stalls at $1.859$ on a batch where the model's own predictions give a mean squared error of
$1.772$"; answer "The model learns to predict the mean and stops there, which is why the number sits at $1.859$ while the
per-row error of the same predictions is $1.772$."
Problem: both numbers are measured on an **untrained** `nn.Linear(3, 1)` (seed 1), not at a stall (`symptoms.mse_shape`
does no training). At the stall the answer describes, the two numbers are equal. The all-pairs loss is
$\frac1B\sum_i(\hat y_i-\bar y)^2+\operatorname{var}(y)$. Its minimum is at $\hat y_i=\bar y$, and there the per-row MSE
is also $\operatorname{var}(y)$. I trained the bug with SGD for 2,000 steps on the same batch: pair loss $1.5541$,
per-row MSE $1.5541$, $\operatorname{var}(y)=1.5541$, every prediction $0.4373=\bar y$. So "stalls at 1.859" is false, and
the gap $1.859$ vs $1.772$ cannot be explained by "predicts the mean".
Fix: either call the numbers what they are ("on a batch where the per-row MSE is 1.772, this loss returns 1.859"), or
quote the stall: "training stalls at $1.554 = \operatorname{var}(y)$, where every prediction equals the mean target".
Then drop "which is why the number sits at 1.859 while ... 1.772".

## iq:iv3:debug-ml-code:54  [severity: wrong]
Where: answer paragraph 3 ("within 5%"), paragraph 2 ("every gradient ... full 11 bits"), paragraph 4 ("makes the scaled
loss infinite")
Claim: "The test compares the scaled gradients with the gradients computed in float32, within $5\%$"; "With a factor of
$2^{12}$, the gradients sit around $10^{-4}$, where float16 still has its full 11 bits"; "a factor of $2^{16}$ makes the
scaled loss infinite and every gradient NaN".
Problem:
(a) `dbg_checks.loss_scale` uses `torch.allclose(got, w_.grad, rtol=0.05)` with the default `atol=1e-8`. The gradients
are all $\le 3.1\times10^{-8}$, so the atol does most of the work. The fixed gradients have relative errors
$(0.009, 0.015, 0.772, 0.048)$: the third is off by **77 %** ($-6.84\times10^{-10}$ against $-3.86\times10^{-10}$). With
`atol=0` the fix fails the check. The error does not come from underflow: it stays at 76 % with a scale of $2^{14}$ or
$2^{15}$. It comes from the forward pass in float16, where $x@w\approx10^{-3}$ is rounded with an absolute error near the
size of the true residual signal. Loss scaling cannot remove it. So "divides the gradients ... gives the true gradient" and
"within 5 %" are both false for this case.
(b) The scaled gradients are $1.27\times10^{-4}$, $1.06\times10^{-4}$, $1.58\times10^{-6}$ and $2.54\times10^{-5}$. Two of
them are below float16's smallest normal, $6.1\times10^{-5}$, so they are subnormal and do not have 11 bits.
(c) The float16 loss itself is $0.0$: the true loss is $1.0\times10^{-8}$, below half of $2^{-24}$. `loss * 2**16` is
$0.0$, not infinite. The NaN comes from the backward seed: $d(\text{loss}\cdot s)/d\,\text{loss}=s$ in float16 is $+\infty$,
and $\infty$ times residuals of mixed sign gives $\infty-\infty$ in the matmul backward.
Fix: assert with `atol=0` and a tolerance the fix really meets, or choose a test where the forward pass is exact enough,
e.g. residuals that do not cancel. Say that loss scaling fixes underflow in backward, not rounding in the float16 forward
pass. Replace "makes the scaled loss infinite" with "the scale itself is not representable in float16, so the gradient
seed of the backward pass is infinite". The forward loss here is 0 in float16 either way, which deserves one sentence.
"Gradients around $10^{-4}$" should become "the two largest lifted to about $10^{-4}$; the others are still subnormal but
non-zero".

## iq:iv3:debug-ml-code:26  [severity: wrong]
Where: answer paragraph 4
Claim: "With causal masking ... The rows near the start then sum to large values and the late rows to small ones".
Problem: it is the other way round. With `softmax(dim=-2)` and a causal mask, column $k$ is shared among queries
$i\ge k$. Row 0 sees only key 0, which it shares with all $T$ queries, so it gets about $1/T$. The last row holds the whole
weight of key $T-1$ (1.0) plus a share of every other column, about $H_T$. Probe (200 random draws, $T=6$, $d=8$): mean row
sums $0.16, 0.35, 0.63, 0.95, 1.46, 2.44$. One draw gives $0.09, 0.17, 1.07, 1.22, 1.35, 2.11$.
Fix: "The rows near the start then sum to small values and the late rows to large ones (the last row always holds the whole
weight of the last key)".

## iq:iv3:debug-ml-code:27  [severity: wrong]
Where: answer paragraph 2
Claim: "the rate after one epoch would be $0.1 \times 0.5^{1000}$, which is zero in float64".
Problem: $0.1\times0.5^{1000}=9.33\times10^{-303}$. That is a normal float64; the smallest normal is
$2.2\times10^{-308}$, and the smallest subnormal is $4.9\times10^{-324}$. Python prints `9.332636185032189e-303`, and
`== 0.0` is False.
Fix: "which is about $10^{-302}$: zero for every practical purpose" (float64 underflows to 0 only after about 1,075
halvings).

## iq:iv3:debug-ml-code:37  [severity: wrong]
Where: answer paragraph 2 (last sentence), paragraph 5
Claim: "A pushed pair at zero distance then gets a large but finite gradient."; "The gradient of
\texttt{torch.linalg.norm(x)} at $x = 0$ is NaN for the same reason".
Problem: (a) With the fix, a pushed pair at exactly zero distance gets a gradient of **exactly 0**. `clamp_min` passes
no gradient below its bound, and $\partial s/\partial a=2(a-b)=0$ anyway. For $0<d\le10^{-6}$ the gradient is also 0
because of the clamp. Above that it is bounded by $2m$: the derivative of $d$ with respect to $a$ is a unit vector.
Probe: gradient $(0,0)$ at $d=0$ and at $d=10^{-7}$, and $(-1.998, 0)$ at $d=10^{-3}$. Nothing is "large". The
practical point is the reverse: coincident pushed pairs get no push at all.
(b) In PyTorch 2.14 (the `.venv`), `torch.linalg.norm(zeros(3)).backward()` gives a gradient of `[0, 0, 0]`, not NaN:
PyTorch's norm backward masks the zero norm. It is `torch.sqrt((x**2).sum())` that gives `[nan, nan, nan]`.
Fix: (a) "A pushed pair at zero distance gets a zero gradient, finite but useless, and the pushed term's gradient is
bounded by $2m$ elsewhere." (b) "The same trap hides in a hand-written norm, \texttt{sqrt((x**2).sum())}, whose
gradient at $x=0$ is NaN; \texttt{torch.linalg.norm} special-cases zero and returns 0."

## iq:iv3:debug-ml-code:42  [severity: misleading]
Where: \iqwrong
Claim: "Testing only that the output shape is right and that position 0 is unchanged. At position 0 every rotation is the
identity, so both versions agree there."
Problem: `rotate` is the identity at position 0, but the attention output at position 0 is not. This attention has no
mask, so output row 0 is $\sum_j w_{0j} R_j v_j$, which mixes values rotated at every position. Probe: the bug and the
fix differ by $1.27$ at output row 0 with positions $0..5$. A test "position 0 is unchanged" would catch the bug, so it is
not the classic wrong answer it is given as.
Fix: make the wrong answer "testing only the shape, and that `rotate` leaves a vector at position 0 unchanged", or drop
the position-0 part.

## iq:iv3:debug-ml-code:41  [severity: misleading]
Where: answer paragraph 4
Claim: "Large finite values also need care in float16, where $-10^9$ overflows to $-\infty$".
Problem: with the code as written (`masked_fill(..., -1e9)`), a float16 score tensor does not overflow silently. It raises
`RuntimeError: value cannot be converted to type c10::Half without overflow` (checked in the `.venv`). Only an additive
mask built in float32 and cast, or `scores + (-1e9)`, gives $-\infty$.
Fix: "in float16, \texttt{masked\_fill} with $-10^9$ raises an overflow error (and an additive $-10^9$ becomes
$-\infty$); the dtype's minimum is the safe choice".

## iq:iv3:debug-ml-code:14  [severity: misleading]
Where: answer paragraph 4
Claim: "differentiating $\log p$ in $p$ gives $1/p$, which overflows long before $p$ reaches zero".
Problem: in float32, $1/p$ overflows only for $p<1/\text{FLT\_MAX}=2.94\times10^{-39}$, which is already below the
smallest normal number ($1.18\times10^{-38}$). So it overflows only in the subnormal range, just before zero. In the
failing case the problem is that $p$ is exactly 0: $1/0=\infty$, then $\infty\cdot0=\text{NaN}$ through the softmax
backward.
Fix: "gives $1/p$, which is infinite once $p$ underflows (and huge just before), so the gradient through the softmax
becomes $\infty \cdot 0 = $ NaN".

## iq:iv3:debug-ml-code:24  [severity: misleading]
Where: answer paragraph 2
Claim: "The original lets the stream grow as blocks add to it, so on inputs with a spread of 3 its outputs average
$2.89$."
Problem: the symptom runs one block (`model.blocks[0]`) of an untrained tiny GPT. The input's own spread is $2.894$ and
the block's output is $2.893$: the stream did not grow, it kept the input's scale. "Grow ... so ... 2.89" explains the
number wrongly, since 2.89 is below 3.
Fix: "The original adds small branch outputs to the stream and leaves its scale alone, so on inputs with a spread of
2.89 its outputs keep a spread of $2.89$."

## iq:iv3:debug-ml-code:14  [severity: ambiguous]
Where: question
Claim: "With logits $(0, 200)$ and the label 0 in the first row, this loss returns \texttt{inf}; the right value is
$100.157$."
Problem: $100.157$ is the mean over two rows, and the stem never gives the second row: logits $(1, 2)$, label 1, as in
the answer and `dbg_checks.log_softmax`. A candidate who re-derives would get 200 for the one row given.
Fix: "With logits $(0, 200)$, label 0, and $(1, 2)$, label 1, ...".

## iq:iv3:debug-ml-code:51  [severity: ambiguous]
Where: question
Claim: "For row \num{60000} of a table with \num{40000} columns, this function returns $-1894967289$."
Problem: the value includes column 7 ($2{,}400{,}000{,}007-2^{32}$), but the stem never says column 7. Without it the
reader gets $-1{,}894{,}967{,}296$.
Fix: "For row \num{60000}, column 7, of a table ...".

## iq:iv3:debug-ml-code:3  [severity: minor]
Where: \iqwrong
Claim: "Classic wrong answer: Using \texttt{keepdims=True} with axis 0 is fine but unnecessary".
Problem: the text says the answer is fine, so it is not a wrong answer, and it does not answer the question either.
Fix: replace it with a real wrong answer, e.g. "transposing X, standardising rows, and forgetting to transpose back", or
"fixing only the mean's axis and leaving `std(axis=1)`".

## iq:iv3:debug-ml-code:20  [severity: minor]
Where: \iqwrong
Claim: "Normalising after the product, dividing by the outer product of the norms. That is correct too".
Problem: a "classic wrong answer" that the text calls correct. (Q1, Q18, Q22 and Q31 use "it works, but..." in the same
slot, which is weaker but defensible; this one and Q3 are not wrong at all.)
Fix: use a real wrong answer, e.g. "keeping `axis=0` and adding `keepdims=True`: it still broadcasts and is still wrong".

## iq:iv3:debug-ml-code:4  [severity: minor]
Where: answer paragraph 4
Claim: "A test on a model that is always right would not catch it: when every prediction is right the table still has
off-diagonal matches, so the bug's value stays below 1, but a loose assertion like \emph{greater than 0.4} would pass."
Problem: the sentence contradicts itself. If the bug's value stays below 1, an exact test on a perfect model (`== 1`)
does catch it, unless all labels are equal. Only the loose assertion misses it.
Fix: "A test on a perfect model catches it only if it asserts exactly 1: the bug gives about $1/C$, and a loose assertion
such as \emph{greater than 0.4} could pass."

## iq:iv3:debug-ml-code:15  [severity: minor]
Where: answer paragraph 4
Claim: "a test with only one sign would pass on the bug half of the time".
Problem: there is nothing random here. A test where every pixel gets darker ($a>b$) passes on the bug every time, and a
test where every pixel gets brighter fails every time.
Fix: "a test where every pixel gets darker passes on the bug".

## iq:iv3:debug-ml-code:11  [severity: minor]
Where: answer paragraph 3
Claim: "a clipping threshold tuned for the true gradient now clips four times more often".
Problem: the clipping frequency is not multiplied by 4. The clip now fires whenever the true norm exceeds $c/4$, and how
often that happens depends on the norm's distribution.
Fix: "now fires whenever the true norm exceeds a quarter of the threshold".

## iq:iv3:debug-ml-code:53  [severity: minor]
Where: answer paragraph 1
Claim: "here $-8.0$, a single spacing below the true $1.025$".
Problem: $-8$ is one spacing (8) below 0, and $9.025$ below the true value. The representable results nearest the truth
are 0 and 8.
Fix: "here $-8.0$, one spacing below zero and about 9 below the true $1.025$".

## iq:iv3:debug-ml-code:42  [severity: minor]
Where: answer paragraphs 3 and 4
Claim: paragraph 3 says the invariance test catches "mixing the two halves of the layout"; paragraph 4 says "That last
bug is worth a word ... the invariance test does not catch it, since both layouts are invariant."
Problem: as written, the same bug is first caught and then not caught. The two sentences mean different bugs (mixing the
layouts between $q$ and $k$, against using the other layout with a checkpoint), but the text calls them the same bug.
Fix: in paragraph 3 write "rotating $q$ and $k$ with different pairings"; in paragraph 4 start with "A related mismatch
is not caught: ...".

## iq:iv3:debug-ml-code:2  [severity: minor]
Where: \iqfollow
Claim: "here row 2 holds $2.179$".
Problem: $2.179$ is the second row (index 1). The stem lists the sums in order $1.076, 2.179, \dots$, so "row 2" reads as
the third row, which holds $0.499$.
Fix: "here the second row holds $2.179$".

## iq:iv3:debug-ml-code:35  [severity: minor]
Where: answer paragraph 5
Claim: "\texttt{names.index(x)} for each label, which is quadratic in the number of classes".
Problem: it costs $O(N\cdot C)$ for $N$ labels and $C$ classes, which is linear in $C$ for a fixed $N$, not quadratic.
Fix: "which costs $O(NC)$; the dictionary is $O(N)$".

## iq:iv3:debug-ml-code:8  [severity: minor]
Where: answer paragraph 3
Claim: "The bug's weights differ in the first decimal."
Problem: they differ by more than a unit: bug $w=(-0.72, -2.63, -1.12)$, $b=0.65$, against fix $(0.84, -1.92, 0.35)$,
$b=0.26$ (probe). "In the first decimal" suggests a small gap.
Fix: "The bug's weights are wrong by more than 1."

No finding: iq:iv3:debug-ml-code:13, 25, 22, 12, 43, 50, 48, 9, 57, 44, 29, 59, 60, 58, 7, 40, 6, 28, 18, 49, 52, 33, 32,
5, 16, 23, 46, 56, 39, 30, 45, 38, 31, 55, 34, 10, 19, 47, 17, 36, 21.
