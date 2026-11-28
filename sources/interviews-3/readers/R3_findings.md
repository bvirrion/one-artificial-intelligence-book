# R3 findings (chapter 4, implement-llm-parts)
Read: 50 of 50 questions, in the shuffled order.

Chapter tests: `52 passed, 6 warnings in 3.75s`. Probes in my scratch directory (`probe1.py`, `probe2.py`, `probe3.py`), run with `.venv/bin/python`, one thread, under the memory cap.

## iq:iv3:implement-llm-parts:5  [severity: wrong]
Where: answer paragraph 1 (and the "direction" part of the question)
Claim: "by Jensen's inequality, the mean of $e^{x_i}$ is at least $e^{\bar x}$, so it is biased upwards."
Problem: Jensen compares the mean of $e^{x_i}$ with $e^{\text{unweighted mean of } x_i}$. The pooled perplexity uses the token-weighted mean, so with unequal lengths the direction can go either way. Counterexample (probed): a 1-token sequence with loss 0 and a 100-token sequence with loss 2. The pooled perplexity is $e^{200/101} = 7.24$, and the mean of the per-sequence perplexities is $(1 + e^2)/2 = 4.19$, which is *lower*. The test's own example only shows the upward case.
Fix: "With equal lengths it is biased upwards (Jensen). With unequal lengths it weights sequences instead of tokens, and the error can go either way. It is high when short sequences are hard, as here, and low when long sequences are the hard ones."

## iq:iv3:implement-llm-parts:29  [severity: wrong]
Where: answer paragraph 3
Claim: "Without them, $\beta(\log\pi_c - \log\pi_r)$, the loss pushes pairs the reference already ranked correctly as hard as the others"
Problem: This is the wrong way round. Without the reference, a pair the reference already ranks correctly starts with a positive margin, so its gradient weight $\sigma(-z)$ is *smaller* and it is pushed *less*. With the reference terms, every pair starts at $z = 0$ and is pushed equally hard ($\beta/2n$), whatever the reference thought of it.
Fix: "Without them, a pair the reference already ranks correctly starts with a positive margin and is pushed less, so the loss mostly rewards rankings the model already had. With them, every pair starts at margin 0 and the loss measures only the change from the reference."

## iq:iv3:implement-llm-parts:34  [severity: misleading]
Where: answer paragraph 3
Claim: "with learned or rotary positions, a document starting at index 1000 of the row would be trained at positions it never occupies at inference."
Problem: This holds for learned (absolute) positions, but not for rotary ones. With the document mask, a token only attends inside its own document, and rotary scores depend only on $m - n$. A document starting at 1000 then gets the same attention as one starting at 0 (up to rounding). Resetting positions matters only for absolute position encodings.
Fix: "With learned absolute positions, a document starting at index 1000 would be trained at positions it never occupies at inference. With rotary positions and this mask, only differences matter, so a reset changes nothing but rounding."

## iq:iv3:implement-llm-parts:39  [severity: misleading]
Where: answer paragraph 3
Claim: "stride $C - 1$ costs about $N/C$ passes and gives most tokens a large share of the context."
Problem: With stride $C - 1$ the window starts one token before its first new target. The new targets then get 1, 2, …, $C - 1$ tokens of context, about $C/2$ on average. That is almost the disjoint case the answer calls a worse estimate. In general, stride $s$ guarantees each scored token at least $C - s$ tokens of context.
Fix: "Stride $s$ gives every scored token at least $C - s$ tokens of context, at about $N/s$ passes. Stride $C - 1$ is almost disjoint windows; the usual compromise is $s = C/2$, which gives every token at least half the context."

## iq:iv3:implement-llm-parts:28  [severity: misleading]
Where: \iqwrong
Claim: "Calling `opt.step()` before `loss.backward()`. Each step then applies the previous step's gradients, one step late, and a loss that still falls hides the swap."
Problem: That is true only if `zero_grad` comes after the step. The listing's loop calls `zero_grad(set_to_none=True)` first. Moving `step` before `backward` in that loop gives zero_grad, step (no gradients, so AdamW skips every parameter), backward, and then the next zero_grad wipes them. The model never changes. Probe: the listing's loop with step and backward swapped, 50 steps: first loss 3.6808, last loss 3.6808.
Fix: "With `zero_grad` at the top of the loop, as here, the step sees no gradients and the loss never moves. With `zero_grad` after the step, each step applies the previous gradients one step late, and the falling loss hides it."

## iq:iv3:implement-llm-parts:26  [severity: misleading]
Where: answer paragraphs 1 and 3
Claim: "the model learns that a new document starts with whatever the shuffling put next" / "they are systematically wrong, and they teach the model something false about the end-of-text token"
Problem: Over a shuffled corpus, the target after an end-of-text token is a draw from the distribution of first tokens of documents. Training on it teaches $P(\text{first token} \mid \text{eos})$, which is true. It is how a GPT-2-style model generates a fresh document after `<|endoftext|>`. The noise is only per example, and many pretraining setups keep these targets on purpose. Masking them is a valid choice, but the stated reason is overstated.
Fix: "Unmasked, each end-of-text token is trained to predict the first token of an unrelated document: per example it is noise, in aggregate it teaches the distribution of document starts. Masking removes the noise at the price of never learning what follows an end-of-text."

## iq:iv3:implement-llm-parts:37  [severity: misleading]
Where: answer paragraph 3
Claim: "Breaking out of the candidate loop once the beam is full is safe, since the candidates are sorted: every later one scores lower."
Problem: The break also discards every *finished* candidate ranked below the `width`-th live one. Such a candidate can still beat the final answer, because live beams only lose score as they grow. Probe: the same function without the `break` returns a different sequence in 92 of 600 cases (seeds 0–199 of the test's `_markov`, widths 1–3, n = 4). Keeping only the finished hypotheses that rank inside the beam is a common convention, and it is what makes width 1 exactly greedy. But it is a choice, not something with no effect.
Fix: "The break also drops finished hypotheses ranked below the beam. That is a deliberate convention (an end-of-sequence counts only if it ranks within the top `width`), which makes width 1 exactly greedy. Collecting them all would return a different sequence in some cases."

## iq:iv3:implement-llm-parts:3  [severity: misleading]
Where: answer paragraph 2, and the code against the question
Claim: "with `remove_duplicate=True`, the head would vanish from the breakdown without explanation … Making the deduplication explicit, by object identity, gives a breakdown whose total is the true one"
Problem: (1) The default `named_parameters()` already removes duplicates by object identity and keeps the first name. The listing is therefore exactly equivalent to `for name, p in model.named_parameters()`, and its head vanishes in the same way (the test asserts `"head" not in counts2`). The contrast the paragraph draws does not exist. (2) The stem asks for *trainable* values, but the code never checks `p.requires_grad`, so frozen parameters are counted. Q41's code does filter them.
Fix: Say that the default `named_parameters()` gives the same breakdown and that the explicit loop only makes the rule visible. Add `if not p.requires_grad: continue`, or drop "trainable" from the stem.

## iq:iv3:implement-llm-parts:17  [severity: minor]
Where: answer paragraph 3
Claim: "Longest first matters when one special is a prefix of another: with `<|end|>` and `<|endoftext|>`"
Problem: `<|end|>` is not a prefix of `<|endoftext|>`: after `<|end` one has `|` and the other `o`. The regular expression fails on `<|end|>` and moves on, so with these two the order does not matter. The example illustrates nothing.
Fix: Use a real prefix pair, such as `<|end` and `<|endoftext|>`, or `<eos>` and `<eos2>`.

## iq:iv3:implement-llm-parts:25  [severity: minor]
Where: answer paragraph 3
Claim: "The held tail is at most one character shorter than the longest stop string"
Problem: The code holds at most `len(s) - 1` characters, so the tail is *at least* one character shorter than the longest stop string. As written, the sentence says the opposite.
Fix: "The held tail is at most one character less than the longest stop string."

## iq:iv3:implement-llm-parts:42  [severity: incomplete]
Where: answer paragraph 1 (the "no gradient at all" part)
Claim: "A token gets no gradient when the clipped term is the smaller: …"
Problem: The answer misses the other common case: a zero advantage gives no gradient whatever the ratio. That is every token of a group whose answers all score the same (Q31's group), and of course every masked token.
Fix: Add: "and whenever its answer's advantage is 0, as in a group whose answers all score the same."

## iq:iv3:implement-llm-parts:38  [severity: incomplete]
Where: answer paragraph 4
Claim: "the random states of NumPy and Python if they are used"
Problem: The list leaves out PyTorch's own global CPU and CUDA generators, which dropout and any `torch.rand` without a generator use. That is the most common source of a resumed run that is not bitwise equal. The test passes only because `lab.gpt` has no dropout.
Fix: Add "PyTorch's global generators (`torch.get_rng_state`, `torch.cuda.get_rng_state_all`) if dropout or unseeded draws are used".

## iq:iv3:implement-llm-parts:28  [severity: minor]
Where: answer paragraph 2
Claim: "a model whose causal mask leaks the future would solve this far faster"
Problem: In this setup (the test draws `y` independently of `x`), the future inputs carry no information about the targets, so a leaking mask gives no shortcut. The sentence holds for the usual shifted targets, $y_t = x_{t+1}$, but not here.
Fix: Say that holds when the targets are the shifted inputs, or drop it here.

## iq:iv3:implement-llm-parts:4  [severity: minor]
Where: \iqwrong
Claim: "the model learns to predict the previous token, and its loss falls just as fast."
Problem: With `x = w[:, 1:]`, `y = w[:, :-1]`, the target at position $t \ge 1$ is the input at $t - 1$, which a causal model sees. It becomes a copy task, and the loss falls much faster and much lower than real language modelling. That suspiciously low loss is how the bug is caught. "Just as fast" suggests it cannot be seen.
Fix: "…the model learns to copy the previous token, and its loss falls far faster and lower than it should: a too-good loss is the symptom."

## iq:iv3:implement-llm-parts:23  [severity: minor]
Where: \iqwrong
Claim: "Normalising the probabilities after the filter … The filter must never empty a row, which the strict inequality guarantees."
Problem: (1) Normalising after the filter is not a mistake; every sampler does it through the softmax. The classic wrong answer is the filter that empties a row, which the first paragraph already covers. (2) The guarantee holds only for $p > 0$. With $p = 0$, `before >= p` drops the first token too. Probe: `top_p_filter([[1, 0]], 0.0)` returns `[[-inf, -inf]]`.
Fix: Name the real slip (the cumulative sum including the token itself), and say "for $p > 0$", or clamp $p$.

## iq:iv3:implement-llm-parts:48  [severity: minor]
Where: answer paragraph 3
Claim: "the running statistics are three small numbers per query"
Problem: The running output `acc` is a vector of $d_h$ values, so the state is two scalars and a $d_h$-vector, not three numbers.
Fix: "two numbers and one output vector per query".

## iq:iv3:implement-llm-parts:49  [severity: ambiguous]
Where: question and answer paragraph 1
Claim: "After a prompt of 4 tokens and 10 generated ones, each layer's key cache has shape $(4, 14, 8)$"
Problem: 14 is right only because the loop also feeds the 10th generated token through `step`, a step whose logits are never used. A candidate who stops after producing the 10th token gets 13 positions. The answer does not say which convention it uses.
Fix: Add "the loop also feeds the 10th token, so the cache holds 4 + 10 = 14 positions; stopping as soon as it is produced leaves 13."

## iq:iv3:implement-llm-parts:36  [severity: minor]
Where: answer paragraph 1 ("fail cleanly")
Claim: "an empty free list raises `MemoryError`"
Problem: When the very first append of a *new* sequence fails, `tables.setdefault` has already made an empty table, but no length. A later `release` of that sequence then raises `KeyError`. Probe: pool of 1 block, filled by `a`. `append("b")` raises `MemoryError` and leaves `tables == {'a': [0], 'b': []}`. Then `release("b")` raises `KeyError: 'b'`.
Fix: Check for a free block before `setdefault`, or say that a failed first append leaves an empty entry.

## iq:iv3:implement-llm-parts:31  [severity: minor]
Where: answer paragraph 2
Claim: "since its numerators are exactly zero, so are its advantages."
Problem: That holds only when the group mean is exact in floating point. Probe: `group_advantages([0.1]*3 + [0.7]*7, [0]*3 + [1]*7)` gives $-1.4 \times 10^{-11}$ and $-1.1 \times 10^{-10}$, not 0. The test uses 0.5, which is exact.
Fix: "…its numerators are zero up to rounding, so its advantages are zero or within $10^{-10}$ of it."

## iq:iv3:implement-llm-parts:32  [severity: minor]
Where: answer paragraph 4
Claim: "argmax is not implemented for boolean tensors on every backend."
Problem: In the `.venv`'s PyTorch it is not implemented at all: `torch.tensor([[False, True]]).argmax(1)` raises `argmax(): does not support bool input` on CPU.
Fix: "`argmax` does not accept boolean tensors."

## iq:iv3:implement-llm-parts:1  [severity: minor]
Where: answer paragraph 1
Claim: "it fails on 188 of 200 random strings"
Problem: Re-running the test's case (series tokeniser, `PerToken` decoder, `rng(1)`, 200 cases) gives 186 failures.
Fix: 186, or have the test assert the number.

## iq:iv3:implement-llm-parts:13  [severity: minor]
Where: test (mutant)
Claim: \iqwrong "`np.where(hit)` followed by deleting each next element … merges both overlapping pairs and loses a symbol."
Problem: The test never runs that mutant. It only asserts `hit.sum() == 2` and that the correct merge has length 2. A test of the wrong version would merge at both hits and check that `[7, 7, 7]` becomes `[9]`.
Fix: Write the mutant inline and assert that its output differs from `labtok._merge`.

## iq:iv3:implement-llm-parts:20  [severity: minor]
Where: test against the stem's "$10^{-12}$"
Claim: "In float64 it matches PyTorch's block to $10^{-12}$"
Problem: `np.allclose(got, ref, atol=1e-12)` keeps the default `rtol=1e-5`, so with outputs of size about 14 the test accepts errors up to about $10^{-4}$. The claim happens to be true (probe: max difference $1.2 \times 10^{-14}$), but the test does not check it. Q49's `atol=1e-10` has the same problem.
Fix: Add `rtol=0` in both tests.

No finding: iq:iv3:implement-llm-parts:33, 24, 22, 46, 6, 43, 7, 35, 12, 10, 8, 9, 15, 50, 2, 41, 16, 18, 11, 44, 21, 40, 30, 14, 19, 27, 47, 45
