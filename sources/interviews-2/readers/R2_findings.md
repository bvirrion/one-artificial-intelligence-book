# R2 findings (chapters 4–6: pretraining-data, scaling-laws, training-runs)
Read: 75 of 75 questions, in the shuffled order.

All 69 tests of the three chapters pass (`.venv/bin/python -m pytest code/interviews-2/0{4,5,6}-*/tests/test_solutions.py`,
reference tests included, 20 s). My own check scripts are in the scratch directory (`num.py`, `sl.py`, `nan.py`).

## iq:iv2:scaling-laws:14  [severity: wrong]
Where: answer paragraph 3
Claim: "a lower floor with a steeper exponent and a higher floor with a shallower one describe the runs almost equally well"
Problem: This is the wrong way round, and it contradicts the +0.85 correlation printed in paragraph 1 (the test asserts
`corrcoef(E, a) = +0.85`). Raising the floor E lowers every reducible part L_i − E by the same amount, so their ratios
grow, and the fitted exponent has to grow too. Question 3 shows it: E = 2.2 gives reducible parts 0.8, 0.4, 0.2 and
α = 0.301, while a lower floor such as E = 2.0 gives 1.0, 0.6, 0.4 and a smaller α. A positive correlation means a
higher floor goes with a steeper exponent.
Fix: "a higher floor with a steeper exponent and a lower floor with a shallower one describe the runs almost equally well".

## iq:iv2:training-runs:10  [severity: wrong]
Where: answer paragraph 2
Claim: "Although padding positions are excluded from the loss, the NaN reaches the real positions through the next layer's attention and through the norms."
Problem: The stem's sequence is made only of padding, so it has no real positions. Attention and layer norms never mix
sequences of a batch, so the NaN stays inside that sequence. In a 2-layer toy (`nan.py`: key-padding mask with −inf,
LayerNorm, `F.cross_entropy(..., ignore_index=-100)`), only the padded sequence holds NaN (`[False, True]`), the loss is
finite (2.806), and the gradients of every weight are NaN. The NaN reaches the weights in the backward pass: each weight
gradient sums activation × upstream gradient over all positions, and the padded positions give 0 × NaN = NaN. The loss
itself turns NaN either through a mask-multiplied mean (0 × NaN), through a per-sequence mean over zero real tokens (0/0),
or on the next step, once the NaN update has reached the weights. A reader who follows the printed path looks for the
fault in the wrong place.
Fix: "Attention and norms do not mix sequences, so the NaN stays in the padded sequence's activations. It reaches the
loss if the mask is applied by multiplication (0 × NaN = NaN) or the mean is taken per sequence (0/0). Even with an
ignore index, which keeps the loss finite, the backward pass multiplies those NaN activations by zero upstream gradients
in every weight gradient, so the update is NaN and the next step's loss is NaN."

## iq:iv2:training-runs:27  [severity: misleading]
Where: answer paragraph 1 (the "higher" list) and paragraph 2
Claim: "It is higher when shards are replayed after a resume, when documents are duplicated across shards, or when the loader reads past the end and wraps around."
Problem: The plan counts steps × batch. A loader that fills every step with a batch of the same size reads the same
number of tokens whatever shard it reads from. Replay, duplication and wrap-around change *which* tokens are read, not
*how many*, so none of them can open a 3 % gap in a count. The same holds for "shards are skipped after a resume" in the
"lower" list. The real causes of a higher count:
- the work redone after each preemption: steps between the last checkpoint and the crash are read twice, but the step
  counter counts them once;
- read-ahead or prefetch buffers thrown away at a restart;
- tokens read and then cut off when a document overflows its window;
- tokens the loader adds or counts that the plan does not (BOS/EOS, a different tokeniser).

The real causes of a lower count are padding counted in the nominal batch, and steps that advance the counter without
reading a full batch (skipped bad batches, short final batches). Replay and skipping belong to a different check: the
shard and offset log the answer recommends, which shows what was read, not how much.
Fix: Split the list into causes that change the amount (lower: padding, masked or dropped tokens inside the nominal
batch, skipped steps; higher: work redone after a preemption, discarded read-ahead, truncated overflow, extra special
tokens) and causes that change the content at an equal count (replay, skipped shards, duplicates, wrap-around). Say that
only the shard and offset log catches the second kind.

## iq:iv2:training-runs:14  [severity: misleading]
Where: answer paragraphs 2 and 3
Claim: "about 0.04 nats at a spread of 10 is as large as many of the differences a run is trying to measure" and "the rounding becomes a visible bias in the logged loss"
Problem: 0.0012 / 0.037 / 0.128 are mean *absolute* per-token errors (`bf16_ce_error` takes `.abs().mean()`).
Round-to-nearest errors have nearly zero mean, so they cancel in a batch mean. I reran the test's seed (`num.py`): the
signed mean error is −0.00002, −0.0015 and −0.0026 nats at spreads 1, 10 and 30, against per-token standard deviations
of 0.0017, 0.048 and 0.151. Over a batch of 10^6 tokens, the logged loss moves by about 0.0015 at most, not 0.04. Calling
it a bias that is as large as the differences a run measures is not supported. What the rounding does add is per-token
noise in the loss and in its gradient, and the absolute error grows with the spread of the logits.
Fix: Say that the figures are per-token mean absolute errors. Say that they mostly cancel in the logged batch mean
(signed mean ≈ −0.0015 at spread 10), and that the harm is noise in every token's gradient, growing with the logits'
size. Drop "visible bias in the logged loss", or give the signed number.

## iq:iv2:training-runs:23  [severity: misleading]
Where: answer paragraph 2
Claim: "At an offset of 200, the logits are rounded to whole numbers, and the loss is wrong by a third of a nat on average."
Problem: This is the same issue as question 14. The 0.037 / 0.116 / 0.310 are mean absolute per-token errors. With the
test's seed, the signed means are −0.0015, −0.0024 and +0.013 nats (`num.py`), so a logged batch loss is off by about
0.01 at offset 200, not by a third of a nat. Read as written, the sentence suggests that the dashboard's loss is 0.3 nats
wrong.
Fix: "each token's loss is off by 0.31 nats on average in absolute value. The errors mostly cancel in a batch mean
(+0.013), but the per-token gradients carry that noise."

## iq:iv2:scaling-laws:9  [severity: misleading]
Where: answer paragraph 2, and the stem
Claim: "Over the fitted range the curve already bends, and the line compromises: it is too steep at the large end"
Problem: `fit_law(rows, "line")` is log L = c − a log N − b log D. At a fixed budget, D = C/(6N), so this form is monotone
in N and cannot produce the isoFLOP valley. Its fitted a ≈ b ≈ 0.077 make it almost a function of C alone. On
noise-free runs (`sl.py`), most of the 0.075 rmse is the missing valley: at 10^17 the residuals are +0.148 at 1/4 and 4
times the optimal size and −0.078 at the optimum. A line in C through the five per-budget optima alone misfits by only
0.02–0.03. The floor's bend is real, and it is what makes the 1.49 extrapolation wrong, but it is not what the residual
of 0.075 mostly measures. A reader told "seven times the noise, so the line is bent" learns the wrong diagnostic. Also,
the line has no compute-optimal point of its own (`compute_optimal` raises for it). The answer evaluates it at the floor
law's true optimum (N, D), and neither the stem nor the answer says so.
Fix: Say that a product of powers cannot curve across sizes at a fixed budget, so its residuals show a U across each
isoFLOP set (+0.15 at the ends, −0.08 at the optimum), and that is most of the 0.075. The compute-direction misfit that
reveals the floor is smaller (about 0.03 through the per-budget minima) and still three times the noise. State that the
line is evaluated at the true optimal (N, D), which hardly matters here since a ≈ b.

## iq:iv2:training-runs:15  [severity: ambiguous]
Where: question; answer paragraph 2
Claim: (stem) "Why does the error stop growing once it starts"; (answer) "The sum grew normally up to that point, then froze."
Problem: (1) Once the sum freezes, its error grows linearly with every token, and the error of the mean tends to the
whole mean. Nothing about the error stops growing: it is the *sum* that stops growing. A candidate who reads the stem
literally is stuck. (2) In bfloat16, 2.3 is stored as 2.296875, and the sum does not grow normally before it freezes
(`num.py`). Between 256 and 512 the spacing is 2, so each addition adds 2 (220 instead of 230 after 100 tokens). Between
512 and 1,024 the spacing is 4, so each addition adds 4. The sum reaches 1,024 at token 374, when the true sum is 860.
The printed 1,024 and 1.024 are right.
Fix: Stem: "Why does the sum stop growing once it reaches a certain size". Answer: "Below 1,024 the sum is already off,
adding 2 or 4 per token as the spacing grows. It reaches 1,024 at token 374 (true sum 860) and then freezes."

## iq:iv2:training-runs:29  [severity: incomplete]
Where: answer paragraph 1 and "Replay"
Claim: "The resume at step 120 000 ... is the prime suspect" and "steps 120 000 to 240 000 may have replayed the first ... 5.0 × 10^11 tokens"
Problem: (1) The stem gives neither the run's token count, nor its batch, nor the size of the data term. The answer uses
2 × 10^12 tokens, 4.19 × 10^6 tokens per step and a data term of 0.15 nats as if they were given. Only the data term is
flagged as assumed. (2) The stem's own batch doubling at step 200,000 moves the end of the replay. 80,000 steps at
4.19 × 10^6 plus 20,000 steps at 8.39 × 10^6 replay the 5.0 × 10^11 tokens by step 220,000, not 240,000. (3) The
estimates (0.014 for the replay, at most, since a second pass is worth nearly a fresh one, and 0.003 for the padding)
add up to well under half of the 0.04 gap. The answer never adds them up. It never says what that implies either: either
an unquantified cause (logit drift with a bfloat16 loss, the batch past its noise scale, an unread domain the validation
set weighs) carries most of the gap, or the law's interval was too narrow. A senior interviewer would expect the sum
and the conclusion that follows from it.
Fix: State the assumed run size and batch. Account for the doubling in the replay span. Add a sentence: "These account
for about 0.017 of the 0.04; the rest is either the unmeasured items or an interval that was too narrow, which the
held-out top rung of the ladder would show."

## iq:iv2:training-runs:24  [severity: minor]
Where: answer paragraphs 1 and 2
Claim: "At step 200 000 it jumps to about 2.6 and stays there" and "a properly mixed run would have shown a steady 2.32 throughout"
Problem: The model has seen no prose for 200,000 steps, so the training loss jumps well *above* prose's eventual 2.6,
then falls towards it while code is forgotten. It neither lands at 2.6 nor stays flat. A mixed run's loss also falls
throughout. 2.32 is the mixture's level at the stated domain losses, not a flat line.
Fix: "jumps above the prose level, then falls towards about 2.6" and "would have sat near 0.2 × 1.2 + 0.8 × 2.6 = 2.32,
falling smoothly, with no jump".

## iq:iv2:training-runs:2  [severity: minor]
Where: answer paragraph 2
Claim: "behaves much like a sample of a few thousand units with large differences between them"
Problem: Paragraph 1 derives 15,625 independent units, which is not "a few thousand". With about a thousand documents
per batch, the effective units are more numerous than the documents, roughly passages of about 64 tokens. As written,
the two paragraphs disagree.
Fix: "behaves like a sample of about 15,000 units: more than the thousand documents, so passages within a document
are partly independent, but far fewer than the 10^6 tokens."

## iq:iv2:training-runs:5  [severity: minor]
Where: answer paragraph 2
Claim: "a checkpoint can skip them and save 84 GB"
Problem: The sentence reads as "saves 84 GB of space". Skipping the bfloat16 copy saves 14 GB (2 bytes × 7 × 10^9) and
leaves an 84 GB checkpoint (12 bytes per parameter), as the test `7e9 * 12 == 84e9` intends.
Fix: "a checkpoint can skip them, saving 14 GB and writing 84 GB (12 bytes per parameter)".

## iq:iv2:scaling-laws:12  [severity: minor]
Where: answer paragraph 2
Claim: "would need N multiplied by (0.395/0.321)^{1/0.32} = 1.91 to match the first, and by 2.21 to match the second"
Problem: Paragraph 1 has just named "the first change" (A → 270) and "the second change" (α → 0.33). Here "the first" and
"the second" mean the two sizes, 10^9 and 10^11, both for the second change. A reader takes 1.91 to be the worth of the
first change, which paragraph 1 gives as 1.39.
Fix: "to match the new architecture at 10^9 parameters, and by 2.21 at 10^11".

## iq:iv2:scaling-laws:3  [severity: minor]
Where: answer paragraph 3
Claim: "Three points always fit a floor law exactly"
Problem: Only when the successive drops shrink, so that the points are convex in log N. For three equally spaced
decades, E = (L1 L3 − L2²)/(L1 + L3 − 2 L2) needs L1 + L3 > 2 L2 to give a floor below the losses and a positive
exponent. Points that fall by equal or growing amounts have no floor-law fit.
Fix: "Three points whose drops shrink always fit a floor law exactly".

## iq:iv2:scaling-laws:1  [severity: minor]
Where: answer paragraphs 1 and 2
Claim: "about 257 times larger" and "N must grow by 2^{1/0.125} = 2^8"
Problem: 2^8 = 256. The 257 comes from the unrounded α = 0.12494 (the test uses `2 ** (1 / a)`). The two numbers sit
side by side, and a reader checking the arithmetic stops on them.
Fix: "about 256 times larger (2^8), 2.6 × 10^10 parameters", or write the exponent as log10(4/3) = 0.1249 and keep 257.

## iq:iv2:pretraining-data:13  [severity: minor]
Where: answer paragraph 3
Claim: "the raw run spends 30 % of its budget on 3 % of the content"
Problem: The clustered content is 3 × 10^11 unique tokens out of 7.3 × 10^12 unique, which is 4.1 % of the content. The
3 % divides it by the raw token count of 10^13 instead.
Fix: "30 % of its budget on about 4 % of the unique content".

## iq:iv2:pretraining-data:25  [severity: minor]
Where: answer, "Stages"
Claim: "A cheap classifier first, then a transformer of 10^8 parameters on the rest (about 1.4 × 10^21 FLOPs over 7 × 10^9 documents)"
Problem: 1.4 × 10^21 = 2 × 10^8 × 10^3 × 7 × 10^9 has the transformer scoring every one of the 7 × 10^9 deduplicated
documents. That means the cheap first stage removed nothing, which contradicts "on the rest".
Fix: Give the cheap stage a keep rate, say half, so the transformer costs about 7 × 10^20 FLOPs over 3.5 × 10^9
documents. Or say that 1.4 × 10^21 is the upper bound without the first stage.

No finding: iq:iv2:training-runs:1, iq:iv2:training-runs:26, iq:iv2:training-runs:21, iq:iv2:training-runs:7, iq:iv2:training-runs:22, iq:iv2:training-runs:3, iq:iv2:scaling-laws:2, iq:iv2:scaling-laws:19, iq:iv2:pretraining-data:6, iq:iv2:scaling-laws:7, iq:iv2:training-runs:12, iq:iv2:scaling-laws:10, iq:iv2:pretraining-data:18, iq:iv2:pretraining-data:20, iq:iv2:scaling-laws:6, iq:iv2:pretraining-data:1, iq:iv2:pretraining-data:4, iq:iv2:training-runs:9, iq:iv2:training-runs:20, iq:iv2:pretraining-data:8, iq:iv2:training-runs:17, iq:iv2:training-runs:30, iq:iv2:training-runs:19, iq:iv2:pretraining-data:12, iq:iv2:training-runs:18, iq:iv2:scaling-laws:8, iq:iv2:pretraining-data:7, iq:iv2:pretraining-data:21, iq:iv2:training-runs:4, iq:iv2:scaling-laws:16, iq:iv2:training-runs:6, iq:iv2:training-runs:16, iq:iv2:scaling-laws:15, iq:iv2:training-runs:11, iq:iv2:pretraining-data:16, iq:iv2:pretraining-data:11, iq:iv2:pretraining-data:17, iq:iv2:pretraining-data:2, iq:iv2:pretraining-data:22, iq:iv2:scaling-laws:11, iq:iv2:scaling-laws:18, iq:iv2:pretraining-data:3, iq:iv2:pretraining-data:15, iq:iv2:training-runs:28, iq:iv2:pretraining-data:5, iq:iv2:scaling-laws:4, iq:iv2:pretraining-data:14, iq:iv2:pretraining-data:23, iq:iv2:scaling-laws:20, iq:iv2:scaling-laws:17, iq:iv2:pretraining-data:24, iq:iv2:scaling-laws:5, iq:iv2:training-runs:8, iq:iv2:training-runs:25, iq:iv2:scaling-laws:13, iq:iv2:pretraining-data:9, iq:iv2:pretraining-data:19, iq:iv2:training-runs:13, iq:iv2:pretraining-data:10
