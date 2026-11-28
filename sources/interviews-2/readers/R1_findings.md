# R1 findings (chapters 1 tokenisers-and-embeddings, 2 transformer-depth, 3 modern-architectures)
Read: 85 of 85 questions, in the shuffled order.

Checks: every number in the 85 answers was recomputed by hand or with scripts in the scratch directory (Zipf
harmonic sums, softmax/top-k weights, bfloat16/float32 spacings and roundings with torch, rotary wavelengths and the
float32 angle error per pair, log-normal tails, all parameter counts of the GPT-2, LLaMA-7B/8B-shaped, Mixtral-shaped,
DeepSeekMoE-shaped and Qwen-shaped configurations, cache and memory sizes, MoE expected experts, recall of the
fixed state against softmax at several temperatures). The 85 tests of chapters 1–3 pass (`pytest`, 5 s).
Unless listed below, the numbers are right.

## iq:iv2:modern-architectures:6  [severity: misleading]
Where: answer paragraphs 1 and 2
Claim: "A parallel scan takes log2 8192 = 13 levels, with about twice the work of the sequential loop." / "combined in a tree: pairs, then pairs of pairs, in 13 levels. Each level does work proportional to its number of elements, about 2 x 8192 combinations in all."
Problem: The tree described (pairs, then pairs of pairs) is the up-sweep. In 13 levels it gives the total and some
partial prefixes, but not every h_t. To get all 8,192 prefixes you need either (a) the work-efficient (Blelloch)
scan: an up-sweep and a down-sweep, about 2 x 13 = 26 levels and about 2n = 16,384 combinations, or (b) the
Hillis–Steele scan: 13 levels but n log2 n, about 106,000 combinations, 13 times the sequential work. "13 levels with
2n work" mixes the two; only special circuits (Ladner–Fischer) reach depth log n with O(n) work, and they cost about
4n. A candidate who copies the answer will be pushed on exactly this point. (The test, `assert math.log2(8192) == 13
and 2 * 8192 == 16_384`, checks only the arithmetic.)
Fix: "A work-efficient scan takes about 2 log2 n = 26 levels (an up-sweep and a down-sweep of 13 each) and about
2 x 8,192 combinations, twice the sequential work; a 13-level scan exists but does n log2 n, about 1.1 x 10^5
combinations." Rewrite paragraph 2 so the tree computes every prefix (up-sweep and down-sweep).

## iq:iv2:transformer-depth:28  [severity: misleading]
Where: answer paragraph 3
Claim: "For a slow pair that is small, but the error is the same size for every pair, and the cosine of the fastest pairs is computed from an argument already off by several hundredths."
Problem: The error is not the same for every pair. Recomputing the test's own setup (frequency rounded to float32,
times 10^6 in float32, against float64), the error per pair is 0.0516 rad for pair 1, 0.022 for pair 2, about
5 x 10^-4 near pair 31, and about 10^-5 for the last pairs: it scales with the size of the angle, so it is large
for the fast pairs and negligible for the slow ones. The 0.052 maximum is right; the sentence contradicts it.
Fix: "The error grows with the angle: it is about 0.05 rad for the fastest pairs and about 10^-5 for the slowest, so
the fast pairs, which encode local order, are computed from an argument off by several hundredths."

## iq:iv2:modern-architectures:20  [severity: ambiguous]
Where: question; answer paragraphs 1 and 2
Claim: "Softmax attention recalls all of them at every K." / "That is 1.01 at K = 64"
Problem: (1) The stem gives unit keys and says only "softmax attention over the same keys". With unit keys, softmax
recall depends on the inverse temperature, and the script uses beta * sqrt(d) = 64 (`iv_arch.recall`,
beta=8). With score = k.k (inverse temperature 1) I get recall 1.0, 0.20, 0.057, 0.0023 at K = 8, 64, 256, 1,024;
with the standard 1/sqrt(d) scaling on unit keys it is even flatter. Only at inverse temperature of about 8 or more
(sqrt(d) for keys of norm sqrt(d)) is it 1.0 at every K. The answer says "at a sharp temperature" in passing, but the
headline claim is printed without it. (2) The noise's relative size sqrt((K-1)/64) at K = 64 is sqrt(63/64) = 0.99,
not 1.01; 1.01 is the signal-to-noise ratio sqrt(64/63) (which the test asserts). The next value, "2 at K = 256", is
the noise again, so the two numbers are on different scales.
Fix: State the scale in the stem or the answer: "softmax with scores scaled by an inverse temperature of 64 (keys of
norm sqrt(d) and the usual 1/sqrt(d)), which recalls all of them at every K; at temperature 1 on unit keys it would
fail too." And "0.99 at K = 64".

## iq:iv2:transformer-depth:17  [severity: ambiguous]
Where: question; answer paragraph 1 and 3
Claim: Stem: "normalises each head's queries and keys with RMSNorm of unit gain"; answer: "The model can still sharpen through the norms' learned gains."
Problem: "Of unit gain" reads as a fixed gain of 1 (no learnable gain), and the bound of 11.31 is computed that
way. The answer then names the learned gains as what lets the model sharpen, which a gain fixed at 1 does not have.
A strong candidate who takes the stem literally will look for something else (a learned temperature or score scale).
Fix: Stem: "with RMSNorm whose gains start at 1"; or answer: "if the gains are learned (they start at 1), they
multiply the bound by their product; otherwise a learned score scale does the same."

## iq:iv2:transformer-depth:23  [severity: ambiguous]
Where: answer paragraphs 1 and 3
Claim: "24 blocks of width 2,048, 16 heads, with 1,310,885,888"
Problem: The stem fixes "as many blocks as d/128". Width 2,048 then has 16 blocks (908,232,704 parameters, 30 %
under), not 24. The answer drops the stem's constraint for its second shape without saying so in the headline;
only paragraph 3 mentions "24 blocks to compensate". The candidate who keeps the constraint gets 2,304 x 18
(1,262,409,984) and 2,432 x 19 (1,470,759,296, 13 % over) and is told the second is wrong.
Fix: Either loosen the stem ("about d/128 blocks") or say in the first paragraph: "keeping blocks = d/128, the
neighbours are 2,304 x 18 (1.26 B) and 2,432 x 19 (1.47 B); relaxing the ratio, 2,048 x 24 gives 1.31 B."

## iq:iv2:transformer-depth:39  [severity: incomplete]
Where: answer paragraph 1 and "FLOPs."
Claim: "A forward pass costs 2.07 x 10^9 FLOPs per token"
Problem: The stem fixes a context of 8,192 and asks for the forward FLOPs per token; the answer counts the weights
only. The causal attention scores add 2 T d N = 2 x 8,192 x 2,048 x 20 = 0.67 x 10^9 FLOPs per token on average
over a full context, a third more (2.74 x 10^9 in all), which matters for a model designed for that context.
Chapter 1 Q8 says "ignoring the attention scores" explicitly; this one does not.
Fix: "2.07 x 10^9 FLOPs per token in the weights, plus about 0.67 x 10^9 for the attention scores at a full
context of 8,192 (2 T d N with T/2 keys on average), 2.74 x 10^9 in all."

## iq:iv2:transformer-depth:22  [severity: incomplete]
Where: answer paragraphs 1 and 2
Claim: "With the table tied, 6N with the total count is only 0.6 % too high" (against "counting the forward pass properly")
Problem: The "proper" count leaves out the attention scores. At the model's own context of 1,024 they cost
2 T d N = 2 x 1,024 x 768 x 12 = 18.9 x 10^6 FLOPs per token forward, 7.6 % of the 247.3 x 10^6 counted, so a
proper count is 266.2 x 10^6 and 6N is about 6.5 % low, not 0.6 % high. The answer's comparison is right for
the weight FLOPs only, and it should say so.
Fix: Say "counting the weight products properly (attention scores aside)", and add: "the attention scores, about
2 T d N = 18.9 x 10^6 per token at 1,024, add 7.6 %, so with them 6N is about 6 % low."

## iq:iv2:transformer-depth:34  [severity: minor]
Where: answer paragraph 1
Claim: "each logit is rounded by up to 0.5 and probability ratios are off by up to e^{0.5} = 1.65"
Problem: The ratio of two tokens' probabilities depends on two roundings, each up to 0.5 in either direction, so it
can be off by up to e^{1} = 2.72. e^{0.5} bounds how far one token moves against the rest, which is what paragraph 3
says ("65 % more likely").
Fix: "the ratio of two tokens' probabilities is off by up to e^1 = 2.7, and one token rounded up by half a unit is
up to 65 % more likely".

## iq:iv2:transformer-depth:37  [severity: minor]
Where: answer paragraph 3
Claim: "Its padded rows are never targets, so they never train (question iq:iv2:tokenisers-and-embeddings:13)."
Problem: The cited answer says the opposite for output rows: they "do train: they are pushed down at every
position" (gradient p_j h). A padded vocabulary of 50,304 sits in the output softmax, and here the table is tied,
so the padded rows are pushed down at every position. What is true is that they are never targets and never
looked up as inputs.
Fix: "Its padded rows are never targets, so the only gradient they get pushes their logits down; they hold nothing
useful. Mask them at sampling time anyway."

## iq:iv2:modern-architectures:7  [severity: minor]
Where: answer paragraph 2
Claim: "The saving tends to a quarter as the context grows past the window."
Problem: As the context grows, the share kept tends to 8/32 = a quarter, and the saving tends to three quarters.
Fix: "The share kept tends to a quarter (the 8 global blocks) as the context grows past the window."

## iq:iv2:modern-architectures:2  [severity: minor]
Where: answer paragraph 1
Claim: "about 10 % of its weight FLOPs per training token. The training cost barely moves."
Problem: The two sentences contradict each other: 10 % of the FLOPs is not "barely". Paragraph 2 explains the real
point (the budget goes back into a wider feed-forward layer, so the total and the cost stay the same), but the
headline reads as an error.
Fix: "about 10 % of its weight FLOPs per training token, which in practice goes back into a wider feed-forward
layer, so the training cost stays about the same."

## iq:iv2:modern-architectures:22  [severity: minor]
Where: answer paragraph 4
Claim: "tables that are an eighth of the active compute"
Problem: The tables are 419,430,400 of 2,828,650,496 active parameters, 14.8 % (about a seventh) of the active
parameters. Of the active compute, only the output table counts (the input table is a lookup, as chapter 2 Q22
stresses): 2 x 209.7 M of 2 x 2,619 M, 8.0 %, about a twelfth. Neither is an eighth.
Fix: "tables that are a seventh of the active parameters (the output table alone is 8 % of the active compute)".

## iq:iv2:modern-architectures:25  [severity: minor]
Where: answer, "When the mixture wins."
Claim: "whether the mixture's quality is worth 2 to 3 times the bandwidth and twice the accelerators"
Problem: The same answer computes 1.46 against 0.40 GB per token at batch 64, 3.6 times the bytes ("Decoding."
paragraph). "2 to 3 times" contradicts it.
Fix: "about 3.6 times the bytes per token at large batches, and twice the accelerators".

## iq:iv2:modern-architectures:19  [severity: minor]
Where: answer paragraph 3
Claim: "a step reads attention and 2 experts per block, the 25.8 GB of active weights in bfloat16. At batch 64 it reads all 93.4 GB."
Problem: The stem gives no model size; the numbers are those of the model of question 10, used without saying so.
A reader who did not just read Q10 cannot tell where 25.8 and 93.4 GB come from.
Fix: "For the model of question 10, ..."

## iq:iv2:transformer-depth:16  [severity: minor]
Where: answer paragraph 1
Claim: "the model reads its prompt as starting at position 4, which it rarely saw in training"
Problem: Position 4 is seen in every training window; what is rare is a sequence that starts at position 4.
Fix: "the model reads its prompt as starting at position 4, a start it rarely saw in training".

## iq:iv2:tokenisers-and-embeddings:2  [severity: minor]
Where: \iqfollow
Claim: "53 % of the model, and still 26 % if tied"
Problem: Tied, the model has 1.0 x 10^9 - 2.63 x 10^8 = 7.37 x 10^8 parameters, and its one table is 35.6 % of
it. 26 % is the table measured against the untied model's total, which the follow-up does not say.
Fix: "and 36 % of the tied model (2.63 x 10^8 of 7.37 x 10^8)".

## iq:iv2:tokenisers-and-embeddings:12  [severity: minor]
Where: answer paragraph 2
Claim: "The new tokens are free in compute and cheap in parameters, 0.36 % of a model of 8 x 10^9."
Problem: The stem gives no model size, and "free in compute" is not quite true with an untied head: the output
layer grows by 3,500 rows, 2 x 3,500 x 4,096 = 2.9 x 10^7 FLOPs more per token.
Fix: "cheap in parameters (0.36 % of an 8 x 10^9 model, say) and nearly free in compute: the head grows by 3,500
rows."

## iq:iv2:tokenisers-and-embeddings:8  [severity: minor]
Where: answer paragraph 2 (also iq:iv2:tokenisers-and-embeddings:2 paragraph 2, iq:iv2:transformer-depth:3
paragraph 2, iq:iv2:transformer-depth:32 paragraph 2, iq:iv2:transformer-depth:35 paragraph 2)
Claim: "The lab's accounting gives the same head count" / "a seeded run of the lab's block" / "the lab's model"
Problem: "The lab" is never defined in the book (the preface speaks of "the lesson books" and of a repository).
In a book whose tags say "frontier lab", a reader will take "the lab's accounting" to mean some employer's
convention, not the series' own code (`lab.accounting`, `lab.gpt`).
Fix: "The accounting code of the lesson books (`lab.accounting`) gives ..." or "the series' own model code", once
per answer.

No finding: iq:iv2:tokenisers-and-embeddings:5, iq:iv2:modern-architectures:15, iq:iv2:transformer-depth:33,
iq:iv2:transformer-depth:19, iq:iv2:modern-architectures:23, iq:iv2:modern-architectures:21,
iq:iv2:tokenisers-and-embeddings:13, iq:iv2:transformer-depth:40, iq:iv2:modern-architectures:17,
iq:iv2:modern-architectures:11, iq:iv2:tokenisers-and-embeddings:2 (main answer), iq:iv2:transformer-depth:36,
iq:iv2:transformer-depth:32 (numbers), iq:iv2:transformer-depth:10, iq:iv2:transformer-depth:25,
iq:iv2:modern-architectures:9, iq:iv2:modern-architectures:14, iq:iv2:tokenisers-and-embeddings:19,
iq:iv2:modern-architectures:18, iq:iv2:tokenisers-and-embeddings:17, iq:iv2:transformer-depth:15,
iq:iv2:transformer-depth:2, iq:iv2:tokenisers-and-embeddings:20, iq:iv2:transformer-depth:14,
iq:iv2:transformer-depth:24, iq:iv2:tokenisers-and-embeddings:8 (numbers), iq:iv2:tokenisers-and-embeddings:11,
iq:iv2:transformer-depth:7, iq:iv2:transformer-depth:21, iq:iv2:transformer-depth:11,
iq:iv2:tokenisers-and-embeddings:10, iq:iv2:tokenisers-and-embeddings:15, iq:iv2:transformer-depth:1,
iq:iv2:modern-architectures:13, iq:iv2:transformer-depth:31, iq:iv2:transformer-depth:13,
iq:iv2:modern-architectures:12, iq:iv2:modern-architectures:1, iq:iv2:transformer-depth:4,
iq:iv2:transformer-depth:18, iq:iv2:transformer-depth:8, iq:iv2:transformer-depth:6,
iq:iv2:modern-architectures:3, iq:iv2:transformer-depth:30, iq:iv2:modern-architectures:5,
iq:iv2:transformer-depth:29, iq:iv2:transformer-depth:20, iq:iv2:transformer-depth:27,
iq:iv2:tokenisers-and-embeddings:4, iq:iv2:modern-architectures:10, iq:iv2:tokenisers-and-embeddings:9,
iq:iv2:tokenisers-and-embeddings:18, iq:iv2:modern-architectures:24, iq:iv2:modern-architectures:8,
iq:iv2:transformer-depth:9, iq:iv2:tokenisers-and-embeddings:7, iq:iv2:transformer-depth:35 (content),
iq:iv2:transformer-depth:3 (numbers), iq:iv2:tokenisers-and-embeddings:6, iq:iv2:transformer-depth:38,
iq:iv2:modern-architectures:16, iq:iv2:tokenisers-and-embeddings:16, iq:iv2:tokenisers-and-embeddings:14,
iq:iv2:transformer-depth:5, iq:iv2:transformer-depth:12, iq:iv2:transformer-depth:26,
iq:iv2:tokenisers-and-embeddings:1, iq:iv2:modern-architectures:4, iq:iv2:tokenisers-and-embeddings:3
