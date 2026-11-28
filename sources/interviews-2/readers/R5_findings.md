# R5 findings (chapters 13 distributed-training, 14 inference, 15 back-of-envelope)
Read: 90 of 90 questions, in the shuffled order.

Checks run in my scratch directory, with `.venv/bin/python`, one thread: `pytest` on the three `test_solutions.py`
files (90 passed). Then my own re-derivations: the expected maximum of 1 024 and 4 096 normals (3.248 and 3.626), the
seeded gradient values of `reduction_orders`, the Zipf top-k mass, the Monte Carlo of the 18th estimate (median 11.06 M,
90 % interval 7.17 to 16.45 M), and the decode step in inference:34 with the cache read included.

## iq:iv2:inference:34  [severity: wrong]
Where: answer paragraph "Decode" (and so the headline, the fleet size and the cost)
Claim: "The 40 ms gap target allows a batch of 320 with steps of $8 + 0.1 B$ ms; a batch of 256, at 33.6 ms, leaves margin. ... in 8 bits, 426, so the batch is set by latency. Each accelerator then gives 7 619 tokens per second ... so 11 with headroom."
Problem: The decode step leaves out the cache read. In this chapter the 0.1 ms per sequence does not include it: inference:11 says that model "leaves out" the attention over the cache, and the simulated server of inference:24/29 (and `cost_model()` in `iv_infer.py`, `per_ctx = KV_PER_TOKEN / BANDWIDTH`) adds it as a separate term. Here the answer itself sizes a 2 150-token average context for the cache's capacity, but not for the read. With the 8-bit cache it chose (64 KiB per token): 256 × 2 150 × 65 536 B = 36.1 GB per step, 18.0 ms at 2 TB/s. So the step is 8 + 25.6 + 18.0 = 51.6 ms, which breaks the 40 ms gap target the question sets. (In bf16 the read would add 36 ms.) My script: with the step at 8 + 0.1 B + B × 2 150 × 65 536 / 2e12 s, the largest batch under 40 ms is B = 187 (39.9 ms), which gives 4 690 tokens per second per accelerator.
Fix: Decode batch about 185 (step ≈ 8 + 0.17 B ms with the 8-bit cache read), about 4 700 tokens per second per accelerator, so 60 000 / 4 700 = 12.8 accelerators and about 17 with the same 30 % headroom. The fleet is 9 + 17 = 26 accelerators, 65 dollars an hour against 216 M tokens an hour: about 0.30 dollars per million at peak and 0.60 at half the peak. The gain from the 8-bit cache is then both capacity and a halved read, so it says more for the 8-bit choice.

## iq:iv2:distributed-training:23  [severity: wrong]
Where: question (and answer paragraph 2)
Claim: "Sum 1 024 seeded gradient values, all near $2 \times 10^{-4}$"
Problem: The values the answer's numbers come from are not all near 2e-4. `reduction_orders` draws `randn * 1e-3 + 2e-4`: a mean of 2e-4 with a standard deviation of 1e-3, five times larger. I ran it: the values range from −2.9e-3 to +3.0e-3, 40.7 % are negative, and the exact sum is 0.204. A candidate who takes the stem at its word (1 024 positive values of about 2e-4) predicts something else for bf16. Past a sum of 2^-4 = 0.0625 the bf16 half-ulp is 2.4e-4, which is more than each addend, so a sequential bf16 sum stalls near 0.06: an error of about 70 %, not the printed 4.8 % spread and 5.8 % error. (Minor point: the fp32 error measured is 1.02e-6, and the test allows < 1.05e-6, so "within $10^{-6}$ of the exact sum" is not quite true.)
Fix: Make the stem say what is drawn: "1 024 seeded gradient values, normal with mean $2 \times 10^{-4}$ and standard deviation $10^{-3}$". Or change the generator to match the stem and redo the numbers. Say "about $10^{-6}$" for the fp32 error.

## iq:iv2:back-of-envelope:16  [severity: ambiguous]
Where: question, and answer paragraph 1
Claim: "$2N$ gives 325 million FLOPs per token ... 14 % too high. At 8 192 tokens it gives 336 million"
Problem: The stem (12 layers, width 768, 12 heads, vocabulary 50 000) describes the classic GPT-2 small, which ties its head to the embedding (about 124 M parameters). It does not say "not tied", unlike back-of-envelope:1. The answer's N (162.5 M at 1 024, 168 M at 8 192) counts an untied head (`lab.accounting.parameters` always adds `head`). It also counts a learned position table sized to each context, which is why 2N changes between 1 024 and 8 192 although the model is the same. With a tied head, 2N ≈ 250 M against the exact 285 M: 12 % too low, not 14 % too high. So the headline conclusion flips on an unstated assumption.
Fix: Add to the stem "an output head not tied to the embedding and learned positions as long as the context". Or state both assumptions in the answer's first paragraph and note the tied-head case (2N about 250 M, too low at both lengths).

## iq:iv2:distributed-training:3  [severity: misleading]
Where: answer paragraph 1
Claim: "Only the last fits on one accelerator, before any activations."
Problem: The stem gives no accelerator memory. The series' accelerator elsewhere, including distributed-training:29, has 80 GB, and the gradients-sharded stage needs 66.6 GB, which fits on it before activations, with 13 GB to spare. The sentence is true only on a device of less than 66.6 GB.
Fix: "On an 80 GB accelerator, the last two fit before activations, but only full sharding leaves room for them (13 GB against 72 GB)." Or give the device size in the stem.

## iq:iv2:distributed-training:30  [severity: minor]
Where: answer paragraph 1 and the last paragraph; question
Claim: "These three explain about 2.9, and communication that is no longer hidden explains what remains."
Problem: The three factors (and the stragglers, which make four) already multiply to 2.92 (`test_q30`), so nothing remains for communication. The sentence contradicts the budget. The stem also never says the job runs an 8-stage pipeline with 64 microbatches per replica. The whole budget rests on that, and the answer brings it in without calling it an assumption.
Fix: "Assume the 8-stage, 64-microbatch layout of question 27. The bubble, failures and stragglers alone give 2.9. Exposed communication would push it lower, so measure it, but it cannot be large here." Or add the layout to the stem.

## iq:iv2:distributed-training:24  [severity: minor]
Where: answer paragraph 1
Claim: "brings it to 1.070 s in both cases, so it recovers both the jitter and all of the pauses"
Problem: It recovers all of the pauses but only about a third of the jitter's cost: 1.109 s becomes 1.070 s, not 1.0 s. The 41st-slowest of 4 096 normals still sits at about 2.32 standard deviations, 1 + 2.32 × 0.03 ≈ 1.070.
Fix: "... so it recovers all of the pauses and about a third of the jitter's cost (0.109 s to 0.070 s)."

## iq:iv2:distributed-training:20  [severity: minor]
Where: answer paragraph 2
Claim: "The first-order formula misses the failures that hit saves and restarts"
Problem: The exact formula (`cs.exact_overhead`, docstring "restarts immune to failures") and the simulation (371 stops = 93 restart hours / 0.25 h = (1 228 − 93) h / 3.05 h) both treat restarts as immune to failures, and they agree at 22.8 %. So the gap to the first-order 20.6 % comes from failures during saves and from repeated failures during redone work, not from failures during restarts.
Fix: "The first-order formula misses the failures that hit saves and the work being redone (several failures per interval), which matter at an interval of a tenth of the mean."

## iq:iv2:distributed-training:10  [severity: minor]
Where: question and answer paragraph 1
Claim: "against about 1 s of compute per rank" (with "about 1 s at 400 TFLOP/s" in paragraph 2)
Problem: The stem gives no compute rate and no link bandwidths, yet the answer judges placement from 400 TFLOP/s, 300 GB/s and 50 GB/s. Those come from other questions (12 and 9), and the answer does not call them assumptions. A candidate cannot reach "must sit in a node" from the stem alone.
Fix: Add "at 400 TFLOP/s per rank, with 300 GB/s inside a node and 50 GB/s between nodes" to the stem, or say in the answer that these are assumed.

## iq:iv2:inference:15  [severity: minor]
Where: answer paragraph 1
Claim: "Separate sets need $2 \times 0.7 \times 0.3 \times (2.8/0.01)^2 = 32\,928$, ten times more."
Problem: 32 928 is the size of each set. Two separate sets are 65 856 items in all, 21 times the paired 3 136. "How many items do you need" reads naturally as the total.
Fix: "Separate sets need 32 928 items each, 65 856 in all, about 20 times more."

## iq:iv2:back-of-envelope:23  [severity: incomplete]
Where: answer paragraph 1
Claim: "At a batch of 128 the step is still a weight read, so throughput doubles to 14 770"
Problem: Unlike back-of-envelope:13, the stem does not say to ignore the cache, and for a 13B model the cache is large. At about 800 KB per token (40 layers, width 5 120, full multi-head attention), the 54 GB left holds about 66 000 tokens: 64 sequences of about 1 000 tokens already fill it, and reading it costs as much as reading the weights. So the batch-128 figure is a ceiling that holds only for very short contexts. The answer then names the cache as the limit but never sizes it.
Fix: Say "ignoring the cache" in the first sentence. Add one line: at about 0.8 MB per token, 54 GB holds about 66k tokens, so batch 128 needs contexts under about 500 tokens, and the cache read then rivals the weight read.

## iq:iv2:inference:4  [severity: minor]
Where: answer paragraph 3
Claim: "far below the 400 at which decoding would stop being limited by memory (question \ref{iq:iv2:inference:2})"
Problem: Question 2's answer never derives or states the batch of 400. It appears in inference:26 (and follows from inference:1/14).
Fix: Point the reference to question \ref{iq:iv2:inference:26}, or give the one-line derivation $2 \times 8 \times 10^9 \times B / 800 \times 10^{12} = 8$ ms, so $B = 400$.

## iq:iv2:inference:14  [severity: minor]
Where: answer paragraph 1
Claim: "At batch 1, 4-bit weights are best: 2 ms against 4 ms for int8"
Problem: inference:7 gives the same 4-bit floor as 2.25 ms, counting the group scales (4.5 bits per weight). The two answers disagree on the same number without saying why.
Fix: "about 2.25 ms with group scales (2 ms without)".

## iq:iv2:back-of-envelope:12  [severity: minor]
Where: answer paragraph 3
Claim: "A few megabytes per second per node is trivial"
Problem: The answer's own total is 16 MB/s for the whole run. Spread over 4 096 accelerators, 8 to a node (512 nodes), that is about 30 kB/s per node, not a few MB/s. The conclusion stands, but the number is off by a factor of about 100.
Fix: "About 30 kB/s per node (16 MB/s over 512 nodes) is trivial ..."

No finding: iq:iv2:distributed-training:12, iq:iv2:inference:29, iq:iv2:distributed-training:13, iq:iv2:distributed-training:15, iq:iv2:back-of-envelope:1, iq:iv2:back-of-envelope:24, iq:iv2:inference:13, iq:iv2:back-of-envelope:18, iq:iv2:inference:16, iq:iv2:inference:10, iq:iv2:back-of-envelope:11, iq:iv2:distributed-training:4, iq:iv2:inference:18, iq:iv2:inference:33, iq:iv2:inference:12, iq:iv2:back-of-envelope:19, iq:iv2:back-of-envelope:14, iq:iv2:inference:19, iq:iv2:distributed-training:5, iq:iv2:inference:1, iq:iv2:inference:26, iq:iv2:inference:6, iq:iv2:distributed-training:11, iq:iv2:back-of-envelope:22, iq:iv2:back-of-envelope:3, iq:iv2:inference:9, iq:iv2:inference:17, iq:iv2:inference:35, iq:iv2:distributed-training:9, iq:iv2:distributed-training:1, iq:iv2:back-of-envelope:17, iq:iv2:distributed-training:21, iq:iv2:inference:8, iq:iv2:back-of-envelope:10, iq:iv2:inference:7, iq:iv2:back-of-envelope:8, iq:iv2:back-of-envelope:25, iq:iv2:back-of-envelope:7, iq:iv2:inference:30, iq:iv2:inference:21, iq:iv2:distributed-training:28, iq:iv2:distributed-training:6, iq:iv2:inference:11, iq:iv2:back-of-envelope:9, iq:iv2:back-of-envelope:4, iq:iv2:distributed-training:14, iq:iv2:inference:5, iq:iv2:inference:2, iq:iv2:distributed-training:2, iq:iv2:distributed-training:17, iq:iv2:distributed-training:8, iq:iv2:inference:22, iq:iv2:distributed-training:16, iq:iv2:distributed-training:22, iq:iv2:distributed-training:27, iq:iv2:back-of-envelope:21, iq:iv2:inference:27, iq:iv2:back-of-envelope:20, iq:iv2:distributed-training:7, iq:iv2:inference:25, iq:iv2:back-of-envelope:13, iq:iv2:inference:28, iq:iv2:back-of-envelope:2, iq:iv2:inference:31, iq:iv2:inference:20, iq:iv2:distributed-training:19, iq:iv2:inference:23, iq:iv2:back-of-envelope:6, iq:iv2:back-of-envelope:5, iq:iv2:distributed-training:18, iq:iv2:distributed-training:26, iq:iv2:distributed-training:29, iq:iv2:inference:32, iq:iv2:inference:24, iq:iv2:inference:3, iq:iv2:back-of-envelope:15, iq:iv2:distributed-training:25
