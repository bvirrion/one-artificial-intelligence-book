# R2 findings (chapters 15-28)
Read: chapters 15-28 whole, with their solutions. PDF build/one_ai_book_07_hardware.pdf of 2026-11-28 04:28 (635 pp.); page numbers are the printed book pages (PDF page - 13). Every figure page of these chapters was looked at. Every dated box was checked against its ledger row. No measured GPU speed was found: GPU and accelerator figures appear only as published numbers in dated boxes or as model arithmetic labelled as such. No fetched page asked for anything.

## ch. 18, p. 334 (sec. 18.4 Choosing what to recompute, prose after Output 18.9)  [severity: wrong]
Claim: "the scores cost one product of the queries and keys, less than any of the four projections or the feed-forward layers"
Problem: Output 18.9 itself prints 8,657 MFLOP for the scores, against 4,295 MFLOP for the out projection and 12,885 MFLOP for query, key and value together (4,295 each). At B = 8, T = 1,024 and d = 512, one projection is 2BTd^2 = 4.29 GFLOP and the scores are 2BT^2d = 8.59 GFLOP, twice any one projection. The scores are cheaper only than linear 1 and linear 2 (17.2 GFLOP each) and than the three QKV projections taken together.
Fix: "the scores cost one product of the queries and keys, 8.7 GFLOP at this length: twice one projection and half a feed-forward layer. They grow as T^2, where the projections grow as T."

## ch. 17, p. 582 (solutions, weekend problem (8))  [severity: wrong]
Claim: "Between TTGIR and LLVM IR, by 1024/8 = 128, the number of threads"
Problem: per element, the load count goes from 2/2,048 (1/1,024) in TTIR to 16/16 (1) in LLVM IR, a factor of 1,024. Per program or thread it goes from 2 to 16, a factor of 8. Block-wide, the 2 tt.load become 16 x 128 = 2,048 loads, again a factor of 1,024. 128 is the number of threads, not the factor by which the count changed.
Fix: "Between TTGIR and LLVM IR, 2 tile-wide loads become 16 scalar loads per thread, 2,048 in the block of 128 threads. The loads per element rise by a factor of 1,024, from one per tile to one per element."

## ch. 24, p. 458 (sec. 24.8, paragraph after Output 24.10) vs ex. 8 solution (p. 606)  [severity: wrong]
Claim: "Exercise 24.8 finds that with this context A never catches up at any batch; with contexts of a few hundred tokens it does, from a batch of about 70."
Problem: ex. 8's own answer is "At 2,048 and 512 tokens of context, A is faster at no batch up to 4,096; at 128 tokens, from a batch of 75; at 32, from 66." At 512 tokens, which is a few hundred, A never catches up. Re-derived from s10's parts, per sequence at a large batch:
- A's compute-bound weight work costs 13.42 GB / 200 TFLOP/s = 0.0671 ms; B's costs 0.1074 ms.
- The KV cache costs c x 524,288 B / 2 TB/s on A and the same over 4 TB/s on B.
- A wins only if 0.0403 ms > c x 1.31e-4 ms, that is, if c is below about 300 tokens.
Fix: "with contexts of 128 tokens or fewer it does, from a batch of about 70; the break-even context is about 300 tokens."

## ch. 26, p. 612 (solutions ex. 7), and p. 489 (Output 26.7, last three lines)  [severity: wrong]
Claim: ex. 7: "Capped, with the limit on the average draw, it feeds 26,704 GPUs and 355.6 billion; with the limit on the cap itself, 35,968 GPUs and 479.0 billion"
Problem: ex7_power_limited.py multiplies the number of whole DGX H100 servers (10.2 kW each) by McDonald et al.'s GPU-only ratios, 1/0.808 and 250/150. That treats a cap on the GPUs as if it lowered the whole server's draw in proportion. s01 shows the rest of the server is 9.42 of 20.89 MW, 45 % of the maximum, and a GPU cap does not touch it.
Scaling only the GPUs' 8 x 700 W:
- Average reading: 4,600 + 0.808 x 5,600 = 9,125 W a server, giving 3,016 servers, 24,128 GPUs and about 321 billion tokens a day (+5 %, not +16 %).
- Cap reading: 4,600 + 0.6 x 5,600 = 7,960 W, giving 3,457 servers, 27,656 GPUs and about 368 billion (+20 %, not +56 %).
s07's lines "1.24x the GPUs ... 1.67x the GPUs" hold for GPU power alone, as the chapter frames them for V100s, but ex. 7 applies them to servers. s07's "39,321 MWh ... 33,934 MWh" likewise applies the GPU energy ratio to a server share of 1,275 W.
Fix: in ex7, scale only the GPUs' share of the server's power. In s07's line for the s04 run, scale only the 700 W part of the 1,275 W. Alternatively, state that the whole server is assumed to scale with the GPU cap, and that this overstates the gain.

## ch. 18, pp. 585-586 (solutions, weekend problem (11) vs (16) and (20))  [severity: misleading]
Claim: (11) "It saved 36.00 MiB for 35.20 needed, a margin of 0.8 MiB, so at the peak it does not fit: it must drop a few more tensors"; (16) "0.04 % of the step, 9.4 MFLOP"; (20) "BASE's step fits in 85 % of its memory by recomputing the GELU outputs and residual sums of its four blocks, 0.04 % more FLOPs"
Problem: Part III says the 9-tensor plan does not fit once the recomputed tensors are counted at the peak. Yet Part IV gives 0.04 % as the fewest FLOPs that fit, and the report sentence says it fits. Also, 9 tensors are not "the GELU outputs and residual sums of its four blocks", which would be 12.
Fix: state Part IV as "9.4 MFLOP (0.04 %) by kept bytes; a few more tensors at the peak, still well under 1 %", and name the 9 tensors dropped.

## ch. 22, p. 406 (chapter opening)  [severity: misleading]
Claim: "A ring all-reduce of 1 GB over 64 hosts takes 19.69 ms on a fat tree whatever the order of its ranks"
Problem: Output 22.6 (s06) gives 59.06 ms on the full (1:1) fat tree in random order with static routes, three times 19.69. Random order returns to 19.69 only when every flow is spread over all paths. Failure box 22.1 says exactly this: "on the full tree the static routes collide and the ring takes 59.06 ms".
Fix: "takes 19.69 ms on a full fat tree in rack order, or in any order if every flow is spread over all paths, and 59.06 ms with static routes in a random order; 98.44 on a tree whose uplinks ..."

## ch. 24, p. 449 (failure box 24.2, last sentence) and solution ex. 1 (p. 605)  [severity: misleading]
Claim: "The tiny model shows why its error is large: Exercise 24.1 finds that 90 % of its predicted step is the cost per call"
Problem: the two exercises use different shapes:
- s04's held-out tiny shape is d 32, 2 heads, 1 layer, B 4, T 32, predicted 2.22 ms.
- ex1_calls.py uses lab.base_model.TINY = GPTConfig(528, 16, 2, 1, 16) at B 8, T 16, predicted 2.04 ms.

For s04's shape, the calls are 48 x 38.1 us = 1.83 ms of 2.22 ms, which is 82 %, not 90 %. The solution of ex. 1 carries the same conflation: "On s04's smallest shape the calls are nearly the whole prediction".
Fix: have ex1 use s04's held-out tiny shape (then 82 %), or say "for lab's TINY, a shape smaller still, 90 %".

## ch. 26, p. 486 (sec. 26.3), and solutions ex. 2 and ex. 3 (p. 611)  [severity: misleading]
Claim: p. 486 "the V100s ran above their 300 W rating"; ex. 2 "330 W ... is above the V100's 300 W rating"; ex. 3 "its V100s ran at 330 W, above their 300 W TDP, which the paper puts down to their Turbo mode and dynamic voltage and frequency scaling"
Problem: the chapter's own description (p. 486) says Patterson et al.'s figure is "the measured average power of each accelerator's whole system, memory, network interface, fans and host processor included". Ledger F6 records it the same way. So 330 W is the system power per V100, not the V100's own draw, and it says nothing about the V100 exceeding its rating. The paper's sentence (F6) is "V100's TDP is closer to average power due to Turbo mode and DVFS": the GPU runs near its TDP, not above it. Comparing a system figure with a chip TDP is why GPT-3 "goes the other way" in ex. 3.
Fix: "the 330 W per V100 includes its share of the host. The paper notes that a V100's average is close to its TDP, so with the host added the system figure exceeds the chip's rating."

## ch. 20, p. 593 (solutions, weekend problem (9)-(10))  [severity: ambiguous]
Claim: (8) "6.05, 7.26 and 2.21 ns saved per element"; (9) "One call repays the compile from 22, 18 and 58 million elements"; (10) "Calls of a million elements repay it from the 29th, the 19th and the 195th."
Problem: with the fitted savings of (8), a call of a million elements saves 6.05, 7.26 and 2.21 ms. The compile would then be repaid at the 22nd, 18th and 58th call, the numbers of (9). The 29, 19 and 195 of (10) come instead from the savings measured at a million elements; for the row sum that is about 0.66 ms a call, a third of the fitted 2.21. The solution never says so. A reader who re-derives (10) from (8) gets different answers, and the threefold gap for the row sum (the per-element fit does not hold at a million) goes unremarked.
Fix: say that (10) uses the measured saving at 10^6 elements and give it, e.g. "0.66 ms a call for the row sum, against 2.21 from the fit: the slope is set by the largest sizes".

## ch. 24, p. 452 (failure box 24.3)  [severity: ambiguous]
Claim: "a bucket per block reaches 0.58, 91.3 ms. The schedule cannot do better: the backward pass lasts about 43 ms of the 69.0, so at most that much of the 53.5 ms of communication has something to hide behind"
Problem: the reason given caps the hidden communication at about 43 ms. That is an overlap of 0.81, or about 0.75 after the head's first 3 ms. It does not cap it at the 31.2 ms (0.58) reached, so it does not show that 0.58 is the best. Rerunning s06's schedule shows where the rest goes:
- Head: 3.04 ms of backward, then 4.50 ms on the link.
- Each block: 10.02 ms of backward, then 11.77 ms on the link.
- Embeddings: 5.40 ms on the link.
- The link sits idle for 5.5 ms between the head's bucket and block 4's gradients.

Finer buckets (per tensor) would fill that gap, and the next paragraph itself says "Smaller buckets hide more".
Fix: "No schedule can hide more than the backward pass, about 43 ms; this one hides 31 ms. It loses the link's idle time before block 4's gradients and the embeddings' all-reduce after the backward pass."

## ch. 28, p. 519 (exercise 3) and p. 617 (its solution)  [severity: ambiguous]
Claim: exercise "Swap the halves of Narayanan's table: develop on the odd rows and hold out the even ones"; solution "Developed on the odd rows ... the held-out even rows now include the 1.7B model"
Problem: counted from 1, as a reader counts rows of a printed table (Output 28.1 and s08), the chapter's development set is already rows 1, 3, 5, 7 and 9 (1.7B, 7.5B, 39B, 146B, 530B), the odd rows. "Develop on the odd rows" then describes the original split, not the swap. The solution only makes sense if rows are counted from 0.
Fix: "develop on the rows the chapter held out (3.6B, 18B, 76B, 310B, 1T) and hold out the other five".

## ch. 15, p. 279 (prose after Output 15.9)  [severity: minor]
Claim: "The steady times are close to eager's, within about 10 % either way"
Problem: in Output 15.9, T 104 gives 5.18 against 4.62 ms, +12.1 %, and T 80 gives 4.22 against 3.88, +8.8 %. The band is -8 % to +12 %, and from T 72 on, compiled is always slower.
Fix: "within about 12 %; compiled is slower at every length from 72 on".

## ch. 15, p. 268 (opening, second paragraph)  [severity: minor]
Claim: "with the three tools of PyTorch 2.14: torch.fx's symbolic tracing, torch.jit.trace, torch.export and dynamo"
Problem: four tools are listed.
Fix: "with the four capture tools of PyTorch 2.14".

## ch. 15, p. 280 (failure box 15.3, last sentence)  [severity: minor]
Claim: "Dynamic shapes, padding inputs to a few lengths, or fail_on_recompile_limit_hit in tests each prevent it."
Problem: fail_on_recompile_limit_hit does not prevent the fallback. It turns the fallback into an error so that a test catches it, as ex. 6's solution says.
Fix: "Dynamic shapes or padding to a few lengths prevent it; fail_on_recompile_limit_hit in tests catches it."

## ch. 16, p. 294 (Output 16.6 and the paragraph after it)  [severity: minor]
Claim: "The bytes ratio is the same at every size, 8.5: eight operations alone each read and write the array, and compiled they read it once and write it once."
Problem: that reasoning gives 16/2 = 8, not 8.5. The printed 64.85 MiB at 1 M floats is 17 array-sized transfers (64.85 / 3.815). The 17th is x * x, which XLA's cost analysis counts as two operand reads of the same array. The prose does not explain the 0.5, and a reader re-deriving it gets 8.
Fix: "... each read and write the array, and x * x is charged two reads: 17 transfers against 2, a ratio of 8.5."

## ch. 16, p. 291 (Figure 16.1)  [severity: minor]
Problem: the red label "4 MiB written and read back" overlaps the bent arrow: the "4" sits under the arrowhead, next to the reduce-window box.
Fix: shift the label right so that it clears the arc.

## ch. 16, p. 579 (solutions, weekend problem (12))  [severity: minor]
Claim: "The array is 4 MiB, larger than this laptop's per-core caches but close to its shared last-level cache"
Problem: lab.cachesim's LAPTOP has a 24 MiB L3, of which 4 MiB is a sixth. The chapter itself (p. 294) says that at 1 M floats "the intermediate arrays fit in the laptop's last-level cache".
Fix: "... larger than the 2 MiB L2 but well inside the 24 MiB shared L3: most of the second read can come from cache".

## ch. 16, p. 301 (paperfile) and ledger F6 (sources/hardware/16-xla-and-jax.md)  [severity: minor]
Claim: ledger "HMM 7.79 s vs 0.057 s (153x)"; book "153 times on a hidden Markov model fit"
Problem: 7.79 / 0.057 = 137, not 153, so the row is internally inconsistent (7.79 / 0.051 = 153 would match). Either the ledger's time or the book's ratio is mistyped.
Fix: check the paper's table and correct the ledger's time or the ratio so that they agree.

## ch. 17, p. 312 (paragraph after Figure 17.2)  [severity: minor]
Claim: "Exercise 17.4 gives the compiler the same hint and finds four elements a thread and half the instructions."
Problem: with sizePerThread [4], 4 warps and a 1,024 tile, a thread still holds 8 elements of x, in two groups of 4. The solution says "4 vector loads instead of 16" (2 for x, 2 for y). "Four elements a thread" reads as 4 instead of 8.
Fix: "finds four contiguous elements per load (sizePerThread 4), 16-byte loads, and half the instructions".

## ch. 17, pp. 306 and 315 (Output 17.1 and its prose vs Output 17.10)  [severity: minor]
Claim: Output 17.1 and its prose say "360 lines of PTX"; Output 17.10 says "PTX: 16 ld.global, 8 st.global, 8 add.f32 in 387 lines"
Problem: the same PTX is 360 lines in one output and 387 in the other, because s01 counts non-blank lines and s08 counts all lines. Nothing says so.
Fix: count the same way in both steps, or say "360 non-blank lines".

## ch. 18, p. 330 (Figure 18.2 caption)  [severity: minor]
Claim: "past it, longer segments cost both more FLOPs and more memory"
Problem: in remat.csv, k = 4 and 5 both recompute 29.17 %, k = 6 and 7 both 30.21 %, and k = 8 to 15 all 31.25 %. FLOPs are flat over most of the range; only the peak rises.
Fix: "past it, longer segments cost more memory and no fewer FLOPs".

## ch. 18, p. 337 (prose) and p. 587 (solution iq 7)  [severity: minor]
Claim: "XLA needs 320 KiB of temporaries where the unfused graph's arena needs 896 KiB"
Problem: the 896 KiB arena includes the input and the output (64 KiB each, as the chapter says), while XLA's 320 KiB is temporaries only. The comparison overstates the gain.
Fix: compare like with like (about 768 KiB of temporaries against 320), or say that the 896 includes input and output.

## ch. 19, p. 352 (Output 19.7 and its caption)  [severity: minor]
Claim: caption "a result within 1.2 x 10^-7 of PyTorch's GELU"; output line "largest difference from F.gelu(x + bias): 1.2e-07"
Problem: s06 compares with F.gelu(x + bias, approximate="tanh"), not with F.gelu's default, the erf form, which differs from the tanh form by up to about 3e-4 at these inputs. The printed label and the caption name a reference the code does not use.
Fix: print "from F.gelu(x + bias, approximate='tanh')" and say "of PyTorch's GELU in its tanh form".

## ch. 21, p. 390 (Figure 21.1 caption) vs the prose  [severity: minor]
Claim: caption "the two paths apart by 25 times for small messages"; prose "24 times less than TCP's 14.63" and "24 times as much as shared memory for a small message"
Problem: the fitted alphas give 14.63 / 0.60 = 24.4. The caption's 25 disagrees with the text it illustrates.
Fix: "24 times".

## ch. 21, p. 390 (paragraph after Output 21.2)  [severity: minor]
Claim: "The line is within 3 % of the measurement from 8 bytes to 32 KiB and at 2 MiB"
Problem: at 2 MiB the line gives 212.51 against 205.52 measured, +3.4 %.
Fix: "within 3.5 %".

## ch. 21, p. 393 (Figure 21.2 and its caption)  [severity: minor]
Claim: "on the laptop's loopback the two NICs are one copy inside the kernel"
Problem: s05 itself prints "copies a way: TCP 2 (into the kernel, out of it)". On loopback the kernel hands the sender's socket buffer to the receiving socket without a third copy, but the caption implies three copies a way. Separately, the middle label "a request posted to the NIC's queue ..." touches the left "registered buffer" box.
Fix: "on the laptop's loopback there is no NIC: the kernel passes the sender's socket buffer to the receiver's, and the two copies remain". Also move the label clear of the box.

## ch. 21, p. 596 (solutions, weekend problem (14))  [severity: minor]
Claim: "in Part IV's second case four GPUs share each PCIe-to-NIC link"
Problem: the two-NICs-per-server case is Part II, item (10). Part IV has no cases.
Fix: "in (10)'s second case".

## ch. 22, p. 414 (paperfile Al-Fares, The derivation)  [severity: minor]
Claim: "a hierarchical tree oversubscribed 3.6:1 reaches about 28 % on patterns that cross pods"
Problem: per ledger F2 (Table 2), the tree gives 28.0 % on Stride(8) but 53.4 % on Random, which also crosses pods for most pairs. 28 % describes one pattern, not "patterns that cross pods".
Fix: "about 28 % on a stride pattern in which every flow crosses pods, and 53 % on random permutations".

## ch. 23, p. 439 (Output 23.12, s12 checklist)  [severity: minor]
Claim: printed line "CPUs; cpu0 shares a core with 22; 0-1"
Problem: s12 joins the label "CPUs; cpu0 shares a core with" to the value f"{os.cpu_count()}; {siblings}". The line therefore reads "cpu0 shares a core with 22", which is false: s08's table shows that CPU 0 shares core 0 with CPU 1, and 22 is the CPU count.
Fix: label "CPUs; cpu0's core" with the value "22; 0-1", or print "CPUs 22; cpu0 shares a core with CPUs 0-1".

## ch. 23, p. 429 (Output 23.4 and the prose after it) vs ex. 7 solution  [severity: minor]
Claim: s04 "8 MiB ... 2.33 1.89 1.16 [1.04, 1.46]"; prose "The gain appears where the data and its page tables no longer fit in the caches, 24 MiB of last-level cache here: below that a TLB miss is a walk through cached page tables"; ex. 7 solution "within the noise from 1 to 16 MiB, with ratios between 0.89 and 1.01"
Problem: two things are unexplained.
1. The printed medians do not divide to the printed ratio (2.33/1.89 = 1.23, 10.90/7.96 = 1.37), because the ratio column is the median of per-round ratios. Nothing says so, and a reader who checks gets other numbers.
2. s04 shows a gain at 8 MiB whose interval excludes 1. That contradicts "below that ..." and ex. 7's "within the noise up to 16 MiB", and the text does not comment.
Fix: say that the ratio column is the median of per-round ratios. Address the 8 MiB row, e.g. "s04's 1.16 at 8 MiB did not repeat in ex. 7: a run-to-run effect of this size is within this shared laptop's noise".

## ch. 23, p. 436 (Figure 23.3)  [severity: minor]
Problem: the red dashed arrow crosses the "inter-socket link" label and overprints it.
Fix: route the arrow above the label, or move the label further below the link line.

## ch. 24, p. 445 (paragraph after Output 24.1)  [severity: minor]
Claim: "Everything after them in the table does little arithmetic on a lot of memory ... most of them are far below it"
Problem: the next three rows are above the 6.30 ridge: scores at 8.12, weights times values at 8.00 and out at 15.52 FLOP/byte. s02 counts them among the 26 compute-bound calls (2 + 4 x 6 = 26).
Fix: "Below the attention products, everything in the table does little arithmetic on a lot of memory".

## ch. 25, p. 471 (Output 25.6 caption)  [severity: minor]
Claim: "Counted: about six gates per square bit, growing as width to the power 2.22 over this range."
Problem: the output shows 4.00 to 5.50 gates per square bit over 4 to 16 bits. 6 is the limit of 6 - 8/n, not a value reached in this range.
Fix: "Counted: 4 to 5.5 gates per square bit, tending to 6".

## ch. 25, pp. 609-610 (solutions, weekend problem (5) and (20))  [severity: minor]
Claim: (5) "The multiplier, at every width."; (20) "an int8 unit is about 3.4 int16 units and 1.6 float16-significand units in area ... int8 rates of about twice the float16 rate per area"
Problem: (5) is contradicted by the solution's own (9) and (19): the int4 MAC's accumulator is 80 of its 144 gates, 55.6 %, and nothing marks (5) as a failed prediction. (20) inverts the ratio. By (7)-(8), an int16 MAC (1,648 gates) holds 3.43 int8 MACs (480 gates), and a float16-significand MAC (758 gates) holds 1.58 of them; an int8 unit is not "3.4 int16 units". And 1.58 is about one and a half, not "about twice".
Fix: (5) "The multiplier, except at int4, where (9) finds the accumulator larger". (20) "an int16 unit holds about 3.4 int8 units and a float16-significand unit about 1.6 ... int8 rates of about 1.6 times the float16 rate per area".

## ch. 26, p. 489 (paragraph after Output 26.7)  [severity: minor]
Claim: "at 100 W training took 31.4 % longer, and 200 W saved less energy at almost no cost in time"
Problem: no training figure at 200 W appears in ledger F7 or in s07. The only 200 W figures are for inference on two V100s: 8.2 % more time for 12.0 % less energy. Next to 150 W's 6.8 %, that is not "almost no cost in time".
Fix: cite a training figure at 200 W with its ledger row, or say "and in inference, 200 W cost 8.2 % more time for 12 % less energy".

## ch. 27, p. 501 (paragraph after Figure 27.1)  [severity: minor]
Claim: "It rises to 1.75 only at large batches and short contexts, where the weights' arithmetic binds and the ratio of FLOP/s per dollar takes over."
Problem: the ratio of FLOP/s per dollar is (989/4.59)/(312/3.19) = 2.20, the training ratio of s09. Decode at batch 512 reaches only 1.75 because the KV cache is still read at one FLOP per byte and stays priced by bandwidth per dollar (1.14). The FLOP/s ratio never "takes over" entirely.
Fix: "It rises to 1.75 at large batches and short contexts, where the weights' arithmetic binds and moves the ratio towards FLOP/s per dollar, 2.20, while the cache keeps it below."

## ch. 28, p. 506 (chapter opening)  [severity: minor]
Claim: "On the six held-out rows of the table it was developed on, its worst error is 9.9 %."
Problem: five rows of Narayanan's table are held out (3.6B, 18B, 76B, 310B, 1T; Output 28.1), and 5 + 3 + 3 = 11. Sec. 28.5 says "The five held-out rows".
Fix: "five".

## ch. 28, p. 507 (dated box, Megatron-LM's weak-scaling table)  [severity: minor]
Claim: "at 137 to 163 teraFLOP/s a GPU, 44 to 52 % of the A100's 312"
Problem: the table includes the 18B row at 135 TFLOP/s, 43 % (Output 28.1; ch. 24's s08 prints 43 for it). The goal section on the previous page itself says "135 to 163 teraFLOP/s".
Fix: "at 135 to 163 teraFLOP/s a GPU, 43 to 52 %".

## ch. 28, p. 513 (Figure 28.1 caption)  [severity: minor]
Claim: "Narayanan's rows sit in the band but for the smallest; MT-NLG's sit above it, Llama's below."
Problem: two of the three MT-NLG points, +13.3 % and +14.4 %, lie inside the dashed 15 % band (y = 1.15x). Only the 3,360-GPU point (+18.9 %) is above it, as the plot and Figure 28.2's shaded band both show.
Fix: "MT-NLG's sit at the top of the band or above it, Llama's well below."

## ch. 28, p. 520 (weekend problem, Part I (1)) and p. 618 (solution (20))  [severity: minor]
Claim: question (1) "Will the leave-one-out median be above or below the 9.9 % of the chapter's split?"; solution (20) "fitted on five published A100 runs, the model predicts the other rows of their table within 5 % typically and 17 % at worst"
Problem: 9.9 % is the chapter split's worst error, not its median (the median of the five held-out rows is 6.6 %), so (1) compares a median with a worst case. In (20), "5 % typically, 17 % at worst" is the leave-one-out result, fitted on nine rows each time, not on five. On the five-point fit, the other rows of the table were within 9.9 %.
Fix: (1) "above or below the chapter split's median, 6.6 %". (20) "fitted on published A100 runs, the model predicts a held-out row of their table within 5 % typically and 17 % at worst (leave-one-out) ...".

ch. 15: read, 3 findings
ch. 16: read, 4 findings
ch. 17: read, 3 findings
ch. 18: read, 4 findings
ch. 19: read, 1 finding
ch. 20: read, 1 finding
ch. 21: read, 4 findings
ch. 22: read, 2 findings
ch. 23: read, 3 findings
ch. 24: read, 4 findings
ch. 25: read, 2 findings
ch. 26: read, 3 findings
ch. 27: read, 1 finding
ch. 28: read, 5 findings
