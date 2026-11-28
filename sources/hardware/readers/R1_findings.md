# R1 findings (chapters 1–14)
Read: chapters 1–14 whole, with their solutions. Every figure page rendered and looked at; the
chapter 9 `.cu` files compiled with nvcc for sm_80 (register counts and the compile error match the
book); dated boxes checked against `sources/hardware/NN-*.md` (all present). Page numbers are the
book's printed page numbers (physical PDF page = book page + 13).

## ch. 3, p. 38 (Sec. 3.x, the A100 balance in bytes per FLOP)  [severity: wrong]
Claim: "a fiftieth of the arithmetic"
Problem: at 8 B per FLOP (the case discussed), the memory feeds 1.555e12 / 8 = 1.94e11 FLOP/s
against 19.5e12 FLOP/s of FP32 arithmetic: 19.5e12 / 1.94e11 = 100, a hundredth, not a fiftieth.
Fix: "a hundredth of the arithmetic".

## ch. 3, p. 531 (solution of Exercise 3.8)  [severity: wrong]
Claim: "32 KiB per token"
Problem: the solution's own total (33.6 MB for its token count) gives 4 KiB per token; 32 KiB per
token would be eight times that total. The per-token figure and the total cannot both be right, and
the total re-derives.
Fix: "4 KiB per token".

## ch. 3, p. 533 (solution of Interview question 3.5)  [severity: wrong]
Claim: "each weight is read once per token and used in one multiply-add: 2 FLOPs per 4 bytes at
FP32, 1 per 2 bytes at 16 bits"
Problem: one multiply-add is 2 FLOPs whatever the format; a 16-bit weight is 2 bytes, so the
intensity is 2 FLOPs per 2 bytes = 1 FLOP per byte, twice FP32's 0.5. "1 per 2 bytes" is 0.5, the
same as FP32, which contradicts the point that halving the bytes doubles the intensity.
Fix: "2 FLOPs per 2 bytes (1 per byte) at 16 bits".

## ch. 1, p. 524 (solution of Problem 1.1, part 2)  [severity: wrong]
Claim: "attention's share of a block grows with T = 128 against 64"
Problem: for SMALL and BASE, T/(4d) = 0.25 in both, so attention's share of a block is identical:
SMALL 3,145,728 / 7,340,032 = 3/7 = 42.9 %, BASE 25,165,824 / 58,720,256 = 3/7 = 42.9 %. What changes
is the head's share of the forward, 22.4 % → 6.9 %.
Fix: say attention's share of a block is unchanged (d doubled with T); its share of the whole
forward grows only because the head's share shrinks.

## ch. 7, p. 125 (Sec. 7.8)  [severity: wrong]
Claim: "not a test of fused AdamW alone: the combination's interval overlaps SDPA's"
Problem: the two intervals printed are [0.868, 0.906] and [0.908, 0.950]; 0.906 < 0.908, they are
disjoint.
Fix: "the intervals are disjoint, but come from different runs, so they still do not isolate fused
AdamW".

## ch. 10, p. 180 (Figure 10.3 caption)  [severity: wrong]
Claim: "no order helps a wave of 128, which needs 24 bands however it is arranged"
Problem: the solution of Exercise 10.5 itself shows an 11 × 12 arrangement needing 23. Only the
orders swept (row-major and groups of 1, 2, 4, 8, 16; CSV row "128,24,24,24") all give 24.
Fix: "none of these orders helps a wave of 128: each needs 24 bands".

## ch. 13, p. 234 (Figure 13.1)  [severity: wrong]
Claim: the last byte of the 32-byte block is labelled "byte 7" and holds w63 and w31.
Problem: in the layout of Listing 13.11 / Definition 13.3 text ("byte j holds weight j in its low
half and weight 32 + j in its high half"), w31 and w63 are in byte 31. The caption says "one block
of 32 bytes". Rendered at 200 dpi: the label reads "byte 7".
Fix: label it "byte 31".

## ch. 13, p. 567 (solution of Exercise 13.7)  [severity: wrong]
Claim: "for 2:4 the difference is 0.7 % of the storage, not worth any logic"
Problem: the same solution gives 18.00 MiB with a position per value and 17.29 MiB at the minimum
(re-derived: 4,096² × 2 B / 2 = 16 MiB of values; 4 bits a group × 4 Mi groups = 2 MiB; log2 6 =
2.585 bits a group = 1.29 MiB). The difference is 0.71 MiB, (18.00 − 17.29) / 18.00 = 3.9 % of the
storage, not 0.7 %.
Fix: "0.71 MiB, about 4 % of the storage".

## ch. 14, p. 260 (Sec. 14.8, after Output 14.9)  [severity: wrong]
Claim: "The backward itself still builds S and P for one head at a time, in memory"
Problem: Listing 14.16's backward computes `p = (q @ k.transpose(-2, -1) ...)` on q of shape
(heads, T, d) — in the model (B·heads, T, d) — so it materialises the T × T P of every head of every
window at once, not one head at a time. That is the point of the sentence (no memory saved at run
time), and it is worse than stated.
Fix: "builds S and P for all heads at once, in memory".

## ch. 3, pp. 50–51 (Sec. 3.8, the small-network case)  [severity: misleading]
Claim: the DQN 4-64-64-2 network is tied to the A3C paper, and such a net "cannot use a GPU however
it is batched".
Problem: A3C's agents were Atari convnets and its speed came from asynchronous CPU actor-learners,
not from a 4-64-64-2 MLP; and "however it is batched" is overstated: at B = 4,096 a 64-wide layer's
output is 262,144 elements, a size at which a GPU kernel is no longer launch-bound.
Fix: cite the paper only for what it shows (CPU actor-learners), and say "at the batch sizes RL
uses" instead of "however it is batched".

## ch. 4, p. 69 (Sec. 4.8)  [severity: misleading]
Claim: "reuse every byte 2 706 times"
Problem: 2,706 is the operation intensity (FLOPs per byte). The number of multiply-add uses per
loaded value is about half, ≈ 1,353, which matches the 1,349 rows of Listing 4.10 and the paper's
1,350. The text uses "operations" for both quantities.
Fix: "do 2,706 operations per byte, using each value about 1,350 times".

## ch. 8, p. 133 (chapter opening)  [severity: misleading]
Claim: cProfile puts "a third of the time" in "a helper function"; the stopwatch says 13 %, the
sampler 12 %.
Problem: Output 8.2 gives the helper alone 9 %; the 35 % is helper + generator + sum, i.e. the
bookkeeping. The 13 % (Output 8.1) and 12 % are the bookkeeping's share; the sampled helper alone is
4.4 % (Output 8.6). As written, the reader compares a helper's 33 % against a function's 13 %.
Fix: "puts a third of the time in the bookkeeping that calls a helper a million times".

## ch. 8, p. 146 (Figure 8.3)  [severity: misleading]
Claim: caption: "the sync waits for the device; the device row has no gaps"
Problem: the TikZ in `parts/hardware/08-profilers.tex` (lines ~176–192) draws every bar with
`x error expr=\thisrow{dur}*0.9`. The compute-bound sync bar (start 50, dur 455 in
`queue_compute_sync.csv`) is drawn ending near 460 instead of 505, i.e. before the device finishes —
the opposite of what the caption says — and the gap-free device row shows ~5 µs gaps between kernels.
Fix: draw full durations; separate adjacent bars with a thin border instead of shortening them.

## ch. 9, p. 553 (solution of Problem 9.1, item 14)  [severity: incomplete]
Claim: "THREADS / 32 = 6 slots lose the seventh warp's sum"
Problem: with a block of 200, warp 6 (threads 192–199) has its lane 0 write `warp_sums[6]` into a
6-float shared array: an out-of-bounds shared-memory write, undefined behaviour (it may corrupt a
neighbouring shared variable), not merely a lost sum.
Fix: say the write is out of bounds and the array must have ceil(THREADS/32) slots.

## ch. 12, p. 219 (Sec. 12.5, prose after Output 12.8)  [severity: incomplete]
Claim: "At 1,000, the last 8 columns are never computed"
Problem: the last row block also has 1,000 − 8 × 120 = 40 rows, of which only 36 (six tiles of 6)
are computed, so its last 4 rows are missing too. The checksum confirms it: 2,250,000,000 −
2,223,072,000 = 26,928,000 = (8 × 1,000 + 4 × 992) × 2,250. (Exercise 12.4's 98.8 % coverage,
992 × 996 / 10⁶, also counts both.)
Fix: "the last 8 columns and the last 4 rows are never computed".

## ch. 9, p. 163 (Hangs 9.3)  [severity: ambiguous]
Claim: "The barrier waits for 256 threads and 128 come" (presented as the mechanism of a hang)
Problem: the CUDA guide only says a `__syncthreads` in divergent code is undefined ("may hang or
produce unintended side effects"). On Volta+ hardware, exited threads do not block the barrier, so
on a real GPU the likely symptom is a wrong result, not a hang; the hang is the simulator's model.
Fix: hedge: "undefined: on `lab.gpusim` it hangs; on a GPU it may hang or silently give wrong
results".

## ch. 13, p. 567 (solution of Exercise 13.6, the 99 % point)  [severity: ambiguous]
Claim: CSR is faster per nonzero at 99 % "most likely because 2.6 MiB of matrix stay in the 24 MiB
of L3 between the five runs"
Problem: the same argument predicts a gain at 95 %, whose 12.8 MiB also fits in the 24 MiB L3, yet
95 % runs at 0.50 ns a nonzero like 50 %. The explanation as given does not distinguish the two
points (2.6 MiB is near the 2 MiB L2; per-row overhead would push the other way).
Fix: say why 12.8 MiB does not benefit (shared, non-inclusive L3; E-cores), or name L2 instead, or
drop the cause and keep "not measured".

## ch. 14, p. 571 (solution of Exercise 14.7)  [severity: ambiguous]
Claim: "8.25 KiB for 8 chunks and 33.00 KiB for 32 whatever T: 0.806 % of the cache at T = 1,024
and 0.050 % at T = 65,536 with 32 chunks"
Problem: 0.806 % is the 8-chunk figure at T = 1,024 (8,448 B / 1 MiB); with 32 chunks at T = 1,024
the extra is 33 KiB / 1,024 KiB = 3.2 %. The sentence reads as both figures being for 32 chunks.
Fix: "0.806 % of the cache at T = 1,024 with 8 chunks (3.2 % with 32), and 0.050 % at T = 65,536
with 32".

## ch. 1, pp. 13–14 (Output 1.11 / Listing 1.19)  [severity: minor]
Claim: 0.45 µs per call
Problem: divides by the call count of a cold first step (1,587 calls cold vs 1,366 warm for TINY;
2,759 vs 2,378 for SMALL). With the warm counts the cost is about 0.52 µs per call.
Fix: count calls on the timed (warm) step, or say the count is the first step's.

## ch. 1, p. 2 (opening)  [severity: minor]
Claim: 97.6 % attributed to Book 5 ch. 12
Problem: that chapter reports about 98.9 % for BASE's forward; `lab.accounting` gives 98.4 % for
SMALL's forward. 97.6 % matches neither.
Fix: quote the figure the cited chapter prints, with its model.

## ch. 1, p. 525 (solution of Problem 1.1, items 12 and 19)  [severity: minor]
Claim: "about twofold"
Problem: 5.5 / 3.3 = 1.67.
Fix: "about 1.7 times".

## ch. 2, p. 21  [severity: minor]
Claim: "one page in every node"
Problem: a 4 KiB page holds 64 nodes of 64 B.
Fix: "one cache line per node" (or "a new page every 64 nodes").

## ch. 2, p. 22 (Figure 2.2 caption)  [severity: minor]
Claim: the prefetcher "hides all of them"
Problem: the address-order curve itself rises from 1.2 to about 5 ns.
Fix: "hides most of them".

## ch. 3, pp. 49–50  [severity: minor]
Claim: overhead attribution, and "chapter 1 synchronised ... around GPU work"
Problem: chapter 1 never synchronised around GPU work (it measured CPU steps only).
Fix: drop or re-point the back-reference.

## ch. 3, p. 49 (Figure 3.4)  [severity: minor]
Claim: label "1 555 GB/s"
Problem: the label overlaps the plot border.
Fix: move the label inside the axis.

## ch. 4, p. 71  [severity: minor]
Claim: heading of Sec. 4.11
Problem: the heading stands alone on an otherwise blank page (book p. 71, physical p. 84).
Fix: `\needspace` or let the float move.

## ch. 5, pp. 74, 80, 82–83, 88 (intro, Figure 5.1 caption, Sec. 5.6, Sec. 5.11)  [severity: minor]
Claim: "a dozen" / "twelve" kernels
Problem: Listing 5.9 and Output 5.7 list 11 kernels.
Fix: "eleven".

## ch. 5, p. 80 (Figure 5.1)  [severity: minor]
Claim: the "GELU" bar label
Problem: clipped by the axis.
Fix: enlarge the axis or rotate the label.

## ch. 7, p. 117 (Output 7.3 / Listing 7.6)  [severity: minor]
Claim: numbered rows "3. attention 5.4 %", "4. GELU … 16.7 %"
Problem: the rows are numbered like ranks (the variable is `rank`) but are not sorted by share.
Fix: sort by share, or drop the numbers.

## ch. 8, p. 139 (Sec. 8.4)  [severity: minor]
Claim: sum's time is charged "to the line of Python that called it"
Problem: Output 8.6 has no `step;bookkeeping` leaf (only 1 "other" stack) though cProfile gives sum
about 8 % of the step: the GIL switch happens between bytecodes, so sum's C time lands in the
`<genexpr>` and helper frames, not in bookkeeping's line.
Fix: say the sampler charges it to whatever Python frame is on top when the sample lands (here the
generator).

## ch. 8, p. 140 (Figure 8.1)  [severity: minor]
Claim: boxes "helper", "bookkeeping"
Problem: the labels overflow their boxes.
Fix: widen the boxes or shrink the font.

## ch. 13, p. 567 (solution of Exercise 13.6, smaller indices)  [severity: minor]
Claim: "16-bit column indices ... make 6 bytes a nonzero and a crossover near 33 %"
Problem: 33 % is the equal-rate figure (4/6 nonzero). The same paragraph has just said CSR's extra
instructions push the 8-byte crossover from 50 % to 57.1 %; at 0.375 ns a nonzero (6 B at
16.0 GB/s) the crossover is 7.17 ms / 0.375 ns = 19.1 M nonzeros of 33.6 M, about 43 % sparsity.
Fix: "near 43 % (33 % if CSR streamed at the dense rate)".

## ch. 14, p. 249 (chapter opening)  [severity: minor]
Claim: "with the causal mask written rows <= T instead of rows < T"
Problem: the edited mask (Listing 14.7, mutant "row mask <= T") is the row/bounds mask
`inside = rows[:, None] <= T`; the causal mask is `cols <= rows`.
Fix: "with the row mask written rows <= T".

## ch. 14, p. 571 (solution of Problem 14.1, item 9)  [severity: minor]
Claim: "255 registers a thread; with 128 threads a program that is 32,640 registers"
Problem: chapter 9's own allocation rule (256-register units per warp) gives 256 × 32 × 4 = 32,768
registers per program; the conclusion (two programs per SM) holds, but the count contradicts the
book's occupancy arithmetic.
Fix: "allocated as 256 a thread, 32,768 a program".

ch. 1: read, 4 findings
ch. 2: read, 2 findings
ch. 3: read, 6 findings
ch. 4: read, 2 findings
ch. 5: read, 2 findings
ch. 6: read, 0 findings
ch. 7: read, 2 findings
ch. 8: read, 4 findings
ch. 9: read, 2 findings
ch. 10: read, 1 findings
ch. 11: read, 0 findings
ch. 12: read, 1 findings
ch. 13: read, 4 findings
ch. 14: read, 4 findings
