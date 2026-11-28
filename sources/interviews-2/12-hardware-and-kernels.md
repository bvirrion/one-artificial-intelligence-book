# 12. Hardware and Kernels --- brief and source ledger

## Brief

- **Kind.** questions: 30, 14 pp
- **Hook.** Hardware and kernels from the model's side: whether an operation is limited by compute or by memory, how a GPU runs a kernel, why fused attention moves less data, what each number format can hold, and what compilers fuse. Written last, after Book 7's terms are fixed.
- **Sections.** Rooflines and arithmetic intensity: is this operation bound by compute or by memory (7); GPU execution: memory hierarchy, occupancy, coalescing, launch overhead (6); Fused attention and other fused kernels: tiling, memory traffic, recomputation (6); Number formats and mixed precision: ranges of bfloat16, float16 and float8, loss scaling, accumulation (6); Matrix-multiply and quantised kernels, compilers and fusion (5).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** Book 7 ch. 1-28 (terms as ruled at the 2026-11-27 sync); B5.12; B10.3; B10.23.
- **Listing arc.** stars 7/12/9/2; tags infra, inference, pretraining, research; frontier lab, big tech; keep clear of Book 7's interviewq boxes, exercises and weekend problems (once written), B5.12 and B10.23; Book 20 (interviews-1) ch. 18 q6 (tiles skipped by a mask), q24 (low-precision accumulation), q29 (the blockwise softmax merge) and ch. 21 q13, q22, q23 (float16 underflow, int8 outliers, bfloat16 serving)
- **Data.** e; x; a; c; t;  ; r; o; o; f; l; i; n; e;  ; a; n; d;  ; t; r; a; f; f; i; c;  ; a; r; i; t; h; m; e; t; i; c; ;;  ; f; l; o; a; t;  ; f; o; r; m; a; t; s;  ; c; h; e; c; k; e; d;  ; i; n;  ; t; o; r; c; h; ;;  ; a; c; c; e; s; s;  ; c; o; u; n; t; s;  ; o; n;  ; l; a; b; .; g; p; u; s; i; m;  ; o; n; c; e;  ; f; r; o; z; e; n;  ; (; c; o; u; n; t; s; ,;  ; n; e; v; e; r;  ; t; i; m; e; s; )
- **Facts to verify.** every GPU figure (bandwidth, FLOP/s, memory sizes) from a public source in a dated box with a ledger row, or given in the stem as an assumption; nothing measured on a GPU (there is none)

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

Every device figure is an assumption stated in the stem (1,000 TFLOP/s and 3.2 TB/s, an SM's register, warp, thread
and shared-memory limits, 100 SMs, 4 us of launch overhead, vector and tensor throughputs), so no product data sheet
is quoted and no ledger row is needed. The SM limits of q10 are those of `lab.gpusim.CC80`, which Book 7 sources; the
answer quotes only the stem's numbers. Format ranges and spacings (q20-q24) are read from `torch.finfo` and torch casts
in `code/interviews-2/12-hardware-and-kernels/tests/test_solutions.py`; memory requests, sectors, bank conflicts,
atomics, shuffles and barriers (q8, q9, q12) are counted by `lab.gpusim` (frozen 2026-11-27, sha256 c536f068...),
which counts and never times; rounding effects (q21, q25) come from seeded numpy simulations. Nothing was measured on
a GPU. No firm is named; the answers avoid vendor names for features (q11 says "capture the launches as a graph").
Terms follow Book 7's definition map (`sources/hardware/DEFINITIONS.md`) as ruled at the 2026-11-27 sync.
