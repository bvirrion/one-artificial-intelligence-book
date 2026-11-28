# 20. Project: A Tiny Tensor Compiler --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** We write a compiler for a small graph language: shape checks, fusion of elementwise chains, lowering to loops, C code compiled by g++. On a chain of eight operations it beats its own naive interpreter by a measured factor; on one operation it loses.
- **Sections.** The goal and the acceptance test; The graph language; The naive interpreter; Shapes and broadcasting; Fusion; Lowering to loops; Generating C; Reductions and epilogues; Testing a compiler; Measured against the interpreter; What it does not do.
- **Defines.** epilogue fusion.
- **Uses (defined elsewhere).** intermediate representation, compiler pass, dead-code elimination, constant folding (ch. 15); fusion, HLO (ch. 16); lowering (ch. 17); tensor lifetime, memory planning (ch. 18); differential testing (B3 ch. 15); memory traffic (ch. 5); lab.bench.
- **Listing arc.** s01_language: Graph, Node, ops (add, mul, exp, gelu, sum, matmul, broadcast) in 60 lines; a GELU-bias graph built (new file); s02_interpreter: evaluate node by node with numpy, every intermediate allocated: result and bytes allocated; s03_shapes: shape inference with broadcasting; a mismatched graph rejected with a message; s04_fuse: a pass grouping maximal elementwise chains; the graph before and after; s05_loops: a loop IR (for, load, store, scalar ops) for one fused group; printed; s06_codegen: C source from the loop IR; compiled with g++ -O2 into a shared library through ctypes; equal to the interpreter; s07_broadcast_bug: a fusion that indexes a broadcast operand as if full-size: right on equal shapes, wrong on broadcast ones; s08_random_graphs: 500 random graphs, compiled against interpreted, differential testing; the bug of s07 found on the first broadcast; s09_epilogue: a matmul with its bias and GELU fused into the store loop; against numpy; s10_measure: interpreter, numpy expression, compiled: time for three graphs at 10^6 elements, compile time apart (MEASURED); s11_bytes: bytes allocated and moved, counted, for each: the traffic the fusion removed; s12_one_op: a one-node graph: the compiled version loses to numpy; why, in numbers (MEASURED)
- **Staged failures.** wrong: a fused loop that indexes a broadcast operand as full-size: passes on equal shapes; crashes: generated C that does not compile (a name clash): g++'s error, caught by the test; wrong: compile time counted into a per-call speedup, or left out of a one-shot one
- **Figures.** schematic: the compiler's stages on the GELU-bias graph; chart: time per graph, interpreter, numpy and compiled, with compile time as a separate bar (laptop)
- **Lab components.** calls lab.bench; the compiler is chapter code (tinycomp_*.py names, not lab modules)
- **Data.** no dataset; generated tensors and the running project's untrained or cached models. Evidence tier: MEASURED on this laptop's CPU (steps/MEASURED.txt, 'laptop' in captions)
- **Weekend problem.** The compiler's report: the named result is the measured speedup and the bytes saved against the interpreter on three graphs, with intervals, and the graph size at which compiling pays for its compile time. Interview angles: design a small fusion pass, how you test a compiler, when fusion does not help.
- **Facts to verify.** Ragan-Kelley et al. 2013, Halide (PLDI): separating algorithm from schedule (secondary, for the idea); Chen et al. 2018, TVM: An Automated End-to-End Optimizing Compiler for Deep Learning, OSDI, arXiv 1802.04799 (secondary); Python ctypes documentation

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Ragan-Kelley, Barnes, Adams, Paris, Durand, Amarasinghe, "Halide: A Language and Compiler for Optimizing Parallelism, Locality, and Recomputation in Image Processing Pipelines", PLDI 2013 (secondary, for the idea): the project page's example separates "The algorithm - no storage or order" from "The schedule - defines order, locality; implies storage" | Halide project page | https://halide-lang.org/ | 2026-11-28 | read | sec. what it does not do |
| F2 | Chen, Moreau, Jiang and 9 others, "TVM: An Automated End-to-End Optimizing Compiler for Deep Learning", arXiv 1802.04799 (12 Feb 2018, v3 5 Oct 2018): "exposes graph-level and operator-level optimizations"; "high-level operator fusion" among the challenges it addresses | arXiv abstract | https://arxiv.org/abs/1802.04799 | 2026-11-28 | read | sec. what it does not do |
| F3 | Python documentation, ctypes: "a foreign function library for Python. It provides C compatible data types, and allows calling functions in DLLs or shared libraries"; argtypes: "Assign a tuple of ctypes types to specify the argument types that the function accepts"; restype: "Use None for void" | Python docs | https://docs.python.org/3/library/ctypes.html | 2026-11-28 | read | sec. generating C |
| F4 | GCC 11.4 manual, Optimize Options: -ffast-math "Sets the options -fno-math-errno, -funsafe-math-optimizations, -ffinite-math-only, -fno-rounding-math" (and more); "it can result in incorrect output for programs that depend on an exact implementation of IEEE or ISO rules"; -ffinite-math-only assumes "arguments and results are not NaNs or +-Infs"; -ftree-loop-vectorize "is enabled by default at -O3" | GCC manual | https://gcc.gnu.org/onlinedocs/gcc-11.4.0/gcc/Optimize-Options.html | 2026-11-28 | read | ex4; sec. measured |

## Deviations

- 14 steps instead of 12: the name clash (s07, crashes) and the payback failure (s12, wrong) got their own steps; bytes and one-op became s13 and s14.
- The compiler is in helper modules (`tinycomp_graph/interp/fuse/loops/c.py`, `graphs3.py`), printed in full; the brief's s01 "60 lines" language is 89 lines.
- s11 measures two forms of the compiled GELU: s06's tanh form loses to the interpreter (glibc's scalar tanh, about 14 ns per element); the exp form, 1/(1+e^{-2z}), wins on all three graphs. The acceptance criterion is met by the exp form, and the prose says so.
- Broadcasting is implicit in add and mul; there is no separate `broadcast` operator.
- No dated box: no GPU figure is quoted.

## Findings

- glibc's `tanh` costs about 14 ns per element on the laptop against a few for `exp`; writing GELU through exp changed the GELU-bias graph from 0.49x to 2.23x the interpreter.
- -O3 alone changes nothing on GCC 11 for these loops; -O3 -ffast-math halves every time while the library's scalar `exp` is still called (nm shows one undefined symbol, exp).
- The wrapped-index bug fails exactly the 69 graphs whose output depends on a column broadcast; the other 67 that broadcast a column do it in dead code.
- CSE before fusion made the shared-value graph move twice the bytes (one kernel became two).
- The row sum's speedup was 1.96 [1.89, 2.03] in s11 and 1.27 [1.23, 1.33] in the weekend problem's run: the context of a measurement moves it beyond its own interval.
