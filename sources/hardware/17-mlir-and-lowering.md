# 17. MLIR and Lowering --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** One Triton vector add, printed six ways: Python, Triton's MLIR, the same with GPU layouts, LLVM IR, PTX and SASS. Each level drops one kind of information and adds another. Following one load down the levels is how compilers are read.
- **Sections.** Levels of representation; MLIR's ideas; Reading a module; Passes and canonicalisation; Lowering, step by step; XLA on a CPU, down to vector instructions; Where lowering goes wrong.
- **Defines.** MLIR; dialect (of MLIR); lowering; canonicalisation (of an IR); LLVM IR; layout conversion.
- **Uses (defined elsewhere).** intermediate representation, compiler pass, constant folding, common-subexpression elimination (ch. 15); HLO, StableHLO, fusion (ch. 16); PTX, SASS, register spill (ch. 9); Triton, tile (ch. 10); vectorisation, vector register (ch. 2).
- **Listing arc.** s01_levels: the six forms of one add kernel, line counts and the first lines of each (new file) (COMPILED); s02_module: jaxlib's MLIR bindings: parse a StableHLO module, walk its operations, print each op's dialect and types (EXACT); s03_passes: canonicalize, cse and inline through PassManager: the module before and after (EXACT); s04_verifier: a malformed module (a type mismatch): MLIR's verifier error; s05_ttir: the add kernel's TTIR: tt.load, tt.store, the mask as a vector of i1; s06_ttgir: TTGIR: the blocked layout (sizePerThread, threadsPerWarp, warpsPerCTA) and what it says about which thread holds which element; s07_layout_conversion: a kernel with a transpose: a ttg.convert_layout and the shared memory it costs, counted in TTGIR and in the compiled metadata (COMPILED); s08_llir_ptx: the same load in LLVM IR and in PTX: ld.global with a predicate; s09_sass: cuobjdump -sass of the cubin: the instructions that run (COMPILED); s10_xla_cpu: XLA's dump for GELU-then-sum: LLVM IR before and after optimisation; <8 x float> operations appear only after (EXACT); s11_unopt_trap: reading ir-no-opt.ll and concluding nothing was vectorised: the failure; the optimised file says otherwise
- **Staged failures.** crashes: a malformed module: MLIR's verifier error, real message; wrong: reading the unoptimised IR and concluding the compiler did not vectorise; wrong: a layout conversion that sends a tile through shared memory, visible only in TTGIR
- **Paper files.** Lattner et al. 2021, MLIR (reproduction: parse, verify and canonicalise a real StableHLO module with the MLIR bindings that ship in jaxlib, and follow a Triton kernel through its MLIR dialects)
- **Figures.** schematic: the lowering ladder from Python to SASS for Triton and from JAX to machine code for XLA on CPU; schematic: a blocked layout: which thread of which warp holds which element of a 128-element tile
- **Lab components.** calls jax._src.lib.mlir (bundled with jaxlib), triton's compiler, nvcc's cuobjdump through a .sh step
- **Data.** no dataset; generated tensors and the running project's untrained or cached models. Evidence tier: EXACT (the IR printed on CPU) and COMPILED by Triton and nvcc for sm_80, not run
- **Weekend problem.** One load, six levels: the named result is the count of instructions per element at each level for the add kernel, from TTIR to SASS, and the level at which the mask stops being a vector and becomes a predicate. Interview angles: what a dialect is, what lowering loses, how to check what the compiler made of your kernel.
- **Facts to verify.** Lattner et al. 2021, MLIR: Scaling Compiler Infrastructure for Domain Specific Computation, CGO, arXiv 2002.11054; MLIR documentation (mlir.llvm.org): language reference, dialects, pass infrastructure, canonicalisation; Triton documentation and source tree: compiler stages (ttir, ttgir, llir, ptx, cubin), layouts; LLVM Language Reference Manual: vector types; NVIDIA PTX ISA: predicated ld.global

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Lattner, Amini, Bondhugula, Cohen, Davis, Pienaar, Riddle, Shpeisman, Vasilache and Zinenko (Google; IISc), "MLIR: A Compiler Infrastructure for the End of Moore's Law", arXiv 2002.11054v2 (1 March 2020): "a single abstraction level" of existing infrastructures; "Little builtin, everything customizable"; "progressive lowering"; verifiers check that "types must match exactly", values obey dominance, blocks end with terminators, and "Verification failures are considered invariant violations and abort compilation"; DCE and CSE rely on traits such as "has no side effect"; one canonicalisation pass subsumes InstCombine, DAGCombine and others; lattice regression compiler: "3 person-month effort", "up to 8x performance improvement on a production model"; applications: TensorFlow graphs, polyhedral (affine), flang, domain-specific compilers. Published at CGO 2021 as "MLIR: Scaling Compiler Infrastructure for Domain Specific Computation" | the paper (arXiv PDF) | https://arxiv.org/abs/2002.11054 | 2026-11-27 | read | pap:hw:mlir-and-lowering:lattner; def:hw:mlir-and-lowering:mlir |

## Deviations from the brief

- **s09 is a Python step**, not a .sh: it writes the cubin and runs the cuobjdump that ships inside Triton's wheel, so it reruns anywhere Triton is installed (no nvcc needed).
- **s03 runs canonicalize on two modules**: on JAX's StableHLO it changes nothing (no pattern applied to this module; the cause was not traced), so a hand-written arith function shows folding, dead-code removal and the signed-zero rule (x + 0.0 kept, x + -0.0 folded).
- **The add kernel is compiled without alignment hints** (sizePerThread 1, scalar loads); ex4 adds tt.divisibility 16 and gets sizePerThread 4, ld.global.v4 and LDG.E.128, as Triton's launcher would for aligned tensors.
- **s10 and s11 swap roles with the brief's wording**: s10 reads both LLVM IR files; s11 is the staged failure (reads ir-no-opt because it sorts first).
- **Local facts, not ledger rows:** all IR, PTX, SASS and verifier messages printed by Triton 3.8 / jaxlib 0.6.2 at run time; the A100 shared-memory limits are chapter 3's and chapter 10's rows.

## Findings

- A transpose in Triton always costs a layout conversion through shared memory (16 KiB at 64 x 64), whether written with tl.trans or as a column load; at 256 x 256 the conversion uses a 64 KiB buffer, not the 256 KiB tile.
- Without alignment hints the add kernel is 77 SASS instructions with 16 scalar predicated loads; with them 39 instructions and 4 vector loads.
- ptxas turned the last of a thread's 8 predicated stores into an early EXIT plus an unpredicated store.
- XLA's CPU LLVM IR is scalar before LLVM's passes (a tanhf call) and uses <8 x float> 44 times after; tanhf is replaced by a vectorised approximation.
