# 15. Graphs and Tracing --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** torch.compile accepts a function with an `if` on a tensor's value and runs it; torch._dynamo.explain shows it was cut in two graphs. torch.fx refuses the same function outright. Both are capturing a program, and Python decides what they can capture.
- **Sections.** Eager execution and its cost; Capturing a program; Symbolic tracing; Tracing by running; The Python that breaks tracing; Graph breaks; Guards and recompilation; What a graph allows.
- **Defines.** eager execution; computation capture; tracing (of programs); intermediate representation; symbolic tracing; data-dependent control flow; graph break; guard (of a compiled graph); recompilation; compiler pass; dead-code elimination; constant folding; common-subexpression elimination.
- **Uses (defined elsewhere).** computation graph (B1 ch. 12); topological order (B3 ch. 4); jit compilation, pure function (B3 ch. 3: its failures are not repeated); module, parameter registration (B3 ch. 6); framework overhead (B10 ch. 8); operator (of a framework) (ch. 1); lab.gpt, lab.bench.
- **Listing arc.** s01_eager: one GPT block op by op with a TorchFunctionMode that logs each call: the operator count of one forward (new file); s02_fx: torch.fx.symbolic_trace of the feed-forward and of a whole block: the graph printed node by node; s03_proxies: what symbolic tracing passes through the code: Proxy objects; shapes unknown; s04_fx_if: symbolic_trace on a function with `if x.sum() > 0`: TraceError, real message; s05_jit_trace: torch.jit.trace on the same function: a TracerWarning, and the branch of the example input baked in: wrong on the other sign; s06_export: torch.export.export of a block: the ATen-level graph, its signature and its guards on shapes; s07_dynamo: torch._dynamo.explain on four functions (clean, .item(), print, numpy call): graphs, breaks and reasons; s08_break_cost: a compiled function with one break against one without: steady time each (MEASURED); s09_recompile: calling a compiled function on 12 sequence lengths: recompilations counted; dynamic shapes after the second; the recompile limit (MEASURED); s10_limit: past the cache limit dynamo falls back to eager with one warning: slow and silent afterwards; s11_passes: three passes over an fx graph written by hand: dead-code elimination, constant folding, CSE; graph sizes before and after; outputs equal; s12_dce_side_effect: a node whose only effect is in-place: removed by a careless DCE; the output changes
- **Staged failures.** crashes: torch.fx on data-dependent control flow: TraceError; wrong: a trace that baked one branch: right on the example input, wrong on others; wrong: a compiled function past its recompile limit: silently eager from then on; wrong: a dead-code pass that deletes an in-place operation
- **Figures.** schematic: a Python function, its fx graph, and where a graph break cuts it; chart: time per call over 12 sequence lengths, recompilations marked (laptop)
- **Lab components.** calls lab.gpt, lab.bench
- **Data.** no dataset; generated tensors and the running project's untrained or cached models. Evidence tier: EXACT for the captured graphs (true on any hardware), MEASURED for the timings
- **Weekend problem.** The graph you got: for a model and a stream of input shapes, the named result is the number of graphs, breaks and recompilations predicted by hand and then counted, and the input pattern that keeps one graph. Interview angles: tracing against bytecode capture, what a graph break costs, why shapes cause recompiles.
- **Facts to verify.** PyTorch documentation: torch.fx (symbolic tracing limitations), torch.export, torch.compiler (dynamo, graph breaks, guards, recompile limit default and dynamic shapes), torch.jit.trace warnings and its deprecation status in 2.14; Ansel et al. 2024, PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation, ASPLOS (dynamo and inductor design); Reed et al. 2022, torch.fx: Practical Program Capture and Transformation for Deep Learning in Python, MLSys, arXiv 2112.08429

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | torch.fx's symbolic tracing: "The main limitation of symbolic tracing is it does not currently support dynamic control flow. That is, loops or if statements where the condition may depend on the input values of the program."; the error shown is "symbolically traced variables cannot be used as inputs to control flow" | PyTorch 2.14 documentation, torch.fx, Limitations of Symbolic Tracing | https://docs.pytorch.org/docs/2.14/fx.html | 2026-11-27 | read | brk:hw:graphs-and-tracing:fxif; s04 |
| F2 | Reed, DeVito, He, Ussery and Ansel, "Torch.fx: Practical Program Capture and Transformation for Deep Learning in Python", MLSys 2022: "a program capture and transformation library for PyTorch written entirely in Python" | arXiv 2112.08429 (v2, March 2022) | https://arxiv.org/abs/2112.08429 | 2026-11-27 | read (abstract) | sec:hw:graphs-and-tracing:symbolic; omsources |
| F3 | Ansel et al., "PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation", ASPLOS '24: "TorchDynamo hooks into the Python frame evaluation API [9] in CPython to dynamically modify Python bytecode right before it is executed"; it extracts PyTorch operations "into an FX graph", designed to "generate smaller graph fragments that can be mixed with Python execution"; TorchInductor generates Triton for GPUs and C++/OpenMP for CPUs; DOI 10.1145/3620665.3640366 | the paper's PDF on PyTorch's site | https://docs.pytorch.org/assets/pytorch2-2.pdf | 2026-11-27 | read (pp. 1-2) | sec:hw:graphs-and-tracing:dynamo; sec:hw:graphs-and-tracing:breakcost; omsources |

## Deviations from the brief

- **s02 also traces the whole block**, which fails with a TypeError in lab.gpt's attention (`self.future[:T, :T]` with T a Proxy): a sharper example of the Python that breaks symbolic tracing than the brief planned.
- **s06 shows a guard failure in export**: asked for lengths 2 to 128, export refuses with the guard `x.size()[1] != 128`; with Dim.AUTO it exports, reports the range [2, 128], and fails the guard at a call of length 128. The cause (slicing a 128 x 128 buffer at its full size) is stated as likely, not traced.
- **s07's numpy call does not break**: dynamo traces numpy calls (the brief expected a break). The chapter says so.
- **s10 is exact, not measured**: a counting backend shows which calls ran a graph; no time is needed to show the fallback. Calls at lengths that already have a graph keep using it after the limit (checked at T = 16).
- **s12: fx's own eliminate_dead_code also removes the in-place call_method** (its is_impure treats every call_method as pure in 2.14; its docstring warns coverage "is very bad"); the step adds a third pass told about in-place methods.
- **lab.bench is not used**: timing is lab.timing (the sync).
- **Local facts, not ledger rows:** recompile_limit = 8 and the FutureWarning deprecating torch.jit.trace, both read from PyTorch 2.14 at run time and printed by s10 and s05.

## Findings

- fx cannot trace lab.gpt's Block (shape-dependent slicing); export can, with a guard at T != 128 that its reported range does not show.
- After the recompile limit, only new shapes run eagerly; existing graphs stay in use.
- s11's CSE merges two random draws (ex7): a CSE key must exclude impure operations; fx's is_impure(impure_random=True) flags them.
