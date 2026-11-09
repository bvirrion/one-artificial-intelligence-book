# 4. Autodiff from Scratch --- brief and source ledger

## Brief

- **Kind.** lesson, 18 pp
- **Hook.** Book 1 did the backward sweep by hand on a table. We now write the sixty lines that do it for any program, then break them with a gradient that is right for every shape but one.
- **Sections.** A scalar engine; Any program, in the right order; From scalars to tensors; Vector-Jacobian products; Broadcasting has a backward pass; Forward mode, and why not.
- **Defines.** automatic differentiation; topological order; unbroadcasting.
- **Uses (defined elsewhere).** computation graph, local derivative, forward accumulation, backward accumulation (B1.12: this is the owner; recall its table and its names exactly, and do not re-teach why contributions add); Jacobian, vector-Jacobian product (B1.13: Book 1 owns the term; this chapter shows what an engine does with it); gradient check, finite differences (B1.10, B1.15); broadcasting (B1.4); softmax (B2.7).
- **Listing arc.** s01 Value with data and +, * recording parents; prints a small expression; s02 local derivatives stored as closures, one per op; s03 backward on one straight chain, by hand-walked reverse; s04 topological sort; the same value used twice (e*e), contributions add; s05 more ops: -, /, exp, log, tanh; a test against finite differences at random points; s06 a property test: random expressions, gradient against torch.autograd, 200 trials; s07 one neuron and a fit on four points: autodiff has now trained something; s08 count: scalars are slow; a 64x64 matmul as 4096+ nodes, time it (MEASURED); s09 Tensor class over numpy: + and * with same shapes; the gradient has the node's shape; s10 matmul, sum, mean, the vector-Jacobian product of each derived on paper and checked; s11 broadcasting: the gradient comes back the wrong shape; unbroadcast fixes it; s12 softmax cross-entropy built from ops against a dedicated stable op, compared at large logits; s13 reshape, transpose, indexing with their vjps; s14 property test over shapes against torch: 500 random small programs with broadcasting; s15 forward mode with dual numbers in 15 lines; cost compared: n inputs and m outputs, count of sweeps
- **Staged failures.** wrong: missing unbroadcast with a scalar added to a vector gives a gradient that shape-checks when the sizes happen to match, and is wrong (needs a keepdim case; test on several shapes); crashes: missing unbroadcast elsewhere: operands could not be broadcast, the good kind; wrong: a transposed matmul vjp passes on square matrices and fails on rectangular ones; the random test must use rectangular shapes, and the mutant test must catch it; wrong: gradients not reset between steps, so a fit oscillates (B1.12 owned the overwrite bug; do not repeat it); wrong: changing .data after the graph was built gives a stale derivative
- **Figures.** the graph of one neuron with values and gradients written in (TikZ, in the style of the Book 1 pilot); a tensor node: forward shapes, backward shapes, the vjp between them (TikZ); chart: time of gradient against number of parameters for finite differences, scalar engine, tensor engine (laptop, log-log)
- **Lab components.** none here; ch. 6 turns the Tensor of this chapter into lab/micro.py
- **Data.** No data. CPU: under 5 s per step except the property tests (cap at 10 s).
- **Weekend problem.** The bill for a gradient: a model with n inputs and m outputs, by forward sweeps, reverse sweeps and finite differences, for an image model, a Jacobian of a small network and a per-example gradient. Named result: the reverse-mode ledger, the crossover of forward and reverse in n and m with the memory reverse mode pays, checked by counting nodes in the engine.
- **Facts to verify.** Baydin et al., Automatic differentiation in machine learning: a survey (JMLR 2018) as the citation; Griewank's cheap-gradient result, stated with a source (Griewank and Walther, Evaluating Derivatives); Linnainmaa 1970 and Werbos 1982 priority: state history only as far as a source allows

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Citation of the survey and its journal reference | Baydin, Pearlmutter, Radul, Siskind, JMLR 18(153), 2018 | https://arxiv.org/abs/1502.05767 | 2026-11-05 | Journal reference on the abstract page: JMLR 18(153):1-43, 2018 | sources |
| F2 | Jacobian cost: forward n c ops(f), reverse m c ops(f), c < 6 and typically 2 to 3, attributed to Griewank and Walther 2008 | Same survey, section 3.2 | https://www.jmlr.org/papers/volume18/17-468/17-468.pdf | 2026-11-05 | "n c ops(f ), whereas the same computation can be done via reverse mode in m c ops(f ), where c is a constant guaranteed to be c < 6 and typically c ~ [2, 3] (Griewank and Walther, 2008)" | section 4.6, problem |
| F3 | Linnainmaa 1970, 1976 is often cited as the first published description of reverse mode; Werbos 1974 cast it with discrete variables | Same survey, section on history | https://www.jmlr.org/papers/volume18/17-468/17-468.pdf | 2026-11-05 | "Prior to Werbos, the work by Linnainmaa (1970, 1976) is often cited as the first published description of the reverse mode." | sources |

The brief's Werbos 1982 is what the survey does not cite: it says 1974, so the chapter says 1974.

## Changed from the brief

- Unplanned crash kept as a failure: the recursive sort runs out of stack on a chain of 2,000 additions, found while building the cost listing.
- Gradients not reset: on separable targets the loss went to 0 while weights ran away; targets of +-0.4, +-0.6 give what the brief expected, a loss that stops and wanders.
- The broadcast failure is stronger than the brief: with `grad + part` in the engine, NumPy broadcasts the gradient too and a bias of shape (1,) grows to (3,) after one step, with no error. Only two batch sizes meeting crash.
- Depth-first preorder is correct on e*e + x; a wrong answer needs u + u*u. The chapter shows that graph.
- The chart was expected to show finite differences losing to the scalar engine. They beat it at every size run (0.5 s against 2.5 s at n = 16,384), because each evaluation is one array call. Printed as the finding. The bench also runs the engine with the garbage collector off, to instrument the explanation: several times faster at n = 16,384, and level with finite differences.
- A property test silently accepted NaN (max(worst, nan) keeps worst). The property test now skips and counts non-finite programs.
- The brief's scalar property test (200 programs against torch.autograd) was cut for length: the tensor property test covers it and more.
