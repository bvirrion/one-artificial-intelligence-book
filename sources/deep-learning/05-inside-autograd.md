# 5. Inside Autograd --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** An evaluation loop that adds up the loss runs out of memory after some thousands of steps, with no error until then, because every total kept a whole graph alive.
- **Sections.** The graph PyTorch builds; Leaves and .grad; In-place, and the version counter; detach and its bugs; Hooks; Second derivatives.
- **Defines.** leaf tensor; version counter; detach; gradient hook; forward hook.
- **Uses (defined elsewhere).** computation graph (B1.12); automatic differentiation (ch. 4); vector-Jacobian product (B1.13); Hessian, Hessian-vector product (B1.14); rematerialisation (B7.18, reserved: named only if a reader asks about memory).
- **Listing arc.** s01 y.grad_fn and .next_functions: walk and print the graph of a small loss; compare with ch. 4's engine; s02 leaves against non-leaves, .grad on each, the warning, retain_grad; s03 backward twice: the crash, retain_graph, what it costs; s04 gradients accumulate: the zero_grad reason, with a gradient-accumulation note that points to B6.12; s05 the version counter: print x._version around an in-place op; s06 the in-place crash on a value autograd saved (real message: modified by an inplace operation); s07 .data bypasses the counter: no error and a wrong gradient; s08 torch.autograd.set_detect_anomaly: where a NaN was born; what it costs (MEASURED); s09 detach and no_grad: what each stops; a frozen encoder done right; s10 detach in the wrong line: half a model silently never trains; s11 tensor hooks: read a gradient, change it, clip it; a gradient-reversal in three lines; s12 module forward hooks: capture activations (ch. 14 relies on this); remove the handle; s13 a custom Function with its own backward: a straight-through estimator, gradcheck passes; s14 create_graph and second derivatives: Hessian-vector product, checked on a quadratic where the Hessian is known (ch. 28 uses it); s15 count nodes kept alive while summing losses with and without .item() (RSS MEASURED, bounded)
- **Staged failures.** crashes: backward through the graph a second time; crashes: in-place on a saved value; wrong: .data edits an input of the graph and the gradient is silently stale; wrong: detach in the middle: a part of the model never learns; find it with a test on .grad being None or zero, and keep that test; hangs: not a true hang: total += loss grows without bound. Use marker wrong with a growing RSS, and cap the run under the cgroup so that nothing can harm the laptop; nolearn: a hook left registered that zeroes a gradient (handle not removed)
- **Figures.** the printed graph redrawn, grad_fn nodes with next_functions arrows (TikZ); chart: RSS against step for the two evaluation loops (laptop); where each of detach, no_grad, requires_grad_(False) stops gradient flow (TikZ)
- **Lab components.** none
- **Data.** Small synthetic tensors and the digits for the frozen-encoder step. CPU: under 10 s per step.
- **Weekend problem.** The evaluator that ate the machine: a leak report with sizes per step, and three candidate causes. Compute nodes and bytes retained per step, the step at which 16 GB runs out, and what each fix saves. Named result: the graph budget, bytes retained per step per parameter touched.
- **Facts to verify.** PyTorch docs (2.14): Autograd mechanics note on saved tensors and version counters; hooks ordering; anomaly detection cost warning; Bengio, Leonard and Courville 2013 for the straight-through estimator as the citation; Dated box: torch.func availability and the recommended per-sample-gradient route at this version

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Saved tensors; version counter; only leaves accumulate .grad | PyTorch 2.14 docs, Autograd mechanics | https://docs.pytorch.org/docs/2.14/notes/autograd.html | 2026-11-05 | "Some operations need intermediary results to be saved during the forward pass"; "Every tensor keeps a version counter, that is incremented every time it is marked dirty in any operation."; "only leaf tensors with requires_grad=True will have gradients accumulated" | sections 5.2, 5.3 |
| F2 | Anomaly mode is for debugging and slows the program; detach returns a new tensor detached from the graph; custom Function needs forward, backward and apply; gradcheck recommended | PyTorch 2.14 docs, torch.autograd | https://docs.pytorch.org/docs/2.14/autograd.html | 2026-11-05 | "This mode should be enabled only for debugging as the different tests will slow down your program execution." | sections 5.3, 5.4, 5.5 |
| F3 | Recommended per-sample route: torch.func, functional_call, grad, vmap | PyTorch tutorial, Per-sample-gradients | https://docs.pytorch.org/tutorials/intermediate/per_sample_grads.html | 2026-11-05 | "We'll use the torch.func.functional_call function to treat an nn.Module like a function." | dat:dl:inside-autograd:func |
| F4 | The name straight-through estimator | Bengio, Leonard, Courville, arXiv:1308.3432, 2013 | https://arxiv.org/abs/1308.3432 | 2026-11-05 | Abstract: a fourth approach "heuristically copies the gradient with respect to the stochastic output directly"; the authors call it the straight-through estimator | sources |

## Changed from the brief

- The brief says gradcheck passes on the straight-through estimator. It rejects it, correctly, since the backward is not the derivative. The chapter says so.
- The named result was "bytes retained per step per parameter touched". Measured: that ratio moves by a factor of 13 across five rows, because the graph keeps activations, not weights. The graph budget is stated in activations, with a measured factor of 1.5 to 2 on top.
- leak_budget needs a fresh process per row, or the allocator reuses freed pages and the slope reads zero.
- `.detach()` on logits still grows by 47 to 60 KB a step for 2,560 bytes of numbers. Instrumented: MALLOC_MMAP_THRESHOLD_=4096 brings it to about 5 KB, and a preallocated array to about 2 KB, so it is the allocator, not the graph. We have not separated the rest of the 1.5 to 2 times.
- The clean loop's 2 KB per step is a warm-up, not a leak: about 6 MiB in the first thousand steps and about zero after (`exercises/warmup_drift.py`). Solutions first said it was float objects and gave a run time from it: wrong, both removed.
- `saved_bytes`: instrumented with `data_ptr`. The two repeats are the ReLU output and the log-probabilities; the logits are not saved, and neither is the first layer's weight.
- A step added: s16, the hook left registered, printed after s12.
