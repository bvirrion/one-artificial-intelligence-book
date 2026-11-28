# 19. Inside an ML Framework --- brief and source ledger

## Brief

- **Kind.** lesson, 16 pp
- **Hook.** In PyTorch, `x + y` on two one-element tensors takes microseconds (to be measured). The addition is one instruction; the rest is the path from Python to the kernel. This chapter walks that path and adds an operator of our own to it.
- **Sections.** What happens in one call; The dispatcher; Dispatch keys; The operator registry; A custom operator; Fake tensors and the compiled path; The cost of the eager path; A dispatcher of our own.
- **Defines.** dispatcher; dispatch key; operator registry; operator schema; custom operator; fake tensor.
- **Uses (defined elsewhere).** operator (of a framework) (ch. 1); eager execution, computation capture, graph break (ch. 15); framework overhead (B10 ch. 8); inside autograd, version counter, gradient hook (B3 ch. 5); module (B3 ch. 6); lab.micro (B3 ch. 6's small autograd); autocast (ch. 6); lab.bench, lab.accounting.
- **Listing arc.** s01_one_add: TorchDispatchMode logging every ATen call for `x + y`, `x.sum().backward()`, and a Linear (new file); s02_keys: torch._C._dispatch_keys of a plain tensor, one requiring grad, one under autocast and one under inference_mode; s03_cost: time of one add against size, 1 to 10^7 elements: fit t = a + b n; a is the fixed cost (MEASURED); s04_inference_mode: the same with grad on, no_grad and inference_mode: which keys are skipped, and the fixed cost each (MEASURED); s05_flop_counter: a dispatch mode counting FLOPs by operator for one GPT step; against lab.accounting and torch.utils.flop_counter; s06_custom_op: torch.library.custom_op for a fused bias-GELU with a schema; a CPU kernel; called from eager; s07_no_fake: torch.compile over it without a fake implementation: the error; s08_fake: register_fake: shapes without data; compiled and eager outputs equal; s09_autograd: register_autograd for the custom op; gradcheck; s10_mutation: an in-place custom op whose schema does not declare the mutation: torch.library.opcheck fails it; s11_tiny_dispatch: a 60-line dispatcher on top of lab.micro: a registry keyed by (op, device), a logging key and an autograd key, in that order
- **Staged failures.** crashes: a custom operator with no fake implementation under torch.compile; wrong: an operator that mutates its input without saying so in its schema: opcheck catches it before a compiler reorders it; wrong: timing an operator with autograd on when the measured code runs under inference mode
- **Figures.** schematic: one call's path: Python binding, dispatcher, autograd key, autocast key, backend kernel; chart: time per add against tensor size under three modes, with the fit (laptop)
- **Lab components.** calls lab.micro, lab.accounting, lab.bench, lab.gpt
- **Data.** no dataset; generated tensors and the running project's untrained or cached models. Evidence tier: MEASURED on this laptop's CPU (steps/MEASURED.txt, 'laptop' in captions)
- **Weekend problem.** The cost of a call: from s03-s04's measurements, the named result is the fixed cost per operator under each mode and the tensor size at which it falls below 10 % of the call, with intervals. Interview angles: what the dispatcher does, why tiny ops are slow, what a custom op must register to work with a compiler.
- **Facts to verify.** PyTorch documentation: the dispatcher (dispatch keys), torch.library and the custom operators tutorial (custom_op, register_fake, register_autograd, opcheck), fake tensors, inference_mode, torch.utils.flop_counter; Yang 2020, Let's talk about the PyTorch dispatcher (blog.ezyang.com), secondary; Paszke et al. 2019, PyTorch: An Imperative Style, High-Performance Deep Learning Library, NeurIPS, arXiv 1912.01703

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Paszke, Gross, Massa and 18 others, "PyTorch: An Imperative Style, High-Performance Deep Learning Library", NeurIPS 2019, arXiv 1912.01703 (3 Dec 2019): "an imperative and Pythonic programming style" while "efficient and supporting hardware accelerators such as GPUs" | arXiv abstract | https://arxiv.org/abs/1912.01703 | 2026-11-27 | read | sec. one call |
| F2 | E. Z. Yang, "Let's talk about the PyTorch dispatcher", blog, 10 September 2020 (secondary): the dispatcher "maintains a table of function pointers" per operator keyed by dispatch key; a dispatch key set "is a bitset over dispatch keys"; tensors contribute their keys; a thread-local include set for modal functionality and an exclude set; it picks "the first dispatch key in the set" by priority; autograd's handler excludes its key and redispatches to the backend | blog | http://blog.ezyang.com/2020/09/lets-talk-about-the-pytorch-dispatcher/ | 2026-11-27 | read | def dispatcher, dispatch key; sec. dispatcher |
| F3 | PyTorch tutorial, Python custom operators: custom ops for "treating an arbitrary Python function as an opaque callable with respect to torch.compile and/or torch.export"; a fake kernel is needed "if it returns tensors and must work with torch.compile or torch.export"; "Fake kernels may inspect metadata, but must not read tensor data"; opcheck "validates the registration contract: schema, fake kernel, autograd registration, and behavior under compilation APIs"; "opcheck is not a numerical correctness test"; "A mutable custom operator must list every mutated argument in mutates_args" | PyTorch tutorials | https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html | 2026-11-27 | read | s06-s10; defs custom operator, fake tensor |
| F4 | PyTorch documentation, torch.autograd.grad_mode.inference_mode (2.15): "Compared to no_grad, it removes additional overhead by disabling view tracking and version counter bumps"; "tensors created in this mode cannot be used in computations recorded by autograd" | PyTorch docs | https://docs.pytorch.org/docs/2.15/generated/torch.autograd.grad_mode.inference_mode.html | 2026-11-27 | read | s02, s04 |

## Deviations

- s03 measures the three modes at every size (the brief had one mode in s03 and the modes in s04), so the chart can show all three; s04 keeps the staged failure.
- The custom operator is a bias add and a GELU with a NumPy kernel; it is slower than PyTorch's at every size (ex7), and the prose says so.
- No dated box: no GPU figure is quoted.

## Findings

- The fixed cost of an add on the laptop: 1.17 / 0.74 / 0.65 microseconds (autograd on / no_grad / inference_mode), under 10 % of a call only from about 61,000-108,000 elements; the linear model fails once arrays outgrow the caches (1.2 ns per element at 10^7).
- Calling `torch.ops.aten.add.Tensor` directly is slower than `x + y` (1.31 against 0.76 microseconds): the OpOverload's Python `__call__` adds a layer.
- A custom op with an undeclared mutation gives 6x compiled where eager gives 5x (ex6): inductor moved a read of the input past the call. opcheck's test_schema catches it.
- torch.utils.flop_counter, a 20-line dispatch mode and lab.accounting agree to the FLOP on SMALL's step (456,130,560).
