# 6. Project: Your Own Micro-Framework --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** We state the test first: a framework of about 300 lines must produce the gradients PyTorch does to within 1e-10 on every parameter, and must fail that test when any one of eight planted faults is put in it.
- **Sections.** The goal and the acceptance test; Stage 1: modules and parameters; Stage 2: layers and a loss; Stage 3: an optimiser and a training loop; Stage 4: the comparison with PyTorch; Stage 5: eight mutants; What this framework does not do.
- **Defines.** module; parameter registration; state dict.
- **Uses (defined elsewhere).** automatic differentiation, unbroadcasting (ch. 4); gradient check (B1.15); SGD (B1.26); softmax, logit (B2.7); activation function, multilayer perceptron (forward to ch. 7: use them as plain words, one sentence each, and define them there).
- **Listing arc.** s01 Tensor from ch. 4 moved into lab/micro.py, float64 by default; s02 Parameter and Module with __setattr__ registering children; named_parameters, count; s03 Linear and ReLU; a forward pass with the shapes printed; s04 Sequential, and Softmax cross-entropy built on a stable log-softmax; s05 state_dict and load_state_dict; a round trip, and a load from PyTorch weights; s06 SGD; training on two spirals generated in the step; a plot of the decision surface; s07 the digits, a test accuracy, seeded; how long it takes against PyTorch (MEASURED); s08 the acceptance test: same weights, same batch, every gradient against torch in float64; s09 twenty training steps in lockstep with torch.optim.SGD: parameters equal to within 1e-9; s10 the mutants: a script that patches eight faults one at a time and shows which test fires
- **Staged failures.** wrong: layers in a plain Python list are not registered; the parameter count is too small and part of the network never trains; add the count to the test; wrong: the sign of a vjp is flipped in one op, gradient check catches it; nolearn: parameters updated without clearing gradients; wrong: a shared parameter counted twice by a naive traversal and stepped twice; crashes: load_state_dict with a transposed matrix from torch (weights are rows in one and columns in the other, if written so): stage only if it really occurs
- **Figures.** the class diagram of the framework and which test covers which class (TikZ); chart: decision surface on the spirals, from a CSV grid; chart: per-parameter gradient difference against torch, on a log axis, right and mutated
- **Lab components.** lab/micro.py: Tensor, Parameter, Module, Linear, ReLU, Sequential, cross_entropy, SGD, later Adam in ch. 15's own file. Frozen from here on; ch. 15 imports it.
- **Data.** Generated spirals, scikit-learn digits. CPU: the whole test in under 20 s. The test suite is the deliverable.
- **Weekend problem.** The gradient auditor: given a list of candidate faults, rank which test finds each, count how many random programs a fault survives on, and estimate the chance a one-point check misses it. Named result: the mutation score, faults caught over faults planted, for one point and for ten.
- **Facts to verify.** PyTorch: nn.Module __setattr__ registration, ModuleList; torch.nn.Linear conventions; gradcheck documentation; float64 requirement noted in its docs; DeMillo, Lipton and Sayward 1978 for mutation testing as a citation, if the term is used

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | ModuleList: modules are properly registered and visible to all Module methods | PyTorch 2.14 docs, ModuleList | https://docs.pytorch.org/docs/2.14/generated/torch.nn.ModuleList.html | 2026-11-05 | "modules it contains are properly registered, and will be visible by all Module methods" | brk:dl:project-your-own-micro-framework:list |
| F2 | Linear weight has shape (out_features, in_features); init uniform(-k, k), k from in_features | PyTorch 2.14 docs, Linear | https://docs.pytorch.org/docs/2.14/generated/torch.nn.Linear.html | 2026-11-05 | "the learnable weights of the module of shape (out_features,in_features)" | listing of layers |
| F3 | gradcheck's defaults are designed for double precision and likely fail otherwise | PyTorch 2.14 docs, gradcheck | https://docs.pytorch.org/docs/2.14/generated/torch.autograd.gradcheck.gradcheck.html | 2026-11-05 | "The default values are designed for input of double precision." | section 6.1 |
| F5 | A Parameter assigned as a Module attribute is added to its parameters | PyTorch 2.14 docs, Parameter | https://docs.pytorch.org/docs/2.14/generated/torch.nn.parameter.Parameter.html | 2026-11-05 | "when they're assigned as Module attributes they are automatically added to the list of its parameters" | section 6.2 |
| F4 | Mutation testing: the citation and the score | Wikipedia, Mutation testing, citing DeMillo, Lipton, Sayward, IEEE Computer 11(4), 34-41, April 1978 | https://en.wikipedia.org/wiki/Mutation_testing | 2026-11-05 | "the mutation score is the number of mutants killed / total number of mutants." IEEE page itself returned nothing readable | section 6.7 |

## Changed from the brief

- Forgetting zero_grad is not plain "nolearn". At lr 0.1 it trains faster than the correct loop (0.003 against 0.343 at step 300) and the update never shrinks; at 0.5 it stays near 1.7. The chapter says both, kept in the nolearn box.
- Speed: we expected a slow framework. Measured: level at batch and width 64, about 1.9 times at 1024.
- The load_state_dict crash occurs only for non-square; for a square matrix no error and wrong outputs. Both printed.
- Ten random points catch exactly what one point catches on the eight mutants; five of eight need a purpose-written test. The chapter's message is this, and the weekend problem shows ten programs do help for a fault in a gradient rule (0.481 to 0.894).
- About 300 lines in the brief: 216 in the end.
