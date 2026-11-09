# ruff: noqa: E501
"""Book 3 briefs (Phase A, 2026-11-05). tools/make_briefs.py turns these into the chapter ledgers and the definition map.

Term shorthand: B1.12 is Book 1 chapter 12, by the outline's numbers. Everything expected here is a plan: what a step
prints decides what the chapter says. "Probe" marks what was really run on this laptop on one thread on 2026-11-05 with
throwaway scripts (see sources/deep-learning/PROGRESS.md); a probe sizes an experiment, and its digits are never quoted.

Data ruling (user, 2026-11-05): Fashion-MNIST (fetched at run time) and load_digits. EuroSAT stays out and became generated
textures below, so a probe's numbers on it no longer size anything until rerun. Ch. 21 pretrains here; no public weights.
Any other download needs the user's manual approval first, probes included.
"""

SLUG = "deep-learning"
PFX = "dl"
HEAD = "One Artificial Intelligence Book 3 --- Deep Learning"

# ---------------------------------------------------------------------------------------------------------------------
# Part I: the tools
# ---------------------------------------------------------------------------------------------------------------------
TOOLS = [
    {
        "slug": "01-numpy-for-deep-learning",
        "title": "NumPy for Deep Learning",
        "kind": "lesson, 15 pp",
        "hook": "One loop over a batch of images takes minutes, the one-line array version of it takes a fraction of a "
                "second, and a third version, just as short, returns wrong numbers because it wrote through a view.",
        "sections": ["From loops to arrays", "Views and copies", "Layout in memory", "When arrays bite"],
        "defines": ["vectorised code", "view (of an array)", "array stride", "row-major order"],
        "uses": ["vector, dot product, norm (B1.2)", "broadcasting (B1.4)", "matrix multiplication (B1.4)",
                 "einsum (B1.8)", "floating-point rounding (B1.1)", "softmax (B2.7)",
                 "memory hierarchy, cache line, SIMD (B7.2, reserved: one sentence and a pointer)",
                 "BLAS (B7.12, reserved: one sentence and a pointer)"],
        "arc": ["s01 synthetic batch of 256 images, mean brightness with three nested Python loops, timed",
                "s02 the same with .mean(axis=(1,2)), timed, ratio printed (MEASURED)",
                "s03 softmax over a batch by loop and by array, assert equal",
                "s04 all pairwise squared distances, 2 loops",
                "s05 the same by broadcasting with x[:,None]-x[None,:], then the ||a||^2+||b||^2-2ab form; time and peak "
                "memory of both (MEASURED)",
                "s06 slices are views: normalise a slice in place, print the parent changed",
                "s07 a table of what returns a view and what a copy: slice, reshape, transpose, boolean mask, fancy "
                "index, ravel, flatten; np.shares_memory for each",
                "s08 .strides and .flags on a C array, a transpose, a slice; sliding_window_view",
                "s09 sum by rows against by columns on a 4000x4000 array, order='C' and order='F' (MEASURED, ratio only)",
                "s10 float64 against float32: bytes, time of a matmul, and where the digits run out",
                "s11 image arithmetic on uint8, staged below",
                "s12 einsum against matmul against tensordot for a batched bilinear form, assert equal, time (MEASURED)",
                "s13 one small helper the later chapters reuse: minibatch index iterator with a seeded Generator"],
        "failures": ["wrong: in-place normalisation through a view corrupts the training set, and later epochs drift",
                     "wrong: uint8 image subtraction wraps around instead of going negative",
                     "wrong: (N,) minus (N,1) broadcasts to NxN and a regression loss trains to the mean (recall of B1.4; "
                     "keep it short, ch. 14 reuses it)",
                     "crashes: the same broadcast at N=10^6 asks for terabytes, a real MemoryError or a capped kill "
                     "(run under ulimit -v so it fails fast and harmlessly)",
                     "wrong: assigning a float into an integer array truncates silently"],
        "figures": ["array layout: how a 2D array sits in one line of memory, strides for C and F order (TikZ)",
                    "chart: time per element against array size for row and column traversal, laptop (fig script)",
                    "view/copy table as a schematic of two headers sharing a buffer (TikZ)"],
        "lab": "none",
        "data": "Synthetic arrays only, no download. CPU: every step under 5 s; keep the slow loop to about 10 s by "
                "choosing the batch size from a first timing.",
        "problem": "The notebook that ran all night: from a colleague's pairwise-distance script, compute the time and "
                   "memory of each version, then the largest N that fits in 16 GB. Named result: the vectorisation "
                   "dividend, the ratio of loop time to array time at that N, with its memory price.",
        "facts": ["NumPy docs: which indexing returns a view (basics.copies), broadcasting rules, version pinned 2.2.6",
                  "NumPy default dtype and order='C'; numpy.lib.stride_tricks.sliding_window_view exists and is read-only",
                  "Any statement about cache sizes goes through B7's pointer and is not asserted here"],
    },
    {
        "slug": "02-pytorch-tensors",
        "title": "PyTorch Tensors",
        "kind": "lesson, 15 pp",
        "hook": "We save a ten-number slice of a tensor and the file is 4 MB, because the slice kept the whole "
                "storage alive (probe: 4,001,577 bytes for 10 floats).",
        "sections": ["A tensor is a header over a storage", "Dtypes and what they cost", "Shapes, and moving axes",
                     "Devices, on a machine with one", "The memory a tensor really uses"],
        "defines": ["storage (of a tensor)", "dtype", "device (of a tensor)", "contiguous tensor"],
        "uses": ["tensor (B1.8)", "view (of an array), array stride (ch. 1)", "broadcasting (B1.4)",
                 "GPU, accelerator (B7.3, B7.4, reserved)", "float16, bfloat16, mixed precision (B7.6, reserved: "
                 "show that the dtypes exist and their bytes; the theory is Book 7's)"],
        "arc": ["s01 torch.tensor against torch.as_tensor against from_numpy: which share memory, shown by writing to one",
                "s02 default dtypes: float32 for floats, int64 for integers; numpy's float64 surviving from_numpy",
                "s03 .nbytes, .untyped_storage().nbytes(), a slice's two numbers",
                "s04 torch.save of a slice against the same slice after .clone(): file sizes",
                "s05 the digits of float32: 1e8+1, a running sum of 0.1, how many exact integers fit",
                "s06 a table of dtypes with bytes and range; bfloat16 and float16 only named, with B7.6's pointer",
                "s07 reshape, view, unsqueeze, squeeze, flatten on a batch of images, printing shapes",
                "s08 permute against reshape on an NCHW batch: same shape, different pictures (see failures)",
                "s09 .is_contiguous, then the view crash, then .contiguous()",
                "s10 devices: cpu, the real cuda error, the meta device for sizing a model without allocating it",
                "s11 a device-mismatch crash staged with meta, which is honest on a machine with no GPU",
                "s12 memory of a small MLP computed from its parameters, against RSS measured before and after (MEASURED)",
                "s13 torch.no_grad and requires_grad seen only as a memory fact; the mechanism waits for ch. 5"],
        "failures": ["wrong: a saved slice keeps the whole storage alive (probe confirmed, 4 MB for 10 numbers)",
                     "wrong: from_numpy shares memory, and an augmentation edits the dataset in place",
                     "crashes: .view on a permuted tensor (real message: view size is not compatible... at least one "
                     "dimension spans across two contiguous subspaces)",
                     "wrong: reshape where permute was meant scrambles the images with no error, and the model still "
                     "trains to a worse score (measured here small, then again in ch. 16)",
                     "crashes: torch.zeros(1, device='cuda') on this laptop (real message: Torch not compiled with CUDA "
                     "enabled); and a meta/cpu mismatch (real message)"],
        "figures": ["header and storage: two tensors over one buffer, offset, shape, strides (TikZ)",
                    "NCHW and NHWC: which axis is which, and what reshape does to a picture (generated image, "
                    "or a generated shape if that chapter must stay offline)",
                    "chart: rounding error of a float32 running sum against float64"],
        "lab": "none",
        "data": "lab/images.py Fashion-MNIST for the picture; no download. CPU: all under 2 s per step. State plainly "
                "that this book runs with no GPU, and that Book 7 and the GPU tier take over there.",
        "problem": "The 40 GB checkpoint: a colleague's saved slices, labels and float64 leftovers. From a manifest, work "
                   "out each tensor's true bytes, what each fix saves and the bytes per parameter of a model. Named "
                   "result: the storage audit, the ratio of file size to the bytes the tensors can actually reach.",
        "facts": ["PyTorch docs for this pinned version (torch 2.14): from_numpy sharing; torch.save and shared storage "
                  "behaviour (Saving and loading tensors preserves views note); Tensor.view contiguity condition",
                  "Dated box: dtypes available and CUDA or other backends named in the docs at this version",
                  "torch.get_default_dtype is float32"],
    },
    {
        "slug": "03-jax-as-the-other-way",
        "title": "JAX as the Other Way",
        "kind": "lesson, 16 pp",
        "hook": "A print statement inside a JAX training step prints once and then never again, while training carries "
                "on: the function that runs is no longer the one you wrote.",
        "sections": ["Pure functions", "grad", "jit, and what it does to your Python", "vmap", "Randomness as an argument",
                     "The same model in both frameworks"],
        "defines": ["pure function", "jit compilation", "function transformation", "PRNG key"],
        "uses": ["gradient (B1.11)", "computation graph (B1.12)", "Jacobian (B1.13)", "minibatch (B1.26)",
                 "tracing (of programs), XLA, computation capture (B7.15-16, reserved: recall in a sentence, then point)",
                 "TPU (B7.4, reserved)"],
        "arc": ["s01 a loss as a pure function of (params, x, y), params as a dict of arrays; jnp feels like numpy",
                "s02 arrays are immutable: the crash, then x.at[0].set(1.0)",
                "s03 jax.grad of the loss; value_and_grad; gradients have the shape of the params pytree",
                "s04 check it by finite differences (recall of B1.15), minding float32",
                "s05 a whole SGD step as a pure function: params in, params out",
                "s06 jit: first call against later calls (MEASURED), and the print that runs once",
                "s07 what jit sees: inspect with jax.make_jaxpr, then the tracer-if crash and jnp.where",
                "s08 static arguments: a new shape recompiles; count compilations with a side-effect counter",
                "s09 vmap: per-example loss and per-example gradients in one line, against a Python loop (MEASURED)",
                "s10 randomness: key, split; reuse a key and every dropout mask matches",
                "s11 a two-layer MLP in JAX on the digits",
                "s12 the same MLP in PyTorch with the same initial weights copied across and the same batches: the two "
                "gradients and loss curves agree within float32 rounding",
                "s13 throughput of one step in both frameworks, one thread (MEASURED); a ratio with a range, and no "
                "verdict on which is faster in general"],
        "failures": ["wrong: side effects inside jit run once at trace time (print, list append, global counter)",
                     "wrong: reusing a PRNG key gives correlated noise; show the two masks equal",
                     "crashes: if x > 0 under jit (real TracerBoolConversionError)",
                     "crashes: x[0] = 1 (real TypeError: JAX arrays are immutable)",
                     "wrong: a Python float captured as a global is baked in at trace time, so changing the learning rate "
                     "changes nothing until a recompile"],
        "figures": ["what grad, jit and vmap each take and return, function to function (TikZ)",
                    "chart: per-step time for the first 20 calls under jit, the first one standing out (laptop)",
                    "chart: JAX and PyTorch loss curves on the same weights and batches, overlaid, and their gap"],
        "lab": "none",
        "data": "scikit-learn digits (bundled, no download). CPU: under 10 s per step. Trap, tested on this machine: "
                "OMP_NUM_THREADS and the XLA thread flags do NOT hold JAX to one core (68 threads, CPU time 4-5 times wall "
                "time); os.sched_setaffinity before importing jax, or taskset, does (5 threads, ratio 1.0). Every JAX step "
                "and test starts with os.sched_setaffinity(0, {min(os.sched_getaffinity(0))}). Print a line in the "
                "chapter that says why, because a reader's timings otherwise use all their cores.",
        "problem": "Two frameworks disagree: a team's torch and JAX ports differ at step 500. Separate what float32 "
                   "rounding allows from a real bug, from order of operations to accumulated drift. Named result: the "
                   "same-gradient tolerance, a measured bound on the gap that rounding alone explains.",
        "facts": ["JAX docs at the pinned 0.6.2: Common Gotchas (pure functions, in-place updates, random numbers), "
                  "default dtype float32 unless jax_enable_x64",
                  "JAX paper or repository as a citation (Bradbury et al., software citation)",
                  "Dated box: how JAX's CPU backend uses threads at this version; only what the docs state, plus our "
                  "measurement"],
    },
    {
        "slug": "04-autodiff-from-scratch",
        "title": "Autodiff from Scratch",
        "kind": "lesson, 18 pp",
        "hook": "Book 1 did the backward sweep by hand on a table. We now write the sixty lines that do it for any "
                "program, then break them with a gradient that is right for every shape but one.",
        "sections": ["A scalar engine", "Any program, in the right order", "From scalars to tensors",
                     "Vector-Jacobian products", "Broadcasting has a backward pass", "Forward mode, and why not"],
        "defines": ["automatic differentiation", "topological order", "unbroadcasting"],
        "uses": ["computation graph, local derivative, forward accumulation, backward accumulation (B1.12: this is the "
                 "owner; recall its table and its names exactly, and do not re-teach why contributions add)",
                 "Jacobian, vector-Jacobian product (B1.13: Book 1 owns the term; this chapter shows what an engine does with it)",
                 "gradient check, finite differences (B1.10, B1.15)", "broadcasting (B1.4)", "softmax (B2.7)"],
        "arc": ["s01 Value with data and +, * recording parents; prints a small expression",
                "s02 local derivatives stored as closures, one per op",
                "s03 backward on one straight chain, by hand-walked reverse",
                "s04 topological sort; the same value used twice (e*e), contributions add",
                "s05 more ops: -, /, exp, log, tanh; a test against finite differences at random points",
                "s06 a property test: random expressions, gradient against torch.autograd, 200 trials",
                "s07 one neuron and a fit on four points: autodiff has now trained something",
                "s08 count: scalars are slow; a 64x64 matmul as 4096+ nodes, time it (MEASURED)",
                "s09 Tensor class over numpy: + and * with same shapes; the gradient has the node's shape",
                "s10 matmul, sum, mean, the vector-Jacobian product of each derived on paper and checked",
                "s11 broadcasting: the gradient comes back the wrong shape; unbroadcast fixes it",
                "s12 softmax cross-entropy built from ops against a dedicated stable op, compared at large logits",
                "s13 reshape, transpose, indexing with their vjps",
                "s14 property test over shapes against torch: 500 random small programs with broadcasting",
                "s15 forward mode with dual numbers in 15 lines; cost compared: n inputs and m outputs, count of sweeps"],
        "failures": ["wrong: missing unbroadcast with a scalar added to a vector gives a gradient that shape-checks when "
                     "the sizes happen to match, and is wrong (needs a keepdim case; test on several shapes)",
                     "crashes: missing unbroadcast elsewhere: operands could not be broadcast, the good kind",
                     "wrong: a transposed matmul vjp passes on square matrices and fails on rectangular ones; the random "
                     "test must use rectangular shapes, and the mutant test must catch it",
                     "wrong: gradients not reset between steps, so a fit oscillates (B1.12 owned the overwrite bug; do "
                     "not repeat it)",
                     "wrong: changing .data after the graph was built gives a stale derivative"],
        "figures": ["the graph of one neuron with values and gradients written in (TikZ, in the style of the Book 1 pilot)",
                    "a tensor node: forward shapes, backward shapes, the vjp between them (TikZ)",
                    "chart: time of gradient against number of parameters for finite differences, scalar engine, tensor "
                    "engine (laptop, log-log)"],
        "lab": "none here; ch. 6 turns the Tensor of this chapter into lab/micro.py",
        "data": "No data. CPU: under 5 s per step except the property tests (cap at 10 s).",
        "problem": "The bill for a gradient: a model with n inputs and m outputs, by forward sweeps, reverse sweeps and "
                   "finite differences, for an image model, a Jacobian of a small network and a per-example gradient. "
                   "Named result: the reverse-mode ledger, the crossover of forward and reverse in n and m with the memory "
                   "reverse mode pays, checked by counting nodes in the engine.",
        "facts": ["Baydin et al., Automatic differentiation in machine learning: a survey (JMLR 2018) as the citation",
                  "Griewank's cheap-gradient result, stated with a source (Griewank and Walther, Evaluating Derivatives)",
                  "Linnainmaa 1970 and Werbos 1982 priority: state history only as far as a source allows"],
    },
    {
        "slug": "05-inside-autograd",
        "title": "Inside Autograd",
        "kind": "lesson, 15 pp",
        "hook": "An evaluation loop that adds up the loss runs out of memory after some thousands of steps, with no error "
                "until then, because every total kept a whole graph alive.",
        "sections": ["The graph PyTorch builds", "Leaves and .grad", "In-place, and the version counter", "detach and its bugs",
                     "Hooks", "Second derivatives"],
        "defines": ["leaf tensor", "version counter", "detach", "gradient hook", "forward hook"],
        "uses": ["computation graph (B1.12)", "automatic differentiation (ch. 4)", "vector-Jacobian product (B1.13)", "Hessian, Hessian-vector product (B1.14)",
                 "rematerialisation (B7.18, reserved: named only if a reader asks about memory)"],
        "arc": ["s01 y.grad_fn and .next_functions: walk and print the graph of a small loss; compare with ch. 4's engine",
                "s02 leaves against non-leaves, .grad on each, the warning, retain_grad",
                "s03 backward twice: the crash, retain_graph, what it costs",
                "s04 gradients accumulate: the zero_grad reason, with a gradient-accumulation note that points to B6.12",
                "s05 the version counter: print x._version around an in-place op",
                "s06 the in-place crash on a value autograd saved (real message: modified by an inplace operation)",
                "s07 .data bypasses the counter: no error and a wrong gradient",
                "s08 torch.autograd.set_detect_anomaly: where a NaN was born; what it costs (MEASURED)",
                "s09 detach and no_grad: what each stops; a frozen encoder done right",
                "s10 detach in the wrong line: half a model silently never trains",
                "s11 tensor hooks: read a gradient, change it, clip it; a gradient-reversal in three lines",
                "s12 module forward hooks: capture activations (ch. 14 relies on this); remove the handle",
                "s13 a custom Function with its own backward: a straight-through estimator, gradcheck passes",
                "s14 create_graph and second derivatives: Hessian-vector product, checked on a quadratic where the "
                "Hessian is known (ch. 28 uses it)",
                "s15 count nodes kept alive while summing losses with and without .item() (RSS MEASURED, bounded)"],
        "failures": ["crashes: backward through the graph a second time",
                     "crashes: in-place on a saved value",
                     "wrong: .data edits an input of the graph and the gradient is silently stale",
                     "wrong: detach in the middle: a part of the model never learns; find it with a test on .grad being None "
                     "or zero, and keep that test",
                     "hangs: not a true hang: total += loss grows without bound. Use marker wrong with a growing RSS, and "
                     "cap the run under the cgroup so that nothing can harm the laptop",
                     "nolearn: a hook left registered that zeroes a gradient (handle not removed)"],
        "figures": ["the printed graph redrawn, grad_fn nodes with next_functions arrows (TikZ)",
                    "chart: RSS against step for the two evaluation loops (laptop)",
                    "where each of detach, no_grad, requires_grad_(False) stops gradient flow (TikZ)"],
        "lab": "none",
        "data": "Small synthetic tensors and the digits for the frozen-encoder step. CPU: under 10 s per step.",
        "problem": "The evaluator that ate the machine: a leak report with sizes per step, and three candidate causes. "
                   "Compute nodes and bytes retained per step, the step at which 16 GB runs out, and what each fix saves. "
                   "Named result: the graph budget, bytes retained per step per parameter touched.",
        "facts": ["PyTorch docs (2.14): Autograd mechanics note on saved tensors and version counters; hooks ordering; "
                  "anomaly detection cost warning",
                  "Bengio, Leonard and Courville 2013 for the straight-through estimator as the citation",
                  "Dated box: torch.func availability and the recommended per-sample-gradient route at this version"],
    },
    {
        "slug": "06-project-your-own-micro-framework",
        "title": "Project: Your Own Micro-Framework",
        "kind": "project, 20 pp",
        "hook": "We state the test first: a framework of about 300 lines must produce the gradients PyTorch does to within "
                "1e-10 on every parameter, and must fail that test when any one of eight planted faults is put in it.",
        "sections": ["The goal and the acceptance test", "Stage 1: modules and parameters", "Stage 2: layers and a loss",
                     "Stage 3: an optimiser and a training loop", "Stage 4: the comparison with PyTorch",
                     "Stage 5: eight mutants", "What this framework does not do"],
        "defines": ["module", "parameter registration", "state dict"],
        "uses": ["automatic differentiation, unbroadcasting (ch. 4)", "gradient check (B1.15)", "SGD (B1.26)",
                 "softmax, logit (B2.7)", "activation function, multilayer perceptron (forward to ch. 7: use them as "
                 "plain words, one sentence each, and define them there)"],
        "arc": ["s01 Tensor from ch. 4 moved into lab/micro.py, float64 by default",
                "s02 Parameter and Module with __setattr__ registering children; named_parameters, count",
                "s03 Linear and ReLU; a forward pass with the shapes printed",
                "s04 Sequential, and Softmax cross-entropy built on a stable log-softmax",
                "s05 state_dict and load_state_dict; a round trip, and a load from PyTorch weights",
                "s06 SGD; training on two spirals generated in the step; a plot of the decision surface",
                "s07 the digits, a test accuracy, seeded; how long it takes against PyTorch (MEASURED)",
                "s08 the acceptance test: same weights, same batch, every gradient against torch in float64",
                "s09 twenty training steps in lockstep with torch.optim.SGD: parameters equal to within 1e-9",
                "s10 the mutants: a script that patches eight faults one at a time and shows which test fires"],
        "failures": ["wrong: layers in a plain Python list are not registered; the parameter count is too small and part of "
                     "the network never trains; add the count to the test",
                     "wrong: the sign of a vjp is flipped in one op, gradient check catches it",
                     "nolearn: parameters updated without clearing gradients",
                     "wrong: a shared parameter counted twice by a naive traversal and stepped twice",
                     "crashes: load_state_dict with a transposed matrix from torch (weights are rows in one and columns in "
                     "the other, if written so): stage only if it really occurs"],
        "figures": ["the class diagram of the framework and which test covers which class (TikZ)",
                    "chart: decision surface on the spirals, from a CSV grid",
                    "chart: per-parameter gradient difference against torch, on a log axis, right and mutated"],
        "lab": "lab/micro.py: Tensor, Parameter, Module, Linear, ReLU, Sequential, cross_entropy, SGD, later Adam in ch. 15's "
               "own file. Frozen from here on; ch. 15 imports it.",
        "data": "Generated spirals, scikit-learn digits. CPU: the whole test in under 20 s. The test suite is the deliverable.",
        "problem": "The gradient auditor: given a list of candidate faults, rank which test finds each, count how many "
                   "random programs a fault survives on, and estimate the chance a one-point check misses it. Named result: "
                   "the mutation score, faults caught over faults planted, for one point and for ten.",
        "facts": ["PyTorch: nn.Module __setattr__ registration, ModuleList; torch.nn.Linear conventions",
                  "gradcheck documentation; float64 requirement noted in its docs",
                  "DeMillo, Lipton and Sayward 1978 for mutation testing as a citation, if the term is used"],
    },
]

# ---------------------------------------------------------------------------------------------------------------------
# Part II: training networks
# ---------------------------------------------------------------------------------------------------------------------
TRAINING = [
    {
        "slug": "07-multilayer-perceptrons",
        "title": "Multilayer Perceptrons",
        "kind": "lesson, 15 pp",
        "hook": "Stack five linear layers on two spirals and the result is exactly as bad as one linear layer. Add one "
                "non-linear function between them and the boundary curls around the data.",
        "sections": ["Why stacking lines gets you a line", "Activations", "Linear regions", "Approximation",
                     "What depth buys", "Your first real dataset"],
        "defines": ["multilayer perceptron", "hidden layer", "activation function", "ReLU", "width (of a network)",
                    "depth (of a network)", "linear region", "universal approximation"],
        "uses": ["logistic regression, softmax, logit, decision boundary (B2.7)", "train, validation and test sets (B2.5)",
                 "gradient descent (B1.25)", "SGD, minibatch, epoch (B1.26)", "module (ch. 6)",
                 "cross-entropy (B1.23; ch. 8 explains why it is used here)"],
        "arc": ["s01 two spirals generated; logistic regression recalled via nn.Linear; its accuracy",
                "s02 five Linear layers with no activation; same accuracy; print the product of the matrices",
                "s03 one hidden layer with tanh, then ReLU; the boundary",
                "s04 sigmoid, tanh, ReLU, GELU plotted with their slopes (the slopes come back in ch. 9)",
                "s05 count linear regions of a random ReLU network on a 2-D grid, by activation pattern",
                "s06 one ReLU layer as a bump builder: a hand-set network that draws a triangle",
                "s07 approximation of a sine by width: error against number of units, trained",
                "s08 the sawtooth: a hand-set deep network with 2^k pieces from O(k) parameters",
                "s09 a shallow network with the same parameter count, trained on it: how close",
                "s10 and a deep network of the same shape, trained from random weights: does it find the sawtooth? "
                "(expected: often not; expressivity is not trainability. Print what happens)",
                "s11 Fashion-MNIST: an MLP, training loop, first real test accuracy",
                "s12 width and depth on Fashion-MNIST at a fixed parameter budget, three seeds; state the spread"],
        "failures": ["nolearn: no activation function, five layers score what one does; the proof is one line",
                     "crashes: forgetting to flatten an image (real shape message)",
                     "nolearn: all-zero start on a ReLU network as a preview only (ch. 9 owns symmetry)",
                     "wrong: reporting the training accuracy on spirals as if it were generalisation, one small table "
                     "(recall B2.5)"],
        "figures": ["an MLP with shapes on the arrows (TikZ)",
                    "chart: activation functions and their slopes",
                    "chart: decision surfaces for 0, 1 and 3 hidden layers on the spirals (three CSV grids)",
                    "chart: linear regions of a small ReLU network coloured by activation pattern (CSV grid)",
                    "chart: the sawtooth at depth 1 to 4"],
        "lab": "lab/nets.py: mlp(sizes, activation=nn.ReLU) -> nn.Sequential; lab/images.py: load_fashion(), load_digits(), "
               "make_spirals(n, seed), make_shapes(n, seed, ...)",
        "data": "Generated spirals. Fashion-MNIST (MIT, 30 MB, fetched at run time; `reference` tests only, CI tests use digits). CPU: "
                "probe 58,000 images a second for an MLP of 270k parameters, so 5 epochs of 60,000 take about 5 s.",
        "problem": "How many regions? Count the pieces a ReLU network can make, for width against depth, on paper and on a "
                   "grid. Named result: the region count, 2^k for the composed sawtooth against 1 + width for one hidden "
                   "layer in one dimension, and the parameters each needs for the same number of pieces.",
        "facts": ["Cybenko 1989, Hornik 1991: exact statement of the theorem and its hypotheses (paper read, not memory)",
                  "Telgarsky 2016, Benefits of depth in neural networks: statement of the separation",
                  "Montufar et al. 2014 on linear regions",
                  "Xiao, Rasul and Vollgraf 2017, Fashion-MNIST: counts, classes, MIT licence",
                  "Hendrycks and Gimpel 2016 for GELU; Nair and Hinton 2010 for ReLU usage (check what each paper claims)"],
    },
    {
        "slug": "08-loss-functions",
        "title": "Loss Functions",
        "kind": "lesson, 15 pp",
        "hook": "Start a classifier confident and wrong. With cross-entropy it recovers in a few steps; with squared error "
                "on the softmax it barely moves. Then a third model prints nan because of how a logarithm was written.",
        "sections": ["The first loss you should expect", "Why not squared error", "Log-softmax and numerical stability",
                     "Reductions and scale", "Regression, outliers and likelihoods", "Loss against accuracy"],
        "defines": ["saturation", "log-softmax", "reduction (of a loss)"],
        "uses": ["entropy, cross-entropy (B1.23: Book 1 owns what they are; this chapter owns the numerics and the "
                 "training behaviour)", "maximum likelihood (B1.21)", "loss function, squared error, Huber loss (B2.6)", "softmax, logit (B2.7)",
                 "calibration (B2.27)", "multilayer perceptron (ch. 7)"],
        "arc": ["s01 initial loss of an untrained 10-class model, ln 10; a test that asserts it",
                "s02 cross-entropy and squared error on a softmax, for one example, as functions of the logit",
                "s03 their gradients at p near 0: the factor p(1-p) appears, derived and measured",
                "s04 start confident and wrong: training curves of the two losses from a planted bad start",
                "s05 from a normal start: the gap is much smaller, and on Fashion-MNIST squared error also trains "
                "(state this; see Hui and Belkin 2020). The argument is about saturation, not about every run",
                "s06 torch.log(torch.softmax(z)) at z=1000: 0, -inf (probe), then nan in the gradient",
                "s07 log-softmax written with the log-sum-exp trick, from scratch, against F.log_softmax in float32",
                "s08 binary case: BCE on sigmoid against BCEWithLogits at large logits",
                "s09 mean against sum: the same model with reduction sum needs a learning rate batch-size times smaller",
                "s10 regression with outliers: squared error, absolute error, Huber; the fitted line",
                "s11 a Gaussian likelihood with a learned variance: squared error as its special case (recall B2.6)",
                "s12 loss rises while accuracy holds: overconfidence on a held-out set, with B2.27's reliability pointer"],
        "failures": ["wrong: softmax applied before F.cross_entropy: trains slower, loss floor above 1.46 for 10 classes "
                     "(measure the floor: -log(e/(e+9)) at best; check the arithmetic in the run)",
                     "nolearn: log(softmax) goes nan in float32 at large logits",
                     "crashes: float labels or wrong shape in cross_entropy (real message)",
                     "wrong: class-probability targets: a float target of the wrong shape can be read as probabilities at "
                     "this version; check and print what really happens",
                     "nolearn: reduction sum at the usual learning rate diverges"],
        "figures": ["chart: both losses and their gradients against the logit",
                    "chart: recovery from a confident wrong start, both losses",
                    "chart: fitted lines with outliers for the three regression losses",
                    "chart: validation loss and accuracy on one axis pair"],
        "lab": "none",
        "data": "Generated points; Fashion-MNIST, or the digits in tests. CPU: under 15 s per step on a 5,000-image subset.",
        "problem": "The confident model: gradients of the two losses for a sequence of wrong predictions, then the time "
                   "to recover. Named result: the saturation ratio, the factor by which squared error's gradient falls below "
                   "cross-entropy's as a function of p, checked against a measured recovery.",
        "facts": ["Hui and Belkin 2020, Evaluation of neural architectures trained with square loss vs cross-entropy: read "
                  "the claim and the conditions",
                  "PyTorch docs: F.cross_entropy input forms at the pinned version, BCEWithLogits' stated numerics",
                  "Huber 1964 as the citation; Golik et al. 2013 on cross-entropy against squared error, if used"],
    },
    {
        "slug": "09-initialisation",
        "title": "Initialisation",
        "kind": "lesson, 16 pp",
        "hook": "Twenty layers, one line changed, the standard deviation of the starting weights: at one value the signal "
                "is gone by layer ten, at another it overflows, and between them is a formula.",
        "sections": ["All the same weights", "Signals through depth", "Deriving Xavier", "Deriving Kaiming",
                     "What frameworks do by default", "Dead units"],
        "defines": ["symmetry breaking", "vanishing gradient", "exploding gradient", "gain", "Xavier initialisation",
                    "Kaiming initialisation", "dead ReLU"],
        "uses": ["variance, independence (B1.17)", "Gaussian (B1.18)", "activation function, ReLU, width, depth (ch. 7)",
                 "forward hook (ch. 5)", "module (ch. 6)"],
        "arc": ["s01 two-layer network with all weights equal: every unit stays identical through training, printed",
                "s02 a 20-layer tanh MLP at std 0.01, per-layer activation std via forward hooks",
                "s03 the same at std 1.0: saturation, histogram at 0 and 1",
                "s04 gradients per layer in both cases",
                "s05 the forward variance derivation, n*var(w) per layer, measured against predicted per layer",
                "s06 the backward variance, and why one number cannot satisfy both; Xavier's compromise",
                "s07 Xavier on tanh: flat profile, trained on Fashion-MNIST",
                "s08 Xavier on ReLU, the half that vanishes; derive the factor 2, measure it",
                "s09 Kaiming on ReLU; train at 30 and 50 layers, with Xavier beside it, several seeds",
                "s10 read PyTorch's default for Linear from its source (kaiming_uniform with a=sqrt(5), var 1/(3 n_in): "
                "probe confirmed the source at 2.14) and what it does at depth",
                "s11 dead ReLUs: a large negative bias, count units that never fire, the fix",
                "s12 orthogonal starts for very deep linear networks (Saxe et al.), one comparison; the term is defined by B4.11, so use plain words or point there"],
        "failures": ["nolearn: identical weights never separate (symmetry); the zero case is a special one",
                     "nolearn: vanishing with too small a start, deep tanh",
                     "nolearn: exploding to nan with too large a start, deep ReLU",
                     "wrong: a network with most ReLUs dead still reports a falling loss for a while; count them",
                     "wrong: re-initialising after building the optimiser with a new tensor (not in-place): the optimiser "
                     "holds the old parameter, training does nothing to the new one (check it happens)"],
        "papers": ["Glorot and Bengio 2010, Understanding the difficulty of training deep feedforward neural networks",
                   "He, Zhang, Ren and Sun 2015, Delving deep into rectifiers"],
        "figures": ["chart: per-layer activation std for four starts (log y)",
                    "chart: activation histograms at layers 1, 5, 10, 20 for three starts",
                    "chart: per-layer gradient norm",
                    "chart: validation curves at depth 30 and 50, Xavier against Kaiming"],
        "lab": "lab/nets.py gains init_kaiming(model), init_xavier(model)",
        "data": "Fashion-MNIST at 14x14 or 28x28; the digits in CI. CPU: a 50-layer MLP of width 64 on 5,000 images in under "
                "30 s. 2010 paper-scale results are not reproduced and the chapter says so.",
        "problem": "The depth budget: for a given gain per layer, how deep can a network go before the signal falls by a "
                   "factor of 1000? Derive, predict, measure on a real stack. Named result: the depth budget, ln(1000) / "
                   "|ln g| layers for a per-layer standard-deviation gain g, with its error against the run.",
        "facts": ["Glorot and Bengio: the formula 2/(n_in+n_out), their tanh/softsign experiments, what they report",
                  "He et al.: the factor 2 and their 30-layer result, as printed",
                  "torch.nn.init documentation and the Linear source at the pinned version",
                  "Saxe, McClelland and Ganguli 2013 on orthogonal initialisation; Lu et al. 2019 on dying ReLU if cited"],
    },
    {
        "slug": "10-normalisation",
        "title": "Normalisation",
        "kind": "lesson, 16 pp",
        "hook": "A network passes every test on batches of 128. Deployed, one image at a time, it answers differently, "
                "and its answer for one image depends on which other images came with it.",
        "sections": ["Normalising inside a network", "Batch normalisation from scratch", "The train/eval bug",
                     "Layer and group normalisation", "Why does it help?", "Where to put it"],
        "defines": ["batch normalisation", "running statistics", "training mode", "layer normalisation", "group normalisation",
                    "internal covariate shift"],
        "uses": ["feature scaling (B2.7)", "Kaiming initialisation, vanishing gradient (ch. 9)", "exponential moving average "
                 "(forward to ch. 11: a clause here; ch. 11 defines it)",
                 "pre-normalisation (B5.8), RMSNorm (B5.14): pointers only"],
        "arc": ["s01 a 30-layer MLP that barely trains (from ch. 9 at a bad learning rate); one BatchNorm line later it does",
                "s02 BN from scratch: mean and variance over the batch, then gain and shift; assert equal to nn.BatchNorm1d",
                "s03 it needs running statistics for a batch of one: the crash, and why",
                "s04 running statistics; print them converge; momentum's meaning in PyTorch's convention",
                "s05 eval mode against train mode on the same image, with different batch-mates",
                "s06 the bug: forget model.eval(): large shuffled test batch hides it, small or sorted batch shows it",
                "s07 a validation loop in train mode pollutes the running statistics; the score after is different",
                "s08 a property test: output for one image must not depend on its batch-mates in eval mode (the habit)",
                "s09 layer norm from scratch and with nn.LayerNorm: which axes; assert equal",
                "s10 group norm; batch size sweep 2, 4, 16, 128 for BN, LN and GN on a small CNN-free MLP or conv",
                "s11 sorted batches: BN with one class per batch scores high in train and falls apart at test",
                "s12 why does it help: the Santurkar experiment at small scale: add noise after BN, compare training; "
                "print whether noise hurts (the original covariate-shift story predicts yes)",
                "s13 gradient-predictiveness measure, if it can be run in a few seconds; otherwise the paper's result in "
                "a sentence and marked not reproduced"],
        "failures": ["wrong: model.eval() forgotten, the score looks fine at large shuffled batches and the deployed answer "
                     "depends on batch-mates",
                     "crashes: BN at batch size 1 in train mode (real ValueError: Expected more than 1 value per channel)",
                     "wrong: evaluating in train mode pollutes running statistics",
                     "wrong: batches sorted by class give a high training score and a poor test score",
                     "nolearn: BN at batch size 2 where GN holds up (measure on two seeds before saying so)"],
        "papers": ["Ioffe and Szegedy 2015, Batch normalization", "Ba, Kiros and Hinton 2016, Layer normalization"],
        "figures": ["which axes each norm averages over: the classic cube, redrawn as our own schematic (TikZ)",
                    "chart: training curves with and without BN at depth 30",
                    "chart: test accuracy against batch size for BN, LN, GN",
                    "chart: the same image's output against batch composition, train and eval mode"],
        "lab": "none (nets.py gains an optional norm argument, if ch. 17 needs it)",
        "data": "Fashion-MNIST subset 10,000, the digits in CI. CPU: under 40 s per step; the batch-size sweep is a 5-minute "
                "total at most, so keep to 1,000 steps each.",
        "problem": "The prediction that changed with its neighbours: from a support ticket, compute how much a batch's mean "
                   "and variance vary with batch size, and how far that moves one image's normalised input. Named result: "
                   "the batch-dependence bound, standard error sigma/sqrt(n), with a measured fall in output change with n.",
        "facts": ["Ioffe and Szegedy: their stated definition of internal covariate shift, and exact claim",
                  "Santurkar et al. 2018, How does batch normalization help optimization?: the noise experiment as printed",
                  "Wu and He 2018, Group normalization: claims on batch size",
                  "PyTorch docs: BatchNorm momentum note (differs from the convention in other frameworks), default 0.1 "
                  "(probe confirmed); ValueError text; Ulyanov et al. 2016 for instance norm if named"],
    },
    {
        "slug": "11-optimisers",
        "title": "Optimisers",
        "kind": "lesson, 16 pp",
        "hook": "We add L2 regularisation to Adam the way the textbooks add it to SGD. It runs, the weights shrink, and "
                "the weights with the largest gradients are the ones it shrinks least.",
        "sections": ["The zig-zag again", "Momentum", "Per-parameter steps", "Adam", "Weight decay done wrong, then right",
                     "Which one should you use"],
        "defines": ["momentum", "exponential moving average", "AdaGrad", "RMSProp", "Adam", "bias correction",
                    "weight decay", "AdamW"],
        "uses": ["gradient descent, learning rate (B1.25)", "condition number (B1.7)", "SGD, minibatch noise (B1.26)", "Hessian "
                 "(B1.14)", "L2 penalty, ridge (B2.8)", "module, parameter (ch. 6)",
                 "target network (B4.7) for the later use of EMA, pointer only"],
        "arc": ["s01 SGD by hand on a 2-D ill-conditioned bowl: the zig-zag, recalling B1.25; trajectory printed",
                "s02 heavy-ball momentum by hand: step count against condition number",
                "s03 the best beta, derived on the quadratic: sqrt(kappa) instead of kappa; checked at several kappa",
                "s04 a too-high learning rate with momentum: the effective step is lr/(1-beta)",
                "s05 exponential moving averages, with bias at the start",
                "s06 AdaGrad, then RMSProp, by hand; what each does on the bowl",
                "s07 Adam from the two averages; drop the bias correction and watch the first steps",
                "s08 assert our Adam equals torch.optim.Adam, parameter for parameter, on a small MLP",
                "s09 all of them on Fashion-MNIST with a small network, five seeds; a table with spreads",
                "s10 L2 inside Adam: per-weight shrink factor measured, large-gradient weights shrink least",
                "s11 decoupled decay, by hand, then torch.optim.AdamW; same measurement",
                "s12 does it matter for test score here? several decays, five seeds each, with error bars; report what "
                "is printed, including no difference",
                "s13 Reddi et al.'s one-dimensional counterexample run at small scale: Adam goes the wrong way"],
        "failures": ["wrong: L2 through Adam is not weight decay; it trains and looks fine",
                     "nolearn: momentum with a learning rate tuned without it diverges",
                     "wrong: a layer added after building the optimiser never trains (no error)",
                     "nolearn: Adam without bias correction at beta2 near 1: first steps are huge (check size; report honestly "
                     "if it just recovers)",
                     "wrong: AdamW given zero decay on one seed and a default 0.01 elsewhere: defaults differ between Adam "
                     "and AdamW"],
        "papers": ["Kingma and Ba 2014, Adam", "Loshchilov and Hutter 2017, Decoupled weight decay regularization"],
        "figures": ["chart: trajectories of SGD, momentum, RMSProp and Adam on the bowl (contours from a CSV)",
                    "chart: steps to tolerance against condition number, log-log, with and without momentum",
                    "chart: per-weight shrink factor against gradient size for L2-in-Adam and AdamW",
                    "chart: test accuracy with error bars against decay"],
        "lab": "none (torch.optim from now on; ch. 15 writes Adam for micro)",
        "data": "Generated quadratic bowls; Fashion-MNIST; digits in CI. CPU: the seeded table in under 60 s with a small MLP. "
                "The 2017 paper's CIFAR results are not reproduced.",
        "problem": "Choosing beta: heavy ball on a quadratic with eigenvalues between m and L. Named result: the sqrt(kappa) "
                   "saving, the rate (sqrt(kappa)-1)/(sqrt(kappa)+1) at the best beta and step, checked numerically at "
                   "kappa = 10, 100, 1000 against steps counted.",
        "facts": ["Kingma and Ba: Algorithm 1, defaults, the bias-correction derivation",
                  "Loshchilov and Hutter: the statement on L2 and decay, and which experiments they ran",
                  "Polyak 1964; Sutskever et al. 2013 on momentum in deep learning; Nesterov 1983 if named",
                  "Tieleman and Hinton RMSProp lecture: unpublished slides, so verify a citable URL or say so",
                  "Duchi et al. 2011 AdaGrad; Reddi, Kale and Kumar 2018 for the counterexample; Wilson et al. 2017 on "
                  "marginal value of adaptive methods",
                  "PyTorch docs for AdamW's default weight_decay (0.01) and Adam's (0) at the pinned version"],
    },
    {
        "slug": "12-learning-rate-schedules",
        "title": "Learning-Rate Schedules",
        "kind": "lesson, 15 pp",
        "hook": "A schedule meant to decay over thirty epochs is stepped once per batch instead of once per epoch. The "
                "learning rate is zero by the first epoch's end, the curve looks calm, and nothing warns you.",
        "sections": ["The learning rate is the first thing to set", "The LR range test", "Decay", "Warmup",
                     "Cycles and one-cycle", "Schedule bugs"],
        "defines": ["learning-rate schedule", "LR range test", "step decay", "cosine decay", "warmup", "one-cycle schedule"],
        "uses": ["learning rate (B1.25)", "Adam, AdamW (ch. 11)", "batch normalisation (ch. 10)", "SGD noise (B1.26)",
                 "effective batch size (B6.12, pointer), linear scaling of the learning rate with batch size (B8, "
                 "pointer; quote Goyal et al. only)"],
        "arc": ["s01 three constant learning rates on the same model: too low, good, too high",
                "s02 the LR range test: raise exponentially for one short run, record the loss",
                "s03 read it: choose a value; then check by a real run that the reading was right, at two other models",
                "s04 step decay",
                "s05 cosine decay, by hand; assert equal to CosineAnnealingLR",
                "s06 compare constant, step and cosine at the same total steps, five seeds",
                "s07 warmup + cosine as one function; into lab/schedules.py",
                "s08 does warmup matter? a net with no normalisation at a high learning rate: early divergence without it",
                "s09 a BN network at the same setting: may not need it; state both",
                "s10 cycles (SGDR) and one-cycle, one run each, and their results",
                "s11 the sum of learning rates as a budget: a schedule stops being the same when you halve the steps",
                "s12 the per-batch and per-epoch step bug; a test that plots or asserts the LR actually used"],
        "failures": ["nolearn: scheduler stepped per batch, sized per epoch: the learning rate hits its floor early, loss flat",
                     "wrong: schedule frozen at warmup's first value because step count never increases (real run)",
                     "wrong: scheduler.step() before optimizer.step(): PyTorch's real warning, and an offset of one",
                     "nolearn: range test read at the loss minimum rather than the descent: the run diverges"],
        "papers": ["Smith 2017, Cyclical learning rates for training neural networks (the LR range test)"],
        "figures": ["chart: loss against learning rate in a range test, with the reading marked",
                    "chart: the schedules against step, on one axis",
                    "chart: validation curves for constant, step, cosine",
                    "chart: learning rate actually used under the bug, against the intended one"],
        "lab": "lab/schedules.py: warmup_cosine(step, total_steps, warmup_steps, lr, min_lr=0.0) -> float. Pure and small, so "
               "Books 5, 6 and 9 can call it.",
        "data": "Fashion-MNIST subset 10,000 with a small CNN-free MLP or the ch. 7 net; digits in CI. CPU: a range test in "
                "about 10 s; a comparison in under 60 s.",
        "problem": "The schedule audit: from logged learning rates, compute the area under each schedule, the fraction of "
                   "the budget spent at each stage and the bug's effect. Named result: the area under the schedule, sum of "
                   "learning rates, with the buggy run's area as a fraction of the intended one.",
        "facts": ["Smith 2015/2017: what the range test prescribes, in its own words",
                  "Loshchilov and Hutter 2016, SGDR; Smith and Topin 2017, super-convergence",
                  "Goyal et al. 2017: warmup and linear scaling as stated, with numbers; Vaswani et al. 2017 section 5.3",
                  "PyTorch docs: the order optimizer.step() then scheduler.step(), and the warning's words"],
    },
    {
        "slug": "13-regularisation-for-networks",
        "title": "Regularisation for Networks",
        "kind": "lesson, 15 pp",
        "hook": "A network on 1,000 images scores 100% on training and 80-odd on test. We try four cures, measured on the "
                "same split and several seeds. One of them makes the score worse, because it changes what the label means.",
        "sections": ["An overfit network to work on", "Dropout", "Data augmentation", "Label smoothing", "Early stopping",
                     "All together"],
        "defines": ["dropout", "data augmentation", "label smoothing", "mixup"],
        "uses": ["early stopping (B2.15: Book 2 defines it on boosting; here it meets a network and restored weights, without a second definition)",
                 "regularisation, L2 penalty, bias-variance (B2.8)", "generalisation (B2.5)", "leakage (B2.10)", "ensemble (B2.14)",
                 "calibration (B2.27)", "weight decay (ch. 11)", "training mode (ch. 10)", "test-set reuse (B2.9)"],
        "arc": ["s01 an MLP that overfits Fashion-MNIST at n=1,000; the two curves; a baseline over five seeds",
                "s02 dropout from scratch: random mask, rescale by 1/(1-p); proposition on the expectation",
                "s03 assert equal to nn.Dropout at the same seed; train and eval",
                "s04 the effect, five seeds; dropout rate sweep",
                "s05 dropout as an ensemble: average of many masked passes against the eval pass",
                "s06 augmentation by hand: shifts and flips on tensors; pictures",
                "s07 the effect on the baseline; on a CNN-free net shift helps less than it will in ch. 16: say so if it does",
                "s08 a label-changing augmentation: rotate digit 6 by 180 degrees on the digits",
                "s09 label smoothing: targets, the loss floor it sets, confidence histogram",
                "s10 smoothing's effect on accuracy and calibration, recalling B2.27",
                "s11 early stopping: validation curve, patience, restoring best weights",
                "s12 early stopping as weight decay on a quadratic (Bishop's result): lambda about 1/(eta t) checked numerically",
                "s13 all together, with the table: which helped, and by how much against the seed spread"],
        "failures": ["wrong: dropout left on at evaluation: a noisy, lower score that varies per run",
                     "wrong: dropout without the rescale: eval scale mismatch",
                     "wrong: an augmentation that changes the label (6 and 9); the score falls and the loss says little",
                     "wrong: early stopping on the test set: a better number that is not real (leak of B2.10's kind; the "
                     "word leak is B5.7's, so use it with a pointer)",
                     "wrong: augmentation applied to validation data: scores become incomparable"],
        "papers": ["Srivastava, Hinton, Krizhevsky, Sutskever and Salakhutdinov 2014, Dropout"],
        "figures": ["chart: train and test curves for baseline and dropout",
                    "augmented images, a grid from the real generator (generated images, and the caption says so)",
                    "chart: confidence histograms with and without smoothing",
                    "chart: comparison table as a dot plot with seed spread"],
        "lab": "none",
        "data": "Fashion-MNIST n=1,000 and the digits. CPU: an MLP run of 1,000 images is about 1 s per 50 epochs; all tables "
                "under 60 s.",
        "problem": "The regulariser's ledger: from a results table with seed spreads, decide which cure is real, then the "
                   "early-stopping equivalence. Named result: the early-stopping equivalence, lambda about 1/(eta t) on a "
                   "quadratic, checked at two condition numbers (it holds only along well-resolved directions).",
        "facts": ["Srivastava et al.: their rescale convention (they scale at test, not train), reported results",
                  "Szegedy et al. 2016 for label smoothing; Muller, Kornblith and Hinton 2019 on when it helps",
                  "Bishop 1995 on early stopping and L2; Goodfellow et al. 2016 section 7.8 as a pointer",
                  "Zhang et al. 2018 mixup; DeVries and Taylor 2017 cutout, if named",
                  "PyTorch docs: nn.Dropout scales during training by 1/(1-p)"],
    },
    {
        "slug": "14-debugging-a-network",
        "title": "Debugging a Network",
        "kind": "lesson, 18 pp",
        "hook": "Ten small programs, each with one fault, none with an error message. We read their curves and find each "
                "fault with the same short ladder of checks.",
        "sections": ["The ladder", "Overfit one batch", "Reading gradient norms", "Ten silent bugs",
                     "A symptom table"],
        "defines": ["overfit one batch", "gradient norm", "update-to-weight ratio", "silent bug"],
        "uses": ["everything of Part II; forward hook, gradient hook (ch. 5); running statistics, training mode (ch. 10); "
                 "learning-rate schedule (ch. 12)", "leakage (B2.10)", "leak (B5.7, pointer)"],
        "arc": ["s01 the healthy baseline: Fashion-MNIST subset, small net, its loss curve; every later bug compares with it",
                "s02 rung 1: the first loss against ln K; rung 2: overfit one batch, into lab/debug.py",
                "s03 rung 3: gradient norms per layer and update-to-weight ratio, into lab/debug.py",
                "s04 rung 4: look at a batch: labels with pictures",
                "s05 bug 1: zero_grad forgotten",
                "s06 bug 2: images and labels shuffled separately",
                "s07 bug 3: softmax before cross-entropy",
                "s08 bug 4: (N,1) against (N) in a regression loss",
                "s09 bug 5: a layer in a plain list, not registered",
                "s10 bug 6: dropout or batch norm left in training mode at evaluation",
                "s11 bug 7: inputs on 0-255",
                "s12 bug 8: reshape in place of permute",
                "s13 bug 9: detach left in the middle",
                "s14 bug 10: scheduler stepped per batch; each of s05-s14 applies one rung and names the fault",
                "s15 the symptom table, generated from the runs: first loss, one-batch loss, final score"],
        "failures": ["The ten above, each boxed with what really happens: bugs 1, 3, 7 and 8 are expected to train to a worse "
                     "score (wrong), bugs 2 and 4 to reach a chance-level or mean-level plateau (nolearn), bugs 5, 9 and 10 "
                     "partly (nolearn or wrong). Assign the marker after the run, and if a bug does not hurt, say so and "
                     "replace it. Keep a test per bug: the ladder must flag it, and must not flag the healthy baseline."],
        "figures": ["the ladder as a decision tree (TikZ)",
                    "chart: ten small loss curves against the healthy one, small multiples",
                    "chart: per-layer gradient norms, healthy against bug 9",
                    "the symptom table as a heat grid generated from the runs"],
        "lab": "lab/debug.py: expected_first_loss(num_classes) -> float; overfit_one_batch(model, x, y, loss_fn, steps=200, "
               "lr=1e-3) -> list[float]; grad_norms(model) -> dict[str, float]; update_ratios(model, lr) -> dict[str, float]. "
               "Books 5, 6 and 9 may call them.",
        "data": "Fashion-MNIST 2,000 images and the digits for CI. CPU: each bug under 10 s, the whole chapter about 3 min.",
        "problem": "Triage: given a list of symptom vectors and the cost of each check, plan the order of checks. Named "
                   "result: mean time to diagnosis, the expected cost of the ladder against checking in random order, from "
                   "the measured symptom table.",
        "facts": ["Karpathy, A Recipe for Training Neural Networks (2019): the overfit-one-batch habit as a citation",
                  "Update-to-weight rule of thumb (about 1e-3), if quoted, with its source; otherwise show the measured range",
                  "No lab attributed without a ledger row; this chapter should need no lab name"],
    },
    {
        "slug": "15-project-an-image-classifier-twice",
        "title": "Project: An Image Classifier, Twice",
        "kind": "project, 20 pp",
        "hook": "The same classifier in our 300-line framework and in PyTorch ends a few tenths of a percent apart. By "
                "the end of the chapter every part of that gap has a name, and with the differences removed the two "
                "runs match to at least nine digits.",
        "sections": ["The goal and the acceptance test", "Stage 1: Adam and init in micro", "Stage 2: the classifier in micro",
                     "Stage 3: the classifier in PyTorch", "Stage 4: the differences, one at a time", "Stage 5: speed",
                     "What the test does not prove"],
        "defines": ["differential testing"],
        "uses": ["module, state dict, parameter registration (ch. 6)", "Adam (ch. 11)", "Kaiming initialisation (ch. 9)",
                 "warmup, cosine decay (ch. 12)", "overfit one batch, the ladder (ch. 14)", "dropout (ch. 13)"],
        "arc": ["s01 Adam and Kaiming init added in a file of this chapter, on top of lab/micro.py",
                "s02 the MLP on Fashion-MNIST in micro; baseline score, time",
                "s03 the same model in PyTorch with PyTorch's defaults; another score",
                "s04 list the differences: init scheme, float64 against float32, RNG, batch order, Adam's eps, reduction",
                "s05 same batch order, by index files shared between them",
                "s06 same initial weights, loaded through the state dict; first-step gradients equal",
                "s07 float64 in torch; the two now track, then one remaining difference is found",
                "s08 the last difference: the Adam details, one by one, until the curves match to nine or more digits",
                "s09 the acceptance test, with mutants: change one rule and it must fail",
                "s10 speed: time per step and where micro loses it (MEASURED, ratios only; profile in Python, not hardware "
                "terms, since the hardware story is Book 7's)",
                "s11 turn differences back on one at a time: how much of the gap each one explains, over several seeds"],
        "failures": ["wrong: the two runs look alike in score because seeds were close; the digits test exposes a real difference",
                     "wrong: float32 rounding hides then amplifies a difference: see where in steps",
                     "nolearn: micro's Adam with a lost state after state_dict round trip (if it occurs)",
                     "crashes: batch of the wrong dtype from torch to micro (real message)"],
        "figures": ["the two pipelines side by side, with the shared parts marked (TikZ)",
                    "chart: the gap between the two runs' losses on a log axis, as each difference is removed",
                    "chart: time per step broken down in micro"],
        "lab": "none added; imports lab/micro.py",
        "data": "Fashion-MNIST 10,000 for the runs; digits in CI tests. CPU: 3 epochs in micro in about 60 s at float64 (to "
                "be measured); no convolutions here, which ch. 16 adds. An MLP is the honest scope of the micro framework.",
        "problem": "The reconciliation: from two logs and a list of differences, attribute the final gap. Named result: the "
                   "reconciliation budget, the share of the gap per difference, with what remains unexplained.",
        "facts": ["McKeeman 1998, Differential testing for software: the citation",
                  "PyTorch Adam's documented algorithm at the pinned version, including eps placement"],
    },
]

# ---------------------------------------------------------------------------------------------------------------------
# Part III: architectures
# ---------------------------------------------------------------------------------------------------------------------
ARCHITECTURES = [
    {
        "slug": "16-convolutions",
        "title": "Convolutions",
        "kind": "lesson, 16 pp",
        "hook": "Move every test image three pixels to the right. The MLP that scored well falls badly. A network of far "
                "fewer parameters barely notices.",
        "sections": ["The shift test", "A filter by hand", "Padding, stride and dilation", "Weight sharing and its price",
                     "Equivariance, and where it breaks", "Pooling and receptive fields"],
        "defines": ["convolution", "filter", "feature map", "padding", "convolution stride", "dilation", "weight sharing",
                    "translation equivariance", "pooling", "receptive field"],
        "uses": ["multilayer perceptron (ch. 7)", "contiguous tensor, NCHW (ch. 2)", "Kaiming initialisation (ch. 9)",
                 "batch normalisation (ch. 10)", "AdamW (ch. 11)", "gradient hook (ch. 5)", "vision transformer (B13.20, "
                 "pointer in the closing lines)"],
        "arc": ["s01 the MLP of ch. 7 on Fashion-MNIST, the same test set shifted by 0 to 6 pixels; accuracy table",
                "s02 a hand-made edge filter by four nested loops on one image; print a corner",
                "s03 the same with unfold, then with F.conv2d, all three asserted equal (and it is correlation, not "
                "convolution, in the signal-processing sense)",
                "s04 padding: output size formula, tested over a grid of kernel, stride, padding, dilation",
                "s05 stride and dilation in pictures",
                "s06 the first CNN; shapes printed after each layer; parameter count against the MLP",
                "s07 train it, 10,000 images, 5 epochs, about 15 s (probe: 4,500 images a second); run the shift test",
                "s08 translation equivariance tested: shift then convolve against convolve then shift, with circular padding "
                "exact, with zero padding off by edges",
                "s09 max pooling breaks exact equivariance: an odd shift changes the output, measured; a global average head",
                "s10 receptive field by the formula, then by measuring: gradient of one output pixel with respect to the input",
                "s11 a task whose answer needs two far-apart pixels, a CNN with too small a receptive field, and the fix",
                "s12 learned filters of the first layer, printed as images"],
        "failures": ["crashes: flatten size wrong after a layer change (real message: mat1 and mat2 shapes cannot be multiplied)",
                     "wrong: NHWC fed as NCHW with reshape, not permute: the model trains on scrambled images, score drops (recall ch. 2)",
                     "nolearn: receptive field smaller than the task",
                     "wrong: a shift test that shifts by pad and crop with the wrong sign tests nothing; a test of the test"],
        "papers": ["LeCun, Bottou, Bengio and Haffner 1998, Gradient-based learning applied to document recognition"],
        "figures": ["sliding a 3x3 filter over a grid, one position highlighted, values real (TikZ)",
                    "padding, stride and dilation, four small schematics (TikZ)",
                    "chart: accuracy against shift for MLP and CNN",
                    "learned first-layer filters as a small image grid",
                    "chart: receptive field: theoretical square against measured gradient magnitude"],
        "lab": "lab/nets.py gains small_cnn(in_channels, num_classes, width=16)",
        "data": "Fashion-MNIST; digits at 8x8 in CI. CPU: probe 4,500 images a second for 20k parameters at 28x28.",
        "problem": "Design under a budget: choose kernels, strides and pools for a required receptive field with the fewest "
                   "parameters. Named result: the receptive-field formula r = 1 + sum (k-1) prod s, with its parameter saving "
                   "against an MLP on the same image, checked by measurement.",
        "facts": ["LeCun et al. 1998: LeNet-5 structure and reported error, as printed",
                  "Azulay and Weiss 2019 or Zhang 2019 for pooling and shift sensitivity; read before citing",
                  "Luo et al. 2016 on the effective receptive field; Fukushima 1980 as history if named",
                  "PyTorch docs: conv2d output-shape formula at this version"],
    },
    {
        "slug": "17-cnn-architectures-and-residual-connections",
        "title": "CNN Architectures and Residual Connections",
        "kind": "lesson, 16 pp",
        "hook": "Three networks, same code, more layers. With batch norm the plain one trains worse as it deepens, on its "
                "training data: not overfitting, since the training loss itself is higher. Add one + per block and the deepest "
                "trains as well as the shallowest.",
        "sections": ["From LeNet to blocks", "Deeper is worse", "The residual block", "Why it works: what we can measure",
                     "A small ResNet"],
        "defines": ["degradation problem", "residual connection", "residual block", "identity mapping", "global average pooling"],
        "uses": ["convolution, pooling, receptive field (ch. 16)", "batch normalisation (ch. 10)", "Kaiming initialisation, "
                 "vanishing gradient (ch. 9)", "gradient norm (ch. 14)", "learning-rate schedule (ch. 12)"],
        "arc": ["s01 LeNet-like CNN to VGG-like blocks: 3x3 stacks, parameter counts, receptive field for two 3x3 against one 5x5",
                "s02 a global-average head against flatten: parameters, and independence from input size",
                "s03 a plain stack with batch norm at 8, 20 and 44 layers, width 8, on Fashion-MNIST at 14x14, 1,500 steps "
                "(probe: train loss 0.31, 0.45, 1.78; 10 to 70 s each)",
                "s04 the deep net's train loss above the shallow one's: this is the degradation problem, and overfitting cannot "
                "be the reason",
                "s05 the deep network can at least copy the shallow one in principle: construct it by setting blocks to the "
                "identity, by hand, and print the same output. So a solution exists and SGD does not find it",
                "s06 the residual block; assert shapes; a projection on the shortcut across a change of shape",
                "s07 the same three depths with the + (probe: train loss 0.28, 0.29, 0.32; the deepest no worse)",
                "s08 gradient norm per block in both, at the start and at the end of training (recall ch. 14)",
                "s09 does a residual net begin as the identity? Measure each block's output against its input at the start",
                "s10 drop one block at test time, plain and residual: plain fails, residual barely notices (Veit et al.); "
                "print it",
                "s11 no normalisation at all: plain stays at ln 10 at every depth in the probe, residual trains. Try a second "
                "learning rate and a Kaiming start before saying why: the same stuck 8-layer run may be about learning "
                "rate or start, not depth",
                "s12 a small ResNet into lab/nets.py, trained on Fashion-MNIST for a real score"],
        "failures": ["crashes: a skip across a change of shape (real message), fixed by a 1x1 projection",
                     "wrong: ReLU on the skip path in a pre-activation block, if a difference is measured; else drop",
                     "nolearn: plain with no normalisation stuck at ln 10 at all three depths in the probe (lr 0.01, default start), while residual trains; check a second learning rate first, as the 8-layer case may not be about depth",
                     "wrong: BN statistics when a frozen block is left in train mode: pointer forward to ch. 21"],
        "papers": ["Simonyan and Zisserman 2014, Very deep convolutional networks (VGG)",
                   "He, Zhang, Ren and Sun 2015, Deep residual learning for image recognition"],
        "figures": ["plain block and residual block side by side (TikZ)",
                    "a small ResNet with the shape at every stage (TikZ)",
                    "chart: training loss against step at three depths, plain and residual",
                    "chart: gradient norm per block, plain and residual"],
        "lab": "lab/nets.py gains small_resnet(depth_per_stage, width=16, in_channels=1, num_classes=10, plain=False). Book "
               "13, 14 and ch. 21 can call it.",
        "data": "Fashion-MNIST at 14x14 for the depth sweeps (probe confirmed above); generated textures at 32x32 for the final score; digits in "
                "CI. CPU: probe 288 images a second for ResNet-20 at 32x32 and 1,279 at 16x16; 856 for ResNet-8 at 32x32. "
                "He et al.'s CIFAR curves (20 to 110 layers) are not reproduced and the chapter says so; 1,500 steps of width 8 "
                "is a much weaker test, so give it three seeds and print the spread.",
        "problem": "Counting paths: a residual stack as a sum over paths through blocks. Named result: the path count, 2^L "
                   "paths with the binomial distribution of their lengths (Veit et al.), and the share of gradient carried by "
                   "short paths, measured by deleting one block at test time at a small scale.",
        "facts": ["He et al. 2015: the degradation claim, the plain 20/56-layer CIFAR results as printed; not reproduced here",
                  "Krizhevsky, Sutskever and Hinton 2012: top-5 error as printed; Simonyan and Zisserman: depths and error",
                  "He et al. 2016 identity mappings; Veit, Wilber and Belongie 2016 on ensembles of paths",
                  "Li et al. 2018 for a pointer on skip connections and the landscape (ch. 28 owns it)",
                  "Dated box: which architectures current image models use, if a primary source exists; else leave out"],
    },
    {
        "slug": "18-recurrent-networks",
        "title": "Recurrent Networks",
        "kind": "lesson, 16 pp",
        "hook": "A network must repeat the first symbol it saw. At a delay of 10 it does. At a delay of 100 it guesses, and "
                "one change to the wiring brings the answer back.",
        "sections": ["A network with a loop", "Backpropagation through time", "Vanishing and exploding, through time",
                     "Clipping", "The LSTM", "The GRU", "Truncation and state"],
        "defines": ["recurrent neural network", "hidden state", "embedding layer", "backpropagation through time",
                    "truncated backpropagation", "gradient clipping", "long short-term memory", "forget gate",
                    "gated recurrent unit", "spectral radius"],
        "uses": ["vanishing gradient, exploding gradient (ch. 9)", "eigenvalue (B1.6)", "Jacobian (B1.13)",
                 "gradient hook (ch. 5)", "cross-entropy (B1.23)", "corpus and tokeniser (B5, data/language-models)",
                 "leak (B5.7, pointer, for bidirectional at prediction time)", "word vector (B5.2, pointer)"],
        "arc": ["s01 embedding layer as a lookup table; check it is a matmul with a one-hot",
                "s02 one RNN cell by hand; roll it over a sequence; print shapes",
                "s03 character model on the corpus: loss from ln(vocab), samples; assert against nn.RNN",
                "s04 BPTT: autograd did it, seen by per-step gradient norms with hooks",
                "s05 the product of Jacobians: gradient against lag at spectral radius 0.5, 1.0, 1.5",
                "s06 clipping: exploding run with nan; by norm, by hand; assert equal to clip_grad_norm_",
                "s07 the delay task (repeat the first symbol), generated, for lag 10, 50, 100: RNN fails",
                "s08 LSTM from scratch: the four equations, one at a time; assert equal to nn.LSTM on copied weights",
                "s09 LSTM on the delay task: lag sweep, several seeds",
                "s10 the forget-gate bias: 0 against 1; print the effect, if any",
                "s11 GRU; parameter count; the same task",
                "s12 truncated BPTT: detach hidden state every k steps; the crash when you do not; the lag beyond k",
                "s13 padding and masks for variable length, in the small"],
        "failures": ["crashes: hidden state not detached between batches (real: backward through the graph a second time)",
                     "nolearn: exploding gradients to nan with no clipping",
                     "nolearn: vanilla RNN at long delay; LSTM at k shorter than the lag cannot learn the dependency",
                     "wrong: hidden state carried across shuffled batches: a stale state that does not crash",
                     "wrong: loss averaged over padding: a score that looks better with more padding"],
        "papers": ["Hochreiter and Schmidhuber 1997, Long short-term memory",
                   "Pascanu, Mikolov and Bengio 2013, On the difficulty of training recurrent neural networks"],
        "figures": ["RNN rolled and unrolled (TikZ)",
                    "the LSTM cell, each gate labelled (TikZ, our own drawing)",
                    "chart: gradient norm against lag at three spectral radii, log y",
                    "chart: delay-task accuracy against lag, RNN, GRU, LSTM"],
        "lab": "none",
        "data": "Generated delay tasks; data/language-models/one_course_sample.txt at character level (own corpus). CPU: probe "
                "4,100 sequences of length 32 a second for an LSTM of 107k parameters; a lag sweep in about 60 s. No "
                "download. CI: short delays only.",
        "problem": "The lag budget: with spectral radius rho, how far back can a gradient reach before falling below a "
                   "floor, and what does truncation cost in memory? Named result: the lag budget, ln(floor)/ln(rho) steps, "
                   "checked against measured gradients and the delay task's failure point.",
        "facts": ["Hochreiter and Schmidhuber 1997: the original cell has no forget gate; Gers, Schmidhuber and Cummins 2000 "
                  "introduced it (read both). A common confusion, so ledger rows for each",
                  "Pascanu et al.: the clipping algorithm and conditions on the spectral radius as printed",
                  "Cho et al. 2014 for the GRU; Jozefowicz, Zaremba and Sutskever 2015 for forget-gate bias; Elman 1990; Werbos 1990",
                  "PyTorch docs: nn.LSTM's gate equations at this version"],
    },
    {
        "slug": "19-the-attention-mechanism",
        "title": "The Attention Mechanism",
        "kind": "lesson, 16 pp",
        "hook": "A recurrent translator squeezes each sentence into one vector. As sentences grow, it falls apart: in the "
                "probe, reversing 24 symbols scored 23% by the bottleneck and 45% with one extra line of code, attention.",
        "sections": ["The bottleneck", "A soft lookup", "Queries, keys and values", "Scores: additive and dot product",
                     "Self-attention and cross-attention", "Multiple heads", "Masks for padding"],
        "defines": ["encoder-decoder model", "teacher forcing", "attention", "query", "key", "value", "attention weights",
                    "additive attention", "scaled dot-product attention", "self-attention", "cross-attention",
                    "multi-head attention", "padding mask", "permutation equivariance"],
        "uses": ["recurrent neural network, hidden state, embedding layer (ch. 18)", "gradient clipping (ch. 18)", "softmax (B2.7)",
                 "einsum (B1.8)", "dot product (B1.2)", "causal mask (B5.7, pointer; the size-of-a-dot-product proposition "
                 "that justifies sqrt(d) is B5.7's: here state the scale, measure that it matters, and point forward)",
                 "word vector (B5.2)"],
        "arc": ["s01 GRU encoder-decoder on sequence reversal, lengths to 8, 16, 24: exact-sequence accuracy against length "
                "(probe: 76%, 38%, 23%)",
                "s02 a soft lookup: a table of keys and values, a query, softmax over similarities, by hand on four numbers",
                "s03 attention in the decoder: context from the encoder states; the same task (probe: 93%, 71%, 45%)",
                "s04 print attention weights for one reversal; the anti-diagonal appears",
                "s05 additive score (Bahdanau) against dot product (Luong); equal or not on this task, printed",
                "s06 each token makes a query, what it is looking for, and a key, what it offers; the score of a pair is the "
                "dot product divided by sqrt(d). The wording is what Book 5 ch. 7 recalls, so keep it",
                "s07 self-attention as a function, by einsum; shapes printed; assert it equals "
                "F.scaled_dot_product_attention",
                "s08 permutation equivariance: proved and tested; no notion of order yet",
                "s09 cross-attention: queries from one sequence, keys and values from another",
                "s10 multi-head: split d into h, concatenate; parameter and cost counts; assert equal to nn.MultiheadAttention "
                "on copied weights",
                "s11 padding masks: the property that output must not change when more padding is added",
                "s12 cost as T grows, time and memory, O(T^2 d) (MEASURED); lab/attention.py"],
        "failures": ["wrong: softmax over the wrong axis: columns instead of rows, runs and trains, and worse",
                     "wrong: multi-head reshaped with view instead of transpose then view: heads mix tokens silently; a test "
                     "against a loop over heads finds it",
                     "wrong: padding mask omitted: results depend on padding length; the property test fires",
                     "crashes: mismatched d between query and key (real shape message)",
                     "nolearn or wrong: scale omitted at large d; measure at d=64 and a large d and report what happens "
                     "(the Book 5 pilot found the failure mild at d=64); leave the proposition to Book 5"],
        "papers": ["Bahdanau, Cho and Bengio 2014, Neural machine translation by jointly learning to align and translate",
                   "Luong, Pham and Manning 2015, Effective approaches to attention-based neural machine translation"],
        "figures": ["chart: exact-sequence accuracy against length, with and without attention",
                    "chart: attention weights heat map for a reversal",
                    "self and cross attention as data flows, query, key and value labelled (TikZ, matching the Book 5 pilot's "
                    "drawing style)",
                    "multi-head: splitting and joining shapes (TikZ)"],
        "lab": "lab/attention.py: scaled_dot_product(q, k, v, mask=None) -> (output, weights); "
               "MultiHeadAttention(d, heads) with forward(q, k, v, mask=None). Book 5 may use it from ch. 8 on, leaving "
               "lab/model.py's frozen CausalSelfAttention as it is.",
        "data": "Generated symbol sequences; no download. CPU: probe 10-33 s per run at 1,200 steps, d=64, batch 64 on one thread.",
        "problem": "The T^2 budget: memory and time of attention against length, width and heads, for a reader who asks "
                   "whether more heads cost more. Named result: the T^2 budget, with its surprise that the head count "
                   "leaves the score computation's cost unchanged at fixed d (checked by operation count and run).",
        "facts": ["Bahdanau et al.: additive form, their sentence-length result as printed; Luong et al.: score functions",
                  "Vaswani et al. 2017 section 3.2 for query, key and value and scaled dot-product attention",
                  "PyTorch docs: nn.MultiheadAttention's batch_first default is False (probe confirmed at 2.14); mask convention "
                  "of F.scaled_dot_product_attention (see the Book 5 pilot's dated box)",
                  "Graves 2013, Bahdanau's predecessors: only if a source supports the priority claim"],
    },
    {
        "slug": "20-the-encoder-decoder-transformer",
        "title": "The Encoder-Decoder Transformer",
        "kind": "lesson, 16 pp",
        "hook": "With nn.MultiheadAttention's default arguments a model trains, the loss falls, and it is attending across "
                "the batch instead of across the sentence. One keyword fixes it, and nothing warned us.",
        "sections": ["A toy language", "Adding position", "An encoder layer", "A decoder layer", "Training with teacher forcing",
                     "Free-running", "Checking against the library"],
        "defines": ["transformer", "feed-forward layer", "encoder layer", "decoder layer"],
        "uses": ["attention, multi-head attention, cross-attention, padding mask, teacher forcing, encoder-decoder model (ch. 19)",
                 "residual connection (ch. 17)", "layer normalisation (ch. 10)", "label smoothing (ch. 13)", "warmup (ch. 12)",
                 "causal mask, assert_causal (B5.7: the owner; two sentences and a pointer, and call lab/checks.py on the "
                 "decoder)", "learned position embedding (B5.9: the owner; here a learned vector per position, with a "
                 "pointer)", "post-normalisation, pre-normalisation, transformer block (B5.8: this chapter builds the paper's post-norm stack; pointer)",
                 "greedy decoding (B5.11, pointer: the words 'most likely token' are enough here)"],
        "arc": ["s01 the toy language generator (lab/toylang.py): 40 words, word-order and agreement rules, reordered clauses; "
                "print pairs",
                "s02 embeddings and self-attention alone from ch. 19, on the task; it cannot use order",
                "s03 a learned position vector: the change, the accuracy jump",
                "s04 feed-forward layer: on its own, parameters, why position-wise",
                "s05 encoder layer: attention + residual + norm, feed-forward + residual + norm; shapes",
                "s06 stack N; assert shapes; parameter count",
                "s07 decoder layer: masked self-attention, cross-attention, feed-forward",
                "s08 the causal check on the decoder (import assert_causal, with a wrapper for two inputs)",
                "s09 train with teacher forcing: Noam schedule from the paper, label smoothing; token accuracy",
                "s10 free-running decoding: the gap between teacher-forced accuracy and sequence accuracy",
                "s11 copy our weights to nn.Transformer: outputs equal to rounding, in both norm orders",
                "s12 the batch_first bug, on our model through nn.MultiheadAttention",
                "s13 sweep d and N within a minute each; a small table"],
        "failures": ["wrong: batch_first left at False: attends across the batch, trains, and scores poorly (a test: output for "
                     "one sequence must not depend on its batch-mates)",
                     "nolearn: no position information on an order-dependent task",
                     "wrong: inverted boolean mask convention (see the Book 5 pilot's box): may still train",
                     "wrong: high teacher-forced accuracy, low free-running accuracy: the metric that looks right",
                     "crashes: tgt mask of the wrong size (real message)"],
        "papers": ["Vaswani et al. 2017, Attention is all you need: this file covers the whole encoder-decoder, the "
                   "position-wise layer, the schedule and label smoothing. Book 5 ch. 7's file on the same paper owns the mask "
                   "and the footnote on scale; do not repeat them"],
        "figures": ["encoder and decoder stacks with cross-attention arrows, our own drawing (TikZ)",
                    "chart: teacher-forced against free-running accuracy against steps",
                    "chart: the Noam schedule at two d",
                    "chart: per-head cross-attention weights on one sentence"],
        "lab": "lab/toylang.py: make_pairs(n, seed, max_words=8, held_out=None) -> list[(src, tgt)], vocabularies and encode. "
               "lab/attention.py gains nothing; the transformer itself stays in this chapter's files, since Book 5 builds its own.",
        "data": "Generated toy language: no download, no licence question. CPU: probe 1,266 sequences of length 32 a second for 2+2 "
                "layers d=64 h=4; with length 10 and d=32 about five times that; a run in under 60 s.",
        "problem": "The free-running gap: why a decoder at 99% per token can be at 80% per sentence. Named result: the "
                   "free-running gap, the difference between token accuracy under teacher forcing and exact-sequence "
                   "accuracy, against the independence estimate p^T and the measured value.",
        "facts": ["Vaswani et al.: N=6, d=512, d_ff=2048, h=8, the schedule formula, label smoothing 0.1, as printed",
                  "PyTorch docs: nn.Transformer defaults (batch_first False, norm_first False), mask conventions",
                  "Xiong et al. 2020 on normalisation placement is B5.8's; only a pointer here"],
    },
    {
        "slug": "21-transfer-learning",
        "title": "Transfer Learning",
        "kind": "lesson, 15 pp",
        "hook": "A thousand satellite images and one minute of CPU. Training a ResNet from scratch reaches about 49% in the "
                "probe. The same network, starting from weights learned on photographs of quite other things, reaches about "
                "89%. Start from those weights at too high a learning rate and it falls to 36%.",
        "sections": ["Someone else's features", "Freezing", "Fine-tuning and learning-rate groups", "Frozen is not frozen",
                     "When it does not help", "A home-made source task"],
        "defines": ["transfer learning", "feature extraction", "freezing", "fine-tuning", "parameter group",
                    "negative transfer"],
        "uses": ["residual block (ch. 17)", "batch normalisation, running statistics, training mode (ch. 10)",
                 "weight decay, AdamW (ch. 11)", "logistic regression (B2.7)", "data leakage (B2.10)",
                 "fine-tuning for language models is B9.2's: pointer in the closing lines"],
        "arc": ["s01 ResNet-18 written by hand with torchvision's parameter names, using ch. 17's blocks; "
                "torch.load(weights_only=True), never an unpickle of untrusted code; all keys match (probe confirmed)",
                "s02 generated textures loaded from the zip, decoded in about 4 s (probe); samples; the split, fixed by seed",
                "s03 the ImageNet mean and std, and why the pretrained network needs them",
                "s04 feature extraction at 64x64, about 320 images a second (probe); cache the features under .lab-cache",
                "s05 logistic regression on features at 100 and 1,000 labels, with two baselines always beside it: linear on "
                "pixels and an untrained ResNet (probe: 31/47/78% at n=100, 31/59/87% at n=1,000)",
                "s06 a label curve at n = 30, 100, 300, 1,000, several seeds",
                "s07 freezing properly: requires_grad False and backbone in eval mode; a test that state_dict is unchanged",
                "s08 the BatchNorm bug: frozen weights, drifting running statistics, the test fails, the score moves",
                "s09 open the last block; parameter groups: head 1e-3, block 1e-4",
                "s10 open everything; head 1e-3, backbone 1e-4 (probe: 89% at n=1,000, 3 epochs, 61 s)",
                "s11 one learning rate of 1e-2 for everything (probe: 36%, worse than an untrained network with a linear head)",
                "s12 from scratch at the same budget (probe: 49%; and 41% at 8 epochs, so this baseline is noisy: several seeds)",
                "s13 the CI version with no download: a small_resnet trained for 30 s on digits classes 0-6, transferred to "
                "7-9 with few labels, against scratch; and a source trained on random labels as the negative-transfer "
                "control, reported whatever it shows",
                "s14 wrong preprocessing, one change: channels reversed or no normalisation, measured"],
        "failures": ["wrong: BatchNorm left in train mode inside a 'frozen' backbone: its statistics drift while no parameter "
                     "changes, and accuracy moves; a test that compares state_dicts before and after finds it",
                     "wrong: a preprocessing mismatch (no ImageNet mean and std, wrong channel order): runs, and scores lower "
                     "than it should",
                     "nolearn: one high learning rate for everything destroys the pretrained weights (probe: 36%, against 89% with groups)",
                     "crashes: load_state_dict key mismatch (real message), the good kind of failure",
                     "wrong: optimiser built with frozen parameters and then unfrozen: new ones not in it"],
        "figures": ["which parameters train at each stage: backbone frozen, last block open, all open (TikZ)",
                    "chart: test accuracy against number of labelled images: scratch, feature extraction, fine-tuning",
                    "generated textures samples, one per class (MIT; ledger row with Copernicus attribution)",
                    "chart: accuracy under the BatchNorm bug against the right run"],
        "lab": "none in lab; the ResNet-18 definition with torchvision's parameter names stays in this chapter",
        "data": "Generated textures (lab/images.py, seeded). No public weights. Formerly: ResNet-18 ImageNet weights "
                "(47 MB; needs the main session's approval, see data/deep-learning/LICENSES.md). Tests that need them are reference; "
                "CI uses s13. CPU: this answers the run file's worry: 64x64 forward is 3.6 ms an image, and a 3-epoch fine-tune of "
                "1,000 images is 60 s on one thread. If the weights are refused, drop to s13 and a source task trained in a "
                "step: a small_resnet on 8 generated textures classes in about 5 minutes, transferred to the other 2.",
        "problem": "The transfer break-even: from a measured table of accuracy against labelled images and cost per epoch, "
                   "decide when to transfer. Named result: the transfer break-even, the label count n* above which training "
                   "from scratch catches feature extraction within the budget, or the statement that it was not reached.",
        "facts": ["He et al. 2015 ResNet-18 layout; torchvision's published weights URL and its ImageNet top-1 from its docs",
                  "torchvision docs on pre-trained model licences (probe read: may have their own terms derived from the dataset)",
                  "generated textures: Helber et al. 2019, classes and counts (27,000 images), MIT licence, Copernicus Sentinel data terms",
                  "Yosinski et al. 2014, How transferable are features; Kornblith et al. 2019, Do better ImageNet models "
                  "transfer better; Raghu et al. 2019 Transfusion, if used for negative results",
                  "Dated box: what torchvision currently offers, and its weight enum's name; not needed in code here"],
    },
    {
        "slug": "22-project-a-small-translator-with-attention",
        "title": "Project: A Small Translator with Attention",
        "kind": "project, 20 pp",
        "hook": "Our translator scores 99% on test sentences. On test sentences that use a known word in a new role, its score "
                "falls hard, and the attention plots look just as good in both cases.",
        "sections": ["The goal and the acceptance test", "Stage 1: data and split", "Stage 2: GRU with attention",
                     "Stage 3: transformer", "Stage 4: plotting attention, and what it tells you", "Stage 5: breaking it",
                     "What a toy language does not prove"],
        "defines": ["attention alignment", "compositional split"],
        "uses": ["encoder-decoder model, attention, cross-attention, padding mask (ch. 19)", "transformer, encoder layer, decoder "
                 "layer (ch. 20)", "test-set contamination (B2.9, B2.10)", "greedy decoding (B5.11, pointer)"],
        "arc": ["s01 toy language pairs; duplicates removed across splits, because otherwise test is partly training data",
                "s02 random split, then a compositional split: combinations held out",
                "s03 GRU encoder-decoder with attention from ch. 19, scored",
                "s04 the transformer of ch. 20, scored; time per step (MEASURED)",
                "s05 attention plots for both; true alignment is known because we wrote the grammar",
                "s06 alignment accuracy as a number: how often the largest weight points at the right word",
                "s07 alignment against correctness: wrong outputs with fine plots, and right outputs with odd plots",
                "s08 the acceptance test: exact-sentence score on each split, plus a mutant test",
                "s09 a broken padding mask, a uniform attention, a shuffled source: each scored and plotted",
                "s10 where it fails: errors sorted by rule, what the model has and has not learned"],
        "failures": ["wrong: duplicates between train and test inflate the score",
                     "wrong: attention looks right and the output is wrong; plots are not evidence of correctness",
                     "wrong: padding mask missing: long sentences are fine and short ones change with padding",
                     "nolearn: attention replaced by uniform weights: the same length-dependent decay as the bottleneck",
                     "wrong: compositional failure: high score on random split, low on the held-out combinations"],
        "figures": ["pipeline with the two models and the two splits (TikZ)",
                    "chart: attention heat maps, GRU and transformer, one sentence with crossing order",
                    "chart: exact-sentence accuracy on both splits, for both models",
                    "chart: accuracy by rule, as a bar chart"],
        "lab": "imports lab/toylang.py, lab/attention.py",
        "data": "Generated toy language, no download. CPU: each model under 90 s; the whole in about 6 minutes. A project may "
                "exceed the 5-minute guide slightly, and the chapter says so.",
        "problem": "The compositional audit: from counts by rule and combination, compute how much of the random-split score is "
                   "memory and how much is rule. Named result: the compositional gap, random-split score minus held-out "
                   "combination score, with the seed spread, and a bound from duplicate rate.",
        "facts": ["Sutskever, Vinyals and Le 2014 and Cho et al. 2014 for sequence to sequence; Lake and Baroni 2018 SCAN for "
                  "compositional splits; Jain and Wallace 2019, Attention is not explanation; Wiegreffe and Pinter 2019, "
                  "Attention is not not explanation (read both; hold them to the same standard)"],
    },
]

# ---------------------------------------------------------------------------------------------------------------------
# Part IV: learning with fewer labels
# ---------------------------------------------------------------------------------------------------------------------
FEWER = [
    {
        "slug": "23-autoencoders-and-representations",
        "title": "Autoencoders and Representations",
        "kind": "lesson, 15 pp",
        "hook": "An autoencoder with a code as wide as its input reaches an almost perfect reconstruction. It has learned "
                "the identity, and its code is worth nothing. A far smaller code with a worse loss is worth more.",
        "sections": ["Compress and rebuild", "The linear case is PCA", "Non-linear codes", "Denoising",
                     "What a good representation means"],
        "defines": ["autoencoder", "bottleneck", "latent code", "reconstruction loss", "denoising autoencoder", "representation",
                    "self-supervised learning"],
        "uses": ["PCA (B2.20)", "SVD, low-rank approximation (B1.7)", "k-nearest neighbours (B2.11)", "logistic regression (B2.7)",
                 "squared error (B2.6)", "cross-entropy (B1.23)", "convolution (ch. 16)", "t-SNE (B2.20)",
                 "variational autoencoder (B12.3), sparse autoencoder (B17.6): pointers; do not define them",
                 "ELBO (B2.21, pointer)"],
        "arc": ["s01 an MLP autoencoder on Fashion-MNIST: 784 to 32 to 784; a reconstruction grid",
                "s02 a linear autoencoder and PCA on the same data: reconstruction error at the same k",
                "s03 the principal angles between subspaces, measured (Baldi and Hornik: the same subspace, not the same axes)",
                "s04 non-linear, k = 2, 8, 32, 128: reconstruction error against k, with PCA on the same chart",
                "s05 a code as wide as the input with linear layers: identity, loss near zero; a test shows it",
                "s06 use of the code: linear classifier and k-NN on code, against raw pixels and PCA",
                "s07 denoising: corrupt the input, score against the clean one; reconstruction grid",
                "s08 does denoising help the classifier on the code? Three seeds; report it",
                "s09 a convolutional autoencoder; transposed convolution, with checkerboard artefacts if they appear",
                "s10 interpolate between two codes: images printed; this is not yet a generator, pointer to B12.3",
                "s11 same score, different code: two runs with equal loss and different probe accuracy"],
        "failures": ["wrong: an overcomplete autoencoder with an excellent loss and a useless code",
                     "nolearn: a final ReLU or too-small range clips outputs, and part of the image cannot be reconstructed",
                     "wrong: evaluating denoising against the noisy target: the score looks good and means nothing",
                     "wrong: comparing two reconstructions at different input scale"],
        "figures": ["encoder, code, decoder with shapes (TikZ)",
                    "reconstruction grid at four k (generated, and the caption says so)",
                    "chart: reconstruction error against k, PCA and autoencoder",
                    "denoising grid",
                    "chart: probe accuracy on the code against k"],
        "lab": "none here; lab/probe.py comes in ch. 24",
        "data": "Fashion-MNIST; digits in CI. CPU: an MLP autoencoder at 60,000 images a second or so for 10 epochs under 15 s; "
                "the conv autoencoder under 60 s on 10,000 images.",
        "problem": "The PCA floor: from a table of singular values, compute what no linear autoencoder can beat, and how much a "
                   "non-linear one gets past it. Named result: the PCA floor, the sum of the discarded squared singular "
                   "values over n, with the measured linear autoencoder's excess over it.",
        "facts": ["Baldi and Hornik 1989: the statement on linear autoencoders and principal subspace",
                  "Hinton and Salakhutdinov 2006, Reducing the dimensionality of data; Vincent et al. 2008, denoising",
                  "Odena, Dumoulin and Olah 2016 on checkerboard artefacts, if shown; Bengio, Courville and Vincent 2013 on "
                  "representation learning"],
    },
    {
        "slug": "24-contrastive-learning",
        "title": "Contrastive Learning",
        "kind": "lesson, 16 pp",
        "hook": "A network with random weights, never trained, already scores about 64% through a linear probe on satellite "
                "images, twice what the pixels manage. Contrastive learning, with no labels at all, adds ten more points in "
                "about twenty seconds of CPU. The first number is the one a report should never leave out.",
        "sections": ["Pull together, push apart", "InfoNCE", "Temperature", "Augmentations define sameness", "Collapse",
                     "Measuring with a linear probe"],
        "defines": ["contrastive learning", "augmented view", "positive pair", "negative pair", "InfoNCE", "projection head",
                    "representation collapse", "linear probe"],
        "uses": ["self-supervised learning, representation, autoencoder (ch. 23)", "cross-entropy (B1.23)", "softmax (B2.7)",
                 "mutual information (B1.24)", "cosine similarity (B1.2)", "negative sampling (B5.2, pointer)", "data augmentation "
                 "(ch. 13)", "small_cnn (ch. 16)", "probes on model activations (B17.2, pointer)",
                 "temperature in other senses: B2.27 and B5.11, say which is meant"],
        "arc": ["s01 two augmented views of one generated shape image; cosine similarity between them, and against another image",
                "s02 a batch's similarity matrix, printed, by hand; the diagonal offset by N is what we want large",
                "s03 InfoNCE by hand as a cross-entropy over that matrix; assert against an explicit formula; its value at "
                "random embeddings, about ln(2N-1); the first-loss test",
                "s04 encoder and projection head; augmentations as functions; a first contrastive run on shapes (CI)",
                "s05 lab/probe.py: linear probe; the standardisation fitted on train only",
                "s06 baselines, always: pixels, untrained encoder. Then the run",
                "s07 generated textures at 32x32, 10,000 unlabelled images: the real run, 100 to 250 steps, batch 128 (probe: loss 4.84 to "
                "2.2; probe 65% to 74%, plateau from step 100 on; 48 s)",
                "s08 temperature sweep at 0.05, 0.2, 1.0, 5; a table of the probe",
                "s09 projection head: probe on the encoder's output and on the head's",
                "s10 which sameness: on shapes, three sets of augmentations (position only; plus colour jitter; plus shape-changing "
                "crop), and two probes, one for shape and one for colour: the invariance you ask for is the one you get",
                "s11 on generated textures, rotations and flips are honest sameness, as there is no up in a satellite image; on Fashion-MNIST "
                "or digits a rotation is not. One comparison",
                "s12 batch size 32 to 512: the ln(2N-1) ceiling, and effect on the probe",
                "s13 no negatives: the same code with the denominator removed; every output equal, and an excellent loss"],
        "failures": ["wrong: invariance you asked for: colour jitter removes colour, so a colour-defined task fails (shapes, "
                     "measured with two probes)",
                     "nolearn: no negatives: all outputs equal, and the loss is excellent (collapse)",
                     "wrong: comparing a self-supervised run with a weak baseline; the random-network baseline is often good "
                     "and must always be printed",
                     "nolearn: temperature far too high or too low; measure, and report which",
                     "wrong: probe fitted on the test set, or probing with the projection head's output"],
        "papers": ["van den Oord, Li and Vinyals 2018, Representation learning with contrastive predictive coding",
                   "Chen, Kornblith, Norouzi and Hinton 2020, A simple framework for contrastive learning"],
        "figures": ["two views, one encoder, the similarity matrix with its diagonal (TikZ)",
                    "chart: InfoNCE against step, with the ln(2N-1) ceiling",
                    "chart: probe accuracy against temperature",
                    "chart: two probes, shape and colour, under each augmentation set"],
        "lab": "lab/probe.py: linear_probe(train_x, train_y, test_x, test_y, steps=400, lr=0.01, weight_decay=1e-3) -> float, "
               "with a standardisation fitted on train only. Books 13, 14 and 17 may call it.",
        "data": "lab/images.py shapes (CI, no download); generated textures at 32x32 (probe: 16-to-128-channel CNN, about 680 images a second "
                "with augmentation and two views, 250 steps in 48 s). SimCLR's ImageNet scale is not reproduced. The supervised run "
                "on the same 1,000 labels (probe 77% in 34 s) must be printed beside the probe's 74%: on this data and at this "
                "scale self-supervision does not beat the labels at n=1,000.",
        "problem": "The ceiling: InfoNCE on N pairs cannot go past ln(2N-1) as an estimate, whatever the data's mutual "
                   "information. Named result: the log-K ceiling, measured on a planted pair whose mutual information is known "
                   "and larger than the ceiling, with batch sizes 16 to 512.",
        "facts": ["van den Oord et al.: the InfoNCE bound as printed; Poole et al. 2019 on variational bounds of MI",
                  "Chen et al.: augmentation study, projection head, temperature, batch-size results as printed; not reproduced",
                  "Wang and Isola 2020 on alignment and uniformity; Tschannen et al. 2020 on MI not being the whole explanation",
                  "He et al. 2020 MoCo as a pointer (queue of negatives)"],
    },
    {
        "slug": "25-non-contrastive-and-masked-learning",
        "title": "Non-Contrastive and Masked Learning",
        "kind": "lesson, 16 pp",
        "hook": "Ask two views of an image to map to the same vector and nothing else, and a constant is a perfect answer. Remove "
                "one detach from a working method and the loss improves, while the features fall below those of an untrained "
                "network. Nothing in the loss curve says so.",
        "sections": ["Learning without negatives", "A stop-gradient", "A momentum encoder", "Variance and redundancy terms",
                     "Masking", "Which should you pick?"],
        "defines": ["non-contrastive learning", "stop-gradient", "predictor head", "momentum encoder", "masked autoencoder",
                    "dimensional collapse"],
        "uses": ["InfoNCE, representation collapse, linear probe, projection head (ch. 24)", "detach (ch. 5)",
                 "exponential moving average (ch. 11)", "autoencoder (ch. 23)", "transformer, encoder layer (ch. 20)",
                 "vision transformer, patch (B13.20, pointer: one sentence, patches as tokens)",
                 "target network (B4.7, pointer: the same idea in RL)", "masked language model (B5.22, pointer)"],
        "arc": ["s01 the loss with no negatives; on paper the constant solution has the lowest loss",
                "s02 the collapse detector: standard deviation of the normalised output, against 1/sqrt(d); a test on planted cases",
                "s03 Siamese network, predictor head, stop-gradient: a run on generated textures at 32x32, 200-400 steps (probe: detector steady at "
                "0.78 to 0.94 of the spread value, probe 66-69%; 40-75 s)",
                "s04 remove the detach, with no BN on the projector's output (probe: loss -0.997, better than with the detach; detector "
                "0.78 to 0.26 and falling; probe 54%, below the untrained 65%)",
                "s05 the same with BN on the projector's output (probe: only a partial fall: detector 0.84, probe 58%). So BN hides "
                "part of it, and this one line decides how dramatic the failure looks: report both",
                "s06 run longer or remove the predictor, one change each, because the Chen and He paper's explanation is a hypothesis: "
                "test what can be tested and say what cannot",
                "s07 a momentum encoder: an EMA copy as the target (BYOL's change), first with tau 0.99; the detector and probe",
                "s08 the EMA from ch. 11; sweeping tau; what happens at 0 and 1",
                "s09 variance and covariance terms in place of the stop-gradient: VICReg's or Barlow Twins' loss in ten lines; dimensional "
                "collapse seen through the singular values of the embedding covariance",
                "s10 masking: patches as tokens (a sentence, with B13.20's pointer); a small encoder and decoder from ch. 20; "
                "reconstruction grid on Fashion-MNIST or generated textures",
                "s11 loss on masked patches only; the mask token; mask ratio sweep 25, 50, 75, 90%",
                "s12 the probe on MAE features (probe: untrained 62%, 64% after 600 steps at 66 s: barely above chance of noise). Print "
                "what you get with seeds, and say that this method's reported strength is at a scale we do not reach",
                "s13 a table: contrastive, non-contrastive, masked, each with its baselines and budget"],
        "failures": ["wrong: no stop-gradient: a better loss and features below an untrained network (probe confirmed, needs "
                     "the detector to see). With BN on the output it is milder; both are printed",
                     "nolearn: tau of 1 for the momentum encoder: the target never moves, so we only regress onto random targets; see what "
                     "the probe does (it may be not bad, which is itself a finding reported by BYOL's authors)",
                     "wrong: an excellent MAE reconstruction loss with features no better than the random baseline, if measured",
                     "wrong: a reconstruction loss over all patches and not only the masked ones: lower number, easier task",
                     "wrong: the collapse detector is fed before normalisation, so the output's scale hides what happened"],
        "papers": ["Grill et al. 2020, Bootstrap your own latent (BYOL)",
                   "Chen and He 2021, Exploring simple Siamese representation learning (SimSiam)",
                   "He, Chen, Xie, Li, Dollar and Girshick 2022, Masked autoencoders are scalable vision learners"],
        "figures": ["Siamese with predictor and stop-gradient, the blocked arrow in red (TikZ)",
                    "chart: output standard deviation against step, with and without stop-gradient, 1/sqrt(d) marked",
                    "masked images and reconstructions (generated, and the caption says so)",
                    "chart: probe accuracy against mask ratio"],
        "lab": "none",
        "data": "generated textures at 32x32, lab/images.py shapes in CI. CPU: 40 to 75 s per Siamese run; a three-layer patch transformer d=64 with "
                "patch 4 at about 1,100 images a second, 600 steps in 66 s. Reported ImageNet results are not reproduced. Here the "
                "honest claim is the collapse mechanism and the method's mechanics; the small-scale ranking (contrastive above the two others) "
                "may not hold at scale, so the text must not generalise it.",
        "problem": "The collapse detector: a normalised output has per-dimension standard deviation near 1/sqrt(d) when it is "
                   "spread out, and near 0 when collapsed. Derive it and set a threshold. Named result: the collapse detector, "
                   "its threshold, the detection time on the staged run, and the false alarms on a healthy one.",
        "facts": ["Grill et al.: architecture, EMA parameter, reported results as printed; Chen and He: the std measure and the "
                  "stop-gradient result, as printed; He et al.: 75% masking, loss on masked patches, as printed",
                  "Zbontar et al. 2021 Barlow Twins; Bardes, Ponce and LeCun 2022 VICReg; Caron et al. 2021 DINO; Jing et al. "
                  "2022 on dimensional collapse",
                  "Dated box: which self-supervised methods current public image models report, only with a primary source"],
    },
    {
        "slug": "26-project-self-supervised-features",
        "title": "Project: Self-Supervised Features",
        "kind": "project, 20 pp",
        "hook": "With no labels, a small network reaches about 74% on ten land-use classes. A random network reaches 64%, and "
                "plain supervised learning on 1,000 labels reaches 77%. So is the unlabelled training worth anything? The "
                "answer depends on how many labels you have, and we measure it.",
        "sections": ["The goal and the acceptance test", "Stage 1: baselines", "Stage 2: contrastive", "Stage 3: non-contrastive",
                     "Stage 4: the label curve", "What a small run does not prove"],
        "defines": [],
        "uses": ["linear probe, InfoNCE, projection head (ch. 24)", "stop-gradient (ch. 25)", "feature extraction, freezing (ch. 21)",
                 "data augmentation (ch. 13)", "small_resnet or small_cnn (ch. 16, 17)", "lab/probe.py"],
        "arc": ["s01 the design: 10,000 unlabelled, labelled subsets of 30, 100, 300, 1,000 and 3,000, 3,000 test, fixed by seed; "
                "the acceptance test is written first: every number comes with its baselines and seeds",
                "s02 baselines: linear on pixels, an untrained encoder through lab/probe.py",
                "s03 supervised from scratch at each label count, with augmentation (a run per label count and seed, under 40 s)",
                "s04 contrastive: one encoder trained once per seed; features cached under .lab-cache; the probe at every label count",
                "s05 non-contrastive from ch. 25, with the collapse detector running",
                "s06 masked autoencoder from ch. 25, or the statement that at this budget it barely passes the baseline",
                "s07 the label curve, with error bars",
                "s08 fine-tuning the contrastive encoder with the labels, against the probe (ch. 21's tools)",
                "s09 transfer from ch. 21 on the same split, for comparison: an ImageNet model is a kind of competitor here",
                "s10 mutant tests: a probe fit on test data must be flagged, and a collapse must be flagged by the detector"],
        "failures": ["wrong: a probe score without a baseline looks impressive",
                     "wrong: batch norm statistics from train mode during feature extraction",
                     "nolearn: a collapse, caught by the detector of ch. 25 before spending the run",
                     "wrong: tuning augmentation on the test set"],
        "figures": ["the experimental design: unlabelled pool, labelled subset, test (TikZ)",
                    "chart: probe accuracy against number of labels, one line per method, error bars",
                    "chart: a 2-D map of features, labelled after the fact (t-SNE with B2.20's warning)",
                    "chart: probe accuracy against training time"],
        "lab": "imports lab/probe.py, lab/images.py, lab/nets.py",
        "data": "Generated textures at 32x32 (seeded). CPU: each pretraining under 90 s, three seeds and three methods is about 15 minutes "
                "once, then cached; probes in about 1 s each. Longer than the chapter guide, and the chapter says why. CI tests: shapes "
                "at very small scale, properties only. Results in the probe suggest self-supervision wins only at few labels; "
                "whatever the curve shows is the chapter's result.",
        "problem": "The label break-even: from the label curve, decide how many labels make self-supervised pretraining not worth "
                   "its compute. Named result: the label break-even, the labels where the supervised run catches the "
                   "self-supervised probe, with its interval across seeds.",
        "facts": ["Linear evaluation protocol as described in Chen et al. 2020 and earlier; Kolesnikov, Zhai and Beyer 2019 "
                  "on revisiting self-supervised learning",
                  "Random-network features: Saxe et al. 2011, On random weights and unsupervised feature learning"],
    },
]

# ---------------------------------------------------------------------------------------------------------------------
# Part V: why deep learning works
# ---------------------------------------------------------------------------------------------------------------------
WHY = [
    {
        "slug": "27-the-generalisation-puzzle",
        "title": "The Generalisation Puzzle",
        "kind": "lesson, 16 pp",
        "hook": "The same network, the same code. On real labels it reaches 100% and generalises. On random labels it also "
                "reaches 100%, on a similar schedule, and generalises not at all. So capacity cannot be what separates them.",
        "sections": ["Fitting noise", "What the classical bounds say here", "Regularisation is not the answer",
                     "A second descent", "Why the peak is at the threshold", "What this does not explain"],
        "defines": ["memorisation", "Rademacher complexity", "interpolating model", "random features model", "interpolation threshold",
                    "double descent", "benign overfitting"],
        "uses": ["PAC bound, VC dimension, uniform convergence (B2.28)", "bias-variance, regularisation (B2.8)", "SVD (B1.7)",
                 "least squares, projection, pseudo-inverse (B1.5, B1.7)", "train and test sets (B2.5)",
                 "dropout, data augmentation (ch. 13)", "weight decay (ch. 11)", "small_cnn (ch. 16)"],
        "arc": ["s01 a CNN on 2,000 Fashion-MNIST images, true labels: epochs to 100%, test score (probe: 60 epochs, 84%)",
                "s02 50% random labels (probe: 75 epochs, 51%), 100% random: test at chance, no error, no warning",
                "s03 test error against noise fraction, with train at 100% throughout",
                "s04 the VC-style bound for this network from B2.28, a number greater than 1 by far: vacuous",
                "s05 empirical Rademacher complexity estimated by fitting random signs: about 1",
                "s06 turn off and on dropout, weight decay and augmentation at true and random labels; what each does",
                "s07 random ReLU features plus minimum-norm least squares, n=1,000: the test curve as k grows, by SVD "
                "in seconds. Probe: test error 22% at k=200, 89% at k=1,000, 22% at k=4,000 on clean labels, with the peak at k=n",
                "s08 the coefficient norm and smallest singular value against k: the peak is a conditioning event; check "
                "the claim by removing small singular values (ridge) and seeing the peak go",
                "s09 the same at a second n and with noise: the peak moves with n and is higher with noise",
                "s10 the bias-variance decomposition at each k, by resampling: which term peaks",
                "s11 does the second descent beat the first minimum? Clean labels: about tie in the probe; noisy: no. Say so",
                "s12 the same for a trained network: leave it to ch. 30, and say that it is weaker there"],
        "failures": ["wrong: a validation score on the training split reads as 100% generalisation",
                     "wrong: an unconverged training run can produce a fake bump or hide a real one: stop by loss rather than steps",
                     "crashes: torch.linalg.solve at the threshold on a singular system (use lstsq; print the real error, if any)",
                     "wrong: 'the model has more parameters, so it must overfit': the rule fails right here, twice"],
        "papers": ["Zhang, Bengio, Hardt, Recht and Vinyals 2017, Understanding deep learning requires rethinking generalization",
                   "Belkin, Hsu, Ma and Mandal 2019, Reconciling modern machine-learning practice and the classical bias-variance trade-off"],
        "figures": ["chart: training curves, true and random labels",
                    "chart: test error against noise fraction",
                    "chart: double descent of random features, test error and norm, log x, with the line at k=n",
                    "chart: bias and variance against k",
                    "chart: smallest singular value against k"],
        "lab": "none",
        "data": "Fashion-MNIST; digits in CI (n=500, closed form, under 5 s). CPU: probe: a CNN of 207k parameters on 2,000 images "
                "fits in 32-42 s; random features over 14 values of k in 14 s including n=1,000 SVDs.",
        "problem": "The vacuous bound: compute the VC-style bound and Rademacher bound for three real networks at the sizes in "
                   "this chapter, against the measured gap. Named result: the vacuous bound, the ratio of bound to measured gap, "
                   "and the sample size that would make the bound non-trivial.",
        "facts": ["Zhang et al.: the experiments and quantities as printed; the ICLR 2017 version against arXiv:1611.03530",
                  "Belkin et al.: the figure, PNAS 2019, what they did and on which data",
                  "Hastie, Montanari, Rosset and Tibshirani 2022; Bartlett et al. 2020 Benign overfitting; Nagarajan and Kolter "
                  "2019 on uniform convergence; Rahimi and Recht 2007 for random features",
                  "Bartlett et al. 2019 for VC bounds of ReLU networks, exact form as printed, if a formula is computed"],
    },
    {
        "slug": "28-landscapes-and-implicit-bias",
        "title": "Landscapes and Implicit Bias",
        "kind": "lesson, 16 pp",
        "hook": "We rescale one layer's weights up by a thousand and the next layer's down by a thousand. The network computes "
                "exactly the same function, and its sharpness has changed by a factor of about a million.",
        "sections": ["Slices of a loss", "Curvature in practice", "The edge of stability", "Flat and sharp: the debate",
                     "The bias of gradient descent", "What we can and cannot say"],
        "defines": ["loss landscape", "sharpness", "flat minimum", "filter normalisation", "edge of stability", "implicit bias",
                    "mode connectivity"],
        "uses": ["Hessian, Hessian-vector product, curvature, saddle point (B1.14; ch. 5 showed it in PyTorch)", "power iteration, eigenvalue (B1.6)", "least squares, pseudo-inverse (B1.5, B1.7)", "SVM, margin (B2.11)",
                 "interpolating model (ch. 27)", "residual connection (ch. 17)", "batch size (B1.26)"],
        "arc": ["s01 linear path from start to final weights on a small network on the digits: loss along the line",
                "s02 a 2-D slice with random directions; filter normalisation; a contour plot, small network",
                "s03 with and without skip connections, the slice as far as this scale shows anything",
                "s04 top Hessian eigenvalue by power iteration on Hessian-vector products; test on a known quadratic",
                "s05 full-batch gradient descent on a small MLP at two learning rates: top eigenvalue climbs towards 2/eta "
                "and hovers there; the loss falls non-monotonically; run a second learning rate before stating this",
                "s06 large batch and small batch on one problem, several seeds: sharpness and test score",
                "s07 Dinh's rescaling: same function asserted to rounding, sharpness changes as alpha^2, a theorem and a test",
                "s08 a scale-free measure (filter normalisation again); does the correlation survive? Print it",
                "s09 least squares with more unknowns than data, GD from zero: arrives at the minimum-norm solution, against "
                "the pseudo-inverse; proposition with its proof",
                "s10 from a non-zero start: it does not; the bias is in the algorithm together with its start",
                "s11 logistic regression on separable data: the direction of w drifts to the max-margin SVM direction, "
                "slowly; print the angle against log t",
                "s12 two solutions connected by a low-loss curve (one small fit, Garipov or Draxler), as far as the run shows"],
        "failures": ["wrong: reading sharpness without fixing the parameterisation: the same function, any sharpness you like",
                     "wrong: 2-D slices at random directions show a bowl even when the Hessian has many negative directions; "
                     "print its top negative eigenvalue beside the picture",
                     "wrong: the power iteration on the wrong sign: returns the largest magnitude, which may be negative",
                     "nolearn: a learning rate above 2/lambda from the start diverges, at a small quadratic and a network"],
        "papers": ["Dinh, Pascanu, Bengio and Bengio 2017, Sharp minima can generalize for deep nets",
                   "Soudry, Hoffer, Nacson, Gunasekar and Srebro 2018, The implicit bias of gradient descent on separable data"],
        "figures": ["chart: the 1-D interpolation curve",
                    "chart: a 2-D contour of the loss (CSV grid)",
                    "chart: top eigenvalue against step, with 2/eta at two learning rates",
                    "chart: angle to the max-margin direction against log t"],
        "lab": "none",
        "data": "scikit-learn digits and generated points only, so the whole chapter stays in CI with no download. CPU: Hessian-vector "
                "products on 5,000 parameters in milliseconds; a full-batch run of 5,000 steps in under 30 s.",
        "problem": "The edge: a quadratic under gradient descent, then a small network. Named result: the edge of stability, "
                   "lambda_max about 2/eta, derived on a quadratic and measured at two learning rates, together with the "
                   "alpha^2 rescaling that shows why that number alone cannot measure generalisation.",
        "facts": ["Keskar et al. 2017 (large-batch sharp minima): the claim and setup as printed; Dinh et al.: the rescaling",
                  "Soudry et al.: the theorem and the 1/log t rate as printed; Gunasekar et al. 2017 for matrix factorisation",
                  "Li et al. 2018 filter normalisation; Goodfellow, Vinyals and Saxe 2015 linear interpolation",
                  "Cohen et al. 2021, Gradient descent on neural networks typically occurs at the edge of stability; Hochreiter and "
                  "Schmidhuber 1997 on flat minima; Garipov et al. 2018, Draxler et al. 2018; Jiang et al. 2020, Fantastic "
                  "generalization measures"],
    },
    {
        "slug": "29-infinite-width-and-feature-learning",
        "title": "Infinite Width and Feature Learning",
        "kind": "lesson, 16 pp",
        "hook": "As a network gets wider, its training can be predicted by a kernel fixed before training starts. That theory is "
                "exact in its limit, and we can watch it fit a wide network to several digits and miss a narrow one that does better.",
        "sections": ["The kernel of a network", "It stops moving as width grows", "The linearised model",
                     "Laziness has a dial", "Where the theory stops matching practice"],
        "defines": ["neural tangent kernel", "linearised model", "lazy training", "NTK parameterisation", "feature learning"],
        "uses": ["kernel, kernel regression (B2.11)", "Gaussian process (B2.26)", "Jacobian (B1.13)", "Taylor expansion (B1.14)",
                 "eigenvalues (B1.6)", "vmap (ch. 3) or torch.func", "interpolating model (ch. 27)", "linear probe (ch. 24)"],
        "arc": ["s01 the kernel on a few 1-D points: Theta(x, x') as the dot product of two parameter gradients, by hand",
                "s02 with torch.func or jax.jacrev: the matrix on 30 points; compute memory first",
                "s03 two random starts, width 16 and width 4096: variation between starts falls with width",
                "s04 kernel at start against kernel after training: relative change against width, log-log; test the slope at a "
                "second dataset before quoting one",
                "s05 the wrong scale: standard parameterisation grows with width; NTK parameterisation fixes it, printed",
                "s06 the linearised model: f0 + J (w - w0); train it by gradient descent; overlay with the real network",
                "s07 gap between the two against width",
                "s08 kernel regression in closed form on the digits subset: its test score against the trained network",
                "s09 the closed-form ReLU NTK for 2 layers, compared with the empirical one at large width",
                "s10 Chizat's scale alpha: f = alpha (net(w) - net(w0)), large alpha: lazy at any width. Sweep alpha, width fixed",
                "s11 test score against alpha: the finite-width advantage, if there is one here. Print it, with seeds",
                "s12 what moved: first-layer filter pictures or a kernel-target alignment, for lazy and rich runs"],
        "failures": ["wrong: comparing kernels under the standard parameterisation: looks like it diverges, and it is a scale",
                     "nolearn: a learning rate that is stable for a narrow network diverges at a wide one; scale it by the "
                     "kernel's largest eigenvalue",
                     "crashes: a full Jacobian on too many points at too large a width, sized first and capped at the 1.5 GB "
                     "limit; print the planned size, not a machine kill",
                     "wrong: one seed reads as a law; a slope of a log-log fit from one start is noise"],
        "papers": ["Jacot, Gabriel and Hongler 2018, Neural tangent kernel",
                   "Chizat, Oyallon and Bach 2019, On lazy training in differentiable programming"],
        "figures": ["chart: kernel change against width, log-log, two datasets",
                    "chart: real against linearised output on 1-D data, at two widths",
                    "chart: test accuracy against alpha",
                    "a schematic: a tangent plane at the start and a path that leaves it (TikZ)"],
        "lab": "none",
        "data": "Generated 1-D points; digits subset of up to 500. All in CI, no download. CPU: a Jacobian on 100 points at width "
                "1024 and 3 layers is about 200 MB, so compute size first (at most 1.5 GB); kernel regression under 1 s.",
        "problem": "How lazy is lazy? For a two-layer network, derive the scale of the kernel's change with width and alpha. Named "
                   "result: the laziness ratio, relative kernel change, with its measured dependence on width and alpha, and the "
                   "width at which it falls below 1%.",
        "facts": ["Jacot et al.: the two theorems as printed (conditions, parameterisation)",
                  "Chizat et al.: the scale argument, and what they say about performance",
                  "Lee et al. 2019, Wide neural networks of any depth evolve as linear models; Arora et al. 2019 for exact "
                  "computation; Yang and Hu 2021, Feature learning in infinite-width networks; Mei, Montanari and Nguyen 2018 "
                  "for mean field, pointer only"],
    },
    {
        "slug": "30-project-reproduce-double-descent",
        "title": "Project: Reproduce Double Descent",
        "kind": "project, 20 pp",
        "hook": "In one small sweep the classic curve appears in seconds. In the small network we expected to show it, test "
                "error simply goes down, and only the test loss has a peak. This project works out what the curve needs.",
        "sections": ["The goal and the acceptance test", "Stage 1: the exact case", "Stage 2: a network, the honest first try",
                     "Stage 3: what brings the peak out", "Stage 4: noise, length and data", "What the sweep does not prove"],
        "defines": ["model-wise double descent", "epoch-wise double descent", "sample-wise non-monotonicity"],
        "uses": ["double descent, interpolation threshold, random features model (ch. 27)", "implicit bias, minimum-norm solution "
                 "(ch. 28)", "squared error (B2.6)", "cross-entropy (B1.23)", "Adam (ch. 11)", "lazy training (ch. 29)"],
        "arc": ["s01 random ReLU features, closed form, n=1,000: the curve at noise 0 and 0.15; peak at k=n (probe: k=1,000, in "
                "14 s for 14 widths)",
                "s02 a second n: the peak moves to the new n; this is the mutant test for the reasoning (a peak that did not move "
                "would be an artefact)",
                "s03 a two-layer MLP, cross-entropy, Adam, 4,000 full-batch steps, widths 2 to 1,600, 15% noise. Probe: test error "
                "falls monotonically from 38% to 28%, test loss has a peak at the width where training first interpolates "
                "(about w=15). Print this as the honest first try",
                "s04 same MLP with squared error on one-hot targets: threshold moves to params about n x K, a bump in test error "
                "and in test squared error at w about 50 in the single-seed probe (0.40 to 0.42 and back, then 0.33 at w=200). "
                "Weak: use at least 5 seeds with error bars (the sweep is about 2 minutes per seed if capped at w=200)",
                "s05 training length: stop at 500, 2,000, 6,000 steps; the bump's dependence; epoch-wise curves at the threshold",
                "s06 noise 0, 15%, 30%: how the bump grows",
                "s07 optimiser and regularisation: small weight decay should cut the peak; measured",
                "s08 sample-wise: fix the width, grow n through the threshold, and test error can get worse with more data",
                "s09 a small CNN width sweep on 14x14 images, capped to fit in minutes: at this scale does anything show? Whatever "
                "prints goes in the chapter, with the note that Nakkiran et al.'s ResNet runs are not reproduced",
                "s10 the acceptance test: closed-form peak within 5% of k=n at two n; ridge removes it (mutant); network bump "
                "greater than its seed spread only if that really holds, otherwise the test states the weaker result"],
        "failures": ["wrong: unconverged runs near the threshold give a fake or missing peak; stop by loss, and print the train loss",
                     "nolearn: full-batch Adam at too high a learning rate at large width",
                     "wrong: the curve is in the loss and not in the error, or the reverse: always print both",
                     "wrong: one seed reads as a peak",
                     "wrong: the x-axis in width rather than parameters hides where the threshold is, and the threshold differs "
                     "by loss: n for cross-entropy interpolation in the probe, about n x K for squared error"],
        "figures": ["chart: closed-form curve, two n, line at k=n, log x",
                    "chart: MLP test error and test loss against parameters, cross-entropy, with the first try's flat error",
                    "chart: MLP with squared error, seeds as error bars",
                    "chart: heat map of test error, width against training length (epoch-wise and model-wise together)",
                    "chart: test error against n at fixed width"],
        "lab": "none",
        "data": "Fashion-MNIST at 14x14, n=1,000, label noise generated. Digits in CI (closed form, n=500). CPU: probe 3-90 s per "
                "width for the MLP, with 88 s at w=1,600. Cap w at about 400 except one run; a CNN sweep at 16x16 is under 2 "
                "minutes per width if w is small. Say plainly that this project takes about 15 minutes in all, longer than the "
                "chapter guide, and why.",
        "problem": "The threshold rule: where should the peak be, for a given n, K and loss? Named result: the sample-wise paradox: "
                   "at fixed width, the range of n over which more data makes test error worse, predicted from p about n x K "
                   "and measured.",
        "facts": ["Nakkiran et al. 2020, Deep double descent: their setup (ResNet18, Adam, 15% label noise, 4,000 epochs), as "
                  "printed; not reproduced at their scale",
                  "Belkin et al. 2019, section on fully connected networks: square loss, n, the threshold at n x K, as printed; "
                  "our probe's agreement is measured, so cite it only after the run",
                  "Advani, Saxe and Sompolinsky 2020; Geiger et al. 2019 on the jamming transition; Somepalli et al. 2022, if used"],
    },
]

PARTS = [
    ("part.dl.tools", TOOLS),
    ("part.dl.training", TRAINING),
    ("part.dl.architectures", ARCHITECTURES),
    ("part.dl.fewer", FEWER),
    ("part.dl.why", WHY),
]
