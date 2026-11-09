# 3. JAX as the Other Way --- brief and source ledger

## Brief

- **Kind.** lesson, 16 pp
- **Hook.** A print statement inside a JAX training step prints once and then never again, while training carries on: the function that runs is no longer the one you wrote.
- **Sections.** Pure functions; grad; jit, and what it does to your Python; vmap; Randomness as an argument; The same model in both frameworks.
- **Defines.** pure function; jit compilation; function transformation; PRNG key.
- **Uses (defined elsewhere).** gradient (B1.11); computation graph (B1.12); Jacobian (B1.13); minibatch (B1.26); tracing (of programs), XLA, computation capture (B7.15-16, reserved: recall in a sentence, then point); TPU (B7.4, reserved).
- **Listing arc.** s01 a loss as a pure function of (params, x, y), params as a dict of arrays; jnp feels like numpy; s02 arrays are immutable: the crash, then x.at[0].set(1.0); s03 jax.grad of the loss; value_and_grad; gradients have the shape of the params pytree; s04 check it by finite differences (recall of B1.15), minding float32; s05 a whole SGD step as a pure function: params in, params out; s06 jit: first call against later calls (MEASURED), and the print that runs once; s07 what jit sees: inspect with jax.make_jaxpr, then the tracer-if crash and jnp.where; s08 static arguments: a new shape recompiles; count compilations with a side-effect counter; s09 vmap: per-example loss and per-example gradients in one line, against a Python loop (MEASURED); s10 randomness: key, split; reuse a key and every dropout mask matches; s11 a two-layer MLP in JAX on the digits; s12 the same MLP in PyTorch with the same initial weights copied across and the same batches: the two gradients and loss curves agree within float32 rounding; s13 throughput of one step in both frameworks, one thread (MEASURED); a ratio with a range, and no verdict on which is faster in general
- **Staged failures.** wrong: side effects inside jit run once at trace time (print, list append, global counter); wrong: reusing a PRNG key gives correlated noise; show the two masks equal; crashes: if x > 0 under jit (real TracerBoolConversionError); crashes: x[0] = 1 (real TypeError: JAX arrays are immutable); wrong: a Python float captured as a global is baked in at trace time, so changing the learning rate changes nothing until a recompile
- **Figures.** what grad, jit and vmap each take and return, function to function (TikZ); chart: per-step time for the first 20 calls under jit, the first one standing out (laptop); chart: JAX and PyTorch loss curves on the same weights and batches, overlaid, and their gap
- **Lab components.** none
- **Data.** scikit-learn digits (bundled, no download). CPU: under 10 s per step. Trap, tested on this machine: OMP_NUM_THREADS and the XLA thread flags do NOT hold JAX to one core (68 threads, CPU time 4-5 times wall time); os.sched_setaffinity before importing jax, or taskset, does (5 threads, ratio 1.0). Every JAX step and test starts with os.sched_setaffinity(0, {min(os.sched_getaffinity(0))}). Print a line in the chapter that says why, because a reader's timings otherwise use all their cores.
- **Weekend problem.** Two frameworks disagree: a team's torch and JAX ports differ at step 500. Separate what float32 rounding allows from a real bug, from order of operations to accumulated drift. Named result: the same-gradient tolerance, a measured bound on the gap that rounding alone explains.
- **Facts to verify.** JAX docs at the pinned 0.6.2: Common Gotchas (pure functions, in-place updates, random numbers), default dtype float32 unless jax_enable_x64; JAX paper or repository as a citation (Bradbury et al., software citation); Dated box: how JAX's CPU backend uses threads at this version; only what the docs state, plus our measurement

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Never reuse keys; split is deterministic and gives independent streams in the pseudorandom sense; a key is an array with a special dtype | JAX docs, Pseudorandom numbers | https://docs.jax.dev/en/latest/random-numbers.html | 2026-11-05 | "The rule of thumb is: never reuse keys (unless you want identical outputs)."; "jax.random.split() is a deterministic function that converts one key into several independent (in the pseudorandomness sense) keys." | section 3.5 |
| F2 | print runs only during tracing; traced values affect control flow only through static attributes; static arguments recompile for each new value | JAX docs, Just-in-time compilation | https://docs.jax.dev/en/latest/jit-compilation.html | 2026-11-05 | "any print() calls will only happen during tracing, and will not appear in the jaxpr"; "can only affect control flow via their static attributes: such as shape or dtype" | section 3.3 |
| F3 | vmap generates the vectorised form; transformations compose | JAX docs, Automatic vectorization | https://docs.jax.dev/en/latest/automatic-vectorization.html | 2026-11-05 | "the jax.vmap() transformation is designed to generate such a vectorized implementation of a function automatically"; "designed to be composable" | section 3.4 |
| F4 | Tracers stand in for arrays; jaxpr is a representation of a functional program | JAX docs, Key concepts | https://docs.jax.dev/en/latest/key-concepts.html | 2026-11-05 | "Tracers are abstract stand-ins for array objects"; "A jaxpr (short for JAX exPRession) is a simple representation of a functional program" | section 3.3 |
| F5 | TracerBoolConversionError and the jnp.where fix | JAX docs, Errors | https://docs.jax.dev/en/latest/errors.html | 2026-11-05 | "occurs when a traced value in JAX is used in a context where a boolean value is expected" | section 3.3 |
| F6 | Transformations need pure functions; single precision by default, jax_enable_x64; x.at[idx].set(y) | JAX docs, Common Gotchas | https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html | 2026-11-05 | "are designed to work only on Python functions that are functionally pure"; "JAX by default enforces single-precision numbers" | section 3.1 |
| F7 | Asynchronous dispatch; block_until_ready for timing | JAX docs, Asynchronous dispatch | https://docs.jax.dev/en/latest/async_dispatch.html | 2026-11-05 | "JAX does not wait for the operation to complete before returning control to the Python program."; "the best choice when writing microbenchmarks" | section 3.3 |
| F8 | Citation of JAX and its description; XLA as its compiler | JAX repository | https://github.com/jax-ml/jax | 2026-11-05 | "JAX uses XLA to compile and scale your NumPy programs"; software citation jax2018github | sources, section 3.3 |
| F9 | The FAQ and dispatch pages name no CPU-thread setting; the rest is our own measurement (bench_cpu_threads.py) at jax 0.6.2 | JAX docs, FAQ and our run | https://docs.jax.dev/en/latest/faq.html | 2026-11-05 | No sentence on CPU threads in the FAQ; measured_cpu_threads.csv | dat:dl:jax-as-the-other-way:threads |

JAX's pages for pinned 0.6.2 return 404 under /en/v0.6.2/; the ledger reads the latest pages, and each behaviour is run at 0.6.2 in a step.

## Changed from the brief

- Step numbers moved by one (s07 side effects is its own file, s08 jaxpr, s09 recompile, s10 vmap, s11 keys, s12 MLP, s13 ports, s14 throughput).
- The brief's "correlated noise" from a reused key is stronger than expected: equal masks exactly, and a normal and uniform from one key correlate 0.977 (exercise 7).
- jit changes the last float32 digits of a result: w = 2.0000565 without, 2.0000563 with. Not in the brief, printed.
- The tolerance problem: float64 clean gap 9e-16 against bugs 4e-6 upwards, so the method is "run in float64 first". A learning rate off by 1e-5 passes the float32 tolerance. Brief expected only a bound.
- "Which is faster" stays near even, and the order swaps between runs. No verdict, as the brief asked.
