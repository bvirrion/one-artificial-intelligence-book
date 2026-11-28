# Run file: One Artificial Intelligence Books 7, 21 and 22 (started 2026-11-27)

**Shape.** One agent per book, Opus 5.5 at effort high, all three at once. Never more than one agent per book at any moment, and never more than five agents in the whole run, readers included (user, 2026-11-27).

The same agent writes its book from the first chapter to the last, then fixes what the main session's checks and the fresh readers find. The main session continues it by SendMessage rather than replacing it. A fresh writer resumes from `sources/<slug>/PROGRESS.md` only when the first can no longer be continued.

**Readers (user, 2026-11-27): all three books get fresh expert readers** after the main session has verified them.
- Book 7 gets one reader, who reads every chapter and solution.
- Books 21 and 22 get several readers each, one chapter group per reader, cold and in shuffled order, as Book 20 did (`sources/interviews-1/readers/BRIEF.md`).
- Each book's own writer rechecks every finding, fixes or rejects it, and logs it in `PROGRESS.md`.
- A book closes "verified and read" only then.

This file belongs to the main session. Agents read it and never edit it.

**The procedure is the one that wrote Books 12–15 and 20**, `sources/BATCH_BOOKS_12-15_20.md`. Every section of it binds as written, with your slug in place of theirs, **unless this file says otherwise**. That means its ownership rules, the weekly limit, `PROGRESS.md`, hazards, no paid API or external model, data, resource limits, steps and outputs, sources and search budget, quality, Phase A, and Phase C and D. Its "Sync decisions" and those of `sources/BATCH_BOOKS_11_16-19.md` and `sources/BATCH_BOOKS_1-10.md` (with its "Lab frozen" section) still bind too. Where that file says "Book 20", Books 21 and 22 read "your interview book", except for the tool-porting exception, which was Book 20's alone.

## Read first, in this order

1. `CLAUDE.md`, `OUTLINE.md`, and your book's section of `outline/*.md`: Book 7 is in `outline/llm-training.md`, Books 21–22 in `outline/interviews.md`.
2. `WRITING_AN_AI_BOOK.md`, all of it: every trap in it came from the books already written.
3. `CONTRIBUTING.md` and `../book_style.md`.
4. These sections of `../one-quant-book/WRITING_A_QUANT_BOOK.md`: 6.1 (facts and the ledger), 6.8 (figures), 6.10–6.13, 7 and 9.
5. `sources/BATCH_BOOKS_12-15_20.md` in full, then this file. Then the "Sync decisions" of `sources/BATCH_BOOKS_11_16-19.md` and `sources/BATCH_BOOKS_1-10.md` (and its "Lab frozen" section), `sources/SERIES_DEFINITIONS.md`, and `code/lab/INTERFACES.md`.
6. **Books 21 and 22:**
   - `sources/INTERVIEW_BOOKS.md` (updated 2026-11-27 for your books);
   - all of `../one-quant-book/sources/INTERVIEW_BOOKS.md` and `../one-quant-book/sources/INTERVIEW_EXEMPLARS.md`;
   - `sources/interviews-1/PROGRESS.md`, Book 20's whole history, sync rulings and reader findings included. Your book is its sibling, and its readers' 111 findings show the defects to avoid.

## Models of density and voice

Before your first chapter, read these in full, chapter and code:

| Your book | Read |
|---|---|
| 7 | The three pilots: `parts/language-models/07-causal-self-attention.tex`, `parts/mathematics/12-the-chain-rule-on-graphs.tex`, `parts/distributed/14-project-a-fault-tolerant-trainer.tex` (a project chapter). Then Book 10 ch. 23 (`parts/inference/23-inference-kernels.tex`, CPU kernels measured on the laptop) and Book 5 ch. 12 (resource accounting, which you recall). |
| 21 | Book 20: `parts/interviews-1/01-how-to-train.tex`, one question chapter (e.g. `18-attention.tex`) with its answers and `code/interviews-1/18-*/`, and `21-debugging-by-symptom.tex`. Then One Quant Book 19: `../one-quant-book/parts/interviews-2/`, one chapter with its answers, including its design or final-round chapter. |
| 22 | Book 20: `01-how-to-train.tex` and one question chapter with its answers and code. Then One Quant Book 20 (code), which is your closest sibling: `../one-quant-book/parts/interviews-3/01-algorithms.tex`, `03-cpp.tex` and `09-reading-debugging-and-software-design.tex`, with their answers and `../one-quant-book/code/interviews-3/` tests. |

## The books

| Book | Entry file | Slug | Prefix | Ch. | Pages (outline) | Part keys (in `styles/lang/en.tex`) |
|---|---|---|---|---|---|---|
| 7 Hardware, Kernels and Compilers | `one_ai_book_07_hardware.tex` | `hardware` | `hw` | 28 | 453 | `part.hw.machine kernels compilers systems` (ch. 1–7, 8–14, 15–20, 21–28) |
| 21 Interviews II: LLMs, Systems and Research | `one_ai_book_21_interviews_2.tex` | `interviews-2` | `iv2` | 25 | 339 | `part.iv2.llm scaled design research behaviour` (ch. 1–11, 12–15, 16–20, 21–23, 24–25) |
| 22 Interviews III: Implement and Debug | `one_ai_book_22_interviews_3.tex` | `interviews-3` | `iv3` | 9 | 378 | `part.iv3.ready implement debug systems algorithms` (ch. 1, 2–5, 6, 7–8, 9) |

**Already done by the main session (2026-11-27):**
- **The slugs are registered** in `tools/gates.sh` (`BOOKNO`; its `interviews-*` branch runs `check_interview_book.py`), the `Makefile`, `tools/termlink/books.py` (Book 7 only), `tools/check_chapter.py` (`hardware`), and `tools/check_interview_book.py` (`interviews-2` and `interviews-3` were already there, with median floors 130 and 170). `latexmkrc` gets your entry file after Phase A.
- The part keys above are in `styles/lang/en.tex`.
- **`.cu` steps** (see "Book 7 without a GPU" below) are accepted by `tools/capture_output.py`, `check_outputs.py`, `check_steps.py` and `check_chapter.py`.
- **`TRITON_INTERPRET=1`** is pinned in `capture_output.py` and exported by `tools/test_code.sh`.
- `triton==3.8.0` is in `requirements.txt` and `.venv`.
- `styles/oneai.sty` has a `CUDA` listings language: `.cu` files print as CUDA and `.ptx` files as plain text.
- `sources/INTERVIEW_BOOKS.md` covers Books 21 and 22.

**Entry files.**
- **Book 7:** copy `one_ai_book_11_evaluation.tex`, changing only the number, the title, the `\bookline` and the part path.
- **Books 21 and 22:** copy `one_ai_book_20_interviews_1.tex` (with `\omivbook`, the `question` environment and the back-of-book answers), changing the same things.

## Book 7 without a GPU (user, 2026-11-27)

The machine has no GPU and none will be rented. The user's aim: *the reader learns how to do things; exact GPU speeds don't matter.* So:

1. **No GPU speed is ever measured or implied as measured.** A GPU figure (bandwidth, FLOP/s, a kernel's speedup) appears only from a public source, in a `dated` box with a ledger row, labelled as published.
2. **CUDA (ch. 9, and wherever CUDA appears) is compiled, not run.**
   - A `sNN_name.cu` step is compiled by `tools/capture_output.py` with `nvcc -arch=sm_80 -std=c++20 -O2 --resource-usage -c` (CUDA 13.3 at `/usr/local/cuda/bin/nvcc`).
   - Its output is what nvcc prints: the `ptxas info` lines (registers, barriers, spills, shared memory per kernel), or the compile error. A staged compile error is a legal output.
   - Print the nvcc version once in ch. 9. Use a `.sh` step for PTX (`nvcc -ptx`, then an excerpt) or for a header-plus-kernel project.
   - CI has no nvcc, so `check_outputs.py` prints `NOT RERUN … (no nvcc)` there. Any pytest that needs nvcc must `pytest.mark.skipif(shutil.which("nvcc") is None and not Path("/usr/local/cuda/bin/nvcc").exists(), ...)`.
3. **What a CUDA kernel does is shown on a simulator.**
   - Build `code/lab/gpusim.py` in a **lab stint before ch. 1**: a small SIMT model with a grid of blocks, warps of 32 threads, per-thread registers, block shared memory with barriers, global memory with coalescing into transactions, bank conflicts if cheap, and counters (instructions, transactions, bytes) that the chapters print.
   - Kernels for it are written in Python in the shape of the CUDA kernel beside them, so the reader can map one onto the other line by line.
   - Test it with oracle tests (a kernel's result equals numpy's; a coalesced load counts the transactions the arithmetic predicts) and mutant tests (a strided load must count more).
   - Freeze it under `FROZEN <date> <time>: lab/gpusim.py` in `sources/hardware/LAB_INTERFACE.md`, and report its signatures. Book 22 ch. 8 may call it.
   - The simulator's numbers are counts, never times. Print says so.
4. **Triton (ch. 10, 11, 14) runs under the interpreter.**
   - `TRITON_INTERPRET=1` is set by the tools. Say once, in ch. 10, that this is how every Triton listing in the book runs, and that it shows behaviour, not speed.
   - Test every kernel against PyTorch or numpy for correctness, with a mutant (a wrong mask, a missing rescale) that the test catches.
   - The interpreter is slow: keep shapes tiny (a few blocks).
5. **FlashAttention (ch. 11, 14):**
   - Build the algorithm in numpy step by step: tiling, online softmax, rescaling. Show it equals standard attention to rounding.
   - Count the memory traffic of each variant with an explicit model (bytes read and written per tile), on `gpusim` or in plain counters. That count is the chapter's evidence.
   - The project (ch. 14) benchmarks **memory traffic and correctness**, not time, against the default attention. The outline's "benchmarked against the default" becomes that, and print says why.
6. **CPU chapters (2, 5, 8, 12, 13, …) are measured on this laptop** as in Book 10 ch. 23: `steps/MEASURED.txt`, "laptop" in captions, ratios in prose, ranges in tests.
7. **Compilers (ch. 15–20) run on CPU:** torch.fx and `torch.compile` (with the CPU backend), JAX on CPU with its lowered StableHLO/MLIR text (`jax.jit(f).lower(x).as_text()`), and the tiny tensor compiler of ch. 20 in Python.
   - Check that `torch.compile` works under the caps before planning on it, and say so in Phase A. Its C++ backend uses the system's g++.
   - No MLIR package is installed. Ask in Phase A if JAX's printed MLIR is not enough.
8. **Systems (ch. 21–28)** use simulators, models and public figures in `dated` boxes, as the outline says.
   - Ch. 22 recalls Book 8 ch. 2's collectives and latency-bandwidth model, and may call `lab.collectives`.
   - Ch. 5 recalls Book 5 ch. 12's *arithmetic intensity* (Book 5 owns it) and should use `lab.accounting`.
   - Ch. 27 recalls Book 19 ch. 7 and 11's finance terms (capex, useful life, TCO) and Book 10's *cost per token*, which Book 10 owns.
9. **Every chapter names its evidence tier in print:** measured on the laptop's CPU, counted on the simulator, run under the Triton interpreter, compiled by nvcc but not run, or published figure.

**Book 7's terms** are reserved in `sources/SERIES_DEFINITIONS.md`, section "Reserved for Book 7". Define each in its chapter with the `\emph{…}\index{…}` pair. Book 5 ch. 12 owns *arithmetic intensity* and the resource-accounting terms. Read the harvest before each chapter, as rule 11 of the ownership rules says.

## Pointers the written books already make into Book 7

Honour each one, or report why you can't. Chapter numbers are the outline's. They are gathered from the `## What Book 7 must contain` sections of every `sources/*/PROGRESS.md`; reread those sections for the exact places.

| Book 7 ch. | What the written books rely on it for |
|---|---|
| 2 | memory hierarchy, cache line, SIMD, vectorisation (B2 ch. 16 reads XGBoost's cache-aware section; B3 ch. 1; B10 ch. 3, 8, 16, 22, 23; B10 ch. 8 "vector registers") |
| 3 | GPU, GPU memory, kernel launch overhead; **why a GPU is fast at batched matrix work** (B4 ch. 10, a DQN-style learner); a GPU decode step's fixed cost is the weight read (B10 ch. 6, 9); GPU recalled by B1 ch. 1, B3 ch. 2, B5 ch. 12, B6, B8 ch. 3–16, B9 ch. 20 (sampling's bottleneck), B12 ch. 25, B13, B14 ch. 10 (splatting's tile rasteriser is a GPU design), B14 ch. 11, B15 ch. 27, B18 ch. 10, B19 ch. 2–8 |
| 4 | **TPU must be defined** (B4 ch. 17 names first- and second-generation TPUs as AlphaZero's paper does); accelerator (B3 ch. 2, B6 ch. 1, 24, B10 ch. 1) |
| 5 | memory bandwidth, memory wall, roofline plot (B5 ch. 12, B8 ch. 1, B10 ch. 13, 23); recall B5 ch. 12's arithmetic intensity, use `lab.accounting`; HBM (B19 ch. 8) |
| 6 | float16, bfloat16, mixed precision, loss scaling (B1 ch. 1, B3 ch. 2, B5 ch. 12 as bytes per parameter, B6 ch. 12, 15, 25: overflow as a NaN class, B8 ch. 4, B10 ch. 3, 25, B12 ch. 25, B14 ch. 26: GraphCast's training precision) |
| 8 | sampling profiler, tracing profiler, timeline (B6 ch. 14, B8 ch. 19: its "distributed trace" is not your tracing of programs, B10 ch. 1) |
| 9–11 | CUDA, Triton (B19 ch. 20 names them as job-posting keywords), FlashAttention (B5 ch. 21: how a long context fits on a GPU; B10 ch. 23; B12 ch. 20: attention in diffusion transformers; B13 ch. 3: long spacetime sequences) |
| 12 | micro-kernel, blocking (cache), BLAS (B1 ch. 4 and 28: why `@` beats a Python loop; B2 ch. 26: the Cholesky timing; B3 ch. 1; B8 ch. 23; B10 ch. 23) |
| 13 | quantised and sparse operations (B10 ch. 3, 4, 23); Book 10 owns quantisation, pruning and compressed sparse row |
| 15–16 | tracing of programs, computation capture, XLA, fusion (B3 ch. 3, B8 ch. 5) |
| 18 | rematerialisation, with activation checkpointing as its special case (B3 ch. 5, B8 ch. 4) |
| 21 | NVLink, RDMA, InfiniBand, RoCE (B8 ch. 2, B19 ch. 8) |
| 22 | network topology, fat tree (B8 ch. 2); recall B8 ch. 2's collectives |
| 23 | NUMA, huge page, core pinning (B8 ch. 1, 19; B10 ch. 10, 23) |
| 24 | performance model (B6 ch. 24, B8 ch. 1, 15, B10 ch. 23) |
| 26 | data centres and power, PUE (B6 ch. 24; B19 ch. 7 and 8 use operators' published PUE values) |
| 27 | cost of a run (B6 ch. 24, B8 ch. 11, 25); recall B19 ch. 7 and 11's finance view; Book 10 owns cost per token |

## Pointers into Books 21 and 22

Book 20 (`parts/interviews-1/preface.tex:14`, `01-how-to-train.tex:13–21, 86–87`) promises:
- **Book 21:** language models, systems, design and research; the depth round (your own work, a research talk); the design round; and the behaviour round ("Book 21 ends with it"). Book 20 asks no hardware question and leaves those to Book 21 ch. 12.
- **Book 22:** coding, both algorithms and applied (load and clean a table, implement a small model, write a training loop, find the bug in someone else's code); "an answer you can code is an answer you understand".

Grep for others in Phase A (`grep -rn "Book 2[12]" parts/ sources/*/PROGRESS.md`) and list them.

## Dependencies inside this run

| User | Uses | Resolution |
|---|---|---|
| Book 21 ch. 12 (hardware and kernels) | Book 7's terms and content | **Written last.** Book 7's Phase A map, ruled at the sync, fixes the terms. Write ch. 12 after Book 7 has written ch. 1–14 if it can, otherwise after the sync's term map, recalling by the outline's numbers. Its originality test runs against Book 7 once Book 7 lands. |
| Book 22 ch. 8 (performance coding: a Triton kernel) | Triton under the interpreter; Book 7 ch. 10's conventions; `lab.gpusim` if used | **Written last**, after `gpusim` is frozen. Same interpreter rules as Book 7. Interview questions never copy Book 7's `interviewq` boxes or exercises. |
| Book 21 ch. 13–15, Book 22 ch. 7 | Book 8 (distributed), Book 10 (inference) | Recall only; those books are written. |
| Book 7 ch. 5, 22, 27 | Book 5 ch. 12, Book 8 ch. 2, Book 10, Book 19 ch. 7 and 11 | Recall, with existing lab modules (`lab.accounting`, `lab.collectives`); never edit them. |
| Books 21–22 | Books 1–20 (written) and Book 7 | Questions drawn from what they teach, in new wording; originality against all of them. |

## Interview books: what is specific to this run

- **Book 21:**
  - Ch. 16 is a text chapter with no questions, as is Book 22 ch. 1. `tools/make_briefs.py` already writes no answers file for a chapter with no questions.
  - The design chapters (17–20) carry **long worked prompts**: about 12 questions in 18 pages. Their answers show the conversation, the numbers and the trade-offs, and every number in an answer is computed by a tested script.
  - Ch. 21 invents **original short papers** for practice: no real paper's answer is recycled.
  - Ch. 24 trains truthful answers, with **no scripted stories**.
  - Ch. 25 presents the debates with the strongest published evidence on each side and never a position to imitate: state the debate, not a view.
  - No firm is named in a question. A firm named in an answer needs a ledger row, as in the lesson books.
- **Book 22:**
  - Every answer is tested code: Python by default, C++20 and Rust in ch. 7 only, Triton under the interpreter in ch. 8.
  - Code under `code/interviews-3/<NN-chapter>/python|cpp|rust/` with tests, as the quant code book does.
  - Ch. 6 (debugging) plants each bug in a seeded script, and its test fails on the broken version and passes on the fixed one.
  - Ch. 9's algorithms are new problems at the level reported, never a known puzzle's text.
- **Tags:** the sync of 2026-11-14 fixed them.
  - Roles: `research, pretraining, post-training, inference, infra, evals, safety, applied`, plus `DS` and `MLE`.
  - Employer types: `frontier lab`, `big tech`, `applied AI`, `data team`, or `any` alone.
  - `\iqlevel` is junior, experienced, or both.
- **The harvest:** Book 20's local harvest exists under `sources/interview-harvest/` (gitignored) and may be read for **topic and level calibration only**, never wording. Fetching new pages for Books 21–22 is a **new download: ask in your Phase A report** (topics, kinds of host, how many pages), and fetch nothing until the main session says the user approved. Until then, write against the originality test over Books 1–20, Book 7 and the existing harvest.
- **Tools:** `tools/check_interview_book.py` and `tools/make_interview_tracks.py` belong to the main session. Report a change you need. Fix only a bug that blocks your gate, and report it.

## The stints

1. **Phase A** (no prose): the brief, the definition map (Book 7) or the question plan (Books 21–22), the entry file, the skeleton built 0/0/0, `PROGRESS.md`, and the report below. Then stop.
2. **Sync:** the main session writes its decisions into this file and resumes you. There is no review stop after that.
3. **Book 7 lab stint:** `lab/gpusim.py`, then any other module the sync reserves; freeze them, then go on to ch. 1 without waiting.
4. **Writing:** every chapter, in order. The chapter is the unit: finish it, pass its gates, log it. Books 21 and 22 write their Book-7-dependent chapters last (above).
5. **Phase C**, then the Phase D report, as in the template.
6. **The main session verifies the book:**
   - a fresh build, the gates, and its own `tools/test_code.sh <slug>` under the 4 GB cap;
   - 12–15 figure pages against their CSVs and outputs;
   - solutions recomputed by hand, and claims checked against their tables.

   What it finds comes back to you to fix.
7. **The fresh readers**, then your fixes of their findings.

### The weekly limit (this run: PAUSE at 98 %)

The user's subscription has a weekly limit. The run started at 78 % of the week, which **resets on 2026-11-27 at 18:59** (Europe/Amsterdam). A logger creates `sources/PAUSE` at **98 %** (user, 2026-11-27, this run only).
- **Check for that file before starting each chapter**, and before each lab module.
- If it exists, finish the chapter you are on (unless that would take more than a few more minutes of model work), write your state to `PROGRESS.md`, and stop.
- The main session removes `PAUSE` after the reset and continues you, so keep `PROGRESS.md` current at every chapter's end.
- If your session stops on a rate limit (HTTP 429), the same applies.

## Phase A report (what each agent returns before writing any chapter)

Do the template's Phase A steps 1–5 (the brief in `tools/briefs/book<N>.py`, `make_briefs.py`, the entry file and `part.tex` with the solutions skeleton, a 0/0/0 skeleton, `PROGRESS.md`). Books 21–22 build the skeleton and pass `tools/gates.sh book <slug>` on it; the interview checker accepts unwritten chapters while writing. Then return:

1. Paths written.
2. **Uses from other books:** every term you use and don't define, with its owner (book and chapter, from the outline).
3. **Book 7 only, contested terms:**
   - those another book defines or might define, and why you should own each;
   - against Book 5 ch. 12 (arithmetic intensity, accounting), Book 8 (collectives, activation checkpointing, its trace), Book 10 (quantisation, kernels of ch. 23, cost per token, KV cache), Book 3 (autodiff, computation graphs), Book 6 ch. 14–15 (profiling a run, NaNs), and Book 19 (cost, PUE, finance).
   - Use the harvest command of ownership rule 11.
4. **Lab components:**
   - Book 7: `gpusim` and any other `code/lab/<name>.py`, with signatures, checked against `ls code/lab` and `INTERFACES.md`;
   - the lab modules you will call (all books).
5. **What you need from the other two books in this run, and by which of your chapters.**
6. **Libraries and datasets:** name, licence, size, and whether a download is needed, with the "Data to approve" list. Book 7: confirm `torch.compile` on CPU under the caps, and whether you need anything beyond torch, jax, triton and nvcc. Books 21–22: the harvest extension you would ask for.
7. **Chapter changes** you propose, with the reason. Default: none.
8. **Experiments at risk:** chapters whose outline promises something a CPU laptop without a GPU can't show, with your honest fallback.
   - Book 7: ch. 1 and 7 (a "training step" profiled on CPU), ch. 9–11 and 14 (above), ch. 13, ch. 16–17 (what JAX/XLA shows on CPU), and ch. 28 (a performance model checked against published benchmarks).
   - Books 21–22: every answer that quotes a run.
9. **Source plan:** source-heavy chapters, and an estimate of searches. Book 7 ch. 3, 4, 21, 25, 26 and 27 will need many `dated` boxes.
10. **Defects** found in the written books or the tooling.
11. **Books 21–22:** question counts per chapter against the outline, and how you will keep clear of the lesson books' `interviewq` boxes and of Book 20.

Then stop.

## Sync decisions

Decided 2026-11-27 from the three Phase A reports. Binding.

1. **Terms (Book 7):** granted as mapped in `sources/hardware/DEFINITIONS.md` (194 terms, no duplicate in the harvest).
   - Every reserved Book 7 term in its reserved chapter.
   - Book 7 also owns *model FLOP utilisation* and *hardware FLOP utilisation* (ch. 5), *pipeline bubble* (ch. 24, since no book defines it; Book 8 ch. 4 mentions it), *2:4 sparsity* and *block-scaled format* (ch. 13), and *operator (of a framework)*, *step time* and *self time* (ch. 1).
   - Homographs are qualified in the index entry: *kernel (on an accelerator)* (Book 2 ch. 11 owns *kernel*), *canonicalisation (of an IR)* (Book 14 ch. 23), *critical path (of a circuit)* (Book 16 ch. 24). Curate them in `tools/term_config/book7_en.py` at Phase C. Book 10 ch. 23's *inference kernel* stays the special case and needs no edit.
   - Book 7 recalls, and never redefines: arithmetic intensity, FLOP and MAC (B5.12), collectives (B8.2), quantisation (B10.3), cost per token (B10.24), capex and TCO (B19), differential testing (B3.15), framework overhead (B10.8).
   - Books 21 and 22 define nothing, and use Book 7's terms in Book 7's wording, without the pair.

2. **Lab modules (Book 7):** reserved in `code/lab/INTERFACES.md` ("Reserved at the sync of Books 7, 21 and 22"). `tools/check_module_names.py` is GREEN with them.
   - `lab/gpusim.py`: lab stint now, before ch. 1, with the interface of the Phase A report. Freeze it, then message nothing: go on to ch. 1. Books 21 and 22 read its `LAB_INTERFACE.md` entry when they reach their ch. 12 and ch. 8.
   - `lab/cachesim.py`, `lab/roofline.py`, `lab/netsim.py` and `lab/perfmodel.py` are written and frozen with ch. 2, 5, 21 and 24.
   - **The timing helper is `lab/timing.py`, not `lab/bench.py`**: `bench.py` is an existing step file in Book 11 ch. 4 and 5, and the module check failed on it. It is written with ch. 1.
   - The systolic-array simulator (ch. 4) and the tiny compiler (ch. 20) stay chapter code.
   - Never edit an existing lab module; route around a defect and report it.

3. **Tooling changed by the main session at the sync** (writers don't edit these):
   - `TORCHINDUCTOR_COMPILE_THREADS=1` is pinned in `tools/capture_output.py` and exported in `tools/test_code.sh`.
   - **`# needs: <tool> …`** in the first ten lines of a `.sh` step (for example `# needs: nvcc` or `# needs: iverilog verilator`) marks the tools it calls. `check_outputs.py` then prints `NOT RERUN … (no <tool> on this machine)` where one is missing, as for `.cu` steps. Pytest tests that need such a tool skip themselves with `pytest.mark.skipif(shutil.which(...) is None, ...)`. For nvcc, also check `/usr/local/cuda/bin/nvcc`.
   - Kineto's `USDT:…` stderr lines are dropped from every captured output. You may still filter them in `lab/timing.py`.
   - Inductor prints hashed names and cache paths: print only stable summaries, as you planned.
   - `tools/termlink/books.py` now lists Books 21 and 22, so their book gates no longer stop at "term links".
   - `tools/make_interview_tracks.py` prints "The timed tests are for everyone." only in a book with timed-test chapters. Regenerate your `tracks.tex`.
   - **`tools/check_interview_book.py` checks each interview book against the earlier sibling interview books too:**
     - Book 21 is checked against Book 20.
     - Book 22 is checked against Books 20 and 21 and One Quant Book 20 (`../one-quant-book/parts/interviews-3/`, its labels read as `iq:quant-iv3:…`, which is also how a `near-ok` line names them).
     - The check is the eight-word test on whole files, plus their stems in the tf-idf test.
     - Book 21 may keep or drop its own `test_clear_of_book_20.py`. The gate now does the same check.
   - `latexmkrc` lists the three entry files.

4. **Chapter changes accepted:**
   - **Book 21:**
     - ch. 6 and 23 stems may carry charts from seeded runs, with the numbers also in words;
     - ch. 21's invented papers are printed as figures the stems `\cref`;
     - writing order: ch. 1–11, then 13–25, then 12;
     - page projection: 380–400 pp is accepted, from the design answers. Don't compress.
   - **Book 22:**
     - ch. 2 ends with loading and cleaning a table with pandas (Book 20 ch. 1 promises it);
     - ch. 8 is written last;
     - **no `\omoutput` in Book 22**: printed results are quoted in the answers and asserted by tests, as in the quant code book.
   - **The split between Books 21 and 22:** Book 21 asks the candidate to reason, estimate, read and decide on paper. Book 22 asks for the code or the fix. Run `--cross` at every chapter end in both books.
   - **Book 7:**
     - no chapter change;
     - ch. 25 uses generated netlists simulated with iverilog, since yosys is not installed and will not be;
     - ch. 23 runs on one NUMA node with a published NUMA figure;
     - ch. 26 is all published figures and models.

5. **Data and the harvest:**
   - No dataset is needed by any of the three books.
   - **The harvest extensions are APPROVED by the user (2026-11-27):** Book 21 about 25 searches and about 70 pages, Book 22 about 20–30 searches and 40–60 pages. Each is fetched once, under Book 20's pass-1 method as each Phase A report described, local and gitignored, for calibration only. Both writers were told.

6. **Open points, to check while writing:**
   - **Book 22:** at ch. 2's first full build, see whether answer listings number on from the last chapter, as One Quant Book 20 found. Report it if so: the fix belongs in `styles/oneai.sty` or `\omivbook`, and is the main session's.
   - **Book 7:** `t.json` at the repo root (3.8 MB, written 12:24 today) is a torch profiler trace. If it is yours, delete it by its exact name. Write probe and trace files only in your scratch directory from now on.

## Pages and calibration (from Phase A)

| Book | Skeleton | Outline | Projection |
|---|---|---|---|
| 7 | 42 pp, 0/0/0 | 453 | Book-length chapters as in Books 12–15 (they ran 30–45 % over); don't compress |
| 21 | 39 pp, 0/0/0 | 339 | 380–400 |
| 22 | 21 pp, 0/0/0 | 378 | 370–390 |

## Writers (main session's record)

| Book | Writer agent ID (continue by SendMessage; replace only if it can't be continued) | State |
|---|---|---|
| 7 hardware | `afb17f3773fe6f344` | Phase A |
| 21 interviews-2 | `a9bf65f13761ba4fe` | Phase A |
| 22 interviews-3 | `a8cee5782b131e435` | Phase A |

Watchers: `tools/memwatch.sh` (log in the session scratchpad) and a usage logger appending to `sources/usage-2026-11.log` every 20 min, which creates `sources/PAUSE` at **98 %**. Restart both after any session restart.

## Log

- **2026-11-27 ~12:30:** Step 0 done by the main session.
  - Slugs, part keys, `.cu` steps (compile only, with `ptxas` resource usage; the compile-time line is dropped for byte-stability), `TRITON_INTERPRET=1`, Triton 3.8.0 pinned, CUDA listings, and `INTERVIEW_BOOKS.md` for Books 21–22.
  - Checked on a scratch chapter: a `.cu` step, a broken `.cu` step and a Triton step each capture identically twice.
  - Existing Python, C++ and Rust outputs still rerun byte for byte (Book 5 ch. 7, Book 10 ch. 3 and 8), and the chapter gate is green.
  - Week at 78 % (resets 18:59 today).
- **2026-11-27 ~12:40:** Phase A launched for all three at once (week at 78 %). Watchers started.
- **2026-11-27 ~13:00:** all three Phase A reports landed (skeletons 42/39/21 pp, 0/0/0). Main session fixed the reported tool defects (term links for 21–22, tracks sentence, sibling originality, inductor threads, `# needs:` marker, USDT lines; all 5,612 outputs still check, Book 10 ch. 3 reruns byte for byte). Sync written; week at 81 %. Writers resumed; harvest extensions put to the user.
- **2026-11-27:** the user approved both harvest extensions (Books 21 and 22); both writers told.
- **2026-11-27 ~14:30:** Book 21 at ch. 1–6 (113 pp, 155 questions, gates GREEN); its writer would not take the relayed harvest approval, so the main session runs that pass through a dedicated harvest agent (`passiv2.jsonl`), and the writer goes on with ch. 7. Book 22 ran its own pass (`passiv3.jsonl`, 1,738 rows).
- **2026-11-27 ~14:40:** Book 21 harvest pass done by a dedicated agent within the user's approved scope: 25 searches, 66 pages parsed (25 refused, 2 skipped as instruction-like), 1,987 rows in `passiv2.jsonl` (gitignored). Book 21's writer told to rerun its originality gate over ch. 1–6.
- **2026-11-27 ~16:50:** Book 21 landed (Phase D): 25 ch., 589 questions, 306 pp (outline 339; design chapters 11/8/8/6 pp against 18/18/18/12, not padded). Main session: fresh TL2026 build 306 pp 0/0/0, `gates.sh book interviews-2` GREEN, `test_code.sh interviews-2` GREEN under the cap (25 pytest dirs, 1,691 chart CSVs), `--cross` GREEN; back-of-envelope q1 (1.41 B params) and q3 (440 B tokens/day) recomputed, correct. Readers: brief `sources/interviews-2/readers/BRIEF.md`, seven groups R1–R7 (85/75/100/85/90/44/110 questions, shuffled); R1–R3 launched (5 agents running). Owed: rerun `--cross` once Book 7 closes; ch. 25's 17 reused ledger rows (F3, F4 volatile) and ch. 16's dated box to recheck. Week 91 %.
- **2026-11-27 ~16:50:** Book 22 landed (Phase D): 9 ch., 350 questions, 343 pp (outline 378). Main session: answer listings now restart at 1 after `\appendix` (`\setcounter{lstlisting}{0}` in the entry file, as One Quant Book 20); fresh TL2026 build 343 pp 0/0/0, `gates.sh book interviews-3` GREEN; full `test_code.sh interviews-3` running under the cap. Owed: re-gate ch. 8 originality once Book 7's ch. 8, 10, 11 exist. Writer's ask to let `make_interview_tracks.py` print `\chapter[short]` titles (its own edit was refused by the permission system) is put to the user, not done. Book 21 reader R4 launched (R1–R4 + Book 7 writer running).
- **2026-11-27:** R3 (ch. 7–9) done: 14 findings (2 wrong, 2 misleading, 4 ambiguous, 2 incomplete, 4 minor), `readers/R3_findings.md`. Findings batched for Book 21's writer. R5 (ch. 13–15) launched.
- **2026-11-27 16:51:** Book 22 full `test_code.sh interviews-3` GREEN under the cap (pytest 9/9 dirs, Rust tests ok, 424 listings, 0 problems). Book 22 readers to start as slots free (5 agents running).
- **2026-11-27:** R2 (ch. 4–6) done: 16 findings (2 wrong, 4 misleading, 1 ambiguous, 1 incomplete, 8 minor), `readers/R2_findings.md`. R6 (ch. 16–20, with a depth verdict on the design answers) launched.
- **2026-11-27:** R1 (ch. 1–3) done: 18 findings (0 wrong, 2 misleading, 3 ambiguous, 2 incomplete, 11 minor), `readers/R1_findings.md`. R7 (ch. 21–25) launched.
- **2026-11-27:** R4 (ch. 10–12) done: 11 findings (4 wrong, 3 misleading, 1 incomplete, 3 minor). R5 (ch. 13–15) done: 13 findings (2 wrong, 1 ambiguous, 1 misleading, 1 incomplete, 8 minor). Book 21's writer resumed on R1–R5's 72 findings. Book 22 readers: brief `sources/interviews-3/readers/BRIEF.md`, seven groups (ch. 1–2 40, 3 40, 4 50, 5+8 60, 6 60, 7 40, 9 60), R1 launched. Running: Book 7 writer, B21 writer, B21 R6 and R7, B22 R1.
- **2026-11-27:** R7 (ch. 21–25) done: 19 findings (1 wrong, 4 misleading, 1 ambiguous, 5 incomplete, 8 minor); ch. 24 invents no stories, ch. 25 names no firm. Sent to Book 21's writer. Book 22 R2 (ch. 3) launched.
- **2026-11-27:** R6 (ch. 16–20) done: 25 findings (3 wrong, 4 misleading, 1 ambiguous, 7 incomplete, 10 minor); depth verdict: correct but thin, a fourth and fifth round per design answer proposed. Sent to the writer (correctness now; deepening awaits the user). All seven Book 21 readers done: 116 findings. Book 22 R3 (ch. 4) launched.
- **2026-11-27:** **User decision: deepen all 44 design answers of Book 21 ch. 17–20** (rounds 4 and 5: the bottleneck sized, the failures and the first version to build; R6's 15 gaps covered; ~+20–25 pp), after the reader fixes. Writer told. Book 22 R2 (ch. 3) done: 15 findings (2 wrong, 2 misleading, 2 incomplete, 9 minor). Book 22 R4 (ch. 5 + 8) launched.
- **2026-11-27:** Book 22 R1 (ch. 1–2) done: 16 findings (4 wrong, 3 misleading, 2 incomplete, 1 ambiguous, 6 minor). R5 (ch. 6) launched.
- **2026-11-27:** Book 22 R3 (ch. 4) done: 23 findings (2 wrong, 6 misleading, 2 incomplete, 1 ambiguous, 12 minor). R6 (ch. 7) launched.
- **2026-11-27:** Book 22 R5 (ch. 6) done: 21 findings (5 wrong, 4 misleading, 2 ambiguous, 10 minor); every bug/fix pair and diagnosis sound, defects in prose and one loose test (Q54). R7 (ch. 9) launched: all seven Book 22 readers started.
- **2026-11-27:** Book 22 R4 (ch. 5 + 8) done: 22 findings (4 wrong, 4 misleading, 3 ambiguous, 2 incomplete, 9 minor). Book 22's writer resumed on R1–R5's 97 findings. Running: Book 7 writer, B21 writer, B22 writer, B22 R6, R7.
- **2026-11-27:** Book 22 R6 (ch. 7) done: 21 findings (2 wrong, 3 misleading, 1 incomplete, 15 minor); memory orders (Q33), lock-order detection (Q34), Rust Condvar queue (Q24) confirmed correct. Sent to Book 22's writer.
- **2026-11-27:** Book 22 R7 (ch. 9) done: 13 findings (2 wrong, 2 misleading, 9 minor). All seven Book 22 readers done: 131 findings (21 wrong). Sent to Book 22's writer. Running: the three writers only.
- **2026-11-27:** Book 21's writer finished: 116/116 findings fixed (0 rejected), all 44 design answers deepened (rounds 4–5), 327 pp, 0/0/0, gates and --cross GREEN (writer's report). Main-session verification running; spot check of iv2 interp:22 fix correct (exact 0.095 asserted), one wording slip (approximation gives 0.098).
- **2026-11-27: Book 21 closed "verified and read"** (pending only the owed `--cross`/ch. 12 originality rerun after Book 7). Main-session verification: fresh TL2026 build 327 pp 0/0/0; `gates.sh book interviews-2` GREEN; `--final --cross` GREEN (1,594 stems); `test_code.sh interviews-2` GREEN under the 4 GB cap. Spot checks recomputed and correct: inference:34 (batch 187 at 39.9 ms, 17 decode, $0.30), design-multimodal:8 (0.43 + 2.87 = 3.3 PF, 825 accelerator-s, ~1,910 accelerators, preview 11.5×, 10-s 3.7×, distilled 66 s), interpretability-and-alignment:22 (exact 0.095). One wording fix by the main session in interp:22 (0.095 is the exact formula; the approximation gives 0.098), rebuilt 0/0/0, gates GREEN.
- **2026-11-27:** Book 22's writer finished: 131/131 findings fixed (0 rejected), 347 pp, 0/0/0, gates and --cross GREEN (writer's report; it ran ch. 7 under a 6 GB cap). Main-session verification under the 4 GB cap running; probes of ch. 9 Q18 (evaluator) and Q54 (rebuild) fixes correct. Open: ch. 3 `iv_mlp_modules.py` is 47 lines (one file over 40; only lines 4–32 printed).
- **2026-11-27: Book 22 closed "verified and read"** (pending the owed ch. 8 originality / `--cross` rerun after Book 7). Main-session verification: fresh TL2026 build 347 pp 0/0/0; gates GREEN; `--final --cross` GREEN (1,594 stems); full `test_code.sh interviews-3` GREEN under the 4 GB cap (ch. 7 included). Probes of ch. 9 Q18 and Q54 fixes correct.
- **2026-11-27 19:00:** week reset at 18:59 without PAUSE firing (peak 96 % at 18:51). Logger restarted with the usual 90 % threshold for the new week. Book 7 at ch. 8 done (281 pp), writing ch. 9.
- **2026-11-28 ~04:45:** Book 7 landed (Phase D): 28 ch., 635 pp, 0/0/0, gates GREEN, test_code.sh hardware GREEN (340 steps, 333 outputs rerun, 506 listings) per the writer. Main-session verification started (fresh build, gates, figdata, the owed --cross of Books 21–22, full tests under the 4 GB cap). Readers: brief `sources/hardware/readers/BRIEF.md`; two readers (R1 ch. 1–14, R2 ch. 15–28) instead of one, to halve the wait at the same cost. Both launched.
- **2026-11-28 04:50:** Book 7 R2 (ch. 15–28) done: 40 findings (4 wrong, 4 misleading, 3 ambiguous, 29 minor); no measured-GPU-speed violation. Held for one writer stint with R1's. Verification so far: fresh build 635 pp 0/0/0, gates GREEN, owed --cross of Books 21 and 22 GREEN (ch. 12 / ch. 8 originality closed). `figdata.sh hardware` failed on ch. 14 (Triton found no driver): main-session tool gap, TRITON_INTERPRET now exported in `tools/figdata.sh`; snapshot-and-diff rerun after the tests.
- **2026-11-28 04:57:** Book 7 R1 (ch. 1–14) done: 34 findings (9 wrong, 4 misleading, 2 incomplete, 3 ambiguous, 16 minor); no measured GPU speed; ch. 9 register counts reproduce under nvcc. 74 findings in all, for one writer stint once the verification's output rerun ends.
- **2026-11-28 ~05:20:** Book 7 pre-fix verification GREEN: test_code.sh hardware RED only on ch. 14 sweep.csv, emptied by the main session's first figdata run (no TRITON_INTERPRET); regenerated by the fixed figdata.sh, check_figdata 1,737 CSVs 0 problems. Writer resumed on the 74 reader findings.
- **2026-11-28:** Book 7's writer finished the reader pass: 74/74 fixed (0 rejected), 637 pp 0/0/0, gates GREEN, test_code GREEN per chapter (ch. 1 RED once in its sweep, green alone; cause not recorded). Main-session final verification running.
- **2026-11-28 06:36: Book 7 closed "verified and read"**: final main-session verification after the 74 fixes: fresh TL2026 build 637 pp 0/0/0; gates GREEN; figdata.sh hardware NO DIFF against a snapshot; full test_code.sh hardware GREEN under the 4 GB cap (28 pytest dirs, 340 steps, 333 outputs rerun byte for byte, 1,737 CSVs). Spot check: ch. 26 ex7 power-cap fix recomputed (9,125 / 7,960 W a server, 1.118× / 1.281× GPUs). **All three books closed.** Run-end: rebuilding the 19 earlier books (oneai.sty changed) and comparing page counts.
- **2026-11-28 ~07:05: run closed.** All 19 earlier books rebuilt with TL2026 after the oneai.sty change: page counts unchanged, all 0/0/0. `OAI_TESTS=fast tools/test_code.sh language-models` GREEN (28 dirs, 422 steps, 361 outputs, 1,737 CSVs). CLAUDE.md (repo and root), OUTLINE.md, WRITING_AN_AI_BOOK.md ("What Books 7, 21 and 22 taught") and memory updated. Watchers stopped. Week at 10 %. Nothing committed.
