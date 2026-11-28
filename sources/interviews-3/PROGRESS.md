# Book 22 (interviews-3) --- progress

Writer: one Opus 5.5 agent (run file `sources/BATCH_BOOKS_7_21-22.md`, which binds `sources/BATCH_BOOKS_12-15_20.md`
with this slug). Rules: `sources/INTERVIEW_BOOKS.md`, then `../one-quant-book/sources/INTERVIEW_BOOKS.md` and its
`INTERVIEW_EXEMPLARS.md` (the clarity bar). Closest siblings: One Quant Book 20 (`../one-quant-book/parts/interviews-3/`,
code and tests in `../one-quant-book/code/interviews-3/`) and Book 20 (`sources/interviews-1/PROGRESS.md`, whose 111
reader findings show the defects to avoid). This file is the whole of what a replacement writer inherits.

## State

**2026-11-27: sync read (binding: `sources/BATCH_BOOKS_7_21-22.md`, "Sync decisions"). Ch. 1-9 written: the book is
complete, 350 questions.** Book at 343 pp (TL2026), 0/0/0; interview gate, `--cross` and `tools/gates.sh book
interviews-3` GREEN; tracks regenerated (8 question chapters); tests: ch. 2 44 passed (2 `reference`), ch. 3 43
(1 `reference`), ch. 4 52, ch. 5 32, ch. 6 63, ch. 7 42 (about 70-90 s: C++ builds under sanitizers, cargo), ch. 8 32
(about 4 s, Triton under `TRITON_INTERPRET=1`), ch. 9 62 (about 6 s); ruff clean. Harvest pass `iv3` done. Open: ch. 8
re-gated for originality once Book 7's ch. 8, 10 and 11 boxes exist (Book 7 had written ch. 1-6 when ch. 8 closed).

| ch | slug | questions | stars (plan) | pages (outline) | state |
|---|---|---|---|---|---|
| 1 | how-to-practise | text | --- | 8 | written: 2,537 words, ~6 pp; ledger F1-F7 (fetched 2026-11-27) |
| 2 | implement-classical-ml | 40 | 10/16/10/4 | 40 | written: 35 pp, 41 listings, answer median 270 words (min 195); 44 tests |
| 3 | implement-deep-learning | 40 | 10/16/10/4 | 45 | written: 34 pp, 42 listings, answer median 234 words (min 198); 43 tests |
| 4 | implement-llm-parts | 50 | 12/20/13/5 | 55 | written: 41 pp, 52 listings, answer median 274 words (min 232); 52 tests |
| 5 | implement-rl-and-generative | 30 | 8/12/7/3 | 40 | written: 23 pp, 30 listings, answer median 240 words (min 200); 32 tests |
| 6 | debug-ml-code | 60 | 15/25/15/5 | 60 | written: 57 pp (21 stems + 36 answers), 126 listings, answer median 271 words (min 235); 63 tests |
| 7 | distributed-and-systems-coding | 40 | 8/16/11/5 | 45 | written: 44 pp, 43 listings (33 Python, 5 C++ headers plus 2 buggy ones in stems, 3 Rust), answer median 334 words (min 282); 42 tests |
| 8 | performance-coding | 30 | 6/12/8/4 | 35 | written: 30 pp, 31 listings (Python and Triton; one slow version in a stem), answer median 287 words (min 240); 32 tests |
| 9 | algorithms | 60 | 12/24/16/8 | 50 | written: 53 pp, 60 listings (Python), answer median 269 words (min 220); 62 tests |
| | **total** | **350** | 81/141/90/38 | 378 | |

Order of writing: 1, 2, 3, 4, 5, 6, 7, 9, then 8.

Set-up done at Phase A:
- Briefs: `tools/briefs/book22.py` (9 chapters, 350 questions, 378 pp), generated into `sources/interviews-3/NN-*.md`
  (brief + empty ledger), `parts/interviews-3/part.tex`, `parts/interviews-3/solutions/solutions.tex`, skeleton
  chapter and answer files. Chapter 1 has no questions, so no answers file and no `\ominputsol` line (make_briefs.py
  now handles that itself). `make_briefs.py` never overwrites a ledger: patch a ledger by hand after editing the brief.
- Entry file `one_ai_book_22_interviews_3.tex` (Book 20's, number, title, `\bookline` and paths changed), preface
  `parts/interviews-3/preface.tex` (draft; revisit at Phase C), generated role table `parts/interviews-3/tracks.tex`
  (`tools/make_interview_tracks.py interviews-3`, rerun after each chapter), `tools/term_config/book22_en.py` (empty).
- Skeleton build (TL2026): 21 pp, 0 errors / 0 undefined / 0 overfull. `tools/check_interview_book.py interviews-3`:
  GREEN. `tools/gates.sh book interviews-3`: RED **only** at "term links", because `tools/termlink/books.py` has no
  entry for Book 22 (main session's file; reported). Every other step green.
- Probes (scratch, under the 4 GB cap): Triton 3.8 under `TRITON_INTERPRET=1` runs a masked add and a row softmax
  correctly on CPU; `torch.compile` works on CPU (4.4 s for a first compile); `torch.distributed` with gloo and a
  `file://` store all-gathers across two spawned processes. g++ 11.4, rustc/cargo 1.97.1 present.

## Conventions (proposed at Phase A; the sync confirms)

**Tags.** As fixed on 2026-11-14: stars by target time, non-decreasing in a chapter; roles from the series' eight plus
`DS`, `MLE`; employer types `frontier lab`, `big tech`, `applied AI`, `data team`, or `any` alone; level junior,
experienced, or both. In a coding round a star includes writing the code, so a one-star question is a function of a
few lines.

**Questions.** The quant code book's form: a plain task, the signature or the input format, the constraints that
matter (time, memory, no library call), the small case to run, and the follow-up the interviewer is likely to ask, all in
the stem. A stem may print a listing (`\omcode`, from a tested file) when the question is to read or fix it, and may
`\cref` only that listing. It states the versions its answer depends on (Python 3.10, PyTorch 2.14 CPU, NumPy 2.2, g++
11.4 C++20, rustc 1.97, Triton 3.8 interpreter) only where the behaviour depends on them.

**Answers.** Result first (the code, or the bug and the fix), then why it is right (invariant, cost, edge cases), then
`\iqwrong`, `\iqfollow`, `\iqwhy` where they earn their place. Median about 220 words per chapter (gate floor 170). No
`\iqlookfor`, no `\emph{...}\index{...}`, no `\omterm`; a technique gets a plain `\index{...}`. An answer may point to
the lesson that owns the topic in prose ("Book 5, chapter 3 builds it step by step").

**Code.** Every printed line comes from a tested file, at most 40 lines per listing, printed lines at most 94
characters (the gate) and in practice under about 80 in a question box.
- Layout: `code/interviews-3/<NN-chapter>/python/iv_<name>.py` (one module per answer, unique names across the whole
  book, never a lab or standard-library name; a book-wide uniqueness test goes in `code/interviews-3/originality/`),
  `.../python/bug_<name>.py` and `fix_<name>.py` in ch. 6, `.../cpp/*.cpp|hpp` and `.../rust/` (one cargo crate) in
  ch. 7, `.../tests/test_solutions.py` per chapter.
- Tests: a `test_q<N>` for every question, or `NONNUMERIC` with a reason. Each implementation is tested against a
  brute force or an independent oracle (a library, a lab module, an exact solution) on seeded random cases, plus the
  edge cases the stem names, plus a **mutant**: the classic wrong version, written in the test, must fail the same
  test. Ch. 6: the test runs `bug_*.py` and `fix_*.py`, and must fail on the first and pass on the second.
- No `\omoutput` and no captured `outputs/`: a printed result is quoted in the answer and asserted by the test, as in
  the quant code book. (If the sync prefers captured outputs for ch. 6's tracebacks, the steps machinery applies.)
- Fast: each chapter's tests under about 20 s on one thread, except ch. 7 (compiles, sanitizers: up to about 2 min).
  Processor-sensitive digits are `reference`. Tests never assert a time.
- C++: `g++ -std=c++20 -O2 -Wall -Wextra -Werror`, ASan/UBSan, TSan under `setarch x86_64 -R`; Rust: `cargo clippy -D
  warnings` and `cargo test`; Rust TSan needs nightly and skips with a reason.
- Triton: tests set `TRITON_INTERPRET=1` before importing triton (also exported by `tools/test_code.sh`), tiny shapes,
  every kernel against PyTorch with a mutant (a wrong mask, a missing rescale) the test catches.
- Servers bind port 0, clients time out well above 2 s, a background process is killed by its exact pid.
- Timings (ch. 7 and 8 only, where the question is about speed): measured on the laptop, named as such in the answer,
  quoted as ratios, never asserted.

**Ledgers.** `sources/interviews-3/NN-*.md`: fact rows with URL and access date, or the line `**No external
facts.**`; lines `- near-ok iq:iv3:... iq:...: <how it differs>` accept a flagged neighbour. Library behaviour that a
test asserts (an error message, a default) needs no ledger row: the test is its source.

## Keeping clear of the lesson books, Book 20, Book 21 and One Quant Book 20

The lesson books implement almost every topic of this book as steps (the Rust-book shape), so originality here is
about the question asked, not the topic.
1. **Lesson boxes, exercises and weekend problems.** Before each chapter: `.venv/bin/python
   tools/check_interview_book.py --lesson-iq <owners>` (counts at Phase A: ch. 2 82 boxes, ch. 3 121, ch. 4 129,
   ch. 5 96, ch. 6 59, ch. 7 69, ch. 8 41 plus Book 7), read every one, and grep the owner chapters' exercises and
   weekend-problem `\item`s for the planned tasks (Book 20's ch. 22 lesson). Ask something else: a constraint the
   lesson did not impose (no library, one pass, constant memory, a stated edge case), a different quantity, a hostile
   input, a bug in a version that looks right.
2. **Lesson code.** Our files are written new, never copied from a lesson's steps; an answer that needs the lesson's
   whole engine points to it.
3. **Book 20.** Its stems ask the same topics on paper (ch. 8-25), and ch. 21 states symptoms in words. Ours always ask
   for code, a test or a fix. The gate's eight-word test and `--cross` cover wording; the topic check is by hand
   against Book 20's chapters of the same owners.
4. **Book 21**, written at the same time: theirs reason, compute and design on paper; ours write and run the code.
   Where both touch a topic (tokenisers, attention, KV cache, DPO, collectives, kernels), our stem asks for the
   implementation or the bug. `--cross` at every chapter's end; their question plan read at the sync.
5. **One Quant Book 20**, the closest sibling, is outside the gate's corpus. Ch. 9 must not repeat its 80 algorithm
   problems (LRU and LFU caches, window maximum and median, running median, two-sum, three-sum, reservoir sampling,
   top-k, intervals, union-find, Dijkstra, KMP, edit distance, LIS, topological order, Bloom filter, Fenwick tree
   and more), and ch. 7 not its rate limiter, rings and OS questions. A scratch script runs the eight-word and tf-idf
   tests of the gate against its stems per chapter until the gate covers it (asked of the main session).
6. **The harvest** (`sources/interview-harvest/`, Book 20's, 2,249 rows) is read for topic and level calibration only:
   its coding rows are few (19 mention implementing, 12 k-means, 8 kernels or CUDA, 1 tokenisers, 0 KV cache or
   collectives), so an extension is asked for (below).

## Harvest extension (asked at Phase A; approved by the user 2026-11-27, pass `iv3` done the same day)

To calibrate topic and level for an implementation book, about 40-60 public pages, through about 20-30 searches:
practitioner guides and blogs about ML coding rounds (implement a model or a loss from scratch, debugging rounds,
infrastructure and concurrency coding, kernel or performance rounds), GitHub-rendered question lists of ML and LLM
coding exercises, and course interview-preparation pages; plus a few general algorithm-round topic lists for level. Same
method as Book 20's pass 1: `curl` into a new scratch directory per page, a local parser run with `python -I` from a
separate scripts directory, rows appended by `add_rows.py` with counts printed only, URL stored as a 12-character hash,
firm names masked, no login wall, no Kaggle or Hugging Face dataset, no review site of named employers, any page with
instruction-like text skipped and logged. Nothing is fetched until the main session says the user approved.

**Pass `iv3` (2026-11-27), after the user's approval relayed by the coordinator.** 20 searches (ML coding rounds,
from-scratch model and loss implementations, LLM parts, RL and diffusion code, debugging rounds, infrastructure and
concurrency coding, GPU kernel rounds, distributed training, NumPy and PyTorch question lists, algorithm-round topic
lists); review sites of named employers, Kaggle, Hugging Face and per-firm question banks blocked or left out. 53 pages
tried, each fetched once with `curl` into its own new scratch directory and parsed by a script run with `python -I`
from a separate directory: 41 fetched (11 failed: 429, 403, 402, 404 or timeout; not retried), 1 skipped for
instruction-like text, 3 gave no rows, 37 gave rows. `add_rows.py` appended **1,738 rows** to
`sources/interview-harvest/passiv3.jsonl` (gitignored), URLs as 12-character hashes, firm names masked, counts only
printed. Rows by the chapter they calibrate: unsorted 943, ch. 4 281, ch. 2 111, ch. 3 107, ch. 9 69, ch. 6 67, ch. 8
62, ch. 7 59, ch. 5 39. Used for topic and level only, never wording. The gate's originality test, rerun over ch. 1-4
with the new rows (3,987 harvest rows in all): GREEN, no harvest hit.

## Data to approve

None. Every dataset is generated in the script, our own text (`lab.corpus`), or a scikit-learn bundled table.

## Pointers into this book from written books

`grep -rn "Book 2[12]"` over parts/ and every PROGRESS.md: Book 20's preface (l. 14-15: ``Book 22 covers
implementation and debugging in code'') and ch. 1 (l. 13: coding, ``algorithms and data structures, or applied code:
load and clean a table, implement a small model, write a training loop, find the bug in someone else's''; l. 86: ``an
answer you can code is an answer you understand''). Honoured: ch. 2-5 implement models and training loops, ch. 6 is
the bug in someone else's code, ch. 9 the algorithms; ``load and clean a table'' goes in ch. 2's last family (a
grouped split and a leak-free preprocessing step) and ch. 6's data family. Book 19 ch. 24 (l. 26) says the interview
books have no projects: true.

## What Book 7 must contain (for ch. 8)

Ch. 8 uses, without defining: vectorisation, cache line, memory bandwidth, roofline plot (B7.2, 5), sampling and
tracing profiler (B7.8), Triton (B7.10), FlashAttention and its online softmax (B7.11), blocking (B7.12),
rematerialisation (B7.18; activation checkpointing is B8.4). It needs Book 7 ch. 10's conventions for Triton (how a
kernel is launched and tested, the sentence on the interpreter), and `lab/gpusim.py`'s frozen signatures if an answer
counts memory transactions.

## For the shared docs

(none yet)

## Chapter log

### Ch. 1 how-to-practise (2026-11-27)
- Text chapter: the five kinds of coding round, what the room allows (with a dated box on coding assistants), working
  live, talking while coding, debugging as a method, how to use the book's code, a plan, the book's limits.
- Two dated boxes, ledger F1-F7: implementation-round formats (two preparation sites and a researcher's account) and
  coding-assistant policies (one employer's 2024 post, a May 2026 news report of a pilot, a policy tracker). No firm
  named in print. Kept clear of Book 20 ch. 1: the first draft's closing section shared eight-word runs with it and
  was reworded.
- Pages fetched were read as data only. No harvest page fetched.

### Ch. 2 implement-classical-ml (2026-11-27)
- 40 questions in star order (no sections, as the quant code book): k-means 1, 2, 11, 12, 13, 27, 28, 37; linear and
  logistic 3, 4, 5, 14, 15, 16, 29, 30, 38; trees 6, 7, 17, 18, 19, 31, 32, 33, 39; naive Bayes 8, 20, 21, 22, 34;
  around 9, 10 (pandas load), 23, 24, 25, 26 (pandas clean), 35, 36, 40 (whole pandas + CV round).
- Code: `code/interviews-3/02-implement-classical-ml/python/iv_*.py` (41 files, each <= 40 lines, <= 88 chars), one
  listing per answer (two for q31). Later answers import earlier files (Lloyd from assign/update, the full k-means from
  four, the round from the Newton fit, AUC and folds).
- Tests: every answer against scikit-learn (oracle only, in tests), a brute force or an exact hand case, and the
  classic wrong version inline. Trees: scikit-learn stores X as float32, so tests draw float32-exact values; deep-tree
  ties across features are broken at random by the library, so exact agreement is required only at depth <= 3, and
  the training impurity is compared. Two `reference` tests: q15 (194 GD steps) and q38 (96.7 %, best epoch 91).
- Lint: ruff B007 forbids returning a `for` loop's variable, so iteration counts use `while` loops.
- **Open point checked (sync item 6):** answer listings print plain "Listing N" in the appendix (1-41 now) and the
  counter is not reset after `\appendix`, so once ch. 9's stems carry listings, the answers will number on from that
  count, exactly as One Quant Book 20 found. Fix for the main session: `\setcounter{lstlisting}{0}` after
  `\appendix` (entry file) or in `\omivbook`. Reported, not done.
- Originality: four eight-word runs with lesson solutions (Book 1 ch. 26 and 28, Book 2 ch. 7, Book 6 ch. 7, Book 9
  ch. 15) and one between stems 15 and 30, all reworded. No tf-idf neighbour printed at 0.45. Lesson-box avoid list
  (82 boxes) read; owners' exercises grepped for implement tasks: none clashes (Book 2 ch. 18 builds gradient boosting
  from scratch as a project; q32 is a stump version, no shared run).

### Ch. 3 implement-deep-learning (2026-11-27)
- 40 questions in star order: autodiff 1, 2, 11, 12, 13, 14, 27, 28; MLP and losses 3, 4, 15, 16, 17, 18, 29, 39;
  optimisers 5, 6, 19, 20, 21, 30, 31; normalisation and dropout 7, 8, 22, 23, 32, 33, 40; convolution and attention
  24, 25, 26, 34, 37, 38; framework idiom 9 (einsum), 10 (buffers), 35 (autograd.Function), 36 (JAX).
- Code: 42 files in `code/interviews-3/03-implement-deep-learning/python/` (each <= 40 lines, <= 88 chars); q11 and
  q39 print two listings each. Later answers import earlier files (MHA from the attention, conv backward from im2col,
  the BN layer from the BN forward, the digits run from the modules, Adam and the loss).
- Tests: every forward and backward pass against PyTorch autograd in float64 (CPU), finite differences, or JAX in
  64-bit mode; each with the classic wrong version inline. One `reference` test: q39 (digits, best validation 0.97 at
  epoch 28, 0.960 on 397 held-out rows). PyTorch's SDPA returns zeros for a fully masked row in the pinned release
  (asserted by q26's test, so the answer says "in the release the test pins").
- Lesson-box avoid list (121 boxes) is the brief's; the gate's tf-idf printed seven neighbours at 0.46-0.54 (Book 20's
  Adam bias-correction factor and AdamW-vs-L2 numbers, Book 6's accumulation box, Book 3's clipping and smoothing
  boxes). Read all seven: q19, q20 and q30 were reframed to ask for the code and the test that tells versions apart,
  not the number Book 20 asks for; q4, q6 and q17 ask for code under a stated check, the boxes ask in words.
- Originality: eight-word runs with Book 5 ch. 8 (GELU definition), Book 10 ch. 2 (float32 digits), Book 11 ch. 17
  (a stem), Book 20 ch. 2, 3, 14 and Book 21 ch. 3 answers: all reworded.
- Slip to note: I overwrote this chapter's generated brief while adding the ledger line; it was regenerated from
  `tools/briefs/book22.py` with the generator's own formatting (scratch script; `tools/` untouched).

### Ch. 4 implement-llm-parts (2026-11-27)
- 50 questions in star order: tokenisers 1, 13, 14, 15, 16, 17, 33; attention and the block 2, 3, 18, 19, 20, 34,
  40, 41 (AdamW decay groups); KV cache and decoding 8, 21, 22, 35, 36, 46, 48, 49, 50; samplers 6, 7, 12, 23, 24, 25,
  37, 43; training loop 4, 5, 26, 27, 28, 38, 39; post-training 9, 10, 11, 29, 30, 31, 32, 42, 44, 45, 47.
- Code: 51 files in `code/interviews-3/04-implement-llm-parts/python/` (<= 40 lines, <= 88 chars, ASCII only: a ruff
  fix turned `\u` escapes into literal characters once, so the tokeniser pool is built with `chr`). Oracles: the lab
  modules (tokenizer.train and Tokenizer, gpt, kv.KVCache/forward_cached, sampling.filter_logits/penalise_repeats/
  generate, accounting), PyTorch (SDPA with enable_gqa, FlopCounterMode, autograd), exhaustive search for beams.
  A float64 lab GPT is fine for every test except those through `lab.kv`, whose cache is float32.
- First draft of q41 (SwiGLU width 8d/3) duplicated the Book 5 boxes lm:norms:2 and lm:open:4 in substance; replaced
  by AdamW parameter groups. q8 reframed (Book 20 attention:8 computes the same size on paper). Two `near-ok` lines in
  the ledger (q8, q30).
- Originality: eight-word runs with Book 5 ch. 3 and 16, Book 9 ch. 17 (a stem), Book 10 ch. 8, Book 16 ch. 22,
  Book 20 ch. 6, Book 21 ch. 2 (a stem), and a stem run with ch. 2 q11: all reworded.

### Ch. 5 implement-rl-and-generative (2026-11-27)
- 30 questions in star order: tabular 1, 8, 9, 10, 11; policy gradients and PPO 2, 5, 12, 13, 14, 25; DQN pieces 3,
  15, 16, 27; diffusion and flows 4, 17, 18, 19, 20, 21, 22, 23, 29, 30; VAE, GAN and tree search 6, 7, 24, 26, 28.
- Code: 30 files in `code/interviews-3/05-implement-rl-and-generative/python/`; tests 32 passed in about 12 s. Oracles:
  linear solves, brute force over the 4^6 policies of a 2x3 grid, `lab.rl_games` exact values, `lab.rl_ppo.gae` and
  `clipped_policy_loss`, `lab.rl_replay`, `lab.diffusion` (loss, ddpm_step, ddim_step and ddim_sample), `lab.flowmatch`,
  `lab.vae.elbo_terms`, and `lab.toy2d`'s exact denoisers and velocities, including per-class ones for guidance.
- Findings worth keeping: 50-step deterministic DDIM scales Gaussian data's spread by 0.472 instead of 0.5 (first-order
  bias, 0.4985 at 1000 steps); guidance at w = 3 on two separated modes moves the class's mean outwards and leaves its
  spread alone; an exact flow velocity divides by t, so a step end computed as t + h (4e-17, not 0) wrecked Heun's
  error at 20 steps until the time grid was computed from the index.
- **Title shortened** to "Implement RL and Generative Models": the full title overflowed the tracks table by 47 pt,
  and `tools/make_interview_tracks.py` always prints the long title (it parses `\chapter[short]{title}` but keeps
  group 1 = the long one). Asked of the main session: let the tool print the short title when given; the long title
  can then come back as `\chapter[Implement RL and Generative Models]{Implement Reinforcement Learning and Generative
  Models}`. (An edit of the tool from here was refused by the permission system; nothing in `tools/` was changed.)
- Stems q6 reframed towards the test (near Book 20 generative-models:10 and Book 12 GAN box). Four `near-ok` lines in
  the ledger (q4, q15, q16, q23). Originality rewordings: Book 12 ch. 14, 15, 17; Book 13 ch. 6; Book 20 ch. 23; and
  one in ch. 4 q29 (the DPO margin formula, a shingle with Book 21 ch. 7, written after ch. 4 closed).

### Ch. 6 debug-ml-code (2026-11-27)
- 60 questions in star order, the brief's six sections: shapes 1-5, 16-20; transformers 6, 7, 21-26, 41-44; training
  loops 8-11, 27-31, 45-47; data and leaks 12, 13, 32-36, 48-50; numerics 14, 15, 37-40, 51-54; test first 55-60
  (a test from a docstring, a shrinker, a bisection, a property test, a metamorphic test, a differential test).
- Code: 60 `bug_*`/`fix_*` pairs plus six `dbg_*` tools in `code/interviews-3/06-debug-ml-code/python/`. The stem
  prints the bug, the answer the fix (and the tool for 55-60). Tests: `tests/dbg_checks.py` holds one check per bug
  (fails on the bug, passes on the fix, against an independent route); `tests/symptoms.py` measures every number a
  stem quotes, frozen in the `SYMPTOMS` table of `test_solutions.py`; 63 passed in about 3 s.
- Library facts quoted in answers are asserted too: `scaled_dot_product_attention` reads a bool mask as allowed,
  `nn.MultiheadAttention` as forbidden; the scheduler-before-optimiser warning; `clip_grad_norm_` returns 0 on cleared
  gradients; NumPy's global generator differs per loader worker in this torch (so the planned seed bug became a
  generator object stored on the dataset); a loss scale of 2^16 overflows a float16 loss (the fix uses 2^12).
- `checks.py` shadowed `lab/checks.py` (gates "module names"); renamed `dbg_checks.py`.
- Originality rewordings: Book 3 ch. 5 and Book 9 ch. 8 (the in-place error message, removed from stem 39), Book 8
  ch. 10 and 23, Book 5 ch. 7, Book 6 ch. 16, Book 4 ch. 17, Book 20 ch. 15, Book 21 ch. 6, One Quant Book 20 ch. 1.
  Two `near-ok` lines (q50, q51).

### Ch. 7 distributed-and-systems-coding (2026-11-27)
- 40 questions in star order over the brief's six sections: collectives 1, 2, 9-11, 25, 36, 37 (ring bytes, a
  dissemination barrier, reduce-scatter, a pipelined chain broadcast, all-to-all with counts first, gradient buckets,
  a hierarchical all-reduce, top-k with error feedback); sharding 3, 4, 12, 13, 26, 27; checkpoints 5, 14, 15, 28, 29,
  38; serialisation 6, 7, 16-18, 30; rate limits and backpressure 8, 19, 20, 31, 32, 39; concurrency 21-24, 33-35, 40.
- Code in `code/interviews-3/07-distributed-and-systems-coding/`: `python/iv_*.py` (33 files, each at most 40 lines);
  `cpp/` five answers with a `*_test.cpp` each (little-endian loads, an ordered parallel map with `std::jthread` and a
  stop token, a single-producer slot ring, a lock-order deadlock, a weights hot swap; `iv_le_bug.hpp` and
  `iv_pserver_bug.hpp` are printed in stems 7 and 34); `rust/` one crate (bounded queue, batcher) with integration
  tests. `tests/test_solutions.py` runs collectives over the lab's sockets (`tests/mesh_harness.py`: threads,
  `connect_mesh`, a byte counter for traffic between nodes), builds every C++ test under ASan+UBSan and TSan
  (`setarch x86_64 -R`), runs `cargo clippy -D warnings` and `cargo test`, and gives every question a mutant that the
  same test catches (a C++ or Rust mutant is a one-line text replacement in a copy of the source).
- Toolchain facts quoted are asserted: UBSan misaligned address, TSan data race and lock-order inversion, GCC 11 `-O2`
  turning the byte-wise load into one `movl`, the relaxed-ring mutant passing without TSan on x86-64, no
  `std::atomic<std::shared_ptr>` in GCC 11's library, the lab transport refusing a zero-byte tensor (so reduce-scatter
  with n < P is an expected failure), `concurrent.futures.TimeoutError` distinct from the built-in on Python 3.10.
- Q23 was first a C++ bounded blocking queue, which duplicated One Quant Book 20's `iq:iv3:cpp:51` (near 0.60);
  replaced by the ordered parallel map. Q24 (the Rust queue, about the test that turns a hang into a failure) keeps a
  `near-ok` line against it. Five `near-ok` lines in all (q2, q6, q8, q24, q36).
- Originality rewordings: Book 8 ch. 2 and 4 (stem 1), Book 6 ch. 13 (answer 5, the atomic rename), One Quant Book 20
  ch. 9 (answer 34, how TSan finds lock-order inversions).
- Gates found two listings over 40 lines (`iv_ordered.hpp`, `rust/src/bqueue.rs`): compacted and printed by range.
- `\texttt{...<T>>}` fails the gate's `>>` check: written `<T>{}>`.

- One failure in nine full runs of the ch. 7 tests, not reproduced. Two likely causes hardened: `mesh_harness.free_base`
  drew ports up to 60000, inside Linux's ephemeral range (32768-60999), so an outgoing connection could take a port
  between the check and the bind (now 20000-32000); the single-flight load slept 50 ms, short for 16 threads on a
  loaded machine (now 300 ms). Then 42 passed in five further full runs in a row (73-89 s each).

### Ch. 9 algorithms (2026-11-27)
- 60 questions in star order (12/24/16/8) over the brief's six sections: arrays, hashing and windows 1, 3, 5, 12-14,
  16, 36, 37, 51; stacks, queues and heaps 2, 4, 6, 10, 20, 21, 32, 38, 39; trees and graphs 7, 11, 23-27, 40-42, 53,
  55; dynamic programming 8, 28-30, 43-45, 56, 57; binary search and sorting 9, 15, 17, 31, 33, 46, 47, 58; small
  designs 18, 19, 22, 34, 35, 48-50, 52, 54, 59, 60. None of One Quant Book 20 ch. 1's 80 problems is repeated (no LRU,
  LFU, window maximum, running median, two-sum, reservoir sampling, top-k stream, merge intervals, Dijkstra, KMP, edit
  distance, LIS, Bloom filter, Fenwick tree, coin change, external sort); the interval store, the TTL cache and the
  CLOCK cache are the design questions instead. Settings from the work (token streams, logs, job graphs, racks,
  shards, caches) where they fit.
- Code in `code/interviews-3/09-algorithms/python/` (60 `iv_*.py`, each at most 40 lines and 88 characters, printed
  whole). `tests/test_solutions.py` checks every answer against a brute force on seeded random cases (every subset,
  permutation, alignment or walk on small cases; Floyd-Warshall closure; Dijkstra; Python's own parser for the
  expression evaluator, 300 random expressions, both sides required to raise on the same division by zero), the edge
  cases the stem names, and a mutant per question (inline, or `patched()`: a copy of the module with one text
  replaced). Stated costs are operation counts (sparse dot 667,000 against 1,667; string buffer 2,001,000 copies;
  naive banned-string scan 500 times the text). The replica-spread mutant (midpoint rounded down) is shown to loop
  forever under a two-second `SIGALRM`.
- Measured numbers pinned by the tests: consistent hashing on 20,000 keys (1.101/0.8855 of the mean with 100 points,
  2.5415 with one point, 8.8 % moved by an eleventh server, 90.675 % for hash modulo n), count-min on a Zipf(1.3)
  stream of 200,000 ids (14,731 distinct; mean overcount 4.38 and max 30 with 5 rows of 2,719; one row of 13,595:
  13.18 and 50,725; the largest-row mutant 291.47), CLOCK 101 misses against 150 without the reference bit.
- Defects found by the tests while writing: the expression evaluator built every operator's result before choosing
  one, so `1 + 0` divided by zero (now `operator` functions); the nearly-sorted heap held k + 1 items (now k, with
  push-then-pop, and the mutant is `heapreplace`); the first shingle hash added 1 to every id with a misleading
  comment (dropped; the mutant is now the outgoing weight $B^k$ instead of $B^{k-1}$, which makes a passage at
  another offset hash differently); the LCA stem said three levels where the example has two; several mutant
  expectations in the tests corrected to what the mutant really returns.
- Originality rewordings: answer 50 (a square-root claim, also untested, cut), answer 37 against One Quant Book 20
  ch. 1 (pushed once, popped at most once). `<<` inside `\texttt` written `<{}<`. No near neighbour at all for this
  chapter, so no `near-ok` line.
- Known results quoted without a test, named in the ledger: greedy list scheduling within 2 - 1/m, largest-first
  two-way split within 7/6, first-fit decreasing within 11/9, the cut property, Markov's inequality for count-min.

### Ch. 8 performance-coding (2026-11-27, written last)
- 30 questions, 6/12/8/4: vectorising (scatter counts, pairwise distances, gathers, segment sums, packed positions and
  document masks, einsum heads, a rolling mean), measuring (a median timer, `cProfile` on a slow tokenizer printed in
  the stem, operator counts, peak bytes, ABBA rounds on a drifting fake clock), memory (in-place updates, a graph kept
  alive by a running loss, dtype promotion, training-state bytes, a preallocated KV cache, chunked cross-entropy,
  checkpointing measured with `saved_tensors_hooks`), compilation (recompiles counted by dynamo's counters, bucketing),
  Triton under the interpreter (masked add, row softmax, tiled matmul, fused residual + RMSNorm, causal attention with
  an online softmax, cross-entropy with an online log-sum-exp), and serving (continuous batching, padding-minimal
  batching by DP, a block-level prefix cache with a parent-chained key).
- Every cost is a count (bytes, calls, nodes, graphs, elements copied), never a time; a fake clock for the timer and
  drift questions. Each test runs a mutant; Triton mutants are written to a tempdir file by `patched()` because
  Triton's `jit` reads the kernel source from its file. `lab.gpusim` (frozen 2026-11-27 12:58) is not used: no answer
  needed a transaction count.
- The gate's cross-stem test caught the online-softmax wording of ch. 4 Q48 in the attention stem (reworded). Reading
  ch. 4 then showed two planned questions repeating it (left-padded batched generation, ch. 4 Q46; a paged KV cache,
  ch. 4 Q36): both replaced, by padding-minimal batching (Q18) and a prefix cache (Q30).
  Originality hits reworded (a quadratic-cost phrase, a gradient phrase, the Adam-sharding phrase, a sum-of-terms
  phrase). Two near-ok lines for Q17 (Book 8 ch. 4 Q2, Book 7 ch. 6 Q2). Ledger: "No external facts", no GPU figure.
- Facts the tests pin: NumPy 2 weak Python scalars (`np.sqrt` promotes, `math.sqrt` does not); PyTorch 0-d tensors
  not promoting; NumPy's temporary elision above about 256 KiB; Adam's moments created at the first `step`;
  `dynamo.config.recompile_limit == 8` (torch 2.14.0+cpu); `np.add.reduceat` on empty segments.
- Not checked: Book 7's ch. 8 (profilers), 10 (Triton) and 11 (FlashAttention) boxes were not written yet, so ch. 8
  could not be gated against them; rerun the gate once they exist.

## Reader findings

Seven fresh readers (R1-R7, files in `readers/`), 131 findings. Each was rechecked by the writer, with a probe where
code was involved, and fixed in the canon (stem, answer, code, test); where a test could not catch the wrong version,
it was strengthened so the mutant fails, and the mutant was kept. Verdicts: 131 fixed, 0 rejected.

### R1 (ch. 1-2): 16 findings, 16 fixed, 0 rejected

- `iq:iv3:implement-classical-ml:2` fixed: argmin returns the first NaN: the NaN centre wins every point (answer
  reworded).
- `iq:iv3:implement-classical-ml:4` fixed: keeps only about three correct digits (relative error near 2e-3).
- `iq:iv3:implement-classical-ml:32` fixed: the y-every-round version diverges (F = ybar + m eta s(x)); test now
  asserts 10 < 60 < 200-round MSE and pins 58.6, 0.44, 723.
- `iq:iv3:implement-classical-ml:35` fixed: per-vector rate is the slowest of lambda_{i+1}/lambda_i (0.36, 0.40, 0.12
  here); 3e7 multiplications per product, two per pass.
- `iq:iv3:implement-classical-ml:37` fixed: reversed: huge for km, tiny for mm; new mutant (tol unscaled) run on the
  data in thousandths, inertia more than twice the right one for one seed.
- `iq:iv3:implement-classical-ml:39` fixed: deep ties change even the training impurity (0.0133 vs 0.0170 by library
  seed, now asserted); purity test: best_split returns zero-gain splits, mutant without it grows 321 nodes against 161
  (asserted).
- `iq:iv3:implement-classical-ml:21` fixed: zero variance gives +inf - inf = NaN for every query; floor invariant to
  the units of the whole data set.
- `iq:iv3:implement-classical-ml:1` fixed: the printed expression peaks at two n x k arrays, about 1.6 GB.
- `iq:iv3:implement-classical-ml:28` fixed: the distance line holds about three chunk-by-n arrays: 25 GB at 1,024,
  near 3 GB at 128; the tautological mutant check replaced by the n_c-denominator mutant run against
  silhouette_samples.
- `iq:iv3:implement-classical-ml:38` fixed: unshifted log-softmax gives -inf for every class, the softmax NaN.
- `iq:iv3:implement-classical-ml:26` fixed: pandas 2 guesses one format from the first value (silent month-first, or
  an error above 12).
- `iq:iv3:implement-classical-ml:15` fixed: lambda_max 1.09 with the intercept column: bound about 0.37, limit about
  5; the unpenalised gradient creeps to 0, so the rule fires late; follow-up restricted to the penalised loss.
- `iq:iv3:implement-classical-ml:27` fixed: bracketed the running-mean sentence.
- `iq:iv3:implement-classical-ml:14` fixed: iqwrong: stacking sqrt(lambda) I, or adding lambda to the diagonal of A^T
  A.
- `ch:iv3:how-to-practise (star times)` fixed: preface gives this book's own times, code included: 5/10/20/30-45 min;
  ch. 1's "whole round" and plan sentence aligned.
- `ch:iv3:how-to-practise (each answer has a mutant)` fixed: ch. 2 q28, q37 and q39 now run real mutants (q36's deal
  of rows kept: it is the wrong fold assignment, run on the groups).

### R2 (ch. 3): 15 findings, 15 fixed, 0 rejected

- `iq:iv3:implement-deep-learning:12` fixed: entry (i, j) subtracts row j's dot product; only the diagonal is right.
- `iq:iv3:implement-deep-learning:36` fixed: the identical-gradients sentence dropped: reused keys make equal-shaped
  layers start identical and others correlated.
- `iq:iv3:implement-deep-learning:2` fixed: code: the floor is now 1e-6 max(1, abs(f)), above the eps abs(f)/h noise;
  test adds a large-f case with a true zero entry (new floor below 2e-4 on 200 points, the old fixed floor scores
  1.0).
- `iq:iv3:implement-deep-learning:9` fixed: default einsum uses its own loops; optimize=True, @ or tensordot reach
  BLAS.
- `iq:iv3:implement-deep-learning:23` fixed: code: training on one row now raises ValueError before the running
  variance is touched; tested.
- `iq:iv3:implement-deep-learning:27` fixed: code: gradients start as None and off-path entries are skipped; test
  records a second output before grad.
- `iq:iv3:implement-deep-learning:13` fixed: follow-up: np.add.at was rewritten in NumPy 1.25, no longer much slower
  (no timing claim).
- `iq:iv3:implement-deep-learning:10` fixed: optimisers skip a None grad; the real hazards named (unfreeze loop,
  parameter counts, DDP buffer broadcast).
- `iq:iv3:implement-deep-learning:24` fixed: about k_h k_w / s^2 times the input.
- `iq:iv3:implement-deep-learning:15` fixed: test now runs a mutant (mask left out of the backward pass) and asserts
  it disagrees with autograd.
- `iq:iv3:implement-deep-learning:21` fixed: code: the dead max(1, ...) removed, sentence dropped; the tautological
  mutant replaced by the step/warmup schedule, run (0 at step 0, below the peak at step 99).
- `iq:iv3:implement-deep-learning:14` fixed: test comment corrected (1 instead of 6) and the tangent-product mutant
  run.
- `iq:iv3:implement-deep-learning:7` fixed: 1 - p (0.7 for the test's p = 0.3).
- `iq:iv3:implement-deep-learning:37` fixed: output position (u, v) contributes to padded pixel (i + s u, j + s v).
- `iq:iv3:implement-deep-learning:39` fixed: 31 batches of 32 or 33 rows per epoch.

### R3 (ch. 4): 23 findings, 23 fixed, 0 rejected

- `iq:iv3:implement-llm-parts:5` fixed: Jensen holds only for equal lengths; the reader's counterexample quoted (4.19
  against 7.24).
- `iq:iv3:implement-llm-parts:29` fixed: reversed: without the reference terms, pairs already ranked correctly are
  pushed less.
- `iq:iv3:implement-llm-parts:34` fixed: position reset matters for learned absolute positions; with rotary and the
  mask only differences matter.
- `iq:iv3:implement-llm-parts:39` fixed: stride s gives every scored token at least C - s of context; C - 1 is nearly
  disjoint; C/2 the compromise.
- `iq:iv3:implement-llm-parts:28` fixed: iqwrong now separates zero_grad at the top (loss never moves, as in the
  listing's loop) from zero_grad after the step; the leaking-mask sentence restricted to shifted targets.
- `iq:iv3:implement-llm-parts:26` fixed: the eos target is per-example noise that teaches the distribution of document
  starts; masking is a choice.
- `iq:iv3:implement-llm-parts:37` fixed: the break also drops finished hypotheses below the beam: a convention (width
  1 = greedy), 92 of 600 differ without it.
- `iq:iv3:implement-llm-parts:3` fixed: code: frozen tensors skipped (the stem asks for trainable values), tested; the
  remove_duplicate contrast rewritten (the default gives the same breakdown).
- `iq:iv3:implement-llm-parts:17` fixed: a real prefix pair: <|end and <|endoftext|>.
- `iq:iv3:implement-llm-parts:25` fixed: at most one character less than the longest stop string.
- `iq:iv3:implement-llm-parts:42` fixed: zero advantage gives no gradient either.
- `iq:iv3:implement-llm-parts:38` fixed: PyTorch's global CPU and CUDA generators added.
- `iq:iv3:implement-llm-parts:4` fixed: the copy task's loss falls far faster and lower: the symptom.
- `iq:iv3:implement-llm-parts:23` fixed: iqwrong replaced by the real slip (the cumulative sum including the token
  itself); the guarantee stated for p > 0.
- `iq:iv3:implement-llm-parts:48` fixed: two numbers and one output vector per query.
- `iq:iv3:implement-llm-parts:49` fixed: the convention stated: the loop feeds the 10th token, so 14; stopping at once
  leaves 13.
- `iq:iv3:implement-llm-parts:36` fixed: code: append raises before recording anything, so a failed first append
  leaves no entry; tested.
- `iq:iv3:implement-llm-parts:31` fixed: advantages zero up to rounding of the mean (within about 1e-10).
- `iq:iv3:implement-llm-parts:32` fixed: argmax does not accept boolean tensors.
- `iq:iv3:implement-llm-parts:1` fixed: 186 of 200, now asserted by the test.
- `iq:iv3:implement-llm-parts:13` fixed: the np.where-then-delete mutant written and run: [7, 7, 7] becomes [9].
- `iq:iv3:implement-llm-parts:20` fixed: rtol=0 in q20 and q49, so the stated 1e-12 and 1e-10 are what is checked.
- `iq:iv3:implement-llm-parts:28 (minor: leaking mask)` fixed: the targets here are drawn apart from the inputs, so a
  leaking mask gives no shortcut; said so.

### R4 (ch. 5 and 8): 22 findings, 22 fixed, 0 rejected

- `iq:iv3:implement-rl-and-generative:5` fixed: real NaN-gradient bug: code now makes log p finite inside the where
  before the product; test checks finite gradients equal to Categorical's, 0 on masked actions, and that the single-
  where mutant gives NaN everywhere.
- `iq:iv3:implement-rl-and-generative:29` fixed: without noise every sample goes to the large mode (share 0, spread
  about 0.001); test now asserts both.
- `iq:iv3:implement-rl-and-generative:28` fixed: confirmed: the rollout-sign mutant passed at 3000 simulations;
  iqwrong now names the terminal-view mutant (asserted: 11 of 12 wrong) and the test runs the rollout mutant at 50
  simulations (at most 30 of 60 right, against at least 50).
- `iq:iv3:implement-rl-and-generative:8` fixed: with self-loop terminals I - P is singular at gamma = 1 for every
  policy; invertibility for gamma < 1 does not depend on them.
- `iq:iv3:implement-rl-and-generative:2` fixed: the carried value is everything after it, episodes two and three
  chained.
- `iq:iv3:implement-rl-and-generative:9` fixed: nine and 99 times.
- `iq:iv3:implement-rl-and-generative:10` fixed: the deficit is nearly uniform, about 0.2; the sentence now says what
  the test checks.
- `iq:iv3:implement-rl-and-generative:4` fixed: float64 matters at the start, in 1 - alpha_bar (2e-4 relative in
  float32 at k = 1, checked).
- `iq:iv3:implement-rl-and-generative (test numbering)` fixed: test_q3 to test_q8 renamed so that test_qN tests
  question N.
- `iq:iv3:performance-coding:5` fixed: confirmed: data_ptr only shows the update is in place; test now counts
  allocations with torch.profiler (12 bytes against 60,024 for the p.sub_(lr * b) mutant, which keeps every data_ptr)
  and matches SGD over 5 steps.
- `iq:iv3:performance-coding:7` fixed: the prefix-sum route cancels large totals; bincount or a float64 prefix sum.
- `iq:iv3:performance-coding:23` fixed: iqwrong: right while values stay above about -87, NaN below; the fill must be
  -inf.
- `iq:iv3:performance-coding:3` fixed: F.cross_entropy forms the log_softmax buffer; fused kernels avoid it.
- `iq:iv3:performance-coding:4` fixed: stem gives the warm-ups (0.3, 0.2 s) and the hiccup's position (the tenth).
- `iq:iv3:performance-coding:29` fixed: stem places the long request at the head of every four; mean 31.125.
- `iq:iv3:performance-coding:20` fixed: stem gives the additive drift (call c costs 1 + 0.01c), 11 rounds of 5, and
  the 55 + 55 baseline.
- `iq:iv3:performance-coding:30` fixed: real leak: acquire now checks capacity first and raises before taking
  anything; test: a request sharing its first block then failing leaves the count unchanged, and all blocks evictable
  after release.
- `iq:iv3:performance-coding:21` fixed: code: loss as log-sum-exp minus the saved target logit; test: logit 120 gives
  PyTorch's 61.0397, the log-of-probability mutant gives inf.
- `iq:iv3:performance-coding:11` fixed: the 100 roundings in between: about 0.004 typically, 0.016 at worst.
- `iq:iv3:performance-coding:10` fixed: the mutant stays causal; wrong pairs and wrong softmax axis.
- `iq:iv3:performance-coding:1` fixed: speed claim replaced by a count (one pass, no per-element dispatch).
- `iq:iv3:performance-coding:14` fixed: a later backward raises; the real cases are a loop without backward under
  grad, and retain_graph.

### R5 (ch. 6): 21 findings, 21 fixed, 0 rejected

- `iq:iv3:debug-ml-code:1` fixed: the two numbers are the untrained model's; stem now says the loss returns them and
  training stalls; answer derives the all-pairs loss (mean of (yhat - ybar)^2 + var y) and says both equal var y at
  the stall.
- `iq:iv3:debug-ml-code:54` fixed: confirmed: the 5 % check passed only through atol; check now atol=0 against the
  exact gradient of the same float16 forward (within 1 %), and the test asserts the smallest entry stays about 77 %
  off the float32 gradient at 2^12 and 2^15, the float16 loss is 0, and 2^16 gives NaN; answer explains forward
  rounding, subnormal entries and the infinite backward seed.
- `iq:iv3:debug-ml-code:26` fixed: reversed: early rows sum small, late rows large.
- `iq:iv3:debug-ml-code:27` fixed: 0.1 x 0.5^1000 is about 1e-302, not 0 (checked).
- `iq:iv3:debug-ml-code:37` fixed: a coincident pushed pair gets zero gradient; torch.linalg.norm returns 0 at 0
  (checked), the hand-written sqrt gives NaN.
- `iq:iv3:debug-ml-code:42` fixed: iqwrong narrowed to rotate at position 0 (attention output at 0 does differ);
  paragraphs 3 and 4 now name two different bugs.
- `iq:iv3:debug-ml-code:41` fixed: masked_fill with -1e9 on float16 raises (checked); an additive -1e9 becomes -inf.
- `iq:iv3:debug-ml-code:14` fixed: 1/p infinite once p underflows, then inf x 0 = NaN; stem gives the second row
  (100.157 rechecked).
- `iq:iv3:debug-ml-code:24` fixed: the block keeps the input's spread of 2.89.
- `iq:iv3:debug-ml-code:51` fixed: stem names column 7.
- `iq:iv3:debug-ml-code:3` fixed: a real wrong answer: the mean's axis fixed, std(axis=1) left.
- `iq:iv3:debug-ml-code:20` fixed: a real wrong answer: axis=0 kept with keepdims=True.
- `iq:iv3:debug-ml-code:4` fixed: a perfect-model test catches it only with an exact assertion.
- `iq:iv3:debug-ml-code:15` fixed: nothing random: an all-darker test passes on the bug.
- `iq:iv3:debug-ml-code:11` fixed: clip fires whenever the true norm exceeds a quarter of the threshold.
- `iq:iv3:debug-ml-code:53` fixed: one spacing below zero, about 9 below the true value.
- `iq:iv3:debug-ml-code:42 (paragraphs 3-4)` fixed: merged into the Q42 entry above: different pairings for q and k
  (caught) against a layout mismatch with a checkpoint (not caught).
- `iq:iv3:debug-ml-code:2` fixed: the second row holds 2.179.
- `iq:iv3:debug-ml-code:35` fixed: O(NC) against O(N).
- `iq:iv3:debug-ml-code:8` fixed: the bug's weights are wrong by more than 1.
- `iq:iv3:debug-ml-code:14 (stem)` fixed: stem now gives the second row, logits (1, 2) and label 1.

### R6 (ch. 7): 21 findings, 21 fixed, 0 rejected

- `iq:iv3:distributed-and-systems-coding:20` fixed: confirmed: the estimate left out the request in service, so served
  requests ran to 6 s against a 5 s deadline; offer() takes in_service_left, the simulation passes it; counts against
  5 s now (200 served, 46 refused, all within 5 s, median 4.6; unbounded 21 of 200 on time); the old estimate kept as
  a mutant (21 on time, median 5.6).
- `iq:iv3:distributed-and-systems-coding:39` fixed: confirmed: with a slow client the producer is cancelled in q.put
  and the generator's finally ran only at loop shutdown; produce opens it with contextlib.aclosing; the test reads the
  flag when stream returns, slow client, and the no-aclosing mutant leaves it unset.
- `iq:iv3:distributed-and-systems-coding:21` fixed: confirmed: a short model output raised in the batcher thread and
  killed it; the length check is now inside the try, so the batch's futures fail and the loop goes on; test with a
  model one row short (four futures raise, thread alive, next request served).
- `iq:iv3:distributed-and-systems-coding:18` fixed: marker and a maximum record size (16 MiB) checked as soon as the
  header is in, before the length is trusted; test flips a length's high byte and gets ValueError after 5 good frames;
  answer says a corrupted length below the maximum still looks like a partial write.
- `iq:iv3:distributed-and-systems-coding:27` fixed: slots balanced, ranks not (94/88/84, checked from the assignment);
  answer adds equal step counts per rank (truncate, pad with weight 0, or an all-reduced stop flag).
- `iq:iv3:distributed-and-systems-coding:7` fixed: both loads break strict aliasing.
- `iq:iv3:distributed-and-systems-coding:12` fixed: state after the last batch reads (epoch, number of batches),
  resumes at next epoch batch 0 (checked against the code).
- `iq:iv3:distributed-and-systems-coding:13` fixed: bisect_left lands on an empty file; windows 0 and 3 are the first
  of files 0 and 4 (checked).
- `iq:iv3:distributed-and-systems-coding:1` fixed: all-gather skips chunk r + 1.
- `iq:iv3:distributed-and-systems-coding:22` fixed: test now runs 16 threads on one key: 1 load, and the check-then-
  compute mutant 16 (was 8 threads); answer matches.
- `iq:iv3:distributed-and-systems-coding:31` fixed: the 10 calls now come from 10 threads behind a barrier while the
  probe is out; still 1 call, 10 refused.
- `iq:iv3:distributed-and-systems-coding:35` fixed: confirmed by probe: unsanitised buggy build clean in 4 of 10 runs;
  answer says only some runs show it, TSan every run.
- `iq:iv3:distributed-and-systems-coding:32` fixed: 1009 explained (reserve 10 + 0.1 x 9,999, the first earning capped
  away); test asserts an eleventh healthy retry is refused.
- `iq:iv3:distributed-and-systems-coding:9` fixed: the lab transport sends the empty frame; the receiver raises
  ValueError on zero bytes (Q9 and Q11 answers).
- `iq:iv3:distributed-and-systems-coding:10` fixed: the send is a blocking sendall relying on socket buffers; large
  pieces couple the stages.
- `iq:iv3:distributed-and-systems-coding:23` fixed: wait(lock, st, pred) returns pred(): a worker with room takes up
  to window more inputs; st.stop_requested() would stop at once; code comment corrected.
- `iq:iv3:distributed-and-systems-coding:30` fixed: iqwrong: a span can run past the end of the file by the header's
  size.
- `iq:iv3:distributed-and-systems-coding:37` fixed: one dtype: 160 against 1,600 bytes, a tenth (or 120 against 800 in
  float32); test's ratio assertion now float64 against float64, 0.1.
- `iq:iv3:distributed-and-systems-coding:38` fixed: snapshot is recursive (tensors cloned, dicts/lists rebuilt, plain
  values kept); test saves a model + Adam state_dict and a step, mutates both after save, checks the copy.
- `iq:iv3:distributed-and-systems-coding:8` fixed: test runs retry with a no-jitter rng stub (all fourth waits 0.8)
  instead of a self-evident set; answer says the slept-time deadline leaves out call time and a production version
  uses an injected clock.
- `iq:iv3:distributed-and-systems-coding:36` fixed: harness counts cross-node messages (28 flat, 4 leaders); the time
  ratio is computed from those counts.

### R7 (ch. 9): 13 findings, 13 fixed, 0 rejected

- `iq:iv3:algorithms:54` fixed: confirmed: (0,1),(2,3) fails the degree check; example now two balanced cycles; test
  asserts them None and keeps the no-length-check mutant ([0, 1, 0]); rebuild([]) returns [] (it raised).
- `iq:iv3:algorithms:18` fixed: confirmed (lr * .5 gave 10, 3 % 2 gave 3); tokeniser covers the input with a catch-
  all, numbers accept .5 and 3e-4, exactly one number left at the end; tests for those, two operands, unknown
  characters, and the old findall tokeniser kept as a mutant.
- `iq:iv3:algorithms:58` fixed: reworded: distinct distances expose the mutant, only a tie at the k-th hides it.
- `iq:iv3:algorithms:19` fixed: confirmed: outer + cur * times was quadratic on sibling groups; code extends outer in
  place; answer gives the per-bracket cost and the 200-million-copy case; test times real against the old version
  (more than 10x on 1[a] x 20,000).
- `iq:iv3:algorithms:3` fixed: the empty rectangle pins the half-open convention; test asserts the inclusive mutant
  returns row 2's sum (> 0) there.
- `iq:iv3:algorithms:53` fixed: scan cost and build cost stated separately, the merged-list term named, dictionary
  links as the linear alternative.
- `iq:iv3:algorithms:22` fixed: iqwrong replaced by a really wrong format (marker only for a missing left child); the
  trimmed BFS noted as correct.
- `iq:iv3:algorithms:49` fixed: the root keeps a best list; suggest("") is the global top 3, asserted against the
  scan; mutant without the root list kept.
- `iq:iv3:algorithms:43` fixed: reworded: start from the vector end; reverse mode when it is a row on the left, here a
  column on the right.
- `iq:iv3:algorithms:14` fixed: the missing prefix step added (running sum never below P).
- `iq:iv3:algorithms:36` fixed: confirmed by probe (95/97 at the ends); stem says a token in the middle; answer gives
  both; test asserts the end case.
- `iq:iv3:algorithms:56` fixed: score 1 (checked) and the linear gap cost said.
- `iq:iv3:algorithms:32` fixed: candidates are the unoutput items among the first j + k + 1.
After the last fix (2026-11-27): TL2026 build 347 pp, 0 errors / 0 undefined / 0 overfull; `tools/gates.sh book
interviews-3` GREEN; `check_interview_book.py interviews-3 --cross` GREEN; ruff clean; pytest of every touched chapter
green (ch. 2: 44, ch. 3: 43, ch. 4: 52, ch. 5: 32, ch. 6: 63, ch. 7: 42 under a 6 GB memory cap, ch. 8: 32, ch. 9: 62).
