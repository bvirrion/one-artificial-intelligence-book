# Book 21 (interviews-2) --- progress

Writer: one Opus 5.5 agent (run file `sources/BATCH_BOOKS_7_21-22.md`, procedure `sources/BATCH_BOOKS_12-15_20.md`).
Rules: `sources/INTERVIEW_BOOKS.md`, then `../one-quant-book/sources/INTERVIEW_BOOKS.md` and its
`INTERVIEW_EXEMPLARS.md` (the clarity bar). Sibling: Book 20, `sources/interviews-1/PROGRESS.md` (its 111 reader
findings are the defects to avoid).

## State

**2026-11-27, sync read; writing.** Order: ch. 1-11, then 13-25, then 12 (after Book 7's frozen terms and gpusim entry).
All 25 chapters written and gated (ch. 12 last, after Book 7's terms and gpusim froze). Book at 306 pp, 0/0/0; interview gate GREEN (with the harvest extension); `--cross` GREEN.
`tools/gates.sh book interviews-2` GREEN (the earlier red on Book 22's `tests/checks.py` module name is gone).
**Reader pass and deepening done 2026-11-27 (see "Reader findings" and "Deepening" at the end): 327 pp, 0/0/0, gates GREEN, `--cross` GREEN.** **Phase C done 2026-11-27:** fresh build 306 pp 0/0/0; gates GREEN; `--cross` GREEN; `tools/test_code.sh interviews-2` GREEN under a 4 GB cap (531 test functions, 24 code chapters); `tools/figdata.sh interviews-2` with no diff; `FIGCHECK.md` (7 figures); numbers covered by each chapter's tests; repetition scan over all answers found no tic beyond labels. No term links (this book defines nothing). Phase D report sent to the coordinator.

| ch | questions | stars (1/2/3/4) | pages (outline) | state |
|---|---|---|---|---|
| 1 Tokenisers and Embeddings | 20 | 6/8/5/1 | 10 | written 2026-11-27: 12 pp (q pp. 5-8, answers 41-51), median 264 words (217-332), 20 tests in 4 s, no external facts, neighbours all < 0.40 |
| 2 The Transformer in Depth | 40 | 10/16/11/3 | 16 | written 2026-11-27: 18 pp, median 204 words (145-304), 40 tests in 2 s, no external facts; neighbours printed (0.48-0.52, all Book 20, read: same set-ups, different questions) |
| 3 Modern Architectures | 25 | 6/10/7/2 | 12 | written 2026-11-27: 12 pp, median 194 words (140-283), 25 tests in 1 s, no external facts (configs given as numbers, unattributed) |
| 4 Pretraining Data | 25 | 7/10/7/1 | 12 | written 2026-11-27: 11 pp, median 196 words (135-267), 24 tests + 1 NONNUMERIC in 2.3 s, no external facts |
| 5 Scaling Laws | 20 | 5/8/6/1 | 10 | written 2026-11-27: 9 pp, median 174 words (140-270), 19 tests + 1 NONNUMERIC in 4 s, no external facts (invented law) |
| 6 Training Runs | 30 | 7/12/9/2 | 14 | written 2026-11-27: 12 pp, median 197 words (146-276), 26 tests (2 `reference`) + 4 NONNUMERIC in 14 s, no external facts, no chart needed |
| 7 Post-Training | 35 | 9/14/10/2 | 15 | written 2026-11-27: 17 pp, median 167 words (127-266), 34 tests + 1 NONNUMERIC in 16 s, no external facts, no chart; neighbours 0.46-0.48 read (different questions) |
| 8 Reasoning and RL for Language Models | 30 | 7/12/9/2 | 14 | written 2026-11-27: 12 pp, median 167 words (124-225), 30 tests in 1 s, no external facts, no chart; no neighbour printed |
| 9 Evaluation | 35 | 9/14/10/2 | 15 | written 2026-11-27: 13 pp, median 142 words (110-231), 34 tests + 1 NONNUMERIC in 0.3 s, no external facts, no chart; uses `lab.evalstats` |
| 10 Interpretability and Alignment | 30 | 7/12/9/2 | 14 | written 2026-11-27: 12 pp, median 142 words (120-206), 29 tests + 1 NONNUMERIC in 22 s, no external facts (no study cited), no chart |
| 11 Safeguards and Security | 25 | 6/10/7/2 | 12 | written 2026-11-27: 9 pp, median 139 words (108-181), 25 tests in 3 s, no external facts, no attack text (planted markers and seeded features only), no chart |
| 12 Hardware and Kernels | 30 | 7/12/9/2 | 14 | written 2026-11-27 (last): 13 pp, answers median 181 words, 30 tests on torch and lab.gpusim, no external facts |
| 13 Distributed Training | 30 | 7/12/9/2 | 14 | written 2026-11-27: 11 pp, median 145 words (103-239), 30 tests in 4 s, no external facts, no chart |
| 14 Inference | 35 | 9/14/10/2 | 15 | written 2026-11-27: 14 pp, median 139 words (106-189), 35 tests in 4 s, no external facts, no chart; a chapter-level paragraph states the model and accelerator every stem assumes |
| 15 Back-of-the-Envelope Estimates | 25 | 6/10/7/2 | 12 | written 2026-11-27: 9 pp, median 134 words (123-167), 25 tests in 0.2 s, no external facts, no chart |
| 16 The Design Conversation | text | --- | 8 | written 2026-11-27: about 6 pp, 2,749 words, one dated box on two reused Book 20 ledger rows (low confidence stated), a sample opening in the worked-prompt form |
| 17 Designing LLM Systems | 12 | 0/0/3/9 | 18 | written 2026-11-27: 11 pp, answers median 412 words (369-517), 12 tests, no near neighbour at 0.45 |
| 18 Designing Applied Systems | 12 | 0/0/3/9 | 18 | written 2026-11-27: 8 pp, answers median 356 words (321-443), 12 tests |
| 19 Designing Classic ML Systems | 12 | 0/0/3/9 | 18 | written 2026-11-27: 8 pp, answers median 319 words (299-380), 12 tests |
| 20 Designing Multimodal Products | 8 | 0/0/2/6 | 12 | written 2026-11-27: 6 pp, answers median 344 words (295-372), 8 tests |
| 21 Paper Discussion | 20 | 2/6/6/6 | 18 | written 2026-11-27: 11 pp, six paper figures, answers median 176 words, 21 tests |
| 22 Your Project in Depth | 25 | 8/10/6/1 | 14 | written 2026-11-27: 10 pp, answers median 164 words, 12 tests + 13 NONNUMERIC |
| 23 Research Judgement | 25 | 5/10/8/2 | 14 | written 2026-11-27: 9 pp, one chart, answers median 153 words, 24 tests |
| 24 Behaviour and Collaboration | 25 | 12/10/3/0 | 12 | written 2026-11-27: 10 pp, answers median 156 words, shape tests |
| 25 Safety and Mission Views | 15 | 4/7/4/0 | 8 | written 2026-11-27: 7 pp, one dated box, 17 reused ledger rows, shape tests |
| **total** | **589** | | **339** | skeleton 39 pp, 0/0/0 |

Order of writing: ch. 1-11, 13-25, then 12.

## Set-up done at Phase A

- Briefs: `tools/briefs/book21.py` (25 chapters, 589 questions, 339 pp; the families, uses, star plans, tags, keep-clear
  lists, runs and facts of every chapter), generated by `python3 tools/make_briefs.py --book 21` into
  `sources/interviews-2/NN-*.md` (brief + empty ledger), `parts/interviews-2/part.tex`,
  `parts/interviews-2/solutions/solutions.tex` and the skeleton chapter and answer files. Ch. 16 is a text chapter, so
  make_briefs (fixed 2026-11-16) wrote no answers file and no `\ominputsol` line for it. `DEFINITIONS.md` is empty (this
  book defines nothing). **Do not rerun make_briefs.py once a ledger or part file has been edited by hand.**
- Entry file `one_ai_book_21_interviews_2.tex` (Book 20's, with number, title, `\bookline` and part paths changed),
  preface `parts/interviews-2/preface.tex`, role table `parts/interviews-2/tracks.tex` (regenerate with
  `.venv/bin/python tools/make_interview_tracks.py interviews-2` after each chapter, then rebuild).
- `tools/term_config/book21_en.py` (empty, as Book 20's).
- Originality tests: `code/interviews-2/originality/tests/test_originality.py` (the gate's own originality, as Book 20's)
  and `test_clear_of_book_20.py` (new: eight-word runs between any of our texts and any of Book 20's questions and
  answers, and the tf-idf cosine of our stems against Book 20's 655 stems at the gate's thresholds, with its near-ok
  lines; a mutant copied from Book 20 is caught both ways). 4 passed.
- Skeleton: TL2026 build 39 pp, 0 errors / 0 undefined / 0 overfull. `tools/gates.sh book interviews-2`: the interview
  gate GREEN (originality saw 948 lesson files, 2,862 interviewq stems, 2,249 harvest rows); every other step green
  **except "term links"**, which is RED only because `tools/termlink/books.py` has no entry 21 (reported, not edited).

## Conventions (Book 20's, unchanged)

**Tags.** Stars by target time, non-decreasing in a chapter. `\iqroles{}` from the series' eight plus `DS`, `MLE`;
`\iqfirm{}` from `frontier lab`, `big tech`, `applied AI`, `data team`, or `any` alone; `\iqlevel{}` junior, experienced
or both.

**Answers.** The result at once, the derivation, then `\iqwrong`, `\iqfollow`, `\iqwhy` where they earn their place.
Median about 170-200 words per chapter (gate floor 130 per chapter of 15 or more, 140 over the book). One star at least
25 words; three stars and up at least 100. No `\iqlookfor`, no `\emph{..}\index{..}`, no `\omterm`; a technique gets a
plain `\index{...}`. Terms keep their owner's wording; an answer may point to the owner in prose ("Book 10, chapter
2"); a stem never refers to other text, and may `\cref` only a figure or a listing.

**Design chapters (17-20).** A stem is a full prompt: the product, the scale stated as assumptions, and what the
interviewer wants at the end. The answer is the conversation, with `\ivround{N}`, `\ivsays{...}` for the
interviewer's interruptions and `\ivstop` before each round's model answer; every number in it (capacity, memory,
latency, cost, recall) comes from `code/interviews-2/NN-*/python/iv_*.py` and is asserted by `test_q<N>`. Each answer
ends with what a weak answer does and what one session cannot settle.

**Paper discussion (21).** About six invented papers, each printed as a figure (abstract, method, results table, one
chart) that its three or four stems `\cref`. Each paper's results come from a seeded simulation with a planted flaw and
a planted strength, so the critique is checked against the truth the simulation knows. No real paper is the subject of
a question, and no paper file of Books 1-19 is reused.

**Behaviour and views (22, 24, 25).** NONNUMERIC with reasons, except the numeric parts of ch. 22 (seed noise, an
interval on a gain). Answers give a plan, how to build one's own answer, an illustration with `[bracketed]`
placeholders for the reader's true facts, the classic wrong answer and follow-ups; no invented employer, history or
anecdote presented as true. Ch. 25 states each debate with the strongest published evidence on each side (ledger
rows), and tells the reader how to form and defend a view, never which view.

**Tests.** `code/interviews-2/NN-*/tests/test_solutions.py`: a `test_q<N>` for every question with a number or a
checkable claim (exact where possible, a seeded simulation beside every probabilistic value, a second route or a limit
case so that the test can fail the model and not only the arithmetic), the rest in `NONNUMERIC` with a reason. Helpers in
`code/interviews-2/NN-*/python/iv_*.py`. Under about 20 s per chapter on one thread; processor-sensitive digits are
`reference`. Dtype set in fixtures, never at module level (Book 20's Phase C trap).

**Ledgers.** `sources/interviews-2/NN-*.md`: fact rows `| F1 | ... |` with URL and access date, or the line
`**No external facts.**`. `- near-ok iq:iv2:... iq:...: <how it differs>` accepts a flagged neighbour (lesson box or
Book 20 stem).

## Keeping clear of the lesson books, of Book 20 and of Book 22

1. Before a chapter: `.venv/bin/python tools/check_interview_book.py --lesson-iq <the brief's ranges>` and read every
   box; grep the owner chapters' exercises and weekend-problem `\item`s for the planned derivations (Book 20's ch. 22
   trap: the avoid list holds only boxes). Read the Book 20 questions the brief lists by label, and their answers.
2. Ask something else: a whole model where Book 20 asked one layer, a run's log where it asked a formula, a design
   decision where a box asks an explanation. A classic idea already asked is skipped or asked as a harder question
   built on it.
3. Gates: `check_interview_book.py interviews-2` (eight-word runs against every lesson file and the harvest, tf-idf
   against lesson boxes, no two of our stems sharing a run), `--cross` (stems across Books 20-22), and
   `code/interviews-2/originality` (Book 20, both ways). After a chapter: `--neighbours NN-chapter`, then read them.
4. Book 22 split (proposed): this book asks to reason, estimate, read and decide; Book 22 asks to write or fix code.
   Before ch. 6, 13 and 14, read Book 22's brief (`tools/briefs/book22.py`, read-only) for its ch. 4, 6, 7 and 8.
5. The fresh readers get each chapter's keep-clear list with the chapter.

Lesson boxes in the owner ranges (counted 2026-11-27 with `--lesson-iq`): B5.1-6 41, B5.7-13 43, B5.14-23 68, B6.1-17
100, B6.18-26 45, B9.1-14 84, B9.15-22 48, B9.23-30 49, B11.1-16 97, B11.17-28 72, B17.1-17 102, B18.1-15 103, B8.1-26
136, B10.1-26 152, B15.14-21 47, B15.27-28 12, B16.1-28 168, B13.17-25 55, B19.1-16 96, B19.17-24 48.

## Harvest

The local harvest (`sources/interview-harvest/pass1.jsonl`, 2,249 rows, Book 20's) is thin on this book's ground:
counting rows by keyword only (no wording read), 0 on tokenisers, 0 on caches, 2 on preference methods, 0 on scaling
laws, 2 on interpretability, 0 on safety, 2 behavioural, 14 on GPUs and kernels, 3 on distributed training, 45 on
"design". **An extension is requested in the Phase A report** (topics, kinds of host, about 70 pages); nothing is
fetched until the main session says the user approved. Meanwhile every chapter is written against the lesson books,
Book 20 and the existing harvest, and the harvest check is rerun over every chapter once the extension exists.

## Page projection (Phase A)

Outline 339 pp. Book 20 printed 376 pp for 319 in its outline (0.57 pp a question). At that rate the 545 short-answer
questions take about 310 pp; the 44 design prompts, whose answers are conversations, about 1.5 pp each, 66 pp; ch. 16
8 pp. So about 380-400 pp all-in, 12-18 % over the outline, from the answers' length, not from extra topics. Recheck at
ch. 10 and ch. 20.

## Pointers into this book from written books

- Book 20, `parts/interviews-1/preface.tex:14`: Book 21 covers language models, systems, design and research.
- Book 20, `01-how-to-train.tex:17`: the depth round (own work, a research talk), "Book 21 prepares it" -> ch. 21 (a
  research talk) and ch. 22.
- Book 20, `01-how-to-train.tex:19`: the design round, "Book 21 has a part on it" -> Part III (ch. 16-20).
- Book 20, `01-how-to-train.tex:21`: behaviour and views on the field, "Book 21 ends with it" -> Part V (ch. 24-25).
- Book 20, `01-how-to-train.tex:87`: "then Book 21's chapters for your role" -> the tracks table.
- Book 20, `sources/interviews-1/PROGRESS.md:364`: hardware questions are Book 21 ch. 12.
- Book 19 ch. 24 (lines 26, 119): the interview books hold no projects. True here.
No other pointer (`grep -rn "Book 2[12]" parts/ sources/*/PROGRESS.md tools/briefs/`).

## What Book 7 must contain

For ch. 12 (and recalls in ch. 13 and 15): the terms reserved for it in `sources/SERIES_DEFINITIONS.md` as ruled at
this run's sync (roofline plot, memory bandwidth, memory wall, GPU memory, float16, bfloat16, mixed precision, loss
scaling, CUDA, Triton, FlashAttention, micro-kernel, blocking, BLAS, fusion, XLA, NVLink, InfiniBand, RDMA, fat tree,
NUMA, performance model, PUE, cost per run). Ch. 12 cites Book 7 by the outline's chapter numbers in prose.

## For the shared docs

(Nothing yet.)

## Next action

Wait for the main session's verification and the fresh readers; fix what they find, log each finding here.

## Page projection at ch. 20 (for the coordinator)

246 pp after ch. 1-11 and 13-20. The four design chapters came out at 11, 8, 8 and 6 pp against 18, 18, 18 and 12
outlined: each worked answer is 300-500 words (three rounds, two interruptions, a weak-answer paragraph), and twelve
of them fill about 8 pp in this layout. Not padded. Remaining as outlined: ch. 21 18 pp, 22 14, 23 14, 24 12, 25 8,
ch. 12 14 = 80 pp, so the book should close at about 315-330 pp, below the 380-400 the sync accepted. If the
coordinator wants the design chapters longer, the natural lever is a fourth round per answer (a follow-up on cost or
failure), about +50 % per chapter; not done unless asked.

## Chapter notes

- **Ch. 12.** 30 questions, 7/12/9/2, written last after reading `sources/hardware/DEFINITIONS.md` and the frozen
  gpusim entry (sha256 c536f068... checked). Every device figure is an assumption in the stem (1,000 TFLOP/s,
  3.2 TB/s, SM limits, 100 SMs), so no ledger row; formats read from torch; sectors, bank conflicts, atomics, shuffles
  and barriers counted on `lab.gpusim` with three transposes and three reductions in `python/iv_kernels.py`;
  occupancy from `gpusim.occupancy(CC80, ...)`. q19 and q20 swapped stars (2 and 3) to keep stars non-decreasing.
  q22 rewritten to bfloat16 only (beta2 0.999 -> 1.0, lost additions, bias correction) after its float16 half
  matched Book 20 ch. 15 q24 (0.49). Four originality runs reworded. Book 7's ch. 7-28 interview boxes were not yet
  written when this chapter was: `--cross` must be rerun when Book 7 closes. 13 pp.

- **Ch. 25.** 15 questions, 4/7/4/0. Debate answers (q4-q11) give the published evidence on both sides with the
  limits each paper's authors state, cite works by authors only (no firm named anywhere in the chapter), and take no
  side; plan answers leave blanks. One dated box (four trends: compute, task horizons, open-model lag, text stock).
  17 ledger rows, all reused from Books 6, 17, 18 and 19 ledgers (not refetched; the main session may want to
  recheck the volatile ones, F3 and F4). Four originality runs against Books 6, 17 and 18 reworded. Near neighbour
  read and kept: q11 against Book 18's "what should a published evaluation contain" (0.47). 7 pp.

- **Ch. 24.** 25 questions, 12/10/3/0, all NONNUMERIC: each answer is a plan, an illustration with blanks in square
  brackets for the reader's own facts (never a story to borrow) and a practice line; the test file checks that shape
  (at least three blanks per story answer). Every prompt set in machine-learning work, clear of One Quant Book 19
  ch. 19 and Book 19 ch. 17-23 boxes. Near neighbour read and kept: q4 (why evaluations) against Book 19's "why this
  team" (0.46). 10 pp.

- **Ch. 23.** 25 questions, 5/10/8/2, every judgement made quantitative (value of information, Bayesian updates, the
  label-noise floor, Simpson's mix, an exact sign test, sunk cost per remaining month, a streak stopping rule that
  kills 31 % of good ideas, geometric tuning returns, a ladder of scales, a knapsack of five experiments where greedy
  loses 0.2). One chart stem (q20): ten recipes, proxy against full run, from a seeded draw (`figures/fig_proxy.py`);
  recipe 1's label offset so that "5" and "1" do not read as "51". Kept clear of Book 11 ch. 17-28 and Book 6 ch. 23
  boxes and Book 20 ch. 21. One NONNUMERIC (q3). Near neighbour read and kept: q9 against Book 11's seeds project
  (0.46). 9 pp.

- **Ch. 22.** 25 questions, 8/10/6/1, five sections as briefed (the last titled "Preparing a project to defend":
  stems may not say "Book N", so the series' project chapters become "a project a textbook walks through"). 12
  computed answers with seeded checks (range-to-spread constant, best-of-20 optimism, timing warm-up, grader
  attenuation); 13 structural answers in NONNUMERIC. Kept clear of Book 19 ch. 22-24, Book 11 ch. 25 and quant
  Interviews II ch. 20 (no two-minute walk-through, no "which part was yours", no "what would you change" stem). Near
  neighbour read and kept: q10 against Book 11 `hyperparameter-search:5` (0.50; there the best of 200 on validation,
  here the best of 20 chosen on the test set, quantified). One answer run reworded (Book 11 ch. 6). 10 pp.

- **Ch. 21.** Six invented papers printed as figures (abstract, method, table, chart; tcolorbox inside `omfigure`),
  A-E by others, F the reader's own. Each is generated by a seeded simulation in `iv_papers.py` that knows the
  planted truth; `figures/fig_papers.py` writes `figdata/interviews-2/21-paper-discussion/*.csv`. Flaws: one seed per
  arm (A), untuned baseline and a rate over answered questions only (B), leakage found by a date split (C), a reward
  model that mostly measures length (D), a gain fitted as a pure power law that cannot change sign (E), a curriculum
  gain that fades by the end of training (F). 20 questions, 2/6/6/6; 21 tests incl. one that checks every printed
  table value against the simulation. Fixes on the way: 'any' may not stand beside another employer tag; q15 was
  0.69 from Book 11's `designing-an-experiment:3` and was reworded; Book 7's new ch. 6 now shares a run with my ch. 2
  q5 answer ("a float32 master copy of the weights"), reworded on my side. Near neighbours read and kept: q3 and q6
  against Book 11's seeds project (0.47, 0.46), both quantified where Book 11 is qualitative. 11 pp.

- **Ch. 20.** Eight worked prompts: voice (meeting transcription, a car assistant with on-device fallback; 3-star; a
  clinic booking line with Erlang B lines), images (text-to-image service, visual search over a clothing catalogue,
  invoice reading with arithmetic checks), video (archive scene search, where captioning dominates the cost; a
  five-second clip service). Kept clear of Book 13's real-time voice latency-budget, barge-in and cascade-vs-duplex
  prompts, the ViT token-count prompt, CLIP image search, watermark design and Book 20 ch. 26. One stem ending
  reworded (shared with Book 5 ch. 22). 6 pp.

- **Ch. 19.** Twelve worked prompts: recommendation (short-video feed objective and exploration share, two-sided
  rental marketplace with market randomisation, news cold start; 3-star), search (product search with position-bias
  swaps, legal search with a language model reranking and summarising, query understanding distilled from a language
  model), advertising (click-model pipeline with downsampling and delayed clicks, auction inputs and a mispredicted
  rate, budget pacing by seeded simulation), moderation (cascade at a 0.1 % base rate, review queues by expected harm
  with a seeded backlog, appeals beside a random audit). Kept clear of Book 15's candidate-generation, home-feed
  sizing, substitutes and fraud prompts, Book 18's threshold and enforcement prompts, and Book 20 ch. 27-28. One claim
  fixed while testing (labels needed to find 100 missed posts: about two million, not 100,000). 8 pp.

- **Ch. 18.** Twelve worked prompts: retrieval (company documents with permissions, help-centre assistant, code
  search; 3-star), agents (build-repair agent with its break-even, browsing research assistant, refund agent with a
  rules engine and approvals, five-step claims workflow), customer deployments (lender extraction, utility support
  with Erlang C staffing, hospital discharge letters, a feature on a cost limit, an on-premises 70B). Kept clear of
  Book 16's design boxes (memory, sandboxes, coding-agent test environments, computer-use infrastructure, cost caps of
  an agent platform, extraction-service first build and review policy) by choosing other products or other questions.
  Helper `iv_design_applied.py`. Gate green at the first run; 8 pp, answers median 356 words.

- **Ch. 17.** Twelve worked prompts: three 3-star (fine-tuning service, batch API on the interactive fleet, metrics
  store), then training (data pipeline, control plane of a 90-day run, shared experiment pool), serving (multi-region,
  small/large routing, million-token documents) and platforms (eval service, RL rollouts, release gate). Each answer:
  result first, three rounds with two `\ivsays` interruptions and `\ivstop`, a weak-answer paragraph. Inputs are stated
  by the interviewer in round 1. Helper `iv_design_llm.py` (Erlang C, MinHash banding, roofline decode, seeded router
  sweep and lognormal rollouts, `lab.clustersim.exact_overhead`). Two originality runs reworded (a stem ending shared
  with Book 10 ch. 21; a MinHash sentence shared with Book 20 ch. 4). Three numbers corrected while testing (80 h not
  79; three stops a day, not eight; the replay cost bounded).

- **Ch. 1.** Sections: Warm-ups (1-star), Costs, bugs and rows (2-star), Harder cases (3- and 4-star); sections follow
  stars, not families, so stars never go down. Helpers `python/iv_tokens.py` (BPE on our own paragraph, pretokenisers,
  digit groups, collator, appended merges, Zipf) and `python/iv_vectors.py` (AdamW unused rows, new-row bound, shared
  direction, IVF on three kinds of data, SSD pages). Facts from the repo itself: the frozen 512-token table and the
  ASCII base corpus (93 byte values). `\iqlevel` takes `junior, experienced`, not `both`.
- **Ch. 2.** Four sections (Warm-ups, Shifts/positions/norms/counts, Harder cases, Long cases). Measured: the lab
  block keeps `16d + hT + 4` numbers per token for backward; a gated, grouped-head block written out keeps
  `10d + 4 d_ff + hT + T/2 + 2` (keys and values repeated to full width; the `T/2` is the per-call mask over a
  batch of 2). Config roundings (11,008; 50,304) are asked in ch. 2 q37: ch. 3's "reading a config" must not repeat them.
- **Ch. 3.** Seeded router (`route(tokens, experts, k, skew)`: Gaussian logits plus a linear bonus) gives the drop
  and straggler numbers; recall of K pairs from a d x d state against softmax; bf16 rounds 0.999 to 1.0. Stem
  phrasing for model shapes trips the eight-word test easily (inference lesson files use the same phrases): vary
  "N blocks with heads of width 128" wording in every chapter.
- **Ch. 4.** `python/iv_corpus.py`: MinHash by exact permutations (keyed BLAKE2b for signatures on text), shingles
  under seeded edits (J = s/(2-s), s = (1-p)^k), chains merged by union-find, a filter with a planted register bias,
  clean-window probability for n-gram tests. The near-neighbour scan covers every lesson box, not only the brief's
  keep-clear list: q3 first repeated Book 1's hash-collision box (0.57) and was replaced by exact dedup at scale.
  `NONNUMERIC` keys are question numbers (ints).
- **Ch. 5.** Invented law `1.8 + 300 N^-0.32 + 500 D^-0.30` (22 tokens/param at 1e23), written in a different
  form in each stem so no two stems share an eight-word run. `python/iv_scaling.py` wraps `lab.scaling`
  (`compute_optimal`, `fit_best`, `fit_law`, `bootstrap_law`) on 25 seeded isoFLOP runs (1e17-1e19, noise 0.01).
  Phrases to avoid in answers (lesson text): "a straight line in log-log axes has no floor", "the loss per token
  depends on what a token is".
- **Ch. 6.** `python/iv_runs.py`: tiny `lab.gpt` runs (width 64, 2 blocks, 64 positions, 160 steps, ~5 s each)
  with events (exact resume, reseeded generator, replay, schedule restart, batch change). At this size replay
  and schedule restarts barely show in the loss, so they became arithmetic questions; only the exact-resume
  test and a gradient noise scale use runs (`reference` tests). bfloat16 facts measured with torch: a running
  sum of 2.3 sticks at 1 024; 0.02 - 3e-5 rounds back; cross-entropy error 0.037 nats at logit spread 10.
- **Ch. 7.** `python/iv_post.py`: Bradley-Terry and DPO by autograd, k1/k3 KL estimators on seeded samples, the
  tilted optimum, a 40-reply linear toy under DPO (cosine 0.9: chosen falls in 99 % of seeds; cosine 0: 33.5 %),
  best-of-n by quadrature, a reward-model ensemble under best-of-16. q26 first asked the Bradley-Terry per-prompt
  offset, which repeats Book 4's `iq:rl:inverse-rl-and-reward-learning:4` in substance (0.48, under the print
  threshold's fail line but the same question): replaced by the ensemble question, and the offset point folded into
  q3's answer. The closed-form KL optimum stem hit `iq:rl:control-as-inference:6` (0.61) and was reworded around
  the numbers. Lesson phrases to avoid: "agree when both are right or both are wrong" (Book 9 ch. 12), "the
  reference's log probabilities computed once" (Book 9 ch. 8).
- **Ch. 8.** `python/iv_reason.py`: pass at k over mixtures, binomial and plurality votes (seeded, random tie-break),
  all-equal-group cost, log-normal stragglers (the 16,384 cap is hit in every batch of 4,096), sharpening over
  Beta(1.2, 0.8) rates (pass@1 0.602 -> 0.632, pass@64 0.994 -> 0.902), a planted verifier and a two-action
  REINFORCE toy (listing 4.7 % -> 94.8 % in 100 updates, true accuracy 0.29 -> 0.004), best-of-k through a noisy
  checker (ceiling 0.667), adaptive budgets, majority as a reward. Kept clear of Book 9's normalisation-by-length
  box and Book 11's pass@k estimator box. Phrases that tripped: "log-normal with a median of" (ch. 3 q16 stem),
  "what is the standard error of the difference" (Book 9 ch. 1).
- **Ch. 9.** `python/iv_evals.py` with `lab.evalstats` as the second route (paired_diff with passage clusters:
  naive p 0.025 against clustered p 0.10 on the seeded set; holm/bh; clustered agent se). q9 first asked a flaky
  all-must-pass gate, which sat at 0.54 from Book 11's `iq:ev:regression-testing:2` and asked the same thing:
  replaced by judge ties. Markdown backticks in an answer broke the build (use `\texttt{}` and `\_`). Phrases that
  tripped: "what is the standard error of a score" (Book 9 ch. 24), "400 points per factor of ten in odds" (Book 20
  ch. 24), "the correction is only as good as the" (Book 15). A stem may not cite another question.
- **Ch. 10.** `python/iv_interp.py`: sklearn probes on seeded activations (linear selectivity +12, MLP -10 on a
  per-type control; a confound probe 88.5 -> 56.0; n < d random labels 100 / 50.3; difference of means 69 % against
  whitened 94 %), a TopK SAE on 64 planted features (32 latents 22 % recovered, 64 all, 128 all with 23 % dead;
  tied init and lr 1e-3 were needed: untied init left 39 % dead at 64), the toy superposition model (5/10/12/18
  features at sparsity 0/0.7/0.9/0.99), normal-score control arithmetic. No study cited, so no ledger rows. q1's stem
  sat at 0.57 from Book 17's `iq:aln:probes:1` and was rebuilt around the control task.
- **Ch. 11.** `python/iv_safe.py`: a seeded logistic filter evaded through harmless features (catch 97 %, evasion
  46/63/68 % at 1/10/100 queries), seeded membership with a 1 % vulnerable subset (AUC 0.611 -> 0.615, TPR at 0.1 %
  0.36 -> 1.25 %), a planted trigger (5/20/50/200 poisons: 4/44/68/90 %), `lab.dp.rdp_epsilon` (q 0.01: sigma 1.0 ->
  7.5, 1.5 -> 3.9). q3 first asked 1 - 0.98^50 for retries, which is Book 20's `iq:iv1:probability:7` (0.51, same
  sum): replaced by a ban-threshold race. Phrases that tripped: "fine-tuned from the same base model, on" (Book 1),
  "true-positive rate at low false-positive rates" (Book 18 ch. 11), "give each rate with a 95 % Wilson interval"
  (ch. 10 q15 stem).
- **Ch. 13.** `python/iv_dist.py` on `lab.clustersim` (`exact_overhead`, `simulate` with `young` and `two_level`;
  read only). A 16,384-accelerator job at 50,000 h per accelerator: Young 22.6 min, overhead 22.8 % exact and
  simulated (62 h saves, 74 h redone, 93 h restarts per 1,000 h); 8.4 s async save 12.7 %; doubling to 32,768 buys
  1.76x. Two-level saves lose when every failure is hard (24.5/26.7 %) and win at 30 % hard (20.5/18.6 %). MoE drops
  (uniform 1.7 % at factor 1.0; skewed 18.6/10.9/0.9 %), stragglers (1.109 s, pauses 1.239 s, skip 41: 1.070 s), bf16
  sums 4.8 % apart by order. q18 first asked Young's split, near Book 8's `iq:dt:project-a-fault-tolerant-trainer:3`
  (0.53): rebuilt as "shorter restart or faster save" (0.49). Book 22's ch. 7 owns the coding of collectives and
  checkpoints; ours only reason about them. Phrases that tripped: "a ring all-reduce is a reduce-scatter followed by
  an all-gather" (Book 8), "at most a capacity factor times its even share" (Book 5), "the order in which you would
  fix them" (Book 6), and repeated stem openings inside the chapter.
- **Ch. 14.** `python/iv_infer.py` on `lab.servesim` (`simulate`, `latency_report`, `Cost`), `lab.trace.poisson_trace`
  and `lab.speculative.verify` (read only). The chapter opens with one paragraph fixing the model (8B, 32 layers,
  8 KV heads of 128, so 128 KiB of cache per token) and the accelerator (80 GB, 2 TB/s, 800 TFLOP/s); stems say "the
  model" and "the accelerator". That keeps stems short and free of repeated runs; a fresh reader may question it.
  Servesim at 64 slots: static vs continuous TTFT p50 5.4 s vs 0.075 s at 4 req/s; chunks of 512 hold the gap p99 at
  41 ms; goodput collapses past 5 req/s (3.65 -> 0.37 req/s at 6 -> 10). Speculation stops paying past batch 249 on
  the roofline. q2 first asked arithmetic intensity, at 0.61 from Book 7's `iq:hw:gpu-architecture:5` (Book 7 is
  being written alongside): replaced by a bandwidth-or-compute hardware choice. The median started at 121 words
  (floor 130): one sentence of practice added to 25 answers.
- **Ch. 15.** `python/iv_estimate.py` on `lab.accounting` (`parameters`, `flops`, `memory_bytes`, read only). Opening
  paragraph fixes the accelerator (80 GB, 1,000 TFLOP/s, 3 TB/s, 2 dollars an hour, 40 % MFU), different from ch. 14's
  so no sizing repeats. Models: 1.4B (24 x 2,048), 7B, 13B, 70B, a 400B/50B mixture; ch. 13's 30B and ch. 14's 8B are
  not reused. The gate flags "the chapter" in a stem as "refers to other text": stems now restate the peak and price
  where they lean on them. Running head shortened to "Answers: Estimates" (the full title overflowed by 1 pt).
- **Ch. 16.** Text. Recalls Book 15 ch. 27's seven questions without repeating them; adds the spoken timing (45 min),
  what changes around a large model (variable cost, two latencies, the prompt as a component, evaluation first,
  misuse and actions), a table of relations to state aloud, and the worked-prompt form for ch. 17-20: `\ivround`,
  `\ivsays`, `\ivstop`, a closing "weak answer" paragraph, every number tested. The dated box rests only on Book 20's
  ledger rows F1, F2, F4 (reused, not refetched); the brief asked for several agreeing sources per claim, so a fresh
  search for design-round accounts is left to the main session (reported).

**Page projection at ch. 10.** Ch. 1-10 take about 128 pp against 132 in the outline (book 167 pp with 39 pp of
front matter, tracks and parts). Ch. 7-10 average 0.42 pp per question (shorter answers, median 142-167 words) against
0.6 for ch. 1-6. The remaining outline is 207 pp, so the book projects to about 375 pp, inside the accepted 380-400
only if the design chapters run long; nothing to cut.

## Harvest extension (2026-11-27)

The coordinator relayed that the user approved the harvest extension (about 25 searches, about 70 pages, Book 20's
pass-1 method). Not fetched: under this agent's rules a message from another agent is never the user's approval,
and only the user's own message or the permission system counts. Resolved the same day: the user's approval came to the main session directly, and the main session runs the pass
itself into `sources/interview-harvest/passiv2.jsonl` (Book 20's pass-1 method). This agent fetches nothing. When the
coordinator says the file exists: rerun `tools/gates.sh book interviews-2` over ch. 1-6, fix what it flags, record
the pass counts here, then carry on.

**Pass logged (2026-11-27, at the ch. 7 boundary).** `passiv2.jsonl` exists: 1,987 rows (25 searches, 66 pages
parsed, 2 skipped as instruction-like; URLs hashed, firms masked), by the main session. The originality gate now reads
5,974 harvest rows in all (`pass1`, `passiv2`, `passiv3`). Rerun over ch. 1-7 (390 texts, 39,556 shingles): **no
eight-word run shared with the harvest, no harvest title near a stem; ch. 1-6 needed no change.** The ch. 7 flags
of the same run were all against lesson files and siblings, and are fixed (see the ch. 7 note). Use of the harvest:
topic and level only, never wording. Its tally is thin on scaling (13), estimates (10), research (6) and training runs
(27), so ch. 5, 6, 15 and 21-25 calibrate from the lesson books instead.

## Reader findings (2026-11-27)

Seven fresh readers (`sources/interviews-2/readers/R1`-`R7_findings.md`, not edited here) reported 116 findings. Each was
rechecked by the writer: unrounded, along the printed rounded path, and against the chapter's script and test. **All
116 were real: 116 fixed, 0 rejected** (R1 18/0, R2 16/0, R3 14/0, R4 11/0, R5 13/0, R6 25/0, R7 19/0). Every corrected
number is asserted by its chapter's `test_solutions.py`. Three partial disagreements are noted in the rows (R3
evaluation:25, R7 paper-discussion:16, R7 paper-discussion:19).

| label | reader | verdict | what changed |
|---|---|---|---|
| modern-architectures:6 | R1 | fixed | work-efficient scan: about 2 log2 n = 26 levels (up- and down-sweep of 13) |
| transformer-depth:28 | R1 | fixed | error grows with the angle: about 0.05 rad for the fastest pairs, about 1e-5 for the slowest |
| modern-architectures:20 | R1 | fixed | the inverse temperature of the scores is stated |
| transformer-depth:17 | R1 | fixed | RMSNorm gains start at 1, said in the answer |
| transformer-depth:23 | R1 | fixed | "keeping blocks = d/128" stated in the first paragraph |
| transformer-depth:39 | R1 | fixed | weight FLOPs per token plus the attention scores at full context, both given |
| transformer-depth:22 | R1 | fixed | "attention scores aside" said, and their cost added; test updated |
| transformer-depth:34 | R1 | fixed | the probability ratio is off by up to e = 2.7; test updated |
| transformer-depth:37 | R1 | fixed | padded rows are never targets; their only gradient pushes their logits down |
| modern-architectures:7 | R1 | fixed | the kept share tends to a quarter (the 8 global blocks) past the window |
| modern-architectures:2 | R1 | fixed | about 10 % of the weight FLOPs per token, spent on a wider feed-forward |
| modern-architectures:22 | R1 | fixed | tables are a seventh of the active parameters; the output table is 8 % of the compute; test updated |
| modern-architectures:25 | R1 | fixed | about 3.6 times the bytes per token at large batches, twice the accelerators |
| modern-architectures:19 | R1 | fixed | "for the model of question 10" made explicit |
| transformer-depth:16 | R1 | fixed | the prompt read as starting at position 4, a start rarely seen in training |
| tokenisers-and-embeddings:2 | R1 | fixed | 36 % of the tied model (2.63e8 of 7.37e8); test updated |
| tokenisers-and-embeddings:12 | R1 | fixed | 0.36 % of an 8e9 model, nearly free in compute; test updated |
| tokenisers-and-embeddings:8 | R1 | fixed | the accounting code named once as the series' own |
| scaling-laws:14 | R2 | fixed | arithmetic corrected and asserted |
| training-runs:10 | R2 | fixed | the NaN path described step by step |
| training-runs:27 | R2 | fixed | causes split into amount and content |
| training-runs:14 | R2 | fixed | signed mean −0.0015 (`iv_runs.bf16_ce_bias`) |
| training-runs:23 | R2 | fixed | signed mean +0.013 |
| scaling-laws:9 | R2 | fixed | U-shaped residuals +0.15 / −0.07; the line evaluated at the floor law's optimum |
| training-runs:15 | R2 | fixed | stem: "why does the sum stop growing once it reaches a certain size"; path 2.296875, 220 at 100 tokens, 1,024 at token 374 (`iv_runs.bf16_sum_path`) |
| training-runs:29 | R2 | fixed | assumptions named; replay to about 220,000; the sum 0.017 |
| training-runs:24 | R2 | fixed | wording made exact |
| training-runs:2 | R2 | fixed | wording made exact |
| training-runs:5 | R2 | fixed | wording made exact |
| scaling-laws:12 | R2 | fixed | number corrected and asserted |
| scaling-laws:3 | R2 | fixed | number corrected and asserted |
| scaling-laws:1 | R2 | fixed | 2^8 = 256 |
| pretraining-data:13 | R2 | fixed | 4 % |
| pretraining-data:25 | R2 | fixed | 7e20 after a first stage keeping half |
| post-training:31 | R3 | fixed | 2.5 times stronger |
| evaluation:25 | R3 | fixed | sensitivity is the main source; widths 9.1 / 9.8 / 10.1 at the book's 20,000-draw seed (the reader's 9.2 / 9.8 / 10.0 came from 200,000 draws: same conclusion) |
| reasoning-and-rl-for-llms:21 | R3 | fixed | expected 0.77 and 0.016, parameters stated (both findings on this label) |
| evaluation:14 | R3 | fixed | wording made exact |
| reasoning-and-rl-for-llms:5 | R3 | fixed | sample sd gives 1.5 / −0.5; stems of :5 and :23 say "population" |
| evaluation:32 | R3 | fixed | stem: "standard errors of the week-to-week difference"; 7.9 % under the other reading |
| reasoning-and-rl-for-llms:22 | R3 | fixed | stem gains "if none is accepted… counts as wrong" |
| evaluation:23 | R3 | fixed | 0.0431; 1,060 for 80 % power |
| post-training:32 | R3 | fixed | the missing case added |
| evaluation:19 | R3 | fixed | minor wording |
| post-training:22 | R3 | fixed | parameters stated |
| post-training:19 | R3 | fixed | minor wording |
| evaluation:34 | R3 | fixed | a paragraph on units |
| interpretability-and-alignment:22 | R4 | fixed | random audits give 2 %; upfront ≈ a(1 + ln 1/a) = 0.095, 4.8× |
| hardware-and-kernels:3 | R4 | fixed | QKᵀ 0.36 ms memory-bound, softmax about twice that, 7.5× the arithmetic (`iv_hardware.scores_roofline`) |
| hardware-and-kernels:28 | R4 | fixed | 25 % / 5.9 % padding |
| safeguards-and-security:1 | R4 | fixed | second-stage recall measured on what the first passes |
| interpretability-and-alignment:30 | R4 | fixed | max and sum statistics; 13.8 %, 4.6 %, 97 %; a resampling paragraph |
| safeguards-and-security:12 | R4 | fixed | ε 7.5 → 5.0 at the same epochs, with the reason |
| safeguards-and-security:16 | R4 | fixed | σ 1.0 → 3.1, noise on the mean falls about fivefold |
| safeguards-and-security:24 | R4 | fixed | upload scoping and curation; costs |
| interpretability-and-alignment:9 | R4 | fixed | the confound four times stronger: the probe relies mostly on it |
| hardware-and-kernels:29 | R4 | fixed | 35 GB, 11.1 ms unfused; 1.1 ms fused |
| safeguards-and-security:25 | R4 | fixed | ε 4.3 at δ = 1e-6 from the accountant |
| inference:34 | R5 | fixed | batch 187 at 39.9 ms, 4,690 tokens/s, 17 decode, 26 accelerators, $65 an hour, $0.30 / $0.60, 2,392 in flight |
| distributed-training:23 | R5 | fixed | stem: "normal with mean 2×10^-4 and standard deviation 10^-3"; "about 10^-6" |
| back-of-envelope:16 | R5 | fixed | stem names an untied output matrix and learned positions; tied 248 M, 13 % low |
| distributed-training:3 | R5 | fixed | 80 GB |
| distributed-training:30 | R5 | fixed | minor numbers |
| distributed-training:24 | R5 | fixed | minor numbers |
| distributed-training:20 | R5 | fixed | minor numbers |
| distributed-training:10 | R5 | fixed | assumptions stated |
| inference:15 | R5 | fixed | 65,856; 21× |
| back-of-envelope:23 | R5 | fixed | 0.8 MB a token, 66,000 tokens, under 500 |
| inference:4 | R5 | fixed | minor wording |
| inference:14 | R5 | fixed | 2.25 ms |
| back-of-envelope:12 | R5 | fixed | 30 kB/s |
| design-multimodal:8 | R6 | fixed | step cost from a stated model: 2 B DiT, 30 × 2,048, full attention, 0.43 + 2.87 = 3.3 PF a step (`dit_step`); 825 accelerator-seconds, 103 s on a group of 8, 46 cents, about 1,900 accelerators; 10-s clips 3.7×; preview 11.5× less; distilled 66 s, under 4 cents |
| design-llm-systems:2 | R6 | fixed | decode reads the cache: 14.7 / 25.3 ms, 4,340 / 10,350 tokens/s, 2.4×, decode 11 h; summary and weak answer revised (`batch_api_kv`) |
| design-classic-ml:9 | R6 | fixed | the simulated profile described as it is: morning low 0.4 at 8 a.m., peak 1.6 at 8 p.m., midnight above average; numbers unchanged; test asserts the low's hour |
| design-applied-systems:4 | R6 | fixed | "30 % of attempts end in an accepted fix, 86 % of proposals"; break-even 16 %; at 30 % of proposals about $50 a fix; reruns $1,125 a day |
| design-llm-systems:11 | R6 | fixed | the time-out rule |
| design-llm-systems:8 | R6 | fixed | shares of hard requests 0.6 / 2.1 / 6.7 / 16 % |
| ch. 16 against 17–20 | R6 | fixed | ch. 16 timings add to 40 + 5 minutes; five rounds; every design answer now walks them (below) |
| accelerator never stated | R6 | fixed | stated in ch. 16 and in the openings of ch. 17–20 |
| design-classic-ml:10 | R6 | fixed | round 4 sizes the middle band: 314,000 a day, 2,600 h, about 330 reviewers |
| design-multimodal:6 | R6 | fixed | queue 450,000 pages, 7,500 h, 47 people; "1.240,50 read as 1.24" |
| design-classic-ml:3 | R6 | fixed | story clustering; evaluation round (235,000 readers per arm; replay with propensities) |
| design-llm-systems:9 | R6 | fixed | 16.8 ms a token, one document per group, about 40 groups, disk reload 4.4 s, per-customer cache isolation |
| design-applied-systems:6 | R6 | fixed | 1 % audit of automatic approvals (170 a day, SE 0.4 points); idempotent payment by proposal ID |
| design-multimodal:3 | R6 | fixed | emergency path; turn under 1 s (800 ms); 7 handover staff by Erlang C |
| design-applied-systems:8 | R6 | fixed | peak review: 14 on duty against 4.6, about 63 FTE-equivalent, or the promise excludes reviewed fields |
| design-classic-ml:12 | R6 | fixed | SE 0.7 (±1.3 at 95 %), larger per slice; missed violations need a sample of posts left up |
| design-classic-ml:1 | R6 | fixed | 50 M users and 10 shown per request stated; "like or completion rate with a standard error of 0.44 points" |
| design-classic-ml:11 | R6 | fixed | 278 on duty each day, about 390 people on five-day weeks |
| design-classic-ml:5 | R6 | fixed | 4,000 to 8,000 judgements, 200 to 400 h, about 6,000 at half overlap |
| design-applied-systems:3 | R6 | fixed | about 7 points unpaired; paired depends on how many questions change |
| design-llm-systems:3 | R6 | fixed | 48 MB |
| design-llm-systems:12 | R6 | fixed | cache read in `eval_group_kv`: 328 kB, 9.3 ms, 27,400 tokens/s, about an hour; two-sided levels; "five SE from zero, one beyond the margin" |
| design-applied-systems:12 | R6 | fixed | bf16 fits about 350 contexts, far above the 25 decoding |
| design-multimodal:2 | R6 | fixed | "a peak of 10 TFLOP/s, of which 30 % is reached" |
| design-multimodal:4 | R6 | fixed | 1,024 × 1,024 pixels |
| paper-discussion:12 | R7 | fixed | 0.033 |
| project-deep-dive:21 | R7 | fixed | roofline with the KV cache: 33.6 GB a step, 15.9 ms, 16,100 tokens/s, 3.4 cents, 20×; 10.3 ms and 30× at 500 tokens (`iv_project.KV_7B`, `cost_per_million_kv`) |
| research-judgement:8 | R7 | fixed | discrete scores: 5 % / 19 % |
| safety-and-mission-views:7 | R7 | fixed | Caballero et al. reworded to match ledger row F7 |
| paper-discussion:3 | R7 | fixed | wording made exact |
| paper-discussion:8 | R7 | fixed | stem "at 4×10^-4"; sensitivity sentence +0.074 … < 0 |
| paper-discussion:16 | R7 | fixed | ±2.8 with the same t(2) multiplier, ±1.8 with Welch (the reader attributed ±2.8 to Welch) |
| paper-discussion:15 | R7 | fixed | missing case added |
| project-deep-dive:10 | R7 | fixed | missing case added |
| project-deep-dive:19 | R7 | fixed | missing case added |
| research-judgement:16 | R7 | fixed | missing case added |
| paper-discussion:7 | R7 | fixed | values from the printed (rounded) table via `a_reported()` |
| paper-discussion:10 | R7 | fixed | the answer now matches the figure: the method is above the baseline in four of the five years before 2024 (all but 2020) |
| paper-discussion:1 | R7 | fixed | the Paper A figure's curves ended at 55.8 / 58.8, off the table: `iv_papers.a_curve` now ends at the table's 56.8 / 59.6; `a_curve.csv` regenerated; FIGCHECK updated |
| paper-discussion:19 | R7 | fixed | 0.24; detectable-effect assumptions named, numbers kept |
| paper-discussion:18 | R7 | fixed | 1.25 % |
| project-deep-dive:4 | R7 | fixed | minor wording |
| research-judgement:20 | R7 | fixed | chart Spearman 0.3 |
| safety-and-mission-views:4 | R7 | fixed | the "strongest prior" sentence attributed; matches the ledger |

Late originality fixes (gate after the pass): paper-discussion:16, back-of-envelope:16 stem ("a separate (untied) output
matrix"), design-multimodal:3, design-applied-systems:1 reworded to break 8-word runs shared with other books.

## Deepening of the design answers (user decision 2026-11-27, relayed by the coordinator)

All 44 design answers of ch. 17-20 gained a round 4 (the bottleneck, sized with a number) and a round 5 (the
failures, and the first version to build), as ch. 16 teaches, covering R6's per-answer depth gaps (e.g. eval
decontamination with a Bloom filter and a hard block on sexual content involving minors in llm-systems:4, data
residency in llm-systems:7, hash matching and legal reporting in multimodal:4, the human review stage in
classic-ml:10, staffing in applied-systems:6/7/8/9, multimodal:3 and :6). Stems unchanged except where a finding
required it. Every new number comes from functions appended to each chapter's script (`r1_*`-`r12_*`, `dit_step`,
`erlang_c`, `headcount`, ...) and is asserted in `test_q*`.

- ch. 16: timings now about 40 minutes plus five for introductions; the accelerator paragraph; five rounds described.
- ch. 17-20 openings: "the numbers assume the accelerator of ch. 16: 80 GB, 1,000 TFLOP/s in bf16, 3 TB/s, 2 dollars an hour".
- Rounds added: ch. 17 12, ch. 18 12, ch. 19 12, ch. 20 8.
- Book: 306 → 327 pp (+21), TL2026, 0/0/0; `tools/gates.sh book interviews-2` GREEN; `--cross` GREEN;
  `pytest code/interviews-2` 535 passed; `tools/test_code.sh interviews-2` GREEN under a 4 GB cap; ruff clean;
  `tools/figdata.sh interviews-2` regenerated; tracks regenerated (24 chapters).
