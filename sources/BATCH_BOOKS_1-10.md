# Run file: One Artificial Intelligence Books 1–6 and 8–10 (started 2026-11-05)

One agent per book, Opus 5.5 at effort high, **at most five agents at once and at most one per book at any moment**. **The same agent writes a book through to its last chapter and then fixes what the main session's checks find (user ruling, 2026-11-05): the main session continues it rather than replacing it.** A fresh writer resumes from `sources/<slug>/PROGRESS.md` only if the first can no longer be continued, as after a closed session. **Book 7 is skipped for now** (user ruling): it needs a GPU this laptop lacks. This file is owned by the main session; agents read it and never edit it.

Read first: `CLAUDE.md`, `OUTLINE.md`, your book's section in `outline/*.md`, `WRITING_AN_AI_BOOK.md`, `CONTRIBUTING.md`, `../book_style.md`, then the sections of `../one-quant-book/WRITING_A_QUANT_BOOK.md` that `WRITING_AN_AI_BOOK.md` points to (6.1 facts and the ledger, 6.8 figures, 6.10–6.13, 7, 9). Before your first chapter, read all three pilots in full, chapter and code, as your models of density and voice: `parts/language-models/07-causal-self-attention.tex`, `parts/mathematics/12-the-chain-rule-on-graphs.tex`, `parts/distributed/14-project-a-fault-tolerant-trainer.tex` (a project chapter).

| Book | Entry file | Slug | Prefix | Ch. | Pages | Part keys (in `styles/lang/en.tex`) |
|---|---|---|---|---|---|---|
| 1 Mathematics for AI | `one_ai_book_01_mathematics.tex` | `mathematics` | `mth` | 28 | 450 | `part.mth.vectors calculus probability optimisation` |
| 2 Classical AI and ML | `one_ai_book_02_classical_ml.tex` | `classical-ml` | `cml` | 30 | 488 | `part.cml.search supervised trees unsupervised bayes` |
| 3 Deep Learning | `one_ai_book_03_deep_learning.tex` | `deep-learning` | `dl` | 30 | 495 | `part.dl.tools training architectures fewer why` |
| 4 Reinforcement Learning | `one_ai_book_04_reinforcement_learning.tex` | `reinforcement-learning` | `rl` | 26 | 423 | `part.rl.tabular deep others frontiers` |
| 5 Language Models | `one_ai_book_05_language_models.tex` | `language-models` | `lm` | 28 | 451 | `part.lm.text gpt modern beyond` |
| 6 Pretraining | `one_ai_book_06_pretraining.tex` | `pretraining` | `pre` | 26 | 418 | `part.pre.data run scaling` |
| 8 Distributed Training | `one_ai_book_08_distributed.tex` | `distributed` | `dt` | 26 | 420 | `part.dt.parallel scale cluster infra` |
| 9 Post-training | `one_ai_book_09_post_training.tex` | `post-training` | `pst` | 30 | 488 | `part.pst.assistant preferences reasoning behaviour` |
| 10 Inference | `one_ai_book_10_inference.tex` | `inference` | `inf` | 26 | 414 | `part.inf.fast serving production` |

## The stints

1. **Phase A** (all nine, no prose): the brief, the definition map and the report below. Then stop.
2. **Sync:** the main session writes the decisions below, then resumes you. There is no stop for review after that (user ruling, 2026-11-05: the usual way of writing a book).
3. **Writing:** every chapter, in order. The chapter is the unit: finish it, pass its gates, log it, then check for `sources/PAUSE`.
4. **Phase C** when the last chapter is done (below), then the Phase D report.
5. After you, the main session verifies the book: gates, solutions recomputed by hand, a sample of figures at 130 dpi, the figure log. What it finds comes back to you to fix. **Fresh readers are dropped for now (user ruling, 2026-11-05)**; they may run later, once the books exist.

### If `sources/PAUSE` exists

The user keeps a 10% reserve of their weekly limit. Check for this file **before starting each chapter**. If it exists, write your state to `PROGRESS.md` and stop at once, without starting anything new. Finish the chapter you are on first, unless it would take more than a few more minutes of model work. The main session continues you after the reset.

### `sources/<slug>/PROGRESS.md`

This is the whole of what the next agent inherits, so keep it current. At every chapter's end, log: its pages (compute with `tools/figpage.sh` or `pdftotext`), listings, figures, tests; what the experiments changed from the brief; the chapter's reasons for any deviation; and the next action. The pilots' existing logs stay at the top. At ch. 10 and ch. 20, add a page projection: more than 15% under the outline means chapters are being compressed, so restore depth before going on. Traps and calibration that later books would want go under `## For the shared docs`.

## Ownership rules (in force at all times)

1. **Write only your own files:**
   - anything under `parts/<slug>/`, `code/<slug>/`, `figdata/<slug>/`, `sources/<slug>/`, `data/<slug>/`;
   - your own `tools/briefs/book<N>.py` and `tools/term_config/book<N>_en.py`;
   - your entry file;
   - the `code/lab/` modules reserved for your book in `code/lab/INTERFACES.md` (none before the sync).
2. **Never edit an existing `code/lab/` file**, whoever wrote it: every printed output in the series depends on those bytes. Wrap or extend in a new module. Report a defect instead of fixing it.
3. **Never edit** another book's files. Put defects you find in your report, with file:line and the fix.
4. **Shared files are append-only**, and only when unavoidable: `styles/oneai.sty` (a new macro or `listings` language) and `tools/firm_names.txt`. Append at the end under a `% Book <N>:` or `# Book <N>:` comment. Never change or reorder existing lines. Re-read the file just before editing, because others append too. Build your book right after.
5. **Do not edit** `tools/gates.sh`, `tools/termlink/`, `tools/test_code.sh`, `tools/figdata.sh`, the other `tools/*.py`, `Makefile`, `latexmkrc`, `CONTRIBUTING.md`, `OUTLINE.md`, `outline/*.md`, `WRITING_AN_AI_BOOK.md`, `code/lab/INTERFACES.md`, `requirements.txt`, `.github/`, any `CLAUDE.md`, `sources/SERIES_DEFINITIONS.md`, or this file. If a tool is buggy or a doc must change, report it and work around it locally if you can.
6. **Git is read-only:** `git status`, `git diff` and `git log` only. Never `checkout`, `stash`, `reset`, `clean`, `restore`, `add` or `commit`. Nothing in this repo is committed, so this working tree is the only copy of everything.
7. **Never wildcard-delete.** Remove files by exact name after looking at them.
8. **Build only your own entry file:** `PATH=~/texlive/2026/bin/x86_64-linux:$PATH latexmk <your entry file>`. Always use TeX Live 2026, never the system's 2022: mixing them breaks the build (`Argument of \@firstoffive has an extra }`), and `latexmk -C <file>` then recovers it. Never run a bare `latexmk`, `make`, `make all` or `make gates`. Never run two `latexmk` on your entry at once, and never wrap one in a short timeout.
9. **Scope every check to your slug:**
   - `make test-code CH=<slug>/NN-chapter` per chapter, `make test-code CH=<slug>` at the end of the book;
   - `tools/figdata.sh <slug>`;
   - `tools/gates.sh chapter|sources|firms <slug>/NN-chapter`, `tools/gates.sh book <slug>`, `tools/gates.sh log <slug>`.

   A global check can go red because of another book's work in progress (ruff, `check_figdata`, "terms defined twice"). Read the failing path. If it is not yours, note it and carry on.
10. **Cross-book references are prose only:** "Book 3, chapter 19" and never a `\cref` into another book. Chapter numbers are the outline's. They are frozen unless the sync changes them.
11. **A term is defined once in the series.** Before each chapter's definitions, search the harvest over every book and read `sources/SERIES_DEFINITIONS.md`:
    `perl -0777 -ne 'while(/\\emph\{([^}]*)\}\s*\\index\{([^}]*)\}/g){($t=$2)=~s/\s+/ /g; print "$t\n"}' parts/*/[0-9]*.tex`
    If another book owns the term, use it with a prose pointer and without the `\emph{…}\index{…}` pair, in the owner's wording.
12. **Figure crops** go to your own scratch directory; check the running header of every crop.
13. **No commits, no pushes, no e-mail address, no personal detail, no curriculum name**, in print or in tools. The printed books never name a school system's programme.

## Book 7 is skipped: what that means for you

Book 7's terms stay reserved for it (`sources/SERIES_DEFINITIONS.md`, "Reserved for Book 7"). If you need one, use it without the definition pair, recall what the reader needs in a sentence or two, and point in prose to "Book 7, chapter N" by the outline's numbers. Nothing relies on Book 7's code. List every such pointer in `PROGRESS.md` under `## What Book 7 must contain`: Book 7's writer reads those lists.

## The pilots

Book 1 ch. 12, Book 5 ch. 7 and Book 8 ch. 14 are written and reviewed. Keep them as they are, and don't reread them unless a neighbour changes them. The chapter that owns what a pilot recalls must teach it in terms the pilot's recall still fits (check the pilot's recall sentences while writing the neighbour): Book 5 ch. 3 and 6 teach the tokeniser in `code/lab/tokenizer.py`; Book 8 ch. 7 teaches the existing `code/lab/ddp.py`; no checkpoint code exists there, so `lab/checkpoint.py` (Book 6) and `lab/distckpt.py` (Book 8) are new modules. Don't replace those files. If a pilot's wording really must change, change it in the pilot and rerun its gates and tests. The pilot stays the same chapter number.

## Resource limits (user rule, binding from the first command)

The machine is the user's laptop (22 logical cores, 19 GB RAM, WSL2), shared with their own work and with up to four other agents.

- Every process stays under about 1.5 GB RSS and on one core. BLAS, torch, XGBoost, LightGBM and CatBoost threads = 1 (`n_jobs=1`, `thread_count=1`). No multiprocessing pools beyond what a chapter teaches, at most four small processes, no `make -j`, one heavy job per agent at a time.
- Run long jobs under `nice -n 19` **and** a cgroup cap: `systemd-run --user --scope -q -p MemoryHigh=2G -p MemoryMax=4G <cmd>`.
- **Memory is enforced now (2026-11-05, after a staged hang reached 16.5 GB).** `tools/capture_output.py` runs every step under a 4 GB cap with no swap. Run anything else of yours, tests and scratch experiments included, under `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0`. A watchdog kills any process over 4 GB whose working directory is in this repo. **A step that stages a hang or a memory blow-up must bound itself:** a limit it prints against (states expanded, seconds, bytes), never the machine's. Say in the text what would happen without the bound.
- Check `free -g` before anything heavy. Leave alone any process that is not yours; the user runs jobs of their own.
- **A typical step runs in under 60 s, and a chapter's steps rerun in about 5 minutes.** If an experiment needs longer, shrink it or say plainly why not. Every chapter's fast test set runs in under 20 s; anything slower or digit-exact is `@pytest.mark.reference` from the start, with an unmarked small test beside it asserting properties. A heavy result computed at import time runs even when every test is deselected, so make it a cached function.
- Ports: Book 8 uses 29500–29990, Book 10 30000–30999, Book 9 31000–31999. Other books: port 0.

## Steps and outputs

- A step is one file: `sNN_name.py`, `.sh`, `.cpp` (g++ 11, `-std=c++20 -O2 -Wall -Wextra`) or `.rs` (`rustc --edition 2021 -O`, no external crates). A compile error is a legal output, so a staged compile failure can be printed. A project with several files is driven from a `.sh` step.
- **Timings:** list a step in `steps/MEASURED.txt` and say "laptop" in its `\omoutput` caption. The gate then compares structure and not digits. Tests assert only properties independent of the machine. Quote timings in prose as ratios and with ranges in `test_prose_numbers.py`, since the main session recaptures them on a quiet machine when the agents have finished (`tools/capture_output.py <chapter> --measured`). With others running, a timing is only roughly right, so never build an argument on a small difference.
- Failure markers are now four: `crashes`, `hangs`, `nolearn`, `wrong`.
- **Exact digits:** steps run with the pinned environment of `tools/capture_output.py`; what a step prints decides what the chapter says. Don't tune an experiment until it shows what the outline promised. Change the chapter and record that in the brief.
- A trained model is a run, not a stored file. No weights in the repo. Caches go under `.lab-cache/`, which is gitignored.

## Data

- Installed in `.venv` and pinned: numpy, scipy, pandas, scikit-learn, xgboost (`xgboost-cpu`), lightgbm, catboost, shap, umap-learn, torch CPU, jax CPU, einops, sympy, networkx. Anything else needs the main session: ask in your report, don't install. In particular, no `transformers`, `datasets` or `gymnasium`; environments and small models are written in-house.
- If the user approves a download: `data/<slug>/SOURCES.json` plus `tools/fetch_data.py <slug>`, which checks a sha256 and writes to `.data-cache/`. A line in `data/<slug>/LICENSES.md` per dataset, licence verified from the source. Prefer small derived tables committed under `data/<slug>/`. Tests that need a download are `reference`: CI has no network.
- **Never send the user's e-mail anywhere.** If a source asks for one, don't use that source. Find a mirror that asks for nothing.
- **Choosing data (user ruling, 2026-11-05: "Can't you just either generate small sample data, or use super established training datasets?").** generate a small sample in the script (seeded, with any defect planted, and say in the text that it is generated), or use our own text, or a super-established teaching table that ships with scikit-learn (iris, wine, breast cancer, diabetes, digits, the bundled sample image `china.jpg`). **No dataset is downloaded without the user's manual approval first, probes included; approved so far: Fashion-MNIST and NIST StRD Longley and Filip (2026-11-05).** If a chapter truly needs another, list the dataset under "Data to approve" in `PROGRESS.md` with its host and URL, contents, licence and why, and write the chapter on generated data meanwhile; I ask the user. Never real people's private messages, e-mails or forum posts, raw web crawls or photographs of people.
- Personal data: none. Book 6 ch. 8 plants synthetic records. Book 6 ch. 2–9 use public text with verified licences, and store only derived statistics and small samples whose licence allows it.
- The running corpus is `data/language-models/` (made by `tools/make_corpus.py`) from the One Course books.

## Sources and search budget

- A model's memory is not a source. Each external fact gets a ledger row with URL, access date and evidence, which you fetched yourself. Paper files read the paper (arXiv API, `pdftotext` on saved PDFs). Volatile facts go in `dated` boxes.
- Labs and companies are named only with a ledger row. Every lab is held to the same standard. Add new names to `tools/firm_names.txt`.
- **A paper you cannot reach legitimately** (paywall, dead author copy): the user supplies no copies (user, 2026-11-06). Its record plus secondary accounts that agree (textbooks, surveys, library documentation, later papers), together with our own code reproducing the method, are enough to use it. Say "not read" in the paper file and the reading list, quote none of its numbers, and move on. Don't fetch copies from mirrors or course pages.
- About 400 web searches per book. Prefer fetching known primary URLs. If searches fail, say so in `PROGRESS.md` and use the fallbacks in `WRITING_A_QUANT_BOOK.md` section 9; never fill a ledger row from memory.
- All interview questions and exercises are new. No leaked or harvested interview question.
- **No hazardous content.** Safety-adjacent chapters teach evaluation and defence only, never bio, chemical or cyber uplift. Book 9's refusal and reward-hacking chapters use harmless stand-in tasks.

## Quality: what the pilots taught

The gates do not find the worst defects, so write as if an expert will check you, because one will:

- **A test must fail on the broken version.** Write the mutant test: a restart from zero, a removed mask.
- **A sentence beginning "because" is a claim.** Instrument the run and check it.
- **A result true at one point is not a rule.** Try a second point before stating it.
- **Prove what the chapter is for.** A proof that covers only the easy half is a defect.
- **A reader typing from print needs instructions:** every caption says what to do (new file, add, replace, delete, in place of) and names its parent if it isn't the previous step.
- **Every figure,** one at a time, on its own page at 130 dpi, for collisions and for correctness in the field. Log each in `sources/<slug>/FIGCHECK.md`. Read the chart again after any data change.
- **Recompute every solution** along its printed rounded path before you call a chapter done.
- **Density:** chapter budgets in the outline are real. A chapter far under budget has usually lost its worked explanations. Don't pad, and don't compress.
- **Reader level.** Book 1: high-school maths plus earlier chapters of the book. Books 2–4: programs well, plus Book 1. Later books: as `OUTLINE.md`'s reading paths imply. Each notion has one owner chapter, and others only recall it.

## Phase A report (what each agent returns before writing any chapter)

Write `tools/briefs/book<N>.py` (fields in `tools/make_briefs.py`; list **every** chapter of the outline, pilots included), run `python3 tools/make_briefs.py --book N`, build the skeleton 0/0/0, start `sources/<slug>/PROGRESS.md`, then return:

1. Paths written.
2. **Uses from other books:** every term you use and don't define, with its owner (book and chapter, from the outline).
3. **Contested terms:** those another book might also define, and why you should own each. Look hard at the outline's overlaps. Book 1/2/3 on optimisation and probability; Book 2/3 on regularisation; Book 3/5 on attention and normalisation; Book 4/9 on PPO and reward learning; Book 5/6 on training; Book 6/8 on checkpoints; Book 5/10 on sampling and caches.
4. **Book 7 terms** you will need.
5. **Lab components:** `code/lab/<name>.py`, one line each, with the function signatures other books would call, and what you need from others' components. Check that nothing already exists under that name.
6. **Libraries and datasets:** name, licence, size, whether a download is needed.
7. **Chapter changes** you propose, with the reason. Default: none.
8. **Experiments at risk:** chapters whose outline promises something a CPU laptop may not show in a few minutes, with your fallback. Example: Book 3 ch. 21's pretrained image model; Book 4 ch. 19's AlphaZero; Book 6 ch. 26's larger run. Say how you would do it honestly at small scale.
9. **Source plan:** source-heavy chapters and an estimate of searches.
10. **Defects** found in the pilots or the tooling.

Then stop.

## Sync decisions

Decided 2026-11-05 from nine Phase A reports. Binding.

1. **Definitions:** `sources/SERIES_DEFINITIONS.md`, including one change to a pilot: B6.13 owns *fingerprint*, *bit-identical*, *atomic replacement* and *complete training state*. A loser removes the term from its brief's `defines` and its `DEFINITIONS.md` **by hand**, and doesn't rerun `make_briefs.py`. Yield whenever you meet a term the rulings give to another book.
2. **Lab:** `code/lab/INTERFACES.md`. Book 5's core modules come first, in a lab stint, before any other book needs them, and its chapters then teach those files as they stand. **Book 5's model, corpus and notation become the contract when that stint reports.**
3. **Series notation:** Book 5's table in `sources/language-models/PROGRESS.md` is adopted: $n_v$, $T$, $T_{\max}$ (block size), $B$, $d$, $h$, $d_h = d/h$, $N$ (``block'', never ``layer''), $d_{\mathrm{ff}}$, $L$ in nats per token. Model format: `d=128, h=4, N=4, T=128`. Book 4's reward convention $r_t$ (the reward on taking $a_t$ in $s_t$) holds in Book 9 too.
4. **Corpus:** Book 5's wide corpus is adopted, with quant Books 1--17 in it (our own text, same licence, domains tagged). The frozen sample stays for ch. 7--10 and Book 8. Book 5 ch. 4 uses no pre-rendered PDF: transliteration and code points, as pdfLaTeX prints no Devanagari or Arabic. **Everything a listing prints must be ASCII.**
5. **Data (rewritten after the user's ruling, 2026-11-05; the rule is under "Choosing data"):** every dataset fetched so far was deleted at the user's request, and `.data-cache/` is empty. So:
   - **Book 1:** ch. 22 generates its messages. Ch. 15 generates its seasonal curve. Ch. 28 may use NIST StRD Longley and Filip (user approved after a licence check, 2026-11-05): `LICENSES.md` carries NIST's 17 U.S.C. 105 statement and the citations.
   - **Book 2:** Bank Marketing, Bike Sharing, Gas Sensor, Covertype, Wine Quality and UD English EWT are all gone. Use scikit-learn's tables, and generated tables with planted defects (ch. 10's leak, ch. 12's imbalance). Ch. 23 tags a corpus generated from a small grammar.
   - **Book 3:** Fashion-MNIST (approved by the user, 2026-11-05) and `load_digits`, plus generated images. EuroSAT is gone. Ch. 21 pretrains on some classes and transfers to the others; no public weights.
   - **Book 6:** the mini-crawl and our own text only. No Common Crawl, Wikipedia or Gutenberg fetch. Public facts about them may be stated with a ledger row, and the chapter says plainly that the book's numbers come from synthetic data. Its writer first updates `PROGRESS.md`, `tools/briefs/book6.py`, the ledgers and every step plan that says otherwise.
   - **Book 10:** generated traces only. No Mooncake or Azure file, committed or fetched. Published figures from their papers may be quoted with a ledger row. Its writer first updates its plans the same way.
   - **ResNet-18 ImageNet weights, CIFAR-10, MNIST, Adult census, SMS Spam, Common Crawl:** not used.
6. **PyYAML** is installed and pinned for Book 8 ch. 16. Nothing else was asked for. No `torchao`.
7. **Long experiments** that exceed the 5-minute rule, each cached, run by CLI before capture, and each stated plainly in print: Book 6 Part III's grid, Book 5 ch. 13's base run, ch. 20 and ch. 28, Book 3 ch. 26 and ch. 30, Book 4's reference runs (ch. 8, 13, 19), and Book 9's cached runs. A step loads the cache and doesn't train, since `capture_output.py` stops a step at 900 s. Run these one at a time per agent, under the cgroup cap.
8. **Exception to the one-core rule:** Book 10 ch. 23's thread-scaling step may use 1, 2 and 4 threads, for a few seconds. So may any other step whose subject is threads, if short and listed as measured. JAX steps are pinned to one core by `capture_output.py`, so no listing carries that line.
9. **Honest scale.** Book 9's plan stands: ``assistant'' means a model that follows the format and passes a tiny graded suite. Each project prints what the model cannot do, each chapter names its evidence tier (measured here, mechanism on a stand-in, not reproduced), raters are programs, and print says so. Book 8's four labels (real, injected, simulated, record) apply across the series. Book 15 and Book 16 of the outline are later books: a forward pointer is enough. Book 8 ch. 15 says plainly that its scripts were not run on real Slurm.
10. **Calibration chapters:** ch. 1--3 of each book, as the plans say none of the first project chapters is practical that early. The pilots already tested the project shape.
11. **Trial numbers** in briefs are leads and never go in print. Rerun them, and let the run decide.
12. **Shared traps, from the reports:**
    - A background server in a `.sh` step must redirect its output to a log file, or the capture blocks for its whole timeout. Use `trap` to kill it by exact pid, and `timeout` as a backstop.
    - A C++ or Rust timing states its flags: `-ffast-math` was worth a factor of 3.5.
    - `.cpp` and `.rs` steps run with no arguments at `-O2`; use `.sh` steps for other flags.
    - `make_briefs.py` never refreshes a ledger: patch a changed brief's ledger by hand, or remove that file by exact name first.
    - Use your own scratch subdirectory, named after your slug. The scratch directory is shared.
    - `lab/ddp.py` `connect` has no accept timeout on rank 0, and `lab/trainer.py` defaults to `block_size=32`. Both are frozen: stage them rather than fix them.
13. **Read the pilots and `book_style.md` in full before writing.** Most Phase A agents read only part of them.

## Lab frozen (2026-11-05)

Book 5's lab stint has reported: its interface is in `code/lab/INTERFACES.md`, and `from lab.base_model import base_model` works. **The cache key hashes `lab/gpt.py`, `lab/base_model.py`, `lab/corpus.py`, `lab/schedules.py`, the corpus and the merges, so even a comment edit in one of them retrains and moves every digest: these are now frozen for everybody, Book 5 included.** Real numbers: `BASE` 942,848 parameters, 20.4 min on one thread, val 2.518 nats per token; `SMALL` 171,264, about 2 min, val 2.924. On the base corpus the best count-based rung, back-off, scores 2.566, so `BASE` clears it by 0.05 on one seed and `SMALL` does not clear it. No book may write that the model "clearly beats" counting. Print what the steps print.

## Calibration

(No calibration stop: dropped by user ruling, 2026-11-05. The main session reads early chapters while writers go on and sends back what it finds.)

## Phase C and the Phase D report

**Phase C:** term links (`python3 tools/link_defined_terms.py --book N --unwrap --apply`, then `--apply`), curate `STOP` and `EXTRA_PROTECT`, rebuild. `tools/gates.sh book <slug>`, `make test-code CH=<slug>`, `tools/figdata.sh <slug>` with no diff. Every figure logged in `FIGCHECK.md`. Numbers pass over every solution. Read the book once front to back for voice, repetition and forward references that should be backward.

**Phase D report:** pages against the outline per part, and chapter count; counts of figures, listings, outputs, failures, paper files, dated boxes, ledger rows, term links, tests; gate results; EXCLUDED facts; everything that differed from the outline; the pointers Book 7 must honour; defects found in other books or the tooling; new traps for the shared docs.

## Paused 2026-11-06 14:20 (user: stop WSL, free disk, restart the computer)

`sources/PAUSE` exists: delete it to resume. State at the pause:

| Book | State | Writer agent ID (try SendMessage first; if it can't be continued, a fresh Opus 5.5 high agent resumes from PROGRESS.md) |
|---|---|---|
| 1 mathematics | closed 2026-11-05 (verified, not read in full) | `ae5b9646fc505eab1` |
| 2 classical-ml | closed 2026-11-06 (verified, not read in full) | `a89a9f354bc68f478` |
| 3 deep-learning | writing, about ch. 21-22 of 30 | `aacb670afdbf4e9dc` |
| 4 reinforcement-learning | writing, about ch. 23-24 of 26 | `a77745e021dc3706e` |
| 5 language-models | writing, about ch. 22-23 of 28 | `a1514444a75322a63` |
| 6 pretraining | writing, ch. 7 of 26 | `af931641f4e913d62` |
| 8 distributed | writing, about ch. 8-9 of 26 (ch. 14 is the pilot) | `a3a94e521a9576eea` |
| 9 post-training | not started: resume its Phase A agent with the full brief (data rule, lab freeze, memory cap, PAUSE, shared traps, whole book) | `ae1531bf1fee790fd` |
| 10 inference | not started, same; generated traces only | `a90ea305c46b42a8f` |

Each running book's PROGRESS.md has a "Paused 2026-11-06" entry with the exact next action. At most five writers at once. On resume, the main session restarts the usage watcher (PAUSE at 95% of the week) and the 4 GB memory watchdog, then verifies each landing book (gates, test_code, clean TL2026 build, solutions by hand, about 15 figures at 130 dpi), sends defects back to its writer and closes it as "verified, not read in full".

Watchers to restart on resume: `MEMWATCH_LOG=<scratch>/memwatch.log tools/memwatch.sh` in the background (kills any repo process over 4 GB, exits 3 after a kill: restart it then), and the usage loop (`claude -p /usage --tools ''` every 20 min, `touch sources/PAUSE` at 95 %). Usage readings so far: `sources/usage-2026-11.log`. All five writers confirmed the pause at 14:20 and nothing of theirs was running.

## Note (main session, 2026-11-07): the book gate reads a stale log

`tools/gates.sh book <slug>` checks `build/<entry>.log` as it stands and never runs latexmk. Edits made after the last build pass the gate unseen, and `build/*.pdf` stays old. Always run `latexmk <entry>.tex` (TeX Live 2026) right before the book gate, and render figure checks from that fresh PDF.

## Book 9 may run four jobs at once (user, 2026-11-07 15:30)

Measured: Book 9's writer spent about 4.8 of 5.7 hours of tool time waiting on single-thread runs while the laptop (22 cores) sat at a load of about 2.5. The user approved, for Book 9 only ("Let's not do it for book 10 yet"): up to 4 heavy jobs at once, each still single-threaded (outputs stay byte-identical), all inside the runtime slice `oaibook9.slice` capped at 8 GB in total (`systemd-run --user --scope -q --slice=oaibook9.slice -p MemoryMax=4G -p MemorySwapMax=0 nice -n 19 ...`). Every other book keeps one heavy job at a time.

## Book 9 split into two writers (user, 2026-11-07 ~17:45)

The user approved a second writer for Book 9: writer A (`ae1531bf1fee790fd`) keeps Part III (ch. 15–22) and Phase C; writer B (`ae0849c3ab5b70a1b`) writes Part IV (ch. 23–30). Rules in `sources/post-training/SPLIT.md`. Writer B's compute: 2 single-thread jobs in `oaibook9b.slice` (4 GB). Book 9's ports split 31000–31499 (A) and 31500–31999 (B).

**End-of-run item (main session, 2026-11-07): `\raggedbottom`.** The book class with `twoside` is `\flushbottom`, so a page whose next unbreakable box or figure does not fit stretches its vertical glue into large gaps (Book 6, p. 45). The physics, chemistry and Earth-sciences styles set `\raggedbottom`; `styles/oneai.sty` does not. Adding it repaginates all nine books, so it waits for the end of the run, followed by a full rebuild, gates and a figure-page check of each book. Writers do not change it.

**End-of-run tooling items from Book 9's writer B (2026-11-08).** `tools/check_outputs.py` has no argument parsing: `--help` starts a full rerun of every chapter (and the selector is unanchored, noted earlier). The run cache's stem holds the function name, not the module, so `lab.tool_env.sft_trial` and `lab.sft.sft_trial` share the prefix `pst-sft_trial-`; editing a lab module while a cache queue runs gives stale `inspect.getsource` keys. pgfplots: inside groupplot options write `/pgf/bar width`; `xtick distance` with an offset `xmin` shifts every label by one (use explicit `xtick`).

- **Gates miss two test_code checks (main session, 2026-11-08).** `tools/gates.sh book` doesn't run the 40-line `\omcode` limit or the module-name check, both of which `tools/test_code.sh` does. Book 9's writer reported GREEN gates with six listings over 40 lines and two exercise files shadowing modules (`verify.py`, `checks.py`). End of run: make the gates run both checks, or have writers run the full test_code before they report.

- **Split boxes are a style-file issue (main session, 2026-11-08).** `\omoutput` doesn't keep its caption with its box, and listings break anywhere. Book 9 alone has 6 output captions alone at a page top and 27 listings carrying one or two lines over a page. Page-local `\enlargethispage` fixes cascade. End of run, together with `\raggedbottom`: put a `\nobreak` before `\omoutput`'s caption (`\vspace{-3pt}` line) in `styles/oneai.sty`, then rebuild every book and count orphans again. A checker must read two-line headers (logo plus running head); Book 9's first count missed half the pages.

- **Quiet recapture: only what breaks (user ruling, 2026-11-08).** The plan recaptured all 339 measured outputs on a quiet laptop. The user chose instead to recapture only the outputs whose rerun differs in more than masked digits, and to fix the prose that reads them. The other timings stay as captured under load; their captions name the laptop.
- **End-of-run style fix done (main session, 2026-11-08).** In `styles/oneai.sty`:
  - `\raggedbottom`;
  - the output style's `belowskip=0pt`, then `\nobreak\vspace{1pt}` before the caption;
  - `\lst@frameExit` patched with a leading `\par\nobreak`, because listings starts the bottom rule in a new paragraph whose parskip was a break;
  - `\lst@DeInit`'s end-of-display `\penalty-50` made `\om@lstendpen`, set to 10000 inside `\omoutput`. It is a `\patchcmd`, with a package warning if it fails.
  Book 9 went from 7 orphan captions to 0 at the same 678 pp. The checker is `scratchpad/orphans.py`.

**2026-11-08, quiet recapture done.** Rerun on the idle laptop: Book 10 ch. 5 (14 outputs), ch. 15 (13) and Book 3
ch. 1 (17) match; Book 10 ch. 26 did not, and was recaptured whole and rewritten (`sources/inference/PROGRESS.md`).
`make reproduce` then runs four books at once (user ruling 2026-11-08), one thread a process; any measured output
that differs under that load is rerun alone on the idle machine afterwards.

**2026-11-08, make reproduce done (13:50–20:10, four books at once).** All nine books' tests, reference tests,
listings, steps and chart CSVs green; every output reproduces except measured ones in Book 10 (ch. 5, 23, 26).
Ch. 5 and 23 pass alone on the idle laptop. Ch. 26 does not: two borderline verdicts flip between idle
captures (`sources/inference/26-idle-rerun-2/`). User ruling: report it in the chapter and mask the verdicts (`<stem> verdicts` in `MEASURED.txt`, `capture_output.mask_verdicts`); done. 12 chart CSVs differed under load, all
timings or last-bit noise; restored from the copy taken before, as was `.lab-cache`. `OAI_TESTS=fast make
test-code` green (33 min). `tools/memwatch.sh` no longer hard-codes the home path. Scratch builds deleted by
name. No commits.
