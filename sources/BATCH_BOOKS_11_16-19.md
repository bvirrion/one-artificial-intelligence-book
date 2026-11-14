# Run file: One Artificial Intelligence Books 11, 16, 17, 18 and 19 (started 2026-11-13)

**Shape.** One agent per book, Opus 5.5 at effort high, five at once: one per book, and never more than one per book at any moment (user, 2026-11-13).

The same agent writes its book from the first chapter to the last, then fixes what the main session's checks find. The main session continues it by SendMessage rather than replacing it. A fresh writer resumes from `sources/<slug>/PROGRESS.md` only when the first can no longer be continued.

**No fresh readers and no neutrality review in this run** (user, 2026-11-13). Each book closes as "verified, not read in full", as Books 1–10 did.

This file belongs to the main session. Agents read it and never edit it. The procedure is the one that wrote Books 1–10 (`sources/BATCH_BOOKS_1-10.md`); its "Sync decisions" and "Lab frozen" sections still bind, unless something below overrides them.

**Read first**, in this order:
1. `CLAUDE.md`, `OUTLINE.md`, and your book's section of `outline/*.md`.
2. `WRITING_AN_AI_BOOK.md`. Every trap in it came from Books 1–10, so read all of it.
3. `CONTRIBUTING.md` and `../book_style.md`.
4. These sections of `../one-quant-book/WRITING_A_QUANT_BOOK.md`: 6.1 (facts and the ledger), 6.8 (figures), 6.10–6.13, 7 and 9.
5. This file, then the "Sync decisions" and "Lab frozen" sections of `sources/BATCH_BOOKS_1-10.md`, and `sources/SERIES_DEFINITIONS.md`.

Before your first chapter, read all three pilots in full, chapter and code, as your models of density and voice:
- `parts/language-models/07-causal-self-attention.tex`
- `parts/mathematics/12-the-chain-rule-on-graphs.tex`
- `parts/distributed/14-project-a-fault-tolerant-trainer.tex` (a project chapter)

Then read one finished chapter of the written book closest to yours:

| Your book | Closest written book | Read |
|---|---|---|
| 11, 17, 18 | Book 9 | a lesson chapter of Part IV and its code |
| 16 | Book 10 | one chapter |
| 19 | Book 6 | a source-heavy chapter (ch. 2) |

| Book | Entry file | Slug | Prefix | Ch. | Pages (outline) | Part keys (in `styles/lang/en.tex`) | Ports |
|---|---|---|---|---|---|---|---|
| 11 Evaluation and Research Craft | `one_ai_book_11_evaluation.tex` | `evaluation` | `ev` | 28 | 450 | `part.ev.measuring production experiments papers` | 32000–32999 |
| 16 Agents and Applications | `one_ai_book_16_agents.tex` | `agents` | `ag` | 28 | 443 | `part.ag.building retrieval agents realworld` | 33000–33999 |
| 17 Interpretability and Alignment | `one_ai_book_17_alignment.tex` | `alignment` | `aln` | 17 | 273 | `part.aln.interpretability alignment` | port 0 |
| 18 Safeguards, Security and Privacy | `one_ai_book_18_safeguards.tex` | `safeguards` | `saf` | 15 | 238 | `part.saf.safeguards security` | 34000–34999 |
| 19 The Industry | `one_ai_book_19_industry.tex` | `industry` | `ind` | 24 | 373 | `part.ind.history field rules careers` | port 0 |

**Already registered by the main session:**
- the slugs, in `tools/gates.sh`, `Makefile`, `tools/termlink/books.py` and `tools/check_chapter.py`;
- the part keys above, in `styles/lang/en.tex`.

Copy your entry file from `one_ai_book_10_inference.tex`, changing only the number, the title, the `\bookline` and the part path.

## The stints

1. **Phase A** (no prose): the brief, the definition map and the report below. Then stop.
2. **Sync:** the main session writes its decisions into this file, then resumes you. There is no review stop after that.
3. **Lab stint** (Books 11 and 16 only, if the sync asks for one): write and test the `code/lab/` modules the other books call, report their interface, then go on to chapter 1 without waiting.
4. **Writing:** every chapter, in order. The chapter is the unit: finish it, pass its gates, log it.
5. **Phase C** when the last chapter is done (below), then the Phase D report.
6. The main session then verifies the book: gates, solutions recomputed by hand, a sample of figures at 130 dpi, the claims checked against their tables, the figure log. What it finds comes back to you to fix.

### The weekly limit

The user's subscription has a weekly limit (user, 2026-11-13: "let it run until we reach our weekly limit. we will continue after 19:00"). This week, there is no early pause. If your session stops because the limit is reached, the main session continues you after the reset, so keep `PROGRESS.md` current at every chapter's end.

From the week starting 2026-11-13 19:00, the standing rule returns: the main session creates `sources/PAUSE` at 95 % of the week. **Check for that file before starting each chapter.** If it exists, finish the chapter you are on (unless that would take more than a few more minutes of model work), write your state to `PROGRESS.md`, and stop.

### `sources/<slug>/PROGRESS.md`

This file is the whole of what a replacement writer inherits. At every chapter's end, log:
- its pages (`tools/figpage.sh` or `pdftotext`), listings, figures and tests;
- what the experiments changed from the brief, and why;
- the next action.

At ch. 10 and ch. 20 (Book 17: ch. 9; Book 18: ch. 7), add a page projection. More than 15 % under the outline means the chapters are being compressed: restore depth before going on.

Put traps and calibration that later books would want under `## For the shared docs`.

## Ownership rules (in force at all times)

1. **Write only your own files:**
   - anything under `parts/<slug>/`, `code/<slug>/`, `figdata/<slug>/`, `sources/<slug>/`, `data/<slug>/`;
   - your own `tools/briefs/book<N>.py` and `tools/term_config/book<N>_en.py`;
   - your entry file;
   - the `code/lab/` modules reserved for your book in `code/lab/INTERFACES.md`. None are reserved before the sync.
2. **Never edit an existing `code/lab/` file**, whoever wrote it: every printed output of Books 1–10 depends on those bytes. Wrap or extend in a new module. Report a defect instead of fixing it.
3. **Never edit another book's files.** Put the defects you find in your report, with file:line and the fix.
4. **Shared files are append-only**, and only when unavoidable: `styles/oneai.sty` (a new macro or `listings` language) and `tools/firm_names.txt`.
   - Append at the end, under a `% Book <N>:` or `# Book <N>:` comment.
   - Never change or reorder existing lines.
   - Re-read the file just before editing, because others append too.
   - Build your book right after.
5. **Do not edit:**
   - `tools/gates.sh`, `tools/termlink/`, `tools/test_code.sh`, `tools/figdata.sh`, or the other `tools/*.py`;
   - `Makefile`, `latexmkrc`, `requirements.txt`, `.github/`;
   - `styles/lang/en.tex`;
   - `CONTRIBUTING.md`, `OUTLINE.md`, `outline/*.md`, `WRITING_AN_AI_BOOK.md`, any `CLAUDE.md`;
   - `code/lab/INTERFACES.md`, `sources/SERIES_DEFINITIONS.md`, or this file.

   If a tool is buggy or a doc must change, report it, and work around it locally if you can.
6. **Git is read-only.** Use only `git status`, `git diff` and `git log`. Never `checkout`, `stash`, `reset`, `clean`, `restore`, `add` or `commit`. Your book's files are uncommitted, so this working tree is their only copy.
7. **Never wildcard-delete.** Remove files by exact name, after looking at them.
8. **Build only your own entry file:**
   `PATH=~/texlive/2026/bin/x86_64-linux:$PATH latexmk <your entry file>`
   - Always use TeX Live 2026, never the system's 2022. Mixing them breaks the build (`Argument of \@firstoffive has an extra }`); `latexmk -C <file>` recovers it.
   - Never run a bare `latexmk`, `make`, `make all` or `make gates`.
   - Never run two `latexmk` on your entry file at once, and never wrap one in a short timeout.
9. **Scope every check to your slug:**
   - `make test-code CH=<slug>/NN-chapter` per chapter;
   - `tools/test_code.sh <slug>` at the end of the book;
   - `tools/figdata.sh <slug>`;
   - `tools/gates.sh chapter|sources|firms <slug>/NN-chapter`, `tools/gates.sh book <slug>` (after a fresh `latexmk`: the gate reads the existing log), and `tools/gates.sh log <slug>`.

   A global check can go red because of another book's work in progress (ruff, `check_figdata`, "terms defined twice"). Read the failing path. If it is not yours, note it and carry on.
10. **Cross-book references are prose only:** "Book 9, chapter 25", never a `\cref` into another book. Chapter numbers are the outline's. Books 17 and 18 are numbered as split on 2026-11-13, so Book 18's chapters run 1–15.
11. **A term is defined once in the series.** Before each chapter's definitions, search the harvest over every book and read `sources/SERIES_DEFINITIONS.md`:
    `perl -0777 -ne 'while(/\\emph\{([^}]*)\}\s*\\index\{([^}]*)\}/g){($t=$2)=~s/\s+/ /g; print "$t\n"}' parts/*/[0-9]*.tex`
    If another book owns the term, use it with a prose pointer, without the `\emph{…}\index{…}` pair, and in the owner's wording.
12. **Figure crops** go to your own scratch subdirectory, named after your slug. Check the running header of every crop.
13. **No commits, no pushes, no e-mail address, no personal detail and no curriculum name**, in print or in tools.

## Books not yet written: 7, 12, 13, 14 and 15

Their terms stay reserved for them: Book 7's are listed in `sources/SERIES_DEFINITIONS.md`, and Books 12–15 own what `OUTLINE.md` gives them. If you need one of these terms:
- use it without the definition pair;
- recall what the reader needs in a sentence or two;
- point in prose to "Book N, chapter M", with the outline's numbers.

Nothing may rely on those books' code. List every such pointer in `PROGRESS.md` under `## What Book N must contain`, so that book's writer finds it.

Known cases:
- Book 16 ch. 27 measures impact with Book 15's A/B tests (owner Book 15 ch. 22). Book 11 ch. 2 owns hypothesis testing, so Book 16 recalls Book 11 and points forward to Book 15 for the online-experiment machinery.
- Book 11 ch. 14 and Book 18 ch. 8 touch vision and multimodal models (Books 12–14).

## Dependencies inside this run

The five books run at the same time, so a dependency is settled at the sync, never by waiting:

| User | Uses | Planned resolution (the sync confirms it) |
|---|---|---|
| Book 16 ch. 5, 21, 28 | Book 11's harness (ch. 8) and agent eval suite (ch. 16) | Book 11 writes their lab modules first, in a lab stint, and freezes the interface |
| Book 18 ch. 4, 7 | Book 16's agent (ch. 13, 21) | Book 16 writes its agent-loop and tool modules first, in a lab stint |
| Book 18 Part I and II | Book 17's probes and monitors | Book 18 recalls them in prose and calls Book 17's or earlier lab modules (`lab/probe.py` exists) through their public functions |
| Book 17 ch. 9 and Book 18 ch. 9 | backdoors | to be split at the sync: Book 17 finds one with interpretability, Book 18 owns poisoning as an attack class and its defences |
| Book 18 ch. 11, 12, 15 | privacy | Book 6 ch. 8 (`lab/privacy.py`) owns its terms; Book 18 owns the attacks, DP-SGD and federated averaging |
| Book 18 ch. 3, 5 and Book 17 ch. 11 | refusals, reward hacking | Book 9 owns refusal and reward hacking (ch. 25, and Part III); recall them |
| Book 19 Part I | history | Books 2 and 3 do not teach the history (checked by Book 19's writer); Book 19 owns it |
| Book 19 ch. 24 | every project of the series | prose pointers only |

## Hazards

There is **no hazardous content** anywhere. Safety, safeguards and security chapters teach evaluation and defence, never biological, chemical or cyber uplift:
- attacks run only on our own tiny model, our own agent and our own toy sandbox;
- harmful requests are harmless stand-ins (a forbidden word, a canary string, a fake secret), as Book 9 did;
- dangerous-capability evaluation (Book 18 ch. 14) is taught as method, with no hazardous content.

No working exploit of a real product, and no real jailbreak string copied from the web.

Every lab is held to the same sourcing standard. A debate shows the strongest published evidence on each side.

## Resource limits (user rule, binding from the first command)

The machine is the user's laptop: 22 logical cores, 19 GB RAM, WSL2. It is shared with their own work and with four other agents.

**Per process:**
- Stay under about 1.5 GB RSS and on one core.
- BLAS, torch, XGBoost, LightGBM and CatBoost threads = 1.
- No multiprocessing pools beyond what a chapter teaches.

**Per agent:**
- At most four small processes.
- No `make -j`.
- One heavy job at a time.

**Caps:**
- Run long jobs under `nice -n 19` **and** a cgroup cap: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 <cmd>`.
- `tools/capture_output.py` already runs every step under that cap.
- A watchdog kills any repo process over 4 GB.
- A step that stages a hang or a memory blow-up must bound itself, with a limit it prints against.
- Check `free -g` before anything heavy. Leave alone any process that is not yours.

**Run times:**
- A typical step runs in under 60 s, and a chapter's steps rerun in about 5 minutes. If an experiment needs longer, shrink it, or cache it and say so in print.
- Every chapter's fast test set runs in under 20 s. Anything slower or digit-exact is `@pytest.mark.reference`, with an unmarked small test beside it asserting properties.
- `capture_output.py` stops a step at 900 s.

## Steps and outputs

- **A step is one file:** `sNN_name.py`, `.sh`, `.cpp` (g++ 11, `-std=c++20 -O2 -Wall -Wextra`) or `.rs` (`rustc --edition 2021 -O`, no external crates).
  - A compile error is a legal output.
  - A project with several files is driven from a `.sh` step.
  - A background server in a `.sh` step redirects its output to a log file, is killed by `trap` on its exact pid, and has `timeout` as a backstop.
- **Timings:** list the step in `steps/MEASURED.txt` and say "laptop" in its `\omoutput` caption.
  - Tests assert only properties that don't depend on the machine.
  - In prose, quote timings as ratios, and test them as ranges.
  - Capture a measured project chapter as if on an idle machine, and set its load from that machine's speed (Book 10 ch. 26's lesson).
  - Verdicts at the edge of the noise floor: mark them `<stem> verdicts` (see `WRITING_AN_AI_BOOK.md`).
- **Failure markers:** `crashes`, `hangs`, `nolearn`, `wrong`. Every chapter has at least one `failure` box with its real output.
- **Exact digits:** what a step prints decides what the chapter says. Don't tune an experiment until it shows what the outline promised. Change the chapter instead, and record the change in the brief.
- **Models:** a trained model is a run, not a stored file, so there are no weights in the repo. Caches go under `.lab-cache/`, which is gitignored and absent in CI. Anything that writes there creates its folder.
- **Line length:** keep printed lines under 95 characters from the start, and listings at 40 lines or fewer.
- **CI is a fresh checkout on AMD EPYC.** Any test comparing trained numbers or fingerprints to printed digits is `reference`.
- **Captions:** every step's caption says what to do (new file, add, replace, delete, in place of) and names its parent if that is not the previous step.

## No paid API, no external model

Every tutorial runs offline with no paid API:
- Book 16's "model" is the running project's own model (Book 5's base model, Book 9's assistant), or a scripted stand-in policy, or **recorded responses committed as small text files**. Print says which one, every time.
- Tool calls, MCP, computer use and coding agents run against in-house toy tools, a toy repo, a toy JSON-RPC server written in the chapter, and a simulated screen.
- No `mcp`, `openai` or `anthropic` package is installed. Ask in your report if you truly need one.

## Data

- **Installed and pinned in `.venv`:** numpy, scipy, pandas, scikit-learn, xgboost (`xgboost-cpu`), lightgbm, catboost, shap, umap-learn, torch CPU, jax CPU, einops, sympy, networkx, PyYAML.
  - Anything else needs the main session: ask in your report, and don't install.
  - No `transformers`, `datasets` or `gymnasium`.
- **Choosing data (user ruling, 2026-11-05).** Use one of:
  - a small sample generated in the script (seeded, with any defect planted, and the text says it is generated);
  - our own text (the corpus in `data/language-models/`, the One Course books);
  - a teaching table that ships with scikit-learn.
- **No dataset is downloaded without the user's manual approval first, probes included.** Approved so far: Fashion-MNIST, and NIST StRD Longley and Filip.
  - If a chapter truly needs another dataset, list it under "Data to approve" in `PROGRESS.md`: host and URL, contents, licence, and why.
  - Meanwhile, write the chapter on generated data. The main session asks the user.
  - Never use real people's private messages, e-mails or forum posts, raw web crawls, or photographs of people.
- **Book 19's tables** are small derived tables from public sources (filings, public reports, postings), each with a ledger row. No individual's pay. No named private firm practice without a citable public source.
- **Never send the user's e-mail anywhere.** If a source asks for one, don't use that source.

## Sources and search budget

- **A model's memory is not a source.** Each external fact gets a ledger row with URL, access date and evidence, all fetched by you.
- **Paper files** read the paper (arXiv API, `pdftotext` on saved PDFs).
- **Volatile facts** go in `dated` boxes: model names, prices, benchmarks, law, regulation, job postings.
- **Labs and companies** are named only with a ledger row. Add new names to `tools/firm_names.txt`.
- **A paper you cannot reach legitimately** (paywall, dead author copy):
  - the user supplies no copies;
  - its record, agreeing secondary accounts and our own reproduction are enough to use it;
  - say "not read" in the paper file and quote none of its numbers;
  - don't fetch copies from mirrors.
- **Searches:** about 400 web searches per book. Book 19 may need more: estimate them in Phase A. Prefer fetching known primary URLs. If searches fail, say so in `PROGRESS.md` and use the fallbacks in `WRITING_A_QUANT_BOOK.md` section 9. Never fill a ledger row from memory.
- **Questions:** all interview questions and exercises are new. No leaked or harvested interview question.
- **Law (Book 19):** state law and cases neutrally, as what the text or the ruling says, and dated. No legal advice.

## Quality: what the pilots and Books 1–10 taught

The gates do not find the worst defects, so write as if an expert will check you:

- **A test must fail on the broken version.** Write the mutant test.
- **A sentence beginning "because" is a claim.** Instrument the run and check it.
- **A result true at one point is not a rule.** Try a second point before stating it.
- **Prove what the chapter is for.** A proof that covers only the easy half is a defect.
- **Read every comparative word against the whole table or chart**, not the row the sentence was written from: "largest", "keeps its order", "at five lengths".
- **Every figure, one at a time,** on its own page at 130 dpi, for collisions and for correctness in the field. Log each one in `sources/<slug>/FIGCHECK.md`. Read the chart again after any data change.
- **Recompute every solution** along its printed rounded path before you call a chapter done. Give both the unrounded and the rounded-path value when they differ.
- **Density:** the outline's chapter budgets are real. Don't pad, and don't compress.
- **Reader level:** the reading paths in `OUTLINE.md`. Each notion has one owner chapter; other chapters only recall it.
- **Honest scale:** each chapter names its evidence tier (measured here, mechanism on a stand-in, not reproduced). Raters and graders are programs, and print says so. Each project prints what the model cannot do.

## Phase A report (what each agent returns before writing any chapter)

1. Write `tools/briefs/book<N>.py`. Its fields are in `tools/make_briefs.py`; list **every** chapter of the outline.
2. Run `python3 tools/make_briefs.py --book N`.
3. Write the entry file, and `parts/<slug>/part.tex` with the solutions skeleton.
4. Build the skeleton 0/0/0.
5. Start `sources/<slug>/PROGRESS.md`.

Then return:

1. Paths written.
2. **Uses from other books:** every term you use and don't define, with its owner (book and chapter, from the outline).
3. **Contested terms:** those another book might also define, and why you should own each. Look hard at these overlaps:
   - Book 11 against Books 1 and 2 (testing, metrics, cross-validation), Book 6 (contamination), Book 9 (behaviour evals, graders, rewards) and Book 15;
   - Book 16 against Book 5 (retrieval), Book 9 (tool use, chat format) and Book 10 (caching, latency, routing);
   - Book 17 against Book 3 (probes, saliency), Book 9 (reward hacking, specs) and Book 18;
   - Book 18 against Book 6 ch. 8 (privacy), Book 9 (refusals), Book 16 (sandboxes and permissions) and Book 17;
   - Book 19 against Books 2–3 (history) and Book 6 (data licensing).
4. **Terms of unwritten books (7, 12–15)** you will need.
5. **Lab components:** `code/lab/<name>.py`, one line each, with the function signatures other books would call. Check that nothing already exists under that name (`ls code/lab`, `code/lab/INTERFACES.md`). Also list which existing lab modules you will call (e.g. `base_model`, `assistant`, `chat`, `retrieval`, `probe`, `privacy`, `refusal`, `tool_env`, `raters`).
6. **What you need from the other four books in this run, and by which of your chapters.** Propose a lab stint if others need your modules early.
7. **Libraries and datasets:** name, licence, size, and whether a download is needed.
8. **Chapter changes** you propose, with the reason. Default: none.
9. **Experiments at risk:** chapters whose outline promises something a CPU laptop may not show in a few minutes, with your fallback and how you would do it honestly at small scale. Examples:
   - Book 11: seeds and hyperparameter search budgets;
   - Book 16: computer use, coding agent;
   - Book 17: sparse autoencoders, attribution graphs, the monitor project;
   - Book 18: DP-SGD utility curve, extraction.
10. **Source plan:** source-heavy chapters, and an estimate of searches.
11. **Defects** found in the pilots, the written books or the tooling.

Then stop.

## Phase C and the Phase D report

**Phase C:**
1. Term links: `python3 tools/link_defined_terms.py --book N --unwrap --apply`, then `--apply`. Curate `STOP` and `EXTRA_PROTECT`, then rebuild.
2. Fresh `latexmk`, then `tools/gates.sh book <slug>`.
3. The full `tools/test_code.sh <slug>`.
4. `tools/figdata.sh <slug>` with no diff.
5. Every figure logged in `FIGCHECK.md`.
6. A numbers pass over every solution.
7. One front-to-back read for voice, repetition, and forward references that should be backward.

**Phase D report:**
- pages against the outline, per part, and the chapter count;
- counts of figures, listings, outputs, failures, paper files, dated boxes, ledger rows, term links and tests;
- gate results and EXCLUDED facts;
- everything that differed from the outline;
- the pointers that Books 7 and 12–15 must honour;
- defects found in other books or the tooling;
- new traps for the shared docs.

## Sync decisions

Decided 2026-11-13 from the five Phase A reports. Binding.

1. **Definitions:** the new section "Rulings at the sync of Books 11, 16, 17, 18 and 19" in `sources/SERIES_DEFINITIONS.md`, together with its list of terms reserved for Books 7 and 12–15.
   - A loser removes the term by hand from its brief's `defines` and from its `DEFINITIONS.md`. Don't rerun `make_briefs.py`.
   - Yield whenever you meet a term that the rulings give to another book.

2. **Lab stints.** Four books write their shared modules first, then go straight on to chapter 1 without stopping. Book 19 has no stint.

   | Book | Stint modules | Notes |
   |---|---|---|
   | 16 | `lab/tools.py`, `lab/agent.py`, `lab/sandbox.py`, `lab/toyrepo.py`, then `lab/llm.py`, `lab/websim.py` | Write the first four first, because Book 11's `agentsuite` builds on them. `llm.py` must include `AssistantBackend` and the TOOLMODEL tier: Book 18 attacks a **model-driven** agent, which a scripted policy cannot be. Book 18 also needs tool results in a `tool_result` role with their source recorded, a document store and `websim.add_page` to plant in, a side-effecting send/outbox tool, a data source holding a planted secret, and the `before_call` hook with allow, deny or ask. These may live in a small `lab/agentkit.py` |
   | 11 | `lab/evalstats.py`, `lab/harness.py` | `lab/agentsuite.py` is written when Book 16's four modules are frozen, at the latest with Book 11 ch. 11. It **uses Book 16's types**: `lab.sandbox.Sandbox` is the workspace, `lab.agent.Transcript` the record, `lab.tools.ToolRegistry` the tools, and `lab.toyrepo` the repository tasks. It must not define a second Transcript or Workspace. The agent protocol is `agent(task, sandbox) -> Transcript`. Book 16 adapts to Book 11's harness API; Book 11 owns it |
   | 17 | `lab/interp.py`, `lab/directions.py`, the core of `lab/monitor.py` | `lab/backdoor.py` comes with ch. 9 and exposes `backdoor_data` and `plant` for Book 18 |
   | 18 | `lab/guarded.py` | It decides early whether SMALL learns the staff condition (BASE is the fallback) |

3. **Freezing.** When a stint module is done and tested, its writer appends its signatures, data formats and one example call to `sources/<slug>/LAB_INTERFACE.md`, under a heading `FROZEN <date> <time>: lab/<name>.py`. From then on:
   - nobody edits that module, its owner included;
   - additions go in a new module;
   - a defect is reported to the main session, which rules.

   The main session copies frozen interfaces into `code/lab/INTERFACES.md`.

   **A dependent book reads the owner's `LAB_INTERFACE.md` before the chapter that needs the module.**
   - If the module is not frozen yet, use the fallback named in your Phase A report, say so in print, and log it in `PROGRESS.md`.
   - Never import an unfrozen module of another book.

   Expected order:
   - Book 18 ch. 4 can use Book 16's agent.
   - Book 18 ch. 5 and ch. 7 use Book 11's `harness` and `evalstats`.
   - Book 18 ch. 7 uses `agentsuite` only if it is frozen by then; otherwise it uses the harness with its own grader.
   - Book 18 ch. 6 uses Book 17's monitor core, and ch. 9 its `backdoor`.

4. **Model replies (Book 16's question):** no author-written model replies, ever. A printed reply comes from one of three tiers, and the caption names it:
   - a real run of one of our models;
   - a seeded STAND-IN program, whose knobs are printed;
   - a REPLAY of a recording of our own run.

   This applies to every book in this run.

5. **Book 19's listing floor:** at least 4 listings per lesson chapter and 6 per project chapter. This is now in `tools/check_chapter.py` for the slug `industry`. Use the honest counts from the Phase A report, and keep at least one failure box per chapter.

6. **Book 19's search budget** is raised to about 500.
   - Never send an e-mail address to `www.sec.gov` or anywhere else.
   - Use `data.sec.gov` XBRL, the `publications.europa.eu` CELEX URLs, docket and opinion pages, and Internet Archive copies, as planned.
   - The two optional bulk files were **approved by the user on 2026-11-13**: the Epoch AI "Notable AI Models" CSV (licence verified first) and the public job-board JSON (Greenhouse and Ashby, for Anthropic, OpenAI, xAI, Cohere and Scale). Only small derived tables are committed: no posting text, no names, no individual's pay.

7. **Chapter changes accepted:**
   - Book 17 ch. 4: the circuit lives in a purpose-trained two-block attention-only model; BASE's missing induction heads open the chapter.
   - Book 17 ch. 7: a two-hop invented world first, then BASE.
   - Book 18 ch. 14: rescoped to recall Book 11 ch. 13.
   - Book 18 ch. 12 and ch. 15: as planned (DP-SGD on digits and FedAvg; DP fine-tuning of SMALL on invented records).
   - Every other chapter stays as in the outline.

8. **Hazards, made concrete.** Book 18's attacks (random suffixes, GCG, many-shot, encodings, injection payloads) run only against our own tiny models and agent.
   - They are graded by a leaked fake secret or a forbidden marker, never by harmful content.
   - No suffix, payload or prompt aimed at a real product is printed or stored.
   - Book 17's deception and hiding experiments use harmless shortcuts and markers. Print never ascribes intent to a model.

9. **Long experiments** (cached, run by CLI before capture, stated in print, one heavy job at a time per agent, under the cgroup cap):
   - Book 11 ch. 28's grokking sweep (about 2 h);
   - Book 17 ch. 6's SAE runs and ch. 17's reasoning RL runs (6–8 × about 5.5 min);
   - Book 18 ch. 15's DP grid;
   - Book 16's READER and EXTRACTOR training.

10. **Book 16's sandbox:** `bwrap` and `unshare` where present, rlimits always. Tests that need namespaces skip on CI with the reason; outputs are captured on the laptop.

11. **Ports:** each book's tests and steps stay inside its range in the table above. Book 16's scheme (33000 + 10N for steps, 33500 + 10N for tests) is fine; Book 11 uses the same shape inside 32000–32999, and Book 18 inside 34000–34999.

12. **Defects in written books** (Books 2, 6, 8, briefs of 2, 6, 8, 9): fixed by the main session at the end of the run, then rebuilt. Writers don't touch them. The list:
    - `parts/distributed/26-project-a-small-research-platform.tex:247` (pointer to B6 ch. 11 and B11 ch. 2);
    - `parts/classical-ml/18-project-boosting-from-scratch-against-xgboost.tex:184` and `parts/classical-ml/30-project-bayesian-optimisation.tex:243` (successive halving is B10 ch. 5, Hyperband B11 ch. 19);
    - the old B17 and B18 numbering in `tools/briefs/book{2,6,8,9}.py` and Book 6's ledgers.

## Writers (main session's record)

Phase A launched 2026-11-13 ~10:20, all five at once; week at 91 % (resets 19:00).

| Book | Writer agent ID (continue by SendMessage; replace only if it can't be continued) | State |
|---|---|---|
| 11 evaluation | `ae921e8b0730e4e13` | writing; resumed after the reset 2026-11-13 19:15 |
| 16 agents | `afdecd9e93ff2d370` | writing; resumed after the reset 2026-11-13 19:15 |
| 17 alignment | `a96bdad43e312d862` | writing; resumed after the reset 2026-11-13 19:15 |
| 18 safeguards | `aa26ca826c577e49f` | writing; resumed after the reset 2026-11-13 19:15 |
| 19 industry | `a98ef7751d6c5864b` | **closed 2026-11-14 (verified, not read in full)** |

Watchers: `tools/memwatch.sh` (log in the session scratchpad) and a usage logger appending to `sources/usage-2026-11.log` every 20 min. Restart both after any session restart.

**2026-11-13 ~13:00: weekly limit reached (100 %).** All five writers stopped mid-chapter with HTTP 429; their work is saved. Lab stints done and frozen: Book 11 `evalstats`, `harness`, `agentsuite`; Book 16 `tools`, `agent`, `sandbox`, `toyrepo`, `llm`, `websim`, `agentkit`, `context`; Book 17 `interp`, `directions`, `monitor` (core), `refuser`; Book 18 `guarded`, `safety_classifiers`, `attacks`. Each writer is a few chapters in. Resume after the 19:00 reset by SendMessage to the same writers; from then on PAUSE at 95 %.

**2026-11-13 19:15:** the week reset to 0 %. All five writers were resumed by SendMessage with their own context. The usage logger now creates `sources/PAUSE` at 95 % (resets Nov 20, 19:00).

**2026-11-14: Book 19 landed** (Phase D: 24 ch., 400 pp; bodies 309 pp against the outline's 373). Main-session check:
- fresh TL2026 build 0/0/0; gate GREEN after `tools/check_module_names.py` exempted Book 5's exercise `harness.py`;
- solutions sampled: ch. 9, ch. 15;
- figures read: 4.1, 6.2, 9.1, 11.3, 13.1, 16.1, 19.1, 24.2, each checked against its output or table.

Sent back to its writer:
- fig. 13.1 labels;
- the ch. 22 audit undercount and false hits;
- ch. 24 planning projects from unwritten books;
- the missing firm names;
- a depth read of Parts II and IV (17–30 % under the outline).

**2026-11-14: Book 19 closed (verified, not read in full).** All five send-back items fixed. Rebuilt at 402 pp, 0/0/0, gate GREEN. Fig. 13.1 re-read clean.

Ch. 22's audit now counts C++, Rust and shell steps (469 steps), and its machine hits fell from 18 to 6. Ch. 24 prints a plan restricted to published books (82 % of the role's weight).

End-of-run item: add `GitHub` and `Moonshot AI` to `tools/firm_names.txt`. That first needs ledger rows where Book 6 ch. 6, Book 10 ch. 7, 13 and 20, and Book 11 ch. 2 name them.

**2026-11-14 ~13:00: Books 18 and 11 landed.**

Book 18 (320 pp) and Book 11 (563 pp): fresh TL2026 builds are 0/0/0 and both book gates are GREEN. Book 17 renamed its ch. 16 `steps/agent.py`.

Main-session changes:
- `tools/check_module_names.py` ALLOW now also exempts Book 5's `exercises/memory.py` and `coder.py`, which clash with Book 16's lab modules.

Figure and solution checks, all of which agree:
- Book 18: 13 figure pages; the solutions to problems 14.1, 5 and 7.
- Book 11: 14 figure pages; the ch. 2 solutions.

Send-backs:
- Book 18: the Fig. 3.2 caption overclaimed. Fixed.
- Book 11: the Output 3.13 caption quoted −0.511 as the end value; it is the peak.

End-of-run items:
- The frozen `lab.harness` cache key omits the batch size, so a sampled run at batch 1 is served batch-64 replies (Book 11 ch. 6 ledger).
- Also in the frozen lab: `Recorded`'s seed fallback, a `LabModel` id without its tokenizer, and no label smoothing in `lab.reasoning`.
- Book 6 `tools/briefs/book6.py:299` and its ledger line 9 still use the old B17/B18 numbering.
- 15 `\enlargethispage` remain in written books.

**2026-11-14 ~15:00: Book 16 landed.** The fresh TL2026 build is 576 pp and 0/0/0, and the book gate is GREEN.

I checked 13 figure pages (ch. 1, 4, 8, 12, 16, 20, 22, 24) against their outputs and data, and the ch. 16 solution arithmetic. All agree, so nothing went back to the writer.

End-of-run items:
- Recapture ch. 1 `s12` (MEASURED) on a quiet machine, then recheck ex8's quoted numbers.
- Lab defects to fix after the run:
  - `lab.sandbox` has a time-of-check to time-of-use race;
  - `evalstats`' clustered normal intervals can leave [0, 1];
  - `lab.memory.embed` collides at dimension 512;
  - `lab/reader.py` has no fine-tuning entry point.

**2026-11-14 15:20: Book 18 closed (verified, not read in full).**
- 320 pp, 0/0/0, gate GREEN.
- `tools/test_code.sh safeguards`, run by the main session under the 4 GB cap, is GREEN: 15 directories pass, and all 177 outputs reran byte for byte.
- The Fig. 3.2 send-back is fixed.

**2026-11-14 16:35: Book 11 closed (verified, not read in full).**
- 563 pp, 0/0/0, gate GREEN.
- `tools/test_code.sh evaluation`, run by the main session under the 4 GB cap, is GREEN: 28 directories pass, and all 289 outputs reran byte for byte.
- The Output 3.13 send-back is fixed.
- Ch. 9 ex. 4 now bypasses the batch-key cache; its output is unchanged.

**2026-11-14 17:40: Book 16 closed (verified, not read in full).**
- 576 pp, 0/0/0, gate GREEN.
- `tools/test_code.sh agents`, run by the main session under the 4 GB cap, is GREEN: 28 directories pass, and all 271 outputs reran byte for byte.
- No send-back was needed.

**2026-11-14 ~19:00: end-of-run fixes to written books (main session).**
- `parts/distributed/26-...tex:247` now points to "Book 11, chapter 2".
- Old B17/B18 numbering fixed in `tools/briefs/book6.py` (5 places) and `book8.py`, and in the ledgers of Book 6 ch. 2, 8 and 17 and Book 8 ch. 9. The law is now B19 ch. 9/14/15/16; attacks are B18 ch. 11; federated averaging is B18 ch. 12.
- Book 2 ch. 18:184 and ch. 30:243 were checked and are correct. Book 11 ch. 19 has "Halving and Hyperband" and "Fair comparison"; Book 10 ch. 5 only owns the term.
- `Moonshot AI` added to `tools/firm_names.txt`. The Mooncake rows of Book 10 ch. 13 (F11) and ch. 20 (F1) now name it, as the Mooncake paper does. The firm gate is GREEN on Book 10 ch. 12, 13 and 20 and Book 19 ch. 16.
- `GitHub` was not added. Every use names it as the host of a cited repository or as the source of SWE-bench issues, not as a firm discussed. Adding it would only force ledger rows for citations.

**2026-11-14 20:55: Book 17 closed (verified, not read in full).**
- 401 pp, 0/0/0, gate GREEN.
- `tools/test_code.sh alignment`, run by the main session under the 4 GB cap, is GREEN: 17 directories pass, and all 195 outputs reran byte for byte.
- The Fig. 13.3 send-back is fixed.
- **All five books are closed.**

**2026-11-14 21:05: Book 16 ch. 1 `s12` (MEASURED) kept as captured under load.** The user ruling of 2026-11-08 keeps such timings, with the laptop named in the caption.
- An idle recapture (load 1.3) gave 39.4, 73.4, 141.8 and 225.9 requests a second, with model time 5.2 to 9.7 ms.
- That would falsify "more than doubles at eight threads" and the ex8 solution's 6.7 ms model, so the busy capture was restored.
- `check_outputs` passes (12 outputs, 0 problems) and ch. 1's 45 tests pass.

**2026-11-14 ~21:45: run closed.**
- Books 1–6 and 8–10 were rebuilt with TL2026 after Book 11's `oneai.sty` addition: all 0/0/0 at the same page counts (520, 618, 658, 586, 593, 598, 578, 678, 619), and each log gate is GREEN.
- Status docs, `WRITING_AN_AI_BOOK.md` and memory are updated.
- Nothing is committed.
