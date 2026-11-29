# Writing a One Artificial Intelligence Book

Read `../one-quant-book/WRITING_A_QUANT_BOOK.md` for the procedure: source ledgers, `dated` boxes, the exercise and problem shapes, gates, figures, batches. This file states only what differs, and what the three pilots of 2026-11-05 taught.

## What differs from the quant series

| Topic | Quant | This series |
|---|---|---|
| Teaching | Lesson, then code as an excerpt | The Rust book's way: every concept is a complete step file, printed as changed lines, with its real output beneath |
| Reader | Master's-level maths | Programs well, high-school maths. Book 1 teaches the rest |
| Listings per chapter | About 2 | At least 10 per lesson chapter, 6 per project chapter. The pilots have 17–19 |
| Output | Prose quotes tested numbers | Output is printed from `outputs/`, written only by `tools/capture_output.py` |
| Failures | Occasional | At least one `failure` box per chapter, with the real output |
| Reading list | `strategyfile` | `paperfile`, with six fixed fields, where the outline marks one |
| Running project | `code/firm/` | `code/lab/` |
| Interview roles | Quant roles | `research, pretraining, post-training, inference, infra, evals, safety, applied` |

## Order of work for a chapter

1. Brief and ledger.
2. Write the steps and run them. **What a step prints decides what the chapter says.** Change the plan when an experiment disagrees, and record that in the brief.
3. Capture outputs, then write the prose from them.
4. Figures, each from a script. Read each on its own page at 130 dpi.
5. Exercises, problem and interview questions, each with a script when the answer is experimental.
6. `test_behaviour.py` (CI, tolerances), `test_prose_numbers.py`, `test_solutions.py` (`reference` marks exact digits).
7. Gates.
8. A fresh expert reader, who also types the chapter from the printed page. Recheck every finding, then fix or reject it in `sources/<slug>/PROGRESS.md`.

## What the pilots taught

**The gates do not find the worst defects.** All three chapters were green when their readers started, and the readers still made 45 findings. The worst of them could not be found by a gate:

- Book 8's acceptance test passed for a trainer that never resumes. A test must also fail on the broken version, so write that mutant test: a restart from zero, for instance.
- Book 1's proof covered only the forward sweep, while the chapter exists for the backward one.
- Book 5's solution gave a tidy reason (a small share of the gradient) where a measurement says the opposite.

So the expert reader is part of the procedure, not an extra.

**Ask each explanation for evidence, as with the numbers.** The tests covered the numbers and not the reasons. A sentence beginning "because" is a claim: instrument the run and check it. Many of the findings were wrong reasons attached to right numbers.

**Watch for a result that is true only at the point you tried.** The overwrite bug halves the gradient only with one data point. Its problem question hid this, because the point chosen had an error of 0. Try a second point before calling something a rule.

**A reader typing from print needs instructions.** Line numbers alone are not enough: the same number means insert in one listing and replace in another. Every step's caption says what to do, and names its parent if that is not the previous step (`check_chapter.py`). Typed this way, every step of all three pilots rebuilt byte for byte.

**Results the plan guessed wrongly.** Masking with the wrong value leaks partly and does not stop learning. Dropping the scale at d = 64 barely hurts, and the usual gradient argument for the scale is weaker than usually told. One honest head only ties the bigram baseline. Each is more useful than the failure we had planned.

**Small mechanics.**

- Term links rewrite prose, so a prose test should quote the words around a number and not a defined term. Edit after `--unwrap`, then relink.
- Processes that may be killed must flush what they print: `sys.stdout.reconfigure(line_buffering=True)`.
- Listing cap: 40 lines. Split a long new file into two listings.
- A scratch generator for steps is fine at first, but stops being true after the first patch: the steps are the source.
- Exact fingerprints depend on the processor, so they are `reference` tests; a test in CI compares two runs on one machine.
- Don't mix TeX Live versions in `build/`. After building with the system's 2022, a 2026 build stops at the first `\Cref` with `Argument of \@firstoffive has an extra }`, and leaves no PDF. Run `latexmk -C <file>` first; that alone fixed it.
- Legends go where the curves are not, with `legend cell align=left` and `fill=white`. Read the chart after every data change.

## What the first nine books taught (2026-11-05 to 11-08)

Books 1–6 and 8–10 were written by one agent per book, and the main session checked each one as it landed. Every book reported green gates, and the main session still found defects in each. The traps below come from those checks and from the writers' logs (`sources/<slug>/PROGRESS.md`, `sources/BATCH_BOOKS_1-10.md`).

**Claims the figure check caught.** Read every comparative word against the whole table or chart, not the row the sentence was written from:

- "the largest change" when a larger one of the other sign sits in the same table;
- "the curves keep their order" when two of them cross;
- "at five lengths" over a chart of seven;
- a caption naming the wrong test for a fault.

A solution that gives the fit's unrounded value after doing its arithmetic with four-figure coefficients prints a number its own steps don't produce. Give both, and say where each comes from.

**Gates and tests.**

- `tools/gates.sh book` reads the existing `build/` log. Run `latexmk` first.
- The book gate now runs the 40-line listing limit and the module-name check as well. Book 9 once reported green gates with six listings over 40 lines and two exercise files named like modules (`verify.py`, `checks.py`).
- Run the full `tools/test_code.sh <slug>` before reporting a book.
- Prose and solution tests strip term links before matching: `re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)`.
- `tools/check_outputs.py <prefix>` takes a prefix under `code/`, and `--help` prints its usage.
- A captured traceback cites line numbers. An edit that moves lines in a step or a lab module makes its output stale.
- **CI is a fresh checkout on another processor** (first tagged run, v0.0.1, 2026-11-09: 4 of 10 code jobs red, all green on the laptop).
  - GitHub's runners are AMD EPYC (7763, 9V45, 9V74). A test that compares a rounding residual, a weight fingerprint or a trained number to its printed digits is a `reference` test. 25 were not marked (three surfaced only on the second tagged run, v0.0.2, once Distributed ch. 24 got past collection).
  - There is no `.lab-cache/` and no `.data-cache/`. Anything that writes into the cache must create its folder (`lab.runcache` now does); nothing a fast test imports may need a downloaded dataset.
  - pytest collects only `tests/test_*.py` (`pytest.ini`). Its default also took steps named `*_test.py` as tests, imported them, and so ran them.
  - A behaviour test must not depend on a tiny run learning something: 20 steps that learn on one processor may draw rewards that are all equal on another, and leave the weights unchanged.
  - Rehearse CI in a clone with the caches absent: `git clone . <scratch>/c && ln -s $PWD/.venv <scratch>/c/.venv`, then run with `PYTHONPATH=<scratch>/c/code`. Without it the venv's `one_ai_book.pth` imports `lab` from the main repo, and its caches with it.
  - Without the cache the post-training job takes about 2.5 hours (ch. 5 and 22 retrain): within the 6-hour limit.

**Measured outputs.**

- Masked digits do not hide verdict words (`overloaded`, `B higher`) or rows sorted by a measured time. Such an output passes only on a machine in the same state.
- A step that saves runs for later steps is overwritten by `check_outputs`. Back up its cache first, and rerun the chapter in order.
- Timings captured while other agents ran stay as captured; their captions name the laptop (user ruling, 2026-11-08). Only outputs whose rerun differs beyond masked digits are recaptured.
- Two-thread results can differ in their last bits with contention, not only with the thread count.
- A load chosen to stress a busy laptop can be light for an idle one. Book 10 ch. 26 was captured while other agents ran. On the idle laptop, recaptured on 2026-11-08, every request was served and goodput's noise floor fell to zero. The failure the chapter staged, a 3 % slowdown measured as 7 %, no longer happened. The whole chapter was recaptured, since its steps read each other's saved runs, and its prose, solutions and tests were rewritten. The busy capture is kept in `sources/inference/26-busy-capture/`. Capture a measured project chapter on an idle machine from the start, and set its load from that machine's speed.
- Even an idle machine does not settle a verdict at the edge of its noise floor. Two idle captures of Book 10 ch. 26, an hour apart, agreed on the decision and on every wide difference, and flipped two borderline verdicts (a 3 % slowdown called and not called; a +1 % against +8 % token gap). Say so in the chapter, and rest the decision on verdicts beyond their floors. Mark such a step `<stem> verdicts` in `steps/MEASURED.txt`: `check_outputs` then also masks `higher`, `lower`, `no difference shown` and the metrics listed after `within N%:`, and still checks every other word, decision lines included (user ruling, 2026-11-08). Keep the second capture in `sources/` with a test that reads it.

**Code layout.**

- Keep printed lines under 95 characters from the start: a reflow afterwards is costly.
  - It remaps every printed range.
  - It changes any cache key built from `inspect.getsource` or from a file's bytes, such as `lab.assistant._stem`, so the runs retrain.
  - If you must wrap, refill a comment block as one paragraph. Never wrap each line on its own: Book 9 printed 75 orphan fragments that way. Never move an inline comment off its line.
- A run cache's stem holds the function name, not the module, so two `sft_trial` functions in different lab modules share a prefix.
- Never edit a lab module while a cache queue that keys on its source is running.

**Term links.**

- `tools/termlink/protect.py` now masks headings two braces deep, `\pgfplotstableread` paths and `\omcode`/`\omoutput` paths for every book. Book 9's slug is a defined term, and a link inside a data path broke the build.
- A hyphenated compound inside its own definition can link to the shorter term: "over-refusal" linked to "refusal". Reword the definition, or add the compound to the config.
- A cross-book `\omterm` is undefined in a single-book build. Point to another book in prose ("Book 5, chapter 24").

**Layout.**

- `styles/oneai.sty` now keeps an output's caption with its box, and uses `\raggedbottom`. Page-local `\enlargethispage` fixes cascade once a page moves, so don't add them.
- A caption right after a narrow `tikzpicture` flows beside it. End the picture with `\par`.
- pgfplots:
  - inside `groupplot` options, write `/pgf/bar width`;
  - `xtick distance` with an offset `xmin` shifts every label, so give explicit `xtick`;
  - `...` in tick lists fails the drafty gate;
  - a CSV name containing a comma breaks `\pgfplotstableread`.
- A page-break checker must read two-line headers (the logo line plus the running head). Book 9's first count missed half its pages.

## What Books 11 and 16–19 taught (2026-11-13 to 11-14)

Five books were written at once, one agent per book (`sources/BATCH_BOOKS_11_16-19.md`). Shared lab modules were written in short **lab stints** before the chapters that needed them, and frozen. The main session checked each book as it landed: a fresh build, the book gate, its own `test_code.sh` run, 12–14 figure pages read against their CSVs and outputs, and a sample of solutions recomputed. Every book reported green gates. Three of the four send-backs were still captions that the data or the code contradicted:

- "adversarial training cuts all five" over a bar that was already zero;
- a log-probability given as the end value when it was the peak;
- a monitor said to catch a drawn episode that its own code scores as consistent.

So read every caption against the CSV, and against the function that scores the example it draws.

**Shared code, several writers.**

- A frozen lab module is never edited during the run. A defect found in one is logged and fixed at the end. Example: `lab.harness`'s cache key leaves out the batch size, so a sampled run at batch 1 is served batch-64 replies. Check every printed number that went through such a path.
- **Name chapter helpers after the chapter's world, not after generic nouns.** Writers kept adding lab modules (`agent`, `tasks`, `probe`, `coder`, `memory`, `assistant`), and helpers named `agent.py` or `tasks.py` in other books started to shadow them. One such file turns every book's gate red.
  - Only `code/` is on the path, so a lab part is importable only as `lab.<name>` and nothing breaks. The names are reserved to avoid confusion.
  - Files that were already committed are exempted in `tools/check_module_names.py` (`ALLOW`).
- The chapter gate checks neither listing ranges nor module names. Run the book gate before declaring a chapter done.
- `inspect.getsource` reads the file at call time. If you edit a module while a job that imported it still runs, the job's cache stems drift, or it dies with an IndentationError.
- A run cache keyed on the source of `train()` retrains everything when a helper beside it changes. Keep helpers that change in a separate file.
- **One build at a time is easy to break.** A `ps | grep latexmk` or `pgrep -f latexmk` waiter matches its own command line, and so does `pgrep -f "perl.*[l]atexmk"` when the same shell command also runs latexmk. Use `pgrep -f "^perl .*latexmk"`, or wait in a separate command.
- An unquoted here-document (`<<EOF`) turns LaTeX's backtick quotes into command substitution and deletes them. Use `<<'EOF'`.

**Experiments and claims.**

- **A criterion that passes when nothing happens** gets easier to pass as the budget shrinks; the "or never" test of a grokking reproduction is one. Require a positive event, and print the budget beside every "not reproduced".
- **A random split of a commutative table leaks through mirrored pairs** ($a+b$ in training, $b+a$ held out). Report accuracy by whether the twin is in training, or split by unordered pair.
- **An ordinary membership audit cannot see a DP implementation bug** that leaves utility and $\varepsilon$ looking normal, such as clipping per batch instead of per example. Only a worst-case audit catches it: one crafted large-gradient record, one step, many trials.
- Canaries must be built to be memorised. Eight-digit codes in ordinary sentences show only $\varepsilon \ge 0.97$ on a model with no privacy at all.

**Tooling.**

- Write counts in words in a draft checked by `numcheck`. Put every setting the draft quotes into its results file.
- A `%` in a pgfplots CSV starts a comment. A TikZ style named `out` is a fatal error.
- Renaming a file to a name with an underscore breaks every `\texttt` that mentions it.
- Strip `\omterm` from SOL before a solution test matches it. Protect quoted statutes and abstracts from term links in `tools/term_config/book<N>_en.py`.
- Python here is below 3.12: an f-string cannot nest quotes of its own kind or hold a backslash.
- `GitHub` is not in `tools/firm_names.txt`. Every mention is a host of cited code, not a firm under discussion.

**Measured outputs.** With four other writers running, the laptop's load was 4–7. Book 16 ch. 1's `s12` timing was captured under that load: recapture such steps on an idle machine at the end of the run.

## What Books 12–15 and 20 taught (2026-11-14 to 11-16)

Run file `sources/BATCH_BOOKS_12-15_20.md`. Four lesson books came in 31 %, 44 %, 38 % and 34 % over their outline pages (556, 644, 659 and 602 against 426, 446, 478 and 448). The extra pages were printed outputs and listings, not extra topics.

**Running and resources.**

- **A step run bare escapes the cap.** The watchdog killed three steps at 4.2–6.6 GB, all run straight from a shell rather than through `capture_output.py` or `systemd-run ... MemoryMax=4G`. A budget or scaling step should count FLOPs and bytes analytically, or on one small layer, and never build the large model.
- **A writer that waits on a background job can end its turn and sit idle for hours.** Book 12 sat from 01:55 to 08:25. Keep working on the next chapter while a job runs, and check on it between edits.
- **Never give a server a fixed port in 32768–60999.** That is Linux's range for outgoing connections, so on a busy machine `bind` fails now and then with "Address already in use". This run's whole port plan, 35000–38999, sat inside it. Bind port 0, read `server.server_port`, and give clients a timeout well above the default 2 s.
- **A training run in a step needs a CPU budget.** Book 13 averaged about 2 h a chapter on its audio part, then about 35 min once each new run was capped at about 10 min of CPU.

**Gates and tests.**

- **The term-link pass breaks quoted-phrase tests:** it wraps defined terms in `\omterm`. Strip `\omterm{id}{text}` to its text inside every prose and solution test, and rerun them after linking.
- **`tools/gates.sh chapter` does not run `check_steps.py` or the "laptop" caption rule of `check_outputs.py`.** Run `check_steps.py <slug>` and `check_outputs.py --no-run <slug>` at each chapter's end: they take seconds. Every measured output's caption says what it was timed on.
- **`\omcode{..}{1}{END}` passes the chapter gate but prints nothing.** Give the last line as a number.
- **pgfplots tick lists written with `...` trip the "drafty" gate.** Write the list out.
- **One flaky step is found only by a full rerun on a busy machine.** Book 15's ch. 6 server failed once in many runs. The main session's own full `test_code.sh` under load found it.
- **A module-level `torch.set_default_dtype` leaks across test files.** Set it in an autouse fixture that restores the default.
- **Running pytest over a whole `code/<slug>` tree** hits import clashes between chapters that reuse module names such as `common`. Run one directory at a time, as `test_code.sh` does.

**Numbers and claims.**

- **A number from one seeded run is one draw.** Book 20's readers found many single-seed figures quoted as general, some at the edge of their spread. Rerun every hook and every quoted simulation on more seeds. Print the spread, or say it is one run.
- **Two errors can cancel.** Check each estimate on its own, not only the end result.
- **Quantiles do not add,** neither across pipeline stages nor across items.
- **A planned failure may not happen at small scale,** such as memorisation of planted duplicates or over-strong guidance. Say so in print rather than staging it, and keep a positive control that shows the detector works.

**Interview books.**

- Fresh expert readers, eight of them in shuffled order, found 111 defects in 655 answers that had passed every gate. The writer confirmed all 111. The common kinds:
  - single-seed numbers read as general;
  - stems missing an assumption the answer uses;
  - `\iqwrong` boxes whose "classic mistake" was not a mistake;
  - independence errors, such as the two views of one image counted as independent negatives.
- Batch all readers' findings into one writer stint. Readers took 5–15 minutes each.
- Interview chapters about books not yet written need their originality and box check rerun once those books land.

## What Books 7, 21 and 22 taught (2026-11-27 to 11-28)

Run file `sources/BATCH_BOOKS_7_21-22.md`. Book 7 came in 40 % over its outline (637 pp against ~453); Book 21 at
327 pp against 339 after deepening; Book 22 at 347 against ~378.

**A hardware book without a GPU.**

- **Compile, count, publish; never time a GPU.**
  - A `.cu` step is compiled only (`nvcc -arch=sm_80 --resource-usage`), and its printed output is the `ptxas info` register
    and shared-memory lines, with ptxas's "Compile time" line stripped so the output reruns byte for byte.
  - A kernel's behaviour is shown on `lab/gpusim.py`, which counts warps, sectors, bank conflicts and races.
  - GPU speeds appear only as published figures in `dated` boxes, each with its ledger row. Both of Book 7's readers
    found no break of this rule.
- **Every tool that runs code needs the same environment.** `TRITON_INTERPRET=1` was set in `capture_output.py` and
  `test_code.sh` but not in `figdata.sh`. A figure script then crashed after writing its CSV header, and the chart was left
  empty. `check_figdata.py` caught it. Set a variable like this in every runner at once.
- **Reserve lab names against step files too.** `lab/bench.py` collided with Book 11's `steps/bench.py`, so the module was
  renamed `lab/timing.py`. `check_module_names.py` finds these collisions.

**Cost and performance arithmetic: count every term.** The commonest real defect across the three books was a cost that
left out one term, and each one changed the conclusion:
- the KV-cache read in a decode step (three answers in Book 21);
- the n² attention term in a DiT step, which made a step 0.4 PF when it is 3.3 PF;
- the attention scores against the projections;
- a GPU-only power cap applied to a whole server, though the host draws 45 % of the server's power.

Write the sum term by term, name what each omitted term is worth, and test the total.

**Tests that cannot fail.** Book 22's readers found tests whose mutant passed:
- an MCTS sign mutant;
- a `data_ptr` check that a temporary-allocating update passes;
- a length check no test reached;
- an `atol` that hid a 77 % error.

Run every test once against its mutant and see it fail. Keep the mutant in the test.

**Readers.**

- **This run's readers were right every time.** All 321 findings were confirmed (74, 116 and 131), against about half
  in earlier runs. The likely reason: readers re-derived each number and ran a probe before reporting.
- **One reader for about 300 pages** halves the wait for the same cost, which is why Book 7 had two readers.
- **A reader can judge depth as well as correctness.** Book 21's design answers were correct but stopped after three
  rounds. Its reader proposed rounds 4 and 5 (the bottleneck sized with a number; then the failures and the first
  version to build), and the user had all 44 answers deepened.

**Interview books.**

- **Answer listings restart after `\appendix`:** add `\setcounter{lstlisting}{0}`.
- **Each interview book's originality test runs against every earlier one.** Book 22 is also checked against One Quant
  Book 20's code questions.
- **A chapter that leans on a book still being written** (Book 21 ch. 12, Book 22 ch. 8, both about hardware) reruns its
  originality check once that book lands.

**Agents.**

- **A writer refused an edit by the permission system may ask the main session to make it.** That request goes to the
  user, not into the edit.
- **Book 7's pace was about 25–40 minutes a chapter,** faster than Books 12–15. Interview books with no steps finish
  sooner, and so take their readers earlier.

## Text off the page: what the log gates cannot see (2026-11-29)

Every book was 0/0/0 while text sat outside the page on 28 pages (22 covers, six boxes): no log warning covers either fault.

- **The cover title** "One Artificial Intelligence Book N" is about 24 cm at 40 pt, wider than A4. It is a TikZ
  overlay node, so the "O" of "One" and the book's number were cut off on all 22 covers. It is now set on two centred
  lines (`frontmatter/titlepage.tex`), as the Earth series does.
- **Six boxes rose above the top edge**, title bar first (Book 1 p. 91, Book 2 p. 186, Book 3 p. 107, Book 11 p. 446,
  Book 13 pp. 407 and 478). tcolorbox moves a box that lacks room for its first lines with `\vspace{h}`, an empty line,
  `\vspace{-h}`. When the page broke at the first skip, the empty line kept the `-h` at the top of the next page.
  `styles/oneai.sty` now puts a `\pdfsavepos` node in place of the empty line, so TeX drops the `-h` at the top of a
  page. Every other page breaks where it did: only Book 13 changed, 644 to 645 pages. `\newpage` was tried first and
  added 8 pages to Book 1, because the trick often keeps the box on a page that can shrink.
- **How they were found:** `pdftotext -bbox` lists every word's box. A word outside the page, or above the running
  header line, marks the page. Render the page before deciding.

## Still open

See "Open points" in `OUTLINE.md`.

## Choosing data

User ruling, 2026-11-05. Generate a small sample in the script (seeded, with any defect planted, and say in the text that it is generated), or use our own text, or a super-established teaching table that ships with scikit-learn (iris, wine, breast cancer, diabetes, digits, the bundled sample image `china.jpg`). **No dataset is downloaded.** If a chapter truly can't work that way, list the dataset under "Data to approve" in `PROGRESS.md` with its host and contents and write the chapter on generated data meanwhile; the user rules. Never real people's private messages, e-mails or forum posts, raw web crawls or photographs of people.

**Any dataset download needs the user's manual approval first** (user rule, 2026-11-05). That covers every book and repo, test downloads and probes during planning, mirrors, partial downloads and pretrained weights, and scripts as well as agents. Before fetching, name the dataset, its host and URL, its contents, its licence and why it is needed, then wait for a yes. No answer means no. Agents ask through their report and never decide this themselves. Papers and web pages read for fact-checking are not datasets. Scikit-learn's bundled tables need no download. **Approved so far:** Fashion-MNIST, NIST StRD Longley and Filip (2026-11-05); for Book 19, the Epoch AI "Notable AI Models" CSV and the public Greenhouse and Ashby job-board JSON of five labs, derived tables only (2026-11-13); for Books 13–15 and 20 (2026-11-14), MovieLens ml-latest-small, QM9 (a derived table of at most 20,000 molecules), about 20 RCSB PDB entries, LJ Speech 1.1 (at most 1 h, derived caches only) and Book 20's local harvest of public interview-question pages (gitignored).
