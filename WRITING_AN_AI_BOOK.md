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

## Still open

See "Open points" in `OUTLINE.md`.

## Choosing data

User ruling, 2026-11-05. Generate a small sample in the script (seeded, with any defect planted, and say in the text that it is generated), or use our own text, or a super-established teaching table that ships with scikit-learn (iris, wine, breast cancer, diabetes, digits, the bundled sample image `china.jpg`). **No dataset is downloaded.** If a chapter truly can't work that way, list the dataset under "Data to approve" in `PROGRESS.md` with its host and contents and write the chapter on generated data meanwhile; the user rules. Never real people's private messages, e-mails or forum posts, raw web crawls or photographs of people.

**Any dataset download needs the user's manual approval first** (user rule, 2026-11-05). That covers every book and repo, test downloads and probes during planning, mirrors, partial downloads and pretrained weights, and scripts as well as agents. Before fetching, name the dataset, its host and URL, its contents, its licence and why it is needed, then wait for a yes. No answer means no. Agents ask through their report and never decide this themselves. Papers and web pages read for fact-checking are not datasets. Scikit-learn's bundled tables need no download. **Approved so far:** Fashion-MNIST, NIST StRD Longley and Filip (2026-11-05).
