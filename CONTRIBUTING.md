# Contributing to the One Artificial Intelligence Book series

Read `WRITING_AN_AI_BOOK.md` first. This file is the short reference to keep open while writing.

## Ground rules

- Packages, macros and environments live **only** in `styles/oneai.sty`.
- Code is never pasted into a chapter. Write a complete file per step under `code/`, then print the lines that changed, at most 40 per listing.
- Output is never typed. `tools/capture_output.py` writes `outputs/`; print it with `\omoutput`.
- **What a step prints decides what the prose says.** If an experiment does not show what the outline promised, change the chapter and record it in the brief. Do not tune the experiment.
- Each number the prose quotes from a run gets a line in `test_prose_numbers.py`. Quote the words around the number and not a defined term, because term links rewrite those.
- Every checkable external fact has a row in the chapter's ledger, `sources/<slug>/NN-chapter.md`. Volatile facts live in `dated` boxes, whose label appears in the ledger's "used in" column.
- A lab or company is named only when the ledger holds a public source for the claim.
- New terms: `\emph{term}\index{term}` inside a `definition`, once in the series. `\omterm` links are generated, never hand-written.
- `` ``quotes'' `` never `"`, also in `\texttt`; `\dots` never `...`; `\cref` never `\ref`; thousands with `\,`.

## Listings and outputs

| Macro | Use |
|---|---|
| `\omcode{path}{a}{b}{caption}\label{lst:...}` | one range of a file, with its real line numbers |
| `\omcodes{path}{5-5,46-49}{caption}\label{lst:...}` | several ranges of a file, as one listing |
| `\omoutput[1-1,5-10]{path}{caption}` | a captured output, all of it or some lines; shows the command that made it |

Step rules, checked by `tools/check_steps.py`:

- `steps/SEQUENCE.txt` gives each step's parent if it is not the previous file: `s07 <- s06`, or `s10 <- new`.
- Every changed non-blank line must lie in a range the chapter prints for that step, and a deletion must touch a printed range. So a reader who types only what is printed ends with the file that ran.
- Ranges begin on a non-blank line.

## Environments

| Environment | Use | Label |
|---|---|---|
| `failure{crashes\|hangs\|nolearn\|wrong}{Title}` | a staged failure, its real output, then the reason | `brk:` |
| `paperfile{Title}` with `\sfield{...}` | The problem, The key idea, The derivation, What actually mattered, What superseded it, A small reproduction, in that order | `pap:` |
| `definition`, `proposition`, `proof` | after the reader has seen the effect | `def:`, `prop:` |
| `dated{YYYY-MM}{Title}` | anything that will age; "not reproduced" for public records | `dat:` |
| `exercise[$\star$]` | 8 per chapter, 3/3/2 stars | `exo:` |
| `problem[{Weekend problem --- Name}]` | about 20 questions, Parts I–IV, ending in a named result | `pb:` |
| `interviewq[$\star$ \iqroles{...}]` | 5–8 per chapter, with `\iqlookfor` in the solution | `iq:` |

Interview roles, and no others: `research, pretraining, post-training, inference, infra, evals, safety, applied`.

Labels are `kind:prefix:chapter-slug:name`, for instance `lst:dt:project-a-fault-tolerant-trainer:kills`.

## A chapter is done when

1. `tools/gates.sh book <slug>` prints GREEN, including 0 errors / 0 undefined / 0 overfull.
2. `make test-code CH=<slug>` is green, including the `reference` tests on this machine.
3. Every figure has been read on its own page at 130 dpi, for collisions and for correctness.
4. A fresh expert reader has read it, recomputed the solutions and run the listings as printed. Every finding is rechecked, then fixed or rejected in `sources/<slug>/PROGRESS.md`.

## Data

**Any dataset download needs the user's manual approval first** (user rule, 2026-11-05). That covers every book and repo, test downloads and probes during planning, mirrors, partial downloads and pretrained weights, and scripts as well as agents. Before fetching, name the dataset, its host and URL, its contents, its licence and why it is needed, then wait for a yes. No answer means no. Agents ask through their report and never decide this themselves. Papers and web pages read for fact-checking are not datasets. Scikit-learn's bundled tables need no download. **Approved so far:** Fashion-MNIST, NIST StRD Longley and Filip (2026-11-05); the Epoch AI "Notable AI Models" CSV and the public Greenhouse and Ashby job-board JSON of five labs, derived tables only (Book 19, 2026-11-13); MovieLens ml-latest-small, QM9 (at most 20,000 molecules, derived), about 20 RCSB PDB entries, LJ Speech 1.1 (at most 1 h, derived caches only) and Book 20's local harvest of public interview-question pages, gitignored (Books 13–15 and 20, 2026-11-14). Otherwise generate a small seeded sample in the script, use our own text, or use a table bundled with scikit-learn.
