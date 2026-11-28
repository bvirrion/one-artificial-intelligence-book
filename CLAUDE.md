# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this is

`one-artificial-intelligence-book/`: the **One Artificial Intelligence Book** series of the One Course project. 22 English LaTeX books, 566 chapters, about 11,860 pages (planned as about 9,100; the old Book 17 was split on 2026-11-13 into Book 17 Interpretability and Alignment and Book 18 Safeguards, Security and Privacy; The Industry is now Book 19 and the interview books 20–22), from high-school maths to frontier LLM training, for readers who already program. Taught like the Rust book: small listings changed one at a time, each with its real output.

**Status (2026-11-28): the series is complete. All 22 books are written: 566 chapters, about 11,860 pages, each 0/0/0 with `tools/gates.sh book` and `tools/test_code.sh` green. Books 1–6 and 8–10 (250 chapters, 5,448 pages: 520, 618, 658, 586, 593, 598, 578, 678, 619) were written 2026-11-05 to 11-08 (`sources/BATCH_BOOKS_1-10.md`) and are committed. Books 11, 16, 17, 18 and 19 (112 chapters, 2,262 pages: 563, 576, 401, 320, 402) were written 2026-11-13/14 (`sources/BATCH_BOOKS_11_16-19.md`); Books 12, 13, 14, 15 and 20 (142 chapters, 2,837 pages: 556, 644, 659, 602, 376) 2026-11-14 to 11-16 (`sources/BATCH_BOOKS_12-15_20.md`). **Books 7, 21 and 22 (62 chapters, 1,311 pages: 637, 327, 347) were written 2026-11-27/28 (`sources/BATCH_BOOKS_7_21-22.md`)**, one Opus 5.5 agent per book, all three at once. Book 7 was written without a GPU: CUDA steps are compiled only (nvcc 13.3, `ptxas info` as output), their behaviour is counted on `lab/gpusim.py`, Triton runs under `TRITON_INTERPRET=1`, and no GPU speed is measured (user). One Opus 5.5 agent wrote each book, at most five at once, and the main session verified each. Fresh expert readers have read Book 20 (eight readers, 111 defects), Book 21 (seven, 116), Book 22 (seven, 131) and Book 7 (two, 74): all fixed, so those four are "verified and read"; the others are "verified, not read". Everything after Book 10 is uncommitted. Never commit yourself, the user does.**

| # | Book | Entry file | Slug / prefix |
|---|---|---|---|
| 1 | Mathematics for AI | `one_ai_book_01_mathematics.tex` | `mathematics` / `mth` |
| 2 | Classical AI and ML | `one_ai_book_02_classical_ml.tex` | `classical-ml` / `cml` |
| 3 | Deep Learning | `one_ai_book_03_deep_learning.tex` | `deep-learning` / `dl` |
| 4 | Reinforcement Learning | `one_ai_book_04_reinforcement_learning.tex` | `reinforcement-learning` / `rl` |
| 5 | Language Models | `one_ai_book_05_language_models.tex` | `language-models` / `lm` |
| 6 | Pretraining | `one_ai_book_06_pretraining.tex` | `pretraining` / `pre` |
| 7 | Hardware, Kernels and Compilers | `one_ai_book_07_hardware.tex` | `hardware` / `hw` |
| 8 | Distributed Training | `one_ai_book_08_distributed.tex` | `distributed` / `dt` |
| 9 | Post-training | `one_ai_book_09_post_training.tex` | `post-training` / `pst` |
| 10 | Inference | `one_ai_book_10_inference.tex` | `inference` / `inf` |
| 11 | Evaluation and Research Craft | `one_ai_book_11_evaluation.tex` | `evaluation` / `ev` |
| 12 | Generative Models I: Foundations and Images | `one_ai_book_12_generative_images.tex` | `generative-images` / `gi` |
| 13 | Generative Models II: Video, Audio and Multimodal | `one_ai_book_13_generative_media.tex` | `generative-media` / `gii` |
| 14 | Vision, Robotics and Science | `one_ai_book_14_vision_robotics_science.tex` | `vision-robotics-science` / `vrs` |
| 15 | Production ML and Recommendation | `one_ai_book_15_production_ml.tex` | `production-ml` / `pml` |
| 16 | Agents and Applications | `one_ai_book_16_agents.tex` | `agents` / `ag` |
| 17 | Interpretability and Alignment | `one_ai_book_17_alignment.tex` | `alignment` / `aln` |
| 18 | Safeguards, Security and Privacy | `one_ai_book_18_safeguards.tex` | `safeguards` / `saf` |
| 19 | The Industry | `one_ai_book_19_industry.tex` | `industry` / `ind` |
| 20 | Interviews I: Fundamentals | `one_ai_book_20_interviews_1.tex` | `interviews-1` / `iv1` (rules: `sources/INTERVIEW_BOOKS.md`) |
| 21 | Interviews II: LLMs, Systems and Research | `one_ai_book_21_interviews_2.tex` | `interviews-2` / `iv2` |
| 22 | Interviews III: Implement and Debug | `one_ai_book_22_interviews_3.tex` | `interviews-3` / `iv3` |

The three pilots, written first and reviewed: Book 5 ch. 7, Book 1 ch. 12, Book 8 ch. 14.

## Read first

1. `OUTLINE.md`, then `outline/*.md`: every book and chapter; each notion has one owner chapter.
2. `WRITING_AN_AI_BOOK.md`: what differs from `../one-quant-book/WRITING_A_QUANT_BOOK.md`, and what the pilots taught.
3. `CONTRIBUTING.md`: the short reference to keep open while writing.
4. `../book_style.md`: the family style.

## Commands

```sh
make venv                                   # .venv from requirements.txt, and `import lab` on the path
export OMP_NUM_THREADS=1                    # always: fingerprints and printed digits depend on it
PATH=~/texlive/2026/bin/x86_64-linux:$PATH latexmk one_ai_book_08_distributed.tex   # one book, into build/; always TeX Live 2026
tools/gates.sh book distributed             # every gate for one book, with the log check
make test-code                              # ruff, pytest, listing ranges, step and output gates, chart CSVs
OAI_TESTS=fast make test-code               # skips `reference` tests of exact digits; this is what CI runs
.venv/bin/python tools/capture_output.py code/<slug>/<chapter> s03 s04   # the only writer of outputs/
.venv/bin/python tools/check_outputs.py     # reruns every step, byte for byte
.venv/bin/python tools/check_steps.py       # every changed line of a step is inside a printed range
python3 tools/link_defined_terms.py --book 8 --unwrap --apply && python3 tools/link_defined_terms.py --book 8 --apply
```

## Layout

```
code/<slug>/NN-chapter/steps/sNN_name.py     a complete runnable file per step; SEQUENCE.txt gives each step's parent
code/<slug>/NN-chapter/outputs/sNN_name.txt  captured output; never typed
code/<slug>/NN-chapter/exercises/            scripts whose results the solutions quote
code/<slug>/NN-chapter/figures/fig_*.py      writes figdata/<slug>/NN-chapter/*.csv
code/<slug>/NN-chapter/tests/                test_behaviour.py (CI), test_solutions.py, test_prose_numbers.py
code/lab/                                    the running project, a miniature frontier lab
data/<slug>/                                 small datasets with LICENSES.md (made by tools/make_corpus.py)
parts/<slug>/NN-chapter.tex                  chapter; parts/<slug>/solutions/NN-chapter.tex its solutions
sources/<slug>/NN-chapter.md                 chapter brief and source ledger
```

## Limits to respect

- Laptop of 19 GB under WSL2: one thread per process, one heavy job at a time, at most four small processes.
- The user's subscription limits are binding: measure what a run costs before scaling it.
- No rented GPU and no AI illustrations. Book 7's CUDA steps compile only (`nvcc` at `/usr/local/cuda/bin`); `tools/capture_output.py`, `tools/test_code.sh` and `tools/figdata.sh` set `TRITON_INTERPRET=1`. Weights are not stored or published: models train when the script runs. Whether weights trained on the CC BY-NC-SA corpus may be published is still open.
- **Any dataset download needs the user's manual approval first** (user rule, 2026-11-05). That covers every book and repo, test downloads and probes during planning, mirrors, partial downloads and pretrained weights, and scripts as well as agents. Before fetching, name the dataset, its host and URL, its contents, its licence and why it is needed, then wait for a yes. No answer means no. Agents ask through their report and never decide this themselves. Papers and web pages read for fact-checking are not datasets. Scikit-learn's bundled tables need no download. **Approved so far:** Fashion-MNIST, NIST StRD Longley and Filip (2026-11-05); for Book 19, the Epoch AI "Notable AI Models" CSV and the public Greenhouse and Ashby job-board JSON of five labs, derived tables only (2026-11-13); for Books 13–15 and 20 (2026-11-14): MovieLens ml-latest-small (research use, cached only), QM9 from figshare (CC0, a derived table of at most 20,000 molecules), about 20 RCSB PDB entries (CC0), LJ Speech 1.1 (public domain, at most 1 h used, derived caches only), and Book 20's local harvest of public interview-question pages (gitignored, never printed); its extensions for Books 21 and 22 (2026-11-27, same rules). `load_digits` ships with scikit-learn.
- No e-mail address, personal detail or curriculum name, in print or in tools.
