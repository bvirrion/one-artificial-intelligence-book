# 17. Designing an Experiment --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** A colleague reports that a new learning-rate warm-up improves the digits model. The run that shows it changed three things at once, has no control, and could not have failed: every outcome would have been read as support. We redesign it so that one cheap run could prove the claim wrong.
- **Sections.** The question; The control; One change at a time; A prediction that can fail; The smallest decisive run; Writing it down first.
- **Defines.** control condition; falsifiable prediction; pre-registration; decisive experiment.
- **Uses (defined elsewhere).** hypothesis test, statistical power, minimum detectable effect (ch. 2); paired comparison (B6 ch. 11); ablation study (B4 ch. 8); hyperparameter, validation set, test set (B2 ch. 5); learning-rate warm-up, warmup_cosine (B3 ch. 12); experiment tracker (B8 ch. 22); lab.rl_stats.run_seeds (B4 ch. 6).
- **Listing arc.** s01_claim: the colleague's two runs: old recipe against new, one seed each: a 0.6-point gain; s02_changes: diff the two configs: three changes (warm-up, batch size, epochs); s03_control: the control condition: the old recipe with the same epochs and batch; the gain shrinks; s04_one_change: warm-up alone, paired over 10 seeds: the effect with an interval; s05_prediction: write the prediction before running: direction, size, and what would refute it; s06_power: the seeds needed to detect the predicted size (ch. 2's formula on measured seed variance); s07_small_first: the cheapest run that could refute it: fewer epochs, same ordering of conditions?; s08_transfer: does the cheap run's verdict agree with the full run's (a transfer check, B6 ch. 21's idea); s09_registered: the pre-registered plan as a file, hashed before the runs, checked after; s10_report: claim, control, prediction, result, what was not tested
- **Staged failures.** wrong: three changes credited to one; wrong: no control: the gain is the epochs, not the warm-up (measured share); wrong: a prediction stated after the result: any outcome confirms it
- **Figures.** schematic: the claimed experiment against the redesigned one; chart: gain by condition over 10 seeds (paired dots); chart: power against seeds for the predicted effect
- **Data.** digits MLP (scikit-learn's bundled table, no download) and lab.reasoning addition models; every sweep cached
- **Weekend problem.** An experiment worth running: from the measured seed variance, the predicted effect and run costs to the named result, the cheapest design that refutes a false claim with 80% probability, in seeds and minutes. Interview angles: design an experiment to test claim X; what is your control; what result would change your mind.
- **Facts to verify.** Platt 1964, Strong inference (Science) as the classic statement, if read; Popper only as a pointer; dated: a public pre-registration practice in ML (e.g. a workshop track that accepted pre-registered proposals), as stated

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Platt, J. R., "Strong Inference", Science 146(3642):347-353, 16 Oct 1964 (Crossref metadata confirmed). The method, verbatim: "1) Devising alternative hypotheses; 2) Devising a crucial experiment (or several of them), with alternative possible outcomes, each of which will, as nearly is possible, exclude one or more of the hypotheses; 3) Carrying out the experiment so as to get a clean result; 1') Recycling the procedure, making subhypotheses or sequential hypotheses to refine the possibilities that remain, and so on." | article (PDF copy) and Crossref record | https://people.csail.mit.edu/ythomas/InterestingArticles/Strong_Inference.pdf ; https://doi.org/10.1126/science.146.3642.347 | 2026-11-14 | quoted text, page 347 | sec:ev:designing-an-experiment:smallest, omsources |
| F2 | PMLR volume 148, "NeurIPS 2020 Workshop on Pre-registration in Machine Learning", held 11 December 2020 (virtual), published 8 July 2021, editors Luca Bertinetto, Joao F. Henriques, Samuel Albanie, Michela Paganini, Gul Varol; 24 entries = a preface + 23 papers (counted) | PMLR proceedings page | https://proceedings.mlr.press/v148/ | 2026-11-14 | volume page, entries counted | dat:ev:designing-an-experiment:prereg, omsources |
| F3 | NeurIPS 2020 workshop page: "A pre-registered paper is a regular paper that is submitted for peer-review without any experimental results", describing "an experimental protocol to be followed after the paper is accepted"; reviewers "must assess these arguments together with the quality of the experimental design"; the workshop "follows a successful small-scale trial of pre-registration in computer vision" | NeurIPS virtual site | https://neurips.cc/virtual/2020/workshop/16158 | 2026-11-14 | quoted sentences | dat:ev:designing-an-experiment:prereg, omsources |

## Notes

- Evidence tier stated in the chapter: real runs of a 64-unit MLP on scikit-learn's bundled digits (no download), cached by recipe, seed and the source of `train`/`split` under `cache_dir()/ev17/`. The colleague and the claim are invented.
- The brief's s01 guessed "a 0.6-point gain"; the measured single-seed gain is 2.0 points, and the chapter uses it.
- DEVIATION: the brief listed `lab.rl_stats.run_seeds` among the tools; the chapter uses its own cached `runs()` in `steps/recipe.py` (a dictionary recipe, validation or test), since run_seeds is built for RL environments. The paired analysis is `lab.evalstats.paired_diff`, unchanged.
- The control of s03 is the new recipe with the warm-up undone (equivalently the old recipe with the new batch and epochs), as the brief's "the old recipe with the same epochs and batch".
- Pre-registration honesty: seeds 0-9 designed the plan; drafts had run seeds 10-29, so the plan uses fresh seeds 100-119. The digest a641e60dedccfa57 was written into s09 before those seeds ran. The plan's power line (0.84) came from an early draft of s06; the printed s06 gives 0.83 at 20 seeds. The plan was left unchanged, and the chapter says so.
- The test images are read only in s10 (and by nothing else in the chapter's code).
- Popper is named only as a pointer for the word "falsifiable"; no claim about his texts is made.
- "270 runs in all" counts the distinct (recipe, seed, split) runs of s03-s10: 30 + 60 + 80 + 40 + 60 (test_prose_numbers recomputes it).
- No timings are quoted; no MEASURED.txt.
