# 8. Project: An Eval Harness --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** The goal: one command that evaluates any version of the running project on four suites, in under a minute, prints every score with an interval, and refuses to compare two runs that were not configured the same way. The acceptance test includes three mutants it must catch: a stale cache, a changed parser, and an unpaired comparison.
- **Sections.** The goal and the acceptance test; Suites as data; Models as adapters; Running and caching; Intervals on every score; Comparing two runs; The report; What this harness does not do.
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** every term of ch. 1-7; fingerprint (B6 ch. 13); experiment tracker (B8 ch. 22); config hash (B8 ch. 23); mutant test (B1 ch. 15); golden output (B8 ch. 24); lab.harness, lab.evalstats (this book's lab stint).
- **Listing arc.** s01_acceptance: the acceptance test written first: four suites, three versions, three mutants, time limit; s02_suites: four suites as data files (task suite, held-out wordings, a free-form suite with the judge, a likelihood suite); s03_models: three versions as adapters: two LabModels and one Recorded; s04_run: lab.harness.run with the content-addressed cache; the second run is all cache hits; s05_intervals: Results.score with clustered intervals per suite and per family; s06_compare: Results.compare: paired differences, Holm across suites, refused when configurations differ; s07_mutants: the three mutants injected; each caught with its message; s08_report: one page: scores, differences, decisions under each suite's rule, and what was not tested; s09_timing: the whole run timed on the laptop, cold and warm cache (MEASURED)
- **Staged failures.** wrong: the stale-cache mutant: caught by the model digest in the key; wrong: the parser mutant: caught because the suite fingerprint includes the grader's source; wrong: the unpaired-comparison mutant: caught because compare refuses mismatched item ids
- **Figures.** schematic: the harness's parts and data flow; chart: every score of three versions with intervals, four suites; chart: cold against warm run time per suite (laptop)
- **Lab components.** lab/harness.py and lab/evalstats.py as frozen at the lab stint; this chapter teaches them and adds nothing to lab
- **Data.** ASSISTANT-BASE and ASSISTANT-SMALL from lab.assistant (cached, loaded only), generated tasks from lab.tasks
- **Weekend problem.** The harness's own error budget: from the run-to-run spread, the format spread and the grader's audit to the named result, the smallest difference this harness will call between two versions on each suite, stated as a table the release process can read. Interview angles: design an eval platform for a lab; what goes in a result record.
- **Facts to verify.** Nothing new beyond ch. 1-7 ledgers

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | lm-evaluation-harness task guide: a task's `output_type` "Selects the type of model output for the given task"; "Options are `generate_until`, `loglikelihood`, `loglikelihood_rolling`, and `multiple_choice`"; `doc_to_choice` gives "a list of possible string choices for `multiple_choice` tasks" and `doc_to_target` an index into it | EleutherAI, lm-evaluation-harness, docs/task_guide.md (main branch) | https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/main/docs/task_guide.md | 2026-11-13 | output_type, doc_to_choice | sec. adapters, omsources |

## Notes

- No new external fact: the chapter quotes only its own runs and chapters 1-7.
- The three versions are B (Book 9's accepted assistant), small (`assistant("small")`) and A (`assistant(turns=3)`), the last replayed from `code/evaluation/08-project-an-eval-harness/recordings/A.jsonl`, our own recording made once by `steps/record.py` (1,800 greedy replies, 166 kB).
- DEVIATION: the free-form suite ("Describe the word w", 300 words) is graded by ch. 7's point judge as the brief says, but none of Book 9's assistants can describe a word: they reply with babble, the judge passes 41-44 % of it and ch. 7's rubric program 0 %. The chapter reports this as the harness's most useful line (a model grader outside the replies it was audited on) instead of a working free-form comparison.
- DEVIATION: the third mutant replaces `Results.compare` with one that pairs by position but keeps the fingerprint check, so that each mutant fails exactly one acceptance check.
- The cold/warm timing is MEASURED (`steps/MEASURED.txt`): prose quotes only the ratio (over ten times) and "under a minute".
