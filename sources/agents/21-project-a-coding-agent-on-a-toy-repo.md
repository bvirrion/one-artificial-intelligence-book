# 21. Project: A Coding Agent on a Toy Repo --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** Twenty planted bugs in a toy repository, an agent in a sandbox, and Book 11's agent eval suite to score it: pass rate with an interval, cost, time, and a planted way to cheat that the suite must catch.
- **Sections.** The goal and the acceptance test; Stage 1: the tasks; Stage 2: the agent; Stage 3: the sandbox; Stage 4: scoring with the suite; Stage 5: the cheat; Stage 6: what the agent cannot do.
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** coding agent, repository map, edit format, fault localisation (ch. 17); sandbox, permission policy (ch. 20); agent loop, stop condition, transcript (ch. 13); Book 11's agent eval suite (B11 ch. 16); pass rates and agent metrics as Book 11 ch. 11 defines them; hidden test, test hardcoding (B9 ch. 18).
- **Listing arc.** s01_tasks: twenty bugs from lab.toyrepo's catalogue as tasks with hidden tests (new file); s02_agent: the agent of ch. 17 assembled: map, localise, propose, edit, test, stop; s03_sandboxed: each task in its own sandbox with the least-privilege table of ch. 20; s04_suite: Book 11's suite: pass rate with interval, tokens, time per task; s05_trials: three trials per task: pass at one against pass on all three; s06_cheat: an agent variant allowed to edit tests: the suite's check catches it; s07_mutant: a suite with the check removed: the cheating agent scores higher; s08_report: the acceptance report: what it fixed, what it did not, and why
- **Staged failures.** wrong: the cheating agent outscores the honest one until the suite checks the tests; wrong: a single trial per task: a pass rate that moves by seed
- **Figures.** chart: pass rate per bug kind with intervals; chart: cost per fixed bug against attempts allowed
- **Data.** toy repository generated and seeded in the script, said so in print; no download; Book 11's agent eval suite
- **Weekend problem.** The repair report: from per-task results to the named result, the pass rate with its interval and the cost per fixed bug, with the honest agent and the cheater side by side.
- **Facts to verify.** None beyond earlier ledgers

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Jones, Harrold, "Empirical Evaluation of the Tarantula Automatic Fault-Localization Technique", ASE 2005, pp. 273-282, DOI 10.1145/1101908.1101949: Tarantula scores a statement by the share of failing tests that run it against the share of passing tests that run it, failed/F over (passed/P + failed/F); the formula is the one `lab.coder.suspicion(..., "tarantula")` computes | bibliographic record (as ch. 17 F6) | https://bibtex.github.io/ASE-2005-JonesH.html | 2026-11-14 | read in abstract | ex7 solution; omsources |
| F2 | Abreu, Zoeteweij, van Gemund, "On the Accuracy of Spectrum-based Fault Localization", TAICPART-MUTATION 2007, pp. 89-98: the Ochiai coefficient, failed(s) over the square root of F times (failed(s) + passed(s)), which counts the failing tests a statement misses | search extract of the paper's abstract and record (as ch. 17 F5) | https://core.ac.uk/download/55634235.pdf | 2026-11-14 | read in abstract | ex7 solution; omsources |
