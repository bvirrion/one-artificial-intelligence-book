# 26. Project: A Small Research Platform --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** One tool launches a run from a config, queues it, starts four ranks, tracks it, survives a kill, compares it, and reproduces it. Then we plant a bad result: a run on a quietly changed data file that looks best on the table. Our platform has to say so before we believe it. All of this runs on one laptop in under five minutes.
- **Sections.** The acceptance test; Stage 1: launch from a config; Stage 2: a queue; Stage 3: four ranks; Stage 4: tracking; Stage 5: surviving a kill; Stage 6: compare, with uncertainty; Stage 7: reproduce; Stage 8: the planted result; What this does not prove.
- **Defines.** research platform.
- **Uses (defined elsewhere).** experiment tracker, run identifier, lineage (ch. 22); run directory, rerun test (B6 ch. 17); run log (B6 ch. 14); lockfile, config hash (ch. 23); test tier, fault-injection test (ch. 24); job script, queue (ch. 15); lab.ddp (ch. 7); lab.distckpt, commit marker (ch. 12); lab.supervise (ch. 13); fingerprint, bit-identical (ch. 14); model card (B6 ch. 17); paired comparisons, confidence on a score (B11 ch. 2, forward); ML platforms (B15 ch. 11, forward).
- **Listing arc.** s01_launch.py: new file, `researchkit launch cfg.json`: resolves a config (lab.configs), hashes it, starts one process, writes a run directory (Book 6's form); s02_queue.py: a local queue with a limit of four worker processes; three runs waiting; s03_ranks.py: the same run on four ranks with lab.ddp; a real trainer on lab.gpt if frozen, else TinyGPT d=64; s04_tracking.py: metrics to lab.tracker, rank 0 only, plus each rank's weight hash at the end; a consistency check; s05_kill.py: a kill at a chosen step; the supervisor resumes; same bytes as an untouched run; s06_sweep.py: three configs by three seeds, nine short runs under the four-process cap (under 2 minutes, on the small model); s07_compare.py: per-config mean with a standard error; which difference is real; s08_reproduce.py: `researchkit reproduce <id>`: the same bytes, or a printed diff of what changed; s09_planted.py: a run on a changed data file wins the table: the failure below; the platform's data-hash column and comparison refuse it; s10_acceptance.py: PASS or FAIL for: launch, queue limit honoured, restart matches, reproduce matches, planted run flagged; tests: each acceptance item in small form (under 20 s, TinyGPT d=32); mutants: a platform without data hash fails the planted test; a resume from zero fails the restart test; a queue with no limit fails
- **Staged failures.** wrong: the planted winner, on the changed data; wrong: 'best' from one seed; the standard error says otherwise; crashes: a run directory from an older schema version; the platform refuses it plainly
- **Figures.** schematic: the platform's parts, as code/lab modules and files on disk; chart: nine runs with seeds, by config; chart: step-by-step timeline of a run with a kill, from its own records; schematic: from a table row to its data, code and environment
- **Lab components.** lab/researchkit.py: launch(config_path, root) -> run_id; Queue(root, max_procs); compare(root, ids); reproduce(root, id) -> Report; a CLI. Named so as not to shadow the standard library's platform module
- **Data.** lab.base_model('small') and lab.corpus.load_corpus (frozen; SMALL is cached, about 2 minutes cold), or the sample corpus and TinyGPT d=64 where nine runs must fit in two minutes. Tier: real, on a laptop, with no claim about scale.
- **Weekend problem.** The cost of the platform: every run spends o on overhead; each planted error caught saves R. Named result: the platform's break-even: the rate of silent errors above which the platform pays for itself, using its own measured numbers and a stated range. Interview angles: design a small research platform, what you would build first, what you would buy, how to know that it works.
- **Facts to verify.** No new external facts; recall ch. 22's dated box for off-the-shelf tools. If a number from Book 6's model card or a Book 5 base-model report is quoted, it is that book's row

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

(No fact rows: the chapter quotes no external fact. Every number is a run of this repository's code on this laptop.)

## Notes

- Tier: real. TinyGPT of width 32 on the frozen sample corpus (`data/language-models/one_course_sample.txt`), 60 steps a run, one thread a process, ranks over `lab.ddp` on ports 29980-29989 (`lab.researchkit.PORTS`). No download; `lab.base_model` is not used, because nine runs of it would not fit the brief's two minutes.
- No step prints a timing, so there is no MEASURED.txt. The weekend problem's `exercises/weekend.py` is measured; its numbers are quoted rounded and checked with tolerances in `tests/test_solutions.py`.
- The opening's 5.2314 is the planted run of s09; the "five minutes" is the brief's bound: s10 takes under a minute here, all ten steps together about three.
- Forward references, by book and subject only: Book 11's chapter on confidence in scores (paired comparisons); Book 6's chapters on the run directory and the run log.
- Deviations from the brief: TinyGPT d=32 rather than d=64 (s03), so that nine runs fit easily; the platform's own `supervise` and Book 6's `lab.checkpoint` rather than `lab.supervise` and `lab.distckpt`, because every data-parallel rank holds the whole state, so rank 0's single checkpoint is complete (said in the text); s08 shows a one-word edit that leaves the bytes unchanged, which the brief did not plan and the text uses.
- EXCLUDED: any claim about how a named lab's research platform works; the number of experiments real teams run; any off-the-shelf tool's features (ch. 22's dated box covers them, and is cited, not repeated).

