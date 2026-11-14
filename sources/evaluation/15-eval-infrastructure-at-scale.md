# 15. Eval Infrastructure at Scale --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** Every checkpoint of a training run is evaluated on 40 suites: 1,200 jobs a run. One worker died halfway through a shard and the dashboard shows a jump that is half a suite. A broken eval returns 0.25 for every model, and nobody notices for a week, because 0.25 looks like a score.
- **Sections.** The eval matrix; Jobs, shards and retries; Results you can trace; Sentinels: evals that test the evals; Dashboards that do not lie; Cost and cadence.
- **Defines.** eval matrix; result store; sentinel eval; score provenance.
- **Uses (defined elsewhere).** checkpoint, fingerprint (B6 ch. 13); shard (B6); training-time evaluation, cheap signal (B6 ch. 16); experiment tracker, lineage (B8 ch. 22); config hash (B8 ch. 23); exponential backoff (B8); SLO (B10 ch. 18); eval harness, eval cache (ch. 6); null policy, oracle policy (B9 ch. 19); lab.harness (lab stint); lab.tracker (B8 ch. 22); sampling profiler (B7 ch. 8, prose pointer).
- **Listing arc.** s01_matrix: checkpoints of one run (a cached SMALL fine-tune saved every 100 steps) times 40 small suites; s02_jobs: the matrix as jobs; a queue with up to 4 worker processes (MEASURED); s03_kill: a worker killed mid-shard: a partial result counted as whole; s04_atomic: results written per shard atomically, completeness checked before aggregation; s05_store: a result store keyed by (checkpoint digest, suite fingerprint, harness version); s06_provenance: any number on the dashboard traced back to its records; s07_broken_eval: a grader bug that scores every reply 0.25: invisible in the matrix; s08_sentinels: sentinel evals: null and oracle models on every suite; the broken eval caught; s09_drift: a suite that changed version mid-run: the dashboard jump, and the fingerprint that flags it; s10_cost: eval cost against training cost per checkpoint; cadence chosen from the cheap signal's agreement
- **Staged failures.** wrong: a killed worker's partial shard averaged in as a full suite; wrong: a broken grader returning a constant that looks like a score; wrong: a suite edited mid-run, compared across checkpoints as if unchanged; hangs: a job waiting on a dead worker with no timeout (bounded by the step's own limit)
- **Figures.** schematic: the eval matrix, jobs, shards, store and dashboard; chart: the matrix as a heat map, with the broken eval and the partial shard; chart: eval cost against cadence, and detection delay
- **Data.** ASSISTANT-BASE and ASSISTANT-SMALL from lab.assistant (cached, loaded only), generated tasks from lab.tasks; checkpoints of one cached SMALL fine-tune; ports 32150-32159 (tests 32650-32659) if workers use sockets (prefer files)
- **Weekend problem.** An eval budget for a run: from per-suite cost, the cheap signal's agreement with the full matrix and the sentinel checks to the named result, the cadence and suite set that keeps eval cost under a stated share of training cost while catching a planted regression within a stated number of checkpoints. Interview angles: design eval infrastructure for a pretraining run; how do you know an eval is broken.
- **Facts to verify.** dated: public descriptions of eval infrastructure (e.g. Inspect, lm-evaluation-harness, HELM, OpenAI simple-evals docs): what they record per result; not reproduced

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Inspect (UK AI Security Institute) documentation, "Log Files": an EvalLog holds version ("File format version (currently 2)"), status ("started", "success", or "error"), eval ("Top level eval details including task, model, creation time, etc."), plan (solvers and generation config), results (aggregate scorer metrics), stats (token usage), error (with traceback), reductions (multi-epoch), samples ("Each sample evaluated, including its input, output, target, and score"); formats .eval ("Binary file format optimised for size and speed") and .json; ".eval is the default" since v0.3.46; logs written to ./logs by default | Inspect docs page | https://inspect.aisi.org.uk/eval-logs.html | 2026-11-14 | field table; "Log Format" section | dat:ev:eval-infrastructure-at-scale:logs, omsources |
| F2 | EleutherAI lm-evaluation-harness, docs/interface.md: --output_path "Output directory or JSON file for results. Required with --log_samples"; --log_samples "Save all model inputs/outputs for post-hoc analysis"; --use_cache "Path prefix for SQLite cache of model responses"; --cache_requests caches preprocessed prompts | GitHub docs (raw) | https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md | 2026-11-14 | flag table | dat:ev:eval-infrastructure-at-scale:logs, omsources |

## Notes

- DEVIATION: the brief's "a queue with up to 4 worker processes" uses at most 3 workers: the run's rule is at most four small processes, and the parent counts. Timings (s02, s10) are in steps/MEASURED.txt; the prose quotes ratios only.
- The run is SMALL's assistant fine-tuned 1,200 steps on 4,000 generated tasks (lr 1e-3, batches of 16, no warm-up), a checkpoint every 100 steps, cached in cache_dir()/ev15 (13 s to train). The 40 suites are generated: six families, seen or new words, trained or new wordings, 50 items each.
- On this toy the evaluation of one checkpoint costs about as much as the 100 training steps between checkpoints; at frontier scale it is a small share. The chapter states the ratio as measured here and keeps the method.
- The worker is killed with os._exit inside the writer, at a fixed job, so the run is reproducible whichever worker takes the job.
- The broken grader is any() for sum(): it gives 0.25 to every reply that is on one line, including an empty one.
