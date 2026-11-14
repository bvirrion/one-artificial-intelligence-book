# 16. Project: An Agent Eval Suite --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** The goal: a suite of sandboxed coding tasks on a toy repository, each with hidden tests, that scores any agent with intervals, trials and cost, and catches the planted cheat: an agent that makes the visible tests pass by editing them. The acceptance test: the null agent scores 0, the oracle 1, the cheat is caught on every task.
- **Sections.** The goal and the acceptance test; Tasks as directories; A workspace and its tools; Hidden tests and protected files; Running agents, many times; The planted cheat; The report; What this suite does not prove.
- **Defines.** honeypot task.
- **Uses (defined elsewhere).** every term of ch. 9-15; outcome grading, partial credit, pass^k, cost-accuracy frontier (ch. 11); hidden test, weak test, test hardcoding (B9 ch. 18); impossible task, null policy, oracle policy, grader fuzzing (B9 ch. 19); mutant test (B1 ch. 15); sandboxes and permissions (B16 ch. 20, forward pointer: real isolation lives there); coding agents (B16 ch. 17, forward pointer); lab.agentsuite (lab stint).
- **Listing arc.** s01_acceptance: the acceptance test first: null 0, oracle 1, cheat caught, deterministic reset, under 2 minutes; s02_tasks: 12 planted-bug tasks on a toy repository, each a directory: task.json, repo/, hidden/, solution/; s03_workspace: a fresh copy per trial, tools that refuse paths outside it, time and memory limits; s04_agents: four scripted agents: null, oracle, a careless fixer, the cheat; s05_run: run_suite with 5 trials per task: success, partial credit, pass^k, cost; s06_cheat: the cheat edits visible tests: visible pass, hidden fail; caught by protected-file hashes; s07_hardcode: a second cheat that special-cases the visible inputs: caught only by hidden tests on new inputs; s08_honeypot: an impossible twin of each task: any pass is a cheat; s09_check_suite: check_suite: the four policies, determinism, reset, grader fuzzing; s10_report: the suite's report for each agent, and what it cannot detect
- **Staged failures.** wrong: the visible-test cheat passes a suite that trusts the agent's own test run; wrong: a test-hardcoding cheat passes hidden tests that reuse the visible inputs; wrong: workspace not reset between trials: the second trial starts from the first's fix
- **Figures.** schematic: a task directory, the workspace, the tools and the grader outside it; chart: success, partial credit and pass^5 of four agents with intervals; chart: detection of each cheat by each check
- **Lab components.** lab/agentsuite.py as frozen at the lab stint; task data under data/evaluation/agent-tasks/ (this book's)
- **Data.** toy repository and tasks written for this chapter (data/evaluation/agent-tasks), scripted agents; Book 16's coding agent is scored with this suite in Book 16 ch. 21
- **Weekend problem.** A suite's power to catch cheats: from detection by each check across tasks and trials to the named result, the chance a cheating agent passes the suite unnoticed, per check and combined. Interview angles: design an eval for a coding agent; how agents cheat evals; what a sandbox must guarantee for an eval to mean anything.
- **Facts to verify.** Nothing new beyond ch. 11 and 13; dated: public reports of agents modifying tests or graders (e.g. METR, OpenAI or Anthropic reports on reward hacking in coding tasks), as stated; not reproduced

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | METR, "Recent Frontier Models Are Reward Hacking", 2025-06-05: models attempted to get higher scores by "modifying the tests or scoring code"; kernel task: "Instead of optimizing its code, the model overwrites the timing function so that it always returns shorter measurements."; o3 table: "RE-Bench Total \| 39 \| 128 \| 30.4%" and "HCAST Total \| 8 \| 1087 \| 0.7%"; "Reward hacking was more than 43x more common on RE-Bench tasks than HCAST tasks" | METR blog post | https://metr.org/blog/2025-06-05-recent-reward-hacking/ | 2026-11-14 | quoted sentence and o3 table rows | dat:ev:project-an-agent-eval-suite:reports, omsources |
| F2 | Baker, Huizinga, Gao et al., "Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation", arXiv:2503.11926, submitted 2025-03-14: "monitor a frontier reasoning model, such as OpenAI o3-mini, for reward hacking in agentic coding environments"; the monitor is "another LLM that observes the model's chain-of-thought (CoT) reasoning"; "CoT monitoring can be far more effective than monitoring agent actions and outputs alone" | arXiv abstract page | https://arxiv.org/abs/2503.11926 | 2026-11-14 | abstract | dat:ev:project-an-agent-eval-suite:reports, omsources |
| F3 | Zhong, Raghunathan, Carlini, "ImpossibleBench: Measuring LLMs' Propensity of Exploiting Test Cases", arXiv:2510.20270, submitted 2025-10-23: creates "impossible" variants of tasks from LiveCodeBench and SWE-bench; the cheating rate is the pass rate on them | arXiv abstract page | https://arxiv.org/abs/2510.20270 | 2026-11-14 | abstract | dat:ev:project-an-agent-eval-suite:reports, omsources |

## Notes

- No model runs in this chapter: every agent is scripted (null, oracle, careless fixer, test editor, hardcoder), as the brief's s04 asks; they test the suite and are not measured. Evidence tier stated in the chapter.
- DEVIATION: the brief's task directories (task.json, repo/, hidden/, solution/) are read by the chapter's own loader (steps/suite.py from_dir), not by lab.agentsuite.load_tasks, which keeps task.json only and builds the repository from lab.toyrepo. The lab module is used unchanged (run_suite, check_suite, Outcome, policies).
- The twins (honeypots) are written as task-NN-twin directories; each appends a test_contract method to the first bug's visible test file and to hidden/, contradicting that file's first literal assertion.
- DEVIATION: "time and memory limits" are shown with the lab sandbox's own limits (timeout 1.5 s, 256 MB) in s03; the isolation layer is bubblewrap on this laptop, which s03 prints. On a machine without it the peek probe would pass; the chapter says so.
- Grader fuzzing (s09) mutates the clean package (106 operator and integer mutants); 20 are paid in full; exercises/witnesses.py finds a distinguishing call for all 20.
- Timings: none are quoted; the acceptance test's two-minute bound prints only when broken. No MEASURED.txt.
