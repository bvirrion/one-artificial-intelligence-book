# 28. Project: An Applied Deployment --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** One simulated customer, one problem, from the first conversation to a rollout report: discovery, success criteria as an eval, a system built from this book's parts, a pilot, a staged rollout and a measured impact, with what the system cannot do written at the top.
- **Sections.** The goal and the acceptance test; Stage 1: discovery; Stage 2: criteria as evals; Stage 3: the system; Stage 4: the pilot; Stage 5: the rollout; Stage 6: the impact; The report.
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** requirements discovery, success criterion, demo gap (ch. 26); impact metric, proxy metric (ch. 27); extraction pieces (ch. 6); RAG pieces (ch. 12); agent loop and tools (ch. 13-14); model cascade, spend limit (ch. 23); canary rollout (B10 ch. 17); Book 11's harness (B11 ch. 8).
- **Listing arc.** s01_discovery: the simulated customer of ch. 26, a new problem; the discovery transcript (new file); s02_criteria: the criteria as an eval suite in Book 11's harness; s03_system: the system assembled from lab modules; the eval run; s04_pilot: the pilot on sampled traffic, with intervals; s05_rollout: a staged rollout, 5 %, 25 %, 100 %, with a rollback rule; s06_regression: a change mid-rollout that the gate blocks; s07_impact: the holdout estimate of impact; s08_report: the rollout report, what it cannot do first
- **Staged failures.** wrong: a rollout step that skipped the gate; the regression reaches 25 % of users; wrong: impact measured on the pilot's chosen customers
- **Figures.** schematic: discovery to rollout with the gates; chart: criteria scores per stage with intervals
- **Data.** simulated customer and traffic generated and seeded in the script, said so in print; no download
- **Weekend problem.** The rollout report: from criteria, pilot and holdout to the named result, the decision with its interval and the conditions that would reverse it.
- **Facts to verify.** None beyond earlier ledgers

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Edwin B. Wilson, "Probable Inference, the Law of Succession, and Statistical Inference", Journal of the American Statistical Association 22(158), June 1927, pages 209-212: the score interval every criterion of the project is judged with (`lab.evalstats.mean_ci(method="wilson")`); as ch. 26 F1 | Crossref record of the article (as ch. 26 F1) | https://api.crossref.org/works/10.1080/01621459.1927.10502953 | 2026-11-14 | bibliographic record read | sec Stage 2; sec Stage 3; omsources |
