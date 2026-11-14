# 22. Building a Public Record --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp, about 7 listings
- **Hook.** Run a script over every project folder of this series and ask what a reviewer would check: a README, tests, results with their seeds, a licence. The first version counts test files and reports every project as tested. Two of the folders it passed have tests that fail on a clean checkout. A public record is evidence only if someone else can rerun it.
- **Sections.** What counts as evidence; Reproductions; Open-source contributions; Writing; Auditing your own record; What a record cannot show.
- **Defines.** public record (of work); portfolio project.
- **Uses (defined elsewhere).** reproducing a paper (B11 ch. 24), writing a paper (B11 ch. 25), full paper reproduction (B11 ch. 28); rerun test, run manifest (B6 ch. 17); experiment tracking, lineage (B8 ch. 22).
- **Listing arc.** s01_inventory: list this repository's project chapters (folders under code/, our own) with their files; s02_count: an audit that counts README, tests, outputs, seeds (failure wrong: test files counted, not run); s03_run: the audit runs each project's fast tests in a clean temporary copy, one at a time, bounded; s04_seeds: does each result state its seed and its machine; read from the captured outputs; s05_score: an evidence score per project, its components shown; s06_reproduction: what a reproduction report must state (B11 recalled), checked on one of our own chapters; s07_limits: what the audit cannot see (quality of ideas, collaboration), listed, not scored
- **Staged failures.** wrong: an audit that counts test files reports projects as tested whose tests fail
- **Figures.** chart: evidence score components by project (this repository); schematic: from a result to a record a stranger can rerun
- **Data.** this repository's own code/ folders, read and run in a temporary copy; no download
- **Weekend problem.** Grade a record: given five described public projects (invented, with stated artefacts), score each on rerunnability, clarity and scope with the chapter's audit, and say which one a reviewer can verify in an hour. Named result: the verifiable-in-an-hour set. Interview angles: walk me through a project you are proud of; how would I reproduce it. Roles research, applied.
- **Facts to verify.** Open-source contribution norms from major projects' CONTRIBUTING files (PyTorch, Hugging Face): dated; Reproducibility checklists (NeurIPS paper checklist; ML Reproducibility Challenge): their items; No individual's record is described; no hiring claim attributed to a lab without its own statement

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | NeurIPS 2026 paper checklist: sixteen questions, among them 4 "Experimental Result Reproducibility", 5 "Open Access to Data and Code" ("Did you include the code, data, and instructions needed to reproduce the main experimental results"), 6 "Experimental Setting/Details" ("did you specify all the training details"), 7 "Experiment Statistical Significance" ("Does the paper report error bars suitably and correctly defined"), 8 "Experiments Compute Resource" ("does the paper provide sufficient information on the computer resources") | NeurIPS | https://neurips.cc/public/guides/PaperChecklist | 2026-11-14 | read: the guide page, question titles and questions 4-8 | dat:ind:building-a-public-record:norms; brk:ind:building-a-public-record:count |
| F2 | PyTorch CONTRIBUTING.md: "If a PR requires a longer discussion, that discussion should happen on the associated issue before the PR is opened"; "When submitting a new feature, we care very much that you write appropriate tests"; linting runs through lintrunner; "Fix all CI failures" before merge | PyTorch | https://github.com/pytorch/pytorch/blob/main/CONTRIBUTING.md | 2026-11-14 | read: the file on the main branch (raw), PR lifecycle and linting sections | dat:ind:building-a-public-record:norms |
| F3 | Hugging Face Transformers CONTRIBUTING.md: "Bug reports without a runnable reproducer won't be triaged"; "You don't need to ask before working on an issue that qualifies"; tests that cover the changed files: "Run those tests locally, and make sure they pass before you open a PR"; "verify that the CI is green" | Hugging Face | https://github.com/huggingface/transformers/blob/main/CONTRIBUTING.md | 2026-11-14 | read: the file on the main branch (raw), issues and pull-request sections | dat:ind:building-a-public-record:norms |
