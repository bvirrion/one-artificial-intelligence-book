# 24. Project: Your Portfolio Plan --- brief and source ledger

## Brief

- **Kind.** project, 20 pp, about 9 listings
- **Hook.** A planner picks projects from this series to cover the requirement lines of a target role, greedily, one at a time. Its plan covers every keyword and takes five hundred hours, and two of its projects teach the same thing. This project builds a planner that knows what a project proves, how long it takes, and when to stop.
- **Sections.** The goal and the acceptance test; Stage 1: the series as data; Stage 2: a target role; Stage 3: a greedy plan; Stage 4: a plan with a budget; Stage 5: the plan as a public record; What this does not prove.
- **Defines.** portfolio plan; coverage (of a role).
- **Uses (defined elsewhere).** every project of the series (prose pointers only, by book and chapter number from the outline); role family, required qualification (ch. 17); public record, portfolio project (ch. 22); greedy algorithms, knapsack (B2 ch. 1 search recalled; interview Book 22 ch. 9 for algorithms).
- **Listing arc.** s01_series: the 70 projects of the series as a table, read from outline/*.md (our own text): book, chapter, title, page budget, topics; s02_hours: hours per project from page budgets and a stated rate; ranges; s03_target: a target role's required lines from ch. 17's table; s04_cover: which projects cover which lines (typed mapping, reviewed); s05_greedy: greedy cover (failure wrong: redundant projects, no budget); s06_budget: a budgeted cover by integer programming on a small instance (exhaustive or branch and bound); s07_marginal: marginal coverage per hour; where to stop; s08_plan: the plan as a dated document with milestones and what each artefact proves; s09_acceptance: the acceptance test: every required line covered or listed as uncovered; the greedy mutant fails the budget
- **Staged failures.** wrong: a greedy cover meets every keyword with redundant projects and no time budget
- **Figures.** chart: coverage against hours, greedy against budgeted; schematic: the plan as a timeline of projects and milestones
- **Data.** the outline (our own text) and ch. 17's typed postings; no download
- **Weekend problem.** Plan for a role: choose one of five role families, a budget of hours and a deadline, and build the plan with the chapter's planner; report coverage, hours, the lines left uncovered and the first milestone. Named result: coverage per hundred hours. Interview angles: none from firms; how to describe a plan's evidence. Roles research, pretraining, post-training, inference, infra, evals, safety, applied.
- **Facts to verify.** Project chapters and page budgets from outline/*.md (own text); Role requirement lines from ch. 17's table (ledgered postings)

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Anthropic's public job board (Greenhouse API), 673 postings on 2026-11-13; 35 research-engineer postings with a qualification list by chapter 17's title rules | Anthropic (Greenhouse) | https://boards-api.greenhouse.io/v1/boards/anthropic/jobs?content=true | 2026-11-13 | read: whole board through the public API (cached); derived counts only, through chapter 17's tables | data/industry/jobs_families.csv; data/industry/jobs_keywords.csv; dat:ind:project-your-portfolio-plan:role; brk:ind:project-your-portfolio-plan:greedy |
| F2 | OpenAI's public job board (Ashby API), 833 listed postings on 2026-11-13; 9 research-engineer postings with a qualification list | OpenAI (Ashby) | https://api.ashbyhq.com/posting-api/job-board/openai?includeCompensation=true | 2026-11-13 | read: whole board through the public API (cached); derived counts only, through chapter 17's tables | data/industry/jobs_families.csv; data/industry/jobs_keywords.csv; dat:ind:project-your-portfolio-plan:role; brk:ind:project-your-portfolio-plan:greedy |
| F3 | xAI's public job board (Greenhouse API), 294 postings on 2026-11-13; 12 research-engineer postings with a qualification list | xAI (Greenhouse) | https://boards-api.greenhouse.io/v1/boards/xai/jobs?content=true | 2026-11-13 | read: whole board through the public API (cached); derived counts only, through chapter 17's tables | data/industry/jobs_families.csv; data/industry/jobs_keywords.csv; dat:ind:project-your-portfolio-plan:role; brk:ind:project-your-portfolio-plan:greedy |
| F4 | Cohere's public job board (Ashby API), 121 listed postings on 2026-11-13; 16 research-engineer postings with a qualification list | Cohere (Ashby) | https://api.ashbyhq.com/posting-api/job-board/cohere?includeCompensation=true | 2026-11-13 | read: whole board through the public API (cached); derived counts only, through chapter 17's tables | data/industry/jobs_families.csv; data/industry/jobs_keywords.csv; dat:ind:project-your-portfolio-plan:role; brk:ind:project-your-portfolio-plan:greedy |
| F5 | Scale AI's public job board (Greenhouse API), 170 postings on 2026-11-13; 6 research-engineer postings with a qualification list | Scale AI (Greenhouse) | https://boards-api.greenhouse.io/v1/boards/scaleai/jobs?content=true | 2026-11-13 | read: whole board through the public API (cached); derived counts only, through chapter 17's tables | data/industry/jobs_families.csv; data/industry/jobs_keywords.csv; dat:ind:project-your-portfolio-plan:role; brk:ind:project-your-portfolio-plan:greedy |

### Own facts (no external source)

| id | claim | source | accessed | used in |
|---|---|---|---|---|
| O1 | Of the series' 22 books, Books 1-6, 8-11 and 16-19 are published as of November 2026 (50 of the outline's 70 project chapters); Book 7 waits for a GPU, Books 12-15 and 20-22 are not yet written | this series: the coordinator's statement of 2026-11-14 and `OUTLINE.md`; the count from `series_projects.csv` | 2026-11-14 | dat:ind:project-your-portfolio-plan:published; steps/s10_published.py |
