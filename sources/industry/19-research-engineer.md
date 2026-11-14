# 19. Research Engineer --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp, about 5 listings
- **Hook.** Classify postings by title, and every 'Member of Technical Staff' lands in one bucket, though some of them train models and others build the cluster they train on. Research engineering is where most of a lab's people work: pretraining, post-training and evaluation, each with its own daily work and its own books in this series.
- **Sections.** Pretraining teams; Post-training teams; Evaluation teams; What the postings ask; The daily work, from public accounts.
- **Defines.** research engineer.
- **Uses (defined elsewhere).** role family (ch. 17); pretraining run, scaling law (B6); RLHF, task environment (B9); eval harness (B11 ch. 8); experiment tracking (B8 ch. 22).
- **Listing arc.** s01_titles: classify postings by title (failure wrong: one title, several families); s02_text: classify by requirement lines with team keywords; the confusion table against title; s03_teams: pretraining, post-training and evals profiles; s04_books: each team's lines against the series' chapters; s05_gaps: lines no book covers (honest list)
- **Staged failures.** wrong: classifying by title puts different jobs in one bucket
- **Figures.** chart: confusion table of title against text classification; chart: share of requirement lines by team and topic
- **Data.** derived tables in data/industry/ (typed from ledgered pages); no download
- **Weekend problem.** Read three postings: given three typed postings with the same title, classify each by its lines, list what a candidate would have to show for each, and map each line to a project of this series. Named result: the per-posting coverage share. Interview angles: debug this training curve; what would you change first to make this run faster. Roles pretraining, post-training, evals.
- **Facts to verify.** Postings as in ch. 17; Labs' own public descriptions of team structure (engineering blogs, dated, equal treatment)

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Anthropic's public job board (Greenhouse API), 673 postings on 2026-11-13; 52 in the two research families, 49 of them in the department "AI Research & Engineering" | Anthropic (Greenhouse) | https://boards-api.greenhouse.io/v1/boards/anthropic/jobs?content=true | 2026-11-13 | read: whole board through the public API (cached); derived counts only | brk:ind:research-engineer:titles; dat:ind:research-engineer:teams |
| F2 | OpenAI's public job board (Ashby API), 833 listed postings on 2026-11-13; 39 research postings, whose departments include "Research / Safety Systems" (9), "Research / Post-training" (7), "Research / Alignment" (3), "Research / Foundations" (3) and "Research / Training" (2) | OpenAI (Ashby) | https://api.ashbyhq.com/posting-api/job-board/openai?includeCompensation=true | 2026-11-13 | read: whole board through the public API (cached) | dat:ind:research-engineer:teams |
| F3 | xAI's public job board (Greenhouse API), 294 postings on 2026-11-13; 12 research postings, 9 in the department "Model", most titled "Model Engineer" | xAI (Greenhouse) | https://boards-api.greenhouse.io/v1/boards/xai/jobs?content=true | 2026-11-13 | read: whole board through the public API (cached) | dat:ind:research-engineer:teams |
| F4 | Cohere's public job board (Ashby API), 121 listed postings on 2026-11-13; 17 titles contain "Member of Technical Staff", all in the department "Modeling" | Cohere (Ashby) | https://api.ashbyhq.com/posting-api/job-board/cohere?includeCompensation=true | 2026-11-13 | read: whole board through the public API (cached) | brk:ind:research-engineer:titles; dat:ind:research-engineer:teams |
| F5 | Scale AI's public job board (Greenhouse API), 170 postings on 2026-11-13; 11 research postings, 6 in the department "Research" | Scale AI (Greenhouse) | https://boards-api.greenhouse.io/v1/boards/scaleai/jobs?content=true | 2026-11-13 | read: whole board through the public API (cached) | dat:ind:research-engineer:teams |
