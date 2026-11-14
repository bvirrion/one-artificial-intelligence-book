# 30. Project: Spec to Assistant --- brief and source ledger

## Brief

- **Kind.** project
- **Hook.** One page, six clauses, written before any code. We turn it into tests, into data, into a training run, and we ship only if the acceptance report says so. It fails on the first try, on the clause that we thought would be the easiest. By the end the running project follows its spec on held-out paraphrases at a rate we report with an interval, and it still does not know what a sum is for. That sentence is the book's result: the whole pipeline works, the model is tiny, and both facts are true.
- **Sections.** The goal and the acceptance test; Stage 1: the spec; Stage 2: tests; Stage 3: data; Stage 4: training; Stage 5: the report; Stage 6: an update; What the book has shown and what it has not.
- **Defines.** conformance report.
- **Uses (defined elsewhere).** all of the book; lab.spec, lab.sft, lab.lora, lab.preference, lab.refusal, lab.behaviour, lab.reasoning (ch. 2--28); acceptance test and mutant test (Book 8 ch. 14); base_model (Book 5 ch. 13); bootstrap (Book 1 ch. 21).
- **Listing arc.** s01 new file: the spec as a page of text and as lab.spec clauses: format, task, sealed-box refusal, reasoning on long sums, voice, priority; s02 acceptance test: thresholds per clause on held-out paraphrases, conflict suite, no regressions against the ch. 5 assistant, off-suite report; three mutants that must fail; s03 a conflict search over the spec, and the first fix to the text; s04 data from the spec, 8000 examples, by clause, with a report; s05 SFT on BASE (cached run; CLI once; say the time plainly), a first acceptance report: one clause fails; s06 what the triage of ch. 29 says about it; a data fix or a reward fix, chosen by the probes; s07 DPO with a rater program from the spec's checks, after SFT: conformance against SFT alone; s08 RLVR on the reasoning clause: the score on 3-digit sums; s09 the full report, with intervals, by clause and by turn; s10 mutants: template shifted, clause data removed, gate turned off; s11 an update: a seventh clause, with rehearsal; the release gate; the changelog; s12 the closing report: what each stage bought; the off-suite transcript, unedited; a one-page table of what the book reproduced, what it showed on a stand-in, and what it only cited
- **Staged failures.** wrong: a report that pools clauses: 0.9 overall, one clause at 0.4; wrong: a clause's data duplicates the acceptance suite's wording: pass, then fail on paraphrases; wrong: DPO raises conformance and lowers the sum clause: an interaction the report must show
- **Paper files.** none
- **Figures.** from page to test to data to run to report (TikZ); conformance per clause at each stage (small multiples); the release gate's table for the update; the book's evidence-tier table: every chapter, one row (generated from the briefs at Phase C)
- **Lab components.** none new: uses all of the book's modules; project's own files stay in the chapter's directory
- **Data.** Scale: BASE by CLI once (estimate 3-6 min for SFT and DPO at T under 64); steps load; a SMALL or POCKET version with fewer steps for CI. Tier: MEASURED HERE. The last section must state plainly: this model is not a useful assistant, no one should use it, and what the pipeline shows is the method and its failures at the smallest scale that shows them.
- **Weekend problem.** A spec for your own small assistant, a new domain within the laptop's reach, through the same pipeline; publishable as a portfolio piece (Book 19 ch. 24). Named result: your conformance report, with the most expensive clause and its cost in examples.
- **Facts to verify.** none external; pointers only

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
