# 5. Testing LLM Features --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** A one-line prompt change fixes the demo case that a manager saw and breaks seven cases in a hundred that nobody ran. An eval is the unit test of an LLM feature, and Book 11's harness makes it one command, with an interval on the score and a gate that says no.
- **Sections.** An eval as a unit test; From ten cases to a set; Gating a change; Flaky evals; The development loop.
- **Defines.** eval-driven development; prompt regression; change gate.
- **Uses (defined elsewhere).** Book 11's eval harness and its report (B11 ch. 6, 8); regression testing, golden set (B11 ch. 9); grader (B9 ch. 16); model grader (B11 ch. 7); hypothesis test, power (B11 ch. 2); flaky test, golden output (B8 ch. 24); confidence interval (B1 ch. 21); prompt variant (ch. 2); output schema (ch. 4).
- **Listing arc.** s01_feature: a feature as a function: the extractor stand-in of ch. 4 behind a prompt (new file); s02_ten_cases: ten hand cases as plain asserts: all pass; s03_harness: two hundred generated cases through Book 11's harness: score and interval; s04_change: a prompt change; the ten cases still pass; the harness shows the drop; s05_gate: gate on the lower bound of the paired difference; the gate's verdict; s06_flaky: the same comparison at temperature 1 on three seeds: the gate flips; s07_samples: k samples per item: the gate stops flipping; what it costs; s08_grow: a production failure added as a case, with its source recorded; s09_grader_bug: an exact-match grader that fails on whitespace: a score that measures the grader; s10_ci: the gate as a script with an exit code, run on two changes
- **Staged failures.** wrong: ten cases pass a change that loses seven points; wrong: a grader stricter than the task: the change that fixed formatting looks like a win; wrong: a gate on one sample at temperature 1 accepts and rejects the same change by seed
- **Figures.** chart: gate decision probability against set size for regressions of 1, 3 and 5 points; chart: score with intervals over a sequence of six changes, the gated ones marked
- **Data.** stand-in feature generated and seeded in the script, said so in print; no download; Book 11's harness (lab module from its lab stint)
- **Weekend problem.** How many cases does a gate need: from the paired test of Book 11 to the named result, the smallest set that detects a three-point regression with 80 % power at this feature's variance, checked by simulation.
- **Facts to verify.** Nothing external beyond Book 11's ledgers; any practitioner advice quoted only with a source

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Lehr's rule: n = 16 s^2 / d^2 per group, a crude sample size for comparing two means at a two-sided 5 % level with 80 % power (from z = 1.96 and 0.84); for two proportions s^2 = pq at the average proportion; R. Lehr, Statistics in Medicine 11(8), 1992, pp. 1099-1102, doi 10.1002/sim.4780110811. The paired form, about 8 s_d^2 / d^2, is our own derivation from the same z values, not Lehr's | R. Lehr, Sixteen S-squared over D-squared: a relation for crude sample size estimates, Statistics in Medicine | https://doi.org/10.1002/sim.4780110811 | 2026-11-13 | abstract and a hosted copy of the first page read | problem part 20; solution; omsources |
