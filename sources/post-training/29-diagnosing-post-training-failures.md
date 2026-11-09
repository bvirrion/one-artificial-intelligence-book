# 29. Diagnosing Post-Training Failures --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** Ten runs, each with one fault, each with the same symptom on the dashboard: the score is lower than it was last week. Three are data, three are the reward, two are the template, one is the optimiser, and one is no fault at all, only a seed. We build the probes that tell them apart in about a minute each, and then test our own triage on the ten faults without looking at the answers.
- **Sections.** One symptom, many causes; Data faults; Reward faults; Template faults; Optimiser faults, and no fault; A triage order; Testing the triage.
- **Defines.** data fault; reward fault; template fault; optimiser fault; triage probe.
- **Uses (defined elsewhere).** all of ch. 2--4, 7--10, 16--19; overfit one batch (Book 3 ch. 14); when a run goes wrong (Book 6 ch. 15); seed variation (Book 11 ch. 18, forward pointer); lab.env_kit (ch. 19); reward-model probe (ch. 7); flip rate (ch. 28).
- **Listing arc.** s01 new file: the fault bench: a function run_with_fault(name) with a seeded registry that doesn't reveal which fault is on; one healthy run for reference; s02 the shared dashboard for the healthy run; s03 fault D1: mislabelled 20 percent; D2: duplicated prompts in train and test; D3: pairs shifted by one row; s04 fault R1: reward's sign; R2: reward model reads padding; R3: weak grader; s05 fault T1: role token swapped in serving; T2: one extra space in the header; s06 fault O1: learning rate 10 times higher; N: only a seed; s07 probes: overfit one batch, shuffled-label run, gold audit, probe table for the reward model, template round trip, seed spread: each under a minute; s08 what each probe says on each fault: the table of 10 by 6; s09 an order: which probe first, by expected time to diagnosis; computed from the table; s10 triage on faults drawn at random by the bench, a fresh seed: a blind run; printed hit rate; s11 two faults at once: what the order misses; s12 the checklist as a page for a wall
- **Staged failures.** wrong: the headline, ten versions of it: all green logs; the marker on each one is decided by its run; wrong: a 'fix' that raises the score by removing the hard family from the suite: a test that fails on that; crashes: a template fault that shows up as a parser error far from its cause (T1), and how to walk back; nolearn: optimiser fault: reads as a data fault at first, and the probe separates them
- **Paper files.** none
- **Figures.** ten faults, six probes: heat map; decision tree of the triage (TikZ, generated from the table); time to diagnosis per order, with intervals
- **Lab components.** lab/fault_bench.py: FAULTS, run_with_fault(name, seed, budget) -> Run, probes (overfit, shuffle, gold_audit, reward_probes, template_round_trip, seed_spread). Book 11 may call it
- **Data.** Scale: POCKET and SMALL; each fault run about 20-30 s, 11 runs under the 5 min budget if the budget is held tightly; else run in a cached sweep. Tier: MEASURED HERE: all faults planted, all in harmless toy tasks. The chapter says what its bench lacks: real faults mix and rarely announce themselves.
- **Weekend problem.** A colleague's run, in printed logs: three candidate causes, one minute per probe, and a decision. Named result: the triage's expected time: from a probe table and priors over faults, compute the best order; compare two orders by simulation.
- **Facts to verify.** no external facts required; public accounts of template or data bugs in deployed models only with a source (for example, Ziegler et al. 2019's sign bug recalled)

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Ziegler et al., "Fine-Tuning Language Models from Human Preferences", arXiv:1909.08593 (2019), sec. 4.4 "Bugs can optimize for bad behavior": "One of our code refactors introduced a bug which flipped the sign of the reward. Flipping the reward would usually produce incoherent text, but the same bug also flipped the sign of the KL penalty. The result was a model which optimized for negative sentiment while still regularizing towards natural language." ... "This bug was remarkable since the result was not gibberish but maximally bad output. The authors were asleep during the training process, so the problem was noticed only once training had finished." | paper (primary) | https://arxiv.org/abs/1909.08593 (PDF v2) | 2026-11-07 | read (sec. 4.4) | sec:pst:diagnosing-post-training-failures:reward; omsources |
