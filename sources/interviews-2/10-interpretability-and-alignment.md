# 10. Interpretability and Alignment --- brief and source ledger

## Brief

- **Kind.** questions: 30, 14 pp
- **Hook.** Interpretability and alignment as an interviewer probes them: what a probe can and cannot show, what patching and ablations measure, what sparse autoencoders trade, what the evidence on misbehaviour says, and how monitors and control protocols are scored.
- **Sections.** Probes and their controls: selectivity, linear representations, what a probe cannot show (6); Patching and ablation: activation patching, zero, mean and resample ablation, circuits (6); Superposition and sparse autoencoders: features against neurons, reconstruction against sparsity, dead latents (6); Alignment problems: reward hacking at scale, the evidence on deceptive behaviour, specification (6); Oversight and control: chain-of-thought monitoring, scalable oversight, control protocols, monitor error rates (6).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B17.1; B17.2; B17.3; B17.4; B17.5; B17.6; B17.8; B17.10; B17.11; B17.12; B17.13; B17.14; B17.15; B3.24.
- **Listing arc.** stars 7/12/9/2; tags safety, research, evals; frontier lab; keep clear of the interviewq boxes of B17.1-17 and B3.24
- **Data.** seeded synthetic activations with planted features for probes and dictionaries; exact monitor and protocol arithmetic with seeded simulations
- **Facts to verify.** results of published studies an answer cites (deception evidence, monitorability): ledger rows, stated as what the paper reports

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

No published study is cited: the questions on evidence about misbehaviour ask how to count and control a seeded scenario evaluation, not what any paper reported. Every number is either given in a stem as an assumption (accuracies, loss values, rates, budgets, separations) or computed and checked in `code/interviews-2/10-interpretability-and-alignment/tests/test_solutions.py`: probes on seeded synthetic activations with planted directions (scikit-learn logistic and MLP probes, a confound, random labels with n < d, difference of means against the whitened direction), a seeded TopK autoencoder on 64 planted features, the toy model of superposition trained in torch, Wilson intervals and Fisher's exact test, and normal-score arithmetic for monitors, deferral, upfront auditing and trajectory monitors (`python/iv_interp.py`). No firm, model or paper is named. No chart was needed in the stems.
