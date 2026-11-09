# 14. Project: A Fault-Tolerant Trainer — brief and source ledger

## Brief

- **Hook.** Four kills, one during a write; the final weights match an untouched run bit for bit.
- **Sections.** The goal and the acceptance test; Stages 1–7 (fingerprint, four workers, checkpoint, first kill, atomic save, kill schedule, a worker that never dies); How often to save; What this does not prove.
- **Defines.** Young's interval; the weekend problem names the square-root tax. Fingerprint, bit-identical, atomic replacement and complete training state moved to Book 6 ch. 13 at the sync (2026-11-05); the chapter recalls them with a prose pointer.
- **Uses (recalled).** collectives (B8.2), DDP (B8.7), checkpoints (B8.12), restart policies (B8.13), `TinyGPT` and corpus (B5.7). Forward: failure modes and silent corruption (B8.18), cluster simulator (B8.21).
- **Adds to `code/lab`.** `ddp.py` (socket group, all-reduce, global batch, digest, agree).
- **Weekend problem.** The square-root tax: overhead about sqrt(2CN/m).
- **Changed from the plan.** The interval curve is measured on a simulation with seeded failures, not on kills of the real trainer: 600 steps are too few to average, and a run long enough would not suit a chapter's rerun gate. The one real data point (210 steps redone against 200 predicted) is labelled an illustration, since the kills were placed by hand. The hang first sat in a `crashes` box; it moved to the `hangs` marker when that was added on 2026-11-05.

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Zhang et al., "OPT: Open Pre-trained Transformer Language Models", arXiv 2205.01068, May 2022, Meta AI | arXiv; paper's first page | https://arxiv.org/abs/2205.01068 | 2026-11-05 | title page lists "Meta AI" | dated box, sources |
| F2 | At least 35 manual restarts and the cycling of over 100 hosts over 2 months, caused by hardware failures | paper, section on hardware failures | https://arxiv.org/pdf/2205.01068 | 2026-11-05 | "hardware failures contributed to at least 35 manual restarts and the cycling of over 100 hosts over the course of 2 months" | dat:dt:project-a-fault-tolerant-trainer:opt, exercise 6 |
| F3 | Estimated 70+ automatic restarts | same | https://arxiv.org/pdf/2205.01068 | 2026-11-05 | "we estimate 70+ automatic restarts due to hardware failures" | dated box, exercise 6 |
| F4 | Manual restarts paused the run, ran diagnostics, cordoned nodes, resumed from the last saved checkpoint | same | https://arxiv.org/pdf/2205.01068 | 2026-11-05 | "the training run was paused, and a series of diagnostics tests were conducted to detect problematic nodes. Flagged nodes were then cordoned off and training was resumed from the last saved checkpoint" | dated box |
| F5 | A logbook of the OPT-175B training was published in the metaseq repository | repository README | https://raw.githubusercontent.com/facebookresearch/metaseq/main/projects/OPT/chronicles/README.md | 2026-11-05 | "our full logbook used while training the OPT-175B model" | dated box, sources |
| F6 | Young, "A first order approximation to the optimum checkpoint interval", CACM 17(9), 1974 | Crossref metadata | https://doi.org/10.1145/361147.361115 | 2026-11-05 | title, journal, volume, issue, year as registered | sources |
| F7 | Daly, "A higher order estimate of the optimum checkpoint interval for restart dumps", FGCS 22(3), 2006 | Crossref metadata; LANL record of the abstract | https://doi.org/10.1016/j.future.2004.11.016 | 2026-11-05 | title, journal, volume, issue, year as registered. The full text was not obtained, so the chapter does not quote its formula | sources |

## Not from a source

Every loss, fingerprint, count and overhead is printed by a step or exercise script in `code/distributed/14-project-a-fault-tolerant-trainer/` and tested in its `tests/`.

The first-order overhead and its minimum, the exact overhead E = M(exp(L/M) - 1), the restart-time result and the square-root tax are derived in the chapter and solutions, and checked by simulation or computation in `test_solutions.py`.

General statements about POSIX rename, `fsync`, object stores having no rename, and GPU non-determinism are general knowledge of the field. Book 8 ch. 11–12 own them and will source them. 105 restarts in 60 days is our rounding of F2 and F3, used only in exercise 6, and the 10-minute save is an assumption stated as such. The machine lifetime of 5 years in the weekend problem is an invented input.

## EXCLUDED

Nothing excluded.
