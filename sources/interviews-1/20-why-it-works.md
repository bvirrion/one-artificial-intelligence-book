# 20. Why Deep Learning Works --- brief and source ledger

## Brief

- **Kind.** questions: 15, 9 pp
- **Hook.** The generalisation puzzle as interview questions: double descent, the implicit bias of gradient descent, and the neural tangent kernel and where it stops matching practice.
- **Sections.** Double descent: the interpolation threshold, noise, what regularisation does to the peak (5); Implicit bias: the minimum-norm solution, margins, flat minima and their debates (5); Infinite width: the neural tangent kernel, lazy training, feature learning (5).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B3.27; B3.28; B3.29; B3.30.
- **Listing arc.** stars 4/6/4/1; tags research; frontier lab, big tech; keep clear of the interviewq boxes of B3.27-30
- **Data.** random-features regression in closed form: the double-descent peak at the threshold, seeded; gradient descent from zero on an underdetermined system reaching the minimum-norm solution
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number is derived and checked in `code/interviews-1/20-why-it-works/tests/test_solutions.py`:
the closed forms, the seeded random-features regressions, the diagonal-network and logistic implicit-bias runs, the
tangent kernels at finite and infinite width, the lazy-training measurements and the misspecified-risk simulation. The
Wishart inverse moment and the singular-value edge are derived in the answers and checked by simulation, not cited.
