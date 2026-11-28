# 11. Safeguards and Security --- brief and source ledger

## Brief

- **Kind.** questions: 25, 12 pp
- **Hook.** Defending models and the systems around them, with no hazardous content: classifiers at real base rates, measuring attacks honestly, prompt injection as a trust-boundary problem, poisoning and extraction, and privacy measured and bounded.
- **Sections.** Threat models and safety classifiers: base rates, thresholds, layered defences (6); Jailbreaks and red-teaming: measuring attack success, adaptive attacks, what a pass rate hides (5); Prompt injection and agent security: trust boundaries, least privilege, what filtering cannot fix (6); Poisoning, backdoors and extraction (4); Privacy: memorisation, membership inference, differential privacy accounting (4).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B18.1; B18.2; B18.3; B18.4; B18.5; B18.6; B18.9; B18.10; B18.11; B18.12; B16.15; B16.20; B17.9.
- **Listing arc.** stars 6/10/7/2; tags safety, applied, research, inference; frontier lab, applied AI, any; keep clear of the interviewq boxes of B18.1-15, B16.15 and B16.20; no attack text against a real product, graded by planted markers only (run file hazards)
- **Data.** e; x; a; c; t;  ; c; a; s; c; a; d; e;  ; a; n; d;  ; b; a; s; e; -; r; a; t; e;  ; a; r; i; t; h; m; e; t; i; c; ;;  ; s; e; e; d; e; d;  ; m; e; m; b; e; r; s; h; i; p; -; i; n; f; e; r; e; n; c; e;  ; a; n; d;  ; D; P; -; a; c; c; o; u; n; t; i; n; g;  ; c; h; e; c; k; s
- **Facts to verify.** published attack or defence results an answer cites: ledger rows

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

No published attack or defence result is cited, and no attack text appears: every attack is a planted marker, a seeded feature vector or an abstract rate. Every number is either given in a stem as an assumption (rates, budgets, prevalences, settings) or computed and checked in `code/interviews-2/11-safeguards-and-security/tests/test_solutions.py`: cascade and layer arithmetic, a seeded scikit-learn filter evaded by random search over harmless features, seeded member and non-member losses with a vulnerable subset, a seeded trigger planted in a logistic classifier, canary exposure, Wilson intervals and Fisher's test, and DP accounting with `lab.dp` (`rdp_epsilon`, `laplace`) (`python/iv_safe.py`). The membership bound TPR <= e^eps FPR + delta is the definition of differential privacy, stated in the stem. No firm, model or paper is named. No chart was needed in the stems.
