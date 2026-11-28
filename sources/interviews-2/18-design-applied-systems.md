# 18. Designing Applied Systems --- brief and source ledger

## Brief

- **Kind.** questions: 12, 18 pp
- **Hook.** Long worked prompts on products built on models: retrieval over documents, agents with tools, and deployments for a customer with real constraints of cost, latency, privacy and evaluation.
- **Sections.** Retrieval-augmented systems: documents of a company, a support knowledge base, search over code (3); Agents with tools: a coding agent, a browsing research assistant, an operations agent with approvals, a multi-step workflow (4); Customer deployments: an extraction service, a support assistant, a regulated customer, a deployment on a cost limit, an on-premises model (5).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B16.3; B16.5; B16.7; B16.8; B16.9; B16.13; B16.17; B16.20; B16.22; B16.23; B16.24; B16.25; B16.26; B16.27; B16.28; B10.20; B18.4.
- **Listing arc.** stars 0/0/3/9; tags applied, inference, evals, safety; applied AI, frontier lab, big tech; keep clear of the interviewq boxes, exercises and weekend problems of B16.1-28 and B18.4
- **Data.** l; a; t; e; n; c; y; ,;  ; c; o; s; t;  ; a; n; d;  ; r; e; c; a; l; l;  ; b; u; d; g; e; t; s;  ; o; f;  ; e; a; c; h;  ; a; n; s; w; e; r;  ; c; o; m; p; u; t; e; d;  ; b; y;  ; a;  ; t; e; s; t; e; d;  ; s; c; r; i; p; t
- **Facts to verify.** none expected; a real price gets a dated box

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

No real product, price, firm, model or published system is cited. Every input to the twelve worked answers (document counts, ticket volumes, token prices, acceptance rates, handover shares, the accelerator of 80 GB, 1,000 TFLOP/s and 3 TB/s) is stated as an assumption by the interviewer in round 1 of each answer. Every number is recomputed in `code/interviews-2/18-design-applied-systems/tests/test_solutions.py` from `python/iv_design_applied.py` (index sizes, cost per call, error compounding, an Erlang C staffing search, sample sizes and a zero-failure bound). The practices described (permission filters inside the search, randomised holdouts, idempotency keys, rules engines outside the model, calibrated field review, signed offline bundles) are standard and recall the owner chapters of Books 16 and 18; no claim depends on a firm's practice. No firm is named.
