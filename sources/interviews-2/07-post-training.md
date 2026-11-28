# 7. Post-Training --- brief and source ledger

## Brief

- **Kind.** questions: 35, 15 pp
- **Hook.** Turning a base model into an assistant, by the numbers and by the failure: what supervised fine-tuning masks and forgets, what a reward model's accuracy means, what the KL term costs, what DPO's loss does to likelihoods, and how sycophancy and over-refusal are measured.
- **Sections.** Supervised fine-tuning: loss masks over prompts, packing, templates, forgetting (7); Reward models: the pairwise likelihood by hand, margins, accuracy against usefulness, overoptimisation (7); RLHF with PPO: the KL penalty and the reference model, per-token rewards, the memory of four models (6); DPO and its relatives: the derivation, beta, what the loss does to both likelihoods, offline against online (7); Constitutional and synthetic methods, distillation, sycophancy and refusals (8).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B9.1; B9.2; B9.3; B9.6; B9.7; B9.8; B9.9; B9.10; B9.11; B9.13; B9.25; B9.27; B9.29; B4.15.
- **Listing arc.** stars 9/14/10/2; tags post-training, research, applied, safety; frontier lab, any; keep clear of the interviewq boxes of B9.1-14 and B9.23-29 (and B4.15); Book 20 (interviews-1) ch. 6 q13 (distillation cross-entropy) and q16 (a KL penalty's size), ch. 23 (PPO details)
- **Data.** e; x; a; c; t;  ; B; r; a; d; l; e; y; -; T; e; r; r; y;  ; a; n; d;  ; D; P; O;  ; c; o; m; p; u; t; a; t; i; o; n; s;  ; w; i; t; h;  ; t; o; r; c; h;  ; a; u; t; o; g; r; a; d; ;;  ; a;  ; s; e; e; d; e; d;  ; t; o; y;  ; p; o; l; i; c; y;  ; o; v; e; r;  ; a;  ; f; e; w;  ; r; e; s; p; o; n; s; e; s;  ; s; h; o; w; i; n; g;  ; t; h; e;  ; l; i; k; e; l; i; h; o; o; d; s;  ; b; o; t; h;  ; f; a; l; l; i; n; g;  ; u; n; d; e; r;  ; D; P; O
- **Facts to verify.** none expected: arithmetic and mechanisms derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

Every number is either given in a stem as an assumption (token counts, pass rates, rater agreement, refusal rates, cost ratios, model sizes) or computed and checked in `code/interviews-2/07-post-training/tests/test_solutions.py`: Bradley-Terry and DPO losses and gradients by autograd, KL estimators on 100,000 seeded samples, the closed-form KL-regularised optimum, a seeded toy policy of 40 replies trained with DPO (`python/iv_post.py`), best-of-n by quadrature with seeded simulations, including a choice made by an ensemble of noisy reward models, and the arithmetic of memory, FLOPs, label noise and thresholds. No firm, model, run or paper is named. No chart was needed in the stems.
