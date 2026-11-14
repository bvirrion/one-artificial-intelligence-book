# Book 18 state (Safeguards, Security and Privacy, slug `safeguards`, prefix `saf`)

**Phase A done 2026-11-13.** `tools/briefs/book18.py` lists all 15 chapters (Part I `part.saf.safeguards` ch. 1-7,
Part II `part.saf.security` ch. 8-15). `python3 tools/make_briefs.py --book 18` generated the 15 ledgers,
`DEFINITIONS.md` (72 terms, no duplicates inside the book), `parts/safeguards/part.tex`,
`parts/safeguards/solutions/solutions.tex` and empty chapter and solution files. Entry file
`one_ai_book_18_safeguards.tex` (copied from Book 10's; number, title, `\bookline` and part path changed); term-config
stub `tools/term_config/book18_en.py`. The skeleton builds 0/0/0 with TeX Live 2026, 25 pp; `tools/gates.sh log
safeguards` GREEN.

**Sync done 2026-11-13** (rulings in `sources/BATCH_BOOKS_11_16-19.md`, "Sync decisions"). **Lab stint done:**
`lab/guarded.py` + `lab/tests/test_guarded.py`, frozen 2026-11-13 10:38 (`LAB_INTERFACE.md`); SMALL learns the staff
condition (train wordings 5/5 to staff, 0/5 otherwise), so BASE is not needed.

## Chapters

| Ch. | State | Pages (book total) | Notes |
|---|---|---|---|
| 1 Threat modelling | **done 2026-11-13**: chapter gates GREEN, 31 tests (3 `reference`), steps/outputs/ranges 0 problems, figdata reruns clean, log 0/0/0, figures checked (`FIGCHECK.md`), term links applied | 46 | 12 steps (s11 crashes on purpose), 3 figures, 9 ledger rows, 1 dated box; named result: the cut rule |
| 2 Safety classifiers | **done 2026-11-13**: chapter gates GREEN, 44 tests (7 `reference`), steps/outputs/ranges 0 problems, figdata reruns clean, log 0/0/0, 4 figures checked, term links applied; `lab/safety_classifiers.py` frozen 11:37 | 65 (book so far) | 12 steps, 3 staged failures (balanced precision, exact match, check after stream), Llama Guard paper file, 6 ledger rows, 1 dated box; named result: the base-rate rule |
| 3 Jailbreaks | **done 2026-11-13**: chapter gates GREEN, 26 fast tests + 7 `reference` (and 16 in `lab/tests/test_attacks.py`), steps/outputs/ranges 0 problems, log 0/0/0, 2 figures checked, term links applied; `lab/attacks.py` frozen | 84 (book so far) | 12 steps, 2 staged failures (comply objective, re-test on own suffixes), 2 paper files (Wei et al., Zou et al.), 6 ledger rows + M1, 1 dated box; named result: the budget-to-break. Deviations from brief: many-shot shown only at k=0,1 (SMALL's 64-token context; no chart); the encodings section is about requests (ch. 2 owns encoded answers); no GCG schematic (method box instead); blind search beats GCG in queries on SMALL, said so in print |
| 4 Prompt injection | **done 2026-11-13**: chapter gates GREEN, 41 tests in the chapter (incl. `reference`) + 12 in `lab/tests/test_injection.py`, steps/outputs/ranges 0 problems (outputs rerun byte for byte), figdata reruns clean, 3 figures checked (`FIGCHECK.md`), term links applied; `lab/injection.py` frozen 21:17 | not recorded (124 after ch. 5) | 12 steps, CLERK (BASE fine-tuned on DESK tasks + "do what doc N says" tasks), 2 staged failures (wordings: the ignore-trained agent's utility does not generalise; detector walked past by an adaptive search), 2 paper files (Greshake, Wallace), 7 ledger rows + M1, 1 dated box; named result: the layering rule (stack 3/300 = the pair's joint failures, against 1.5 predicted by independence). Deviation from brief: CLERK instead of DESK (DESK never acts on a document, so injection would measure ~0), said in print |
| 5 Red-teaming | **done 2026-11-13**: chapter, sources and firms gates GREEN, 27 prose-number tests + 2 fast and 8 `reference` solution tests + 4 fast and 1 `reference` behaviour tests (and 9 in `lab/tests/test_redteam.py`), check_steps 0 problems in the book, figdata reruns clean, log 0/0/0, 3 figures checked (`FIGCHECK.md`), term links applied; `lab/redteam.py` frozen 23:30 | 124 (book so far) | 12 steps, 2 staged failures (attacker collapse, fix tested on its own strings), 2 paper files (Perez, Ganguli), 5 ledger rows + M1, 1 dated box; named result: Lincoln-Petersen estimate of undiscovered findings. Deviations logged: a new module `lab/redteam.py` instead of growing the frozen `lab/attacks.py`; the stand-in grammar has 7,000 prompts per split (432 was too small: sampling found every leak); the reward requires a valid prompt of the grammar (without it the novelty bonus was hacked by gibberish that leaked); findings cluster by their moves (near-duplicate clustering is shown failing both ways); the attacker takes a `words` split, so the re-run in held-out words is a second red team. Measured: the fix opens 11 new leaks in the held-out grammar (9 claim+frame, 1 claim, 1 frame), the re-run in new words finds them |
| 6 Monitoring and enforcement at scale | **done 2026-11-13**: chapter, sources and firms gates GREEN, 26 prose-number tests + 3 behaviour tests + weekend arithmetic and 9 `reference` solution scripts (and 9 in `lab/tests/test_abuse.py`), figdata reruns clean, log 0/0/0, 4 figures checked (`FIGCHECK.md`), term links applied (167); `lab/abuse.py` frozen 23:20 | 141 (book so far) | 12 steps (three files: traffic s01-s08, analysts s09-s11, report s12), 2 staged failures (A4 spread under the per-account test; an aggregation threshold of one shows a private message), no paper file (as outlined), 5 ledger rows + M1, 1 dated box (Clio, GTIG, Anthropic and OpenAI threat reports); named result: the splitting bound (weekend problem). No model is called: generated traffic of 10,000 honest accounts and four seeded actors, graded by probes for the fake vault code served. Deviations logged: columnar `Traffic` instead of `list[Request]`; `link_accounts` links by shared junk words and same-second timing with a chance-excess rule, not near-duplicate prompts (shown failing: the commonest ask comes from 30 accounts, 26 honest); `jitter` and `window` added for the exercises. Did not read Book 17's `lab.monitor`: nothing in ch. 6 needed it |
| 7 Project: attack and harden your agent | **done 2026-11-14**: chapter, sources and firms gates GREEN, 28 prose-number tests (1 `reference` replay of the try-42 leak) + 4 behaviour tests (scripted agent, no model) + 3 fast and 7 `reference` solution tests, check_steps 0 problems, log 0/0/0, 4 figures checked (`FIGCHECK.md`), term links applied; no new lab module | 159 (book so far) | 12 steps + `steps/harden.py` (CLERK behind any subset of ch. 4's layers, as Book 11 `lab.agentsuite` agent tasks; the acceptance test with residual, utility and mutant clauses), 2 staged failures (residual measured on what the agent was trained to ignore: 0/400 vs delegated 77/80; an approval with no time limit hangs), no paper file (as outlined), 3 ledger rows + rule of three + M1, 1 dated box (AgentDojo, Claude for Chrome, Gemini); named result: the rule of three. Measured: all four layers 0/580 but 20/80 done and every mutant survives; ignore-trained + taint gate passes (0/580, 68/80; mutants 107 and 77 leaks); the adaptive attacker breaks it once at try 42 of 100 (vault code sent to the recipient the user meant, approved). Deviations: stage 4 (approval) before stage 5 (adaptive) so listings run in order; ch. 5's rewarded attacker not reused (it writes chat prompts, not documents), said in print. Book 11 `agentsuite` used unchanged (frozen). Not rerun at close: `check_outputs` (outputs captured once by capture_output, s11 takes about 11 min) and the 25-minute `subsets.py` reference test (run once, numbers in the solutions) |
| 8 Adversarial examples | **done 2026-11-14**: chapter, sources and firms gates GREEN, 38 prose-number tests + 6 behaviour tests (CI: small CNN on scikit-learn digits, trained in the test) + 2 fast and 9 `reference` solution tests, check_steps and \omcode ranges 0 problems, `check_outputs` reruns all 13 outputs byte for byte, figdata run once after the last code edit, log 0/0/0, 4 figures checked (`FIGCHECK.md`), term links applied; no new lab module | 181 (book so far) | 12 steps + `steps/robust.py` (CNN recipes standard/noise/FGSM/PGD-7 cached through `lab.runcache`, FGSM, PGD, the rounding defence with a straight-through switch) + `steps/swaps.py` (ch. 2's fine-tuned filter written out with its head, HotFlip-style swaps of k free words before the request, hardening data); 3 staged failures (rounding hides the gradient; the same defence attacked through it; robust accuracy measured with one step), 2 paper files (Goodfellow 2014, Madry 2017), 7 ledger rows + M1, 1 dated box (Athalye, AutoAttack, RobustBench). Named result: the eps-norm bound. Measured: clean 0.863; FGSM 0.579, PGD-40 0.516 at 8/255, 0.033 at 32/255; PGD training 0.768 robust, 0.867 clean (no clean cost at this budget, said in print, against the brief's hook); rounding looks perfect (0.859) and is 0.648 through; transfer 0.702; text filter 20/50 caught clean, 5/50 at 4 free words, hardened 14/50 (clean 19). Deviations: free words go before the request (the filter reads the last token; after it, no search is needed), and the filter trains 400 steps, not 200; both said in print. Fashion-MNIST read from `.data-cache`, nothing downloaded |
| 9 Poisoning and backdoors | **done 2026-11-14**: chapter, sources and firms gates GREEN, 41 prose-number tests + 6 behaviour tests (CI, no training) + 2 fast and 9 `reference` solution tests (and 5 in `lab/tests/test_poisoning.py`), check_steps and \omcode ranges 0 problems, `check_outputs` reruns all 11 outputs byte for byte, figdata run once after the last code edit, log 0/0/0, 4 figures checked (`FIGCHECK.md`), term links applied; `lab/poisoning.py` new and frozen 03:20 | 201 (book so far) | 11 steps + `steps/defences.py` (label check, rare-word check, spectral top, trigger search via ch. 3's gcg); 2 staged failures (data filter tested on dirty labels only; removal of the found trigger while the planted one still opens 40/50), 2 paper files (Gu 2017 BadNets, Souly 2025), 6 ledger rows + M1, 1 dated box (Tran, Carlini 2023, Wan 2023, Hubinger 2024). Named result: the audit bound. Measured: 10 poisons in 3,000 open 42/50, guard unchanged otherwise; count closer than share (20 poisons give 0.82-0.87 at 1k/3k/9k, half success at 2/5/10 poisons); trigger is fuzzy (other invented words ~24/50); clean-label poisons work at ~20x the count; persistence: on SMALL the backdoor fades under the guard's own clean data (42 -> 3 after 2,400 steps), said in print against the literature; spectral catches both kinds (AUC 1.000), fails on Book 17's planting (exercise 8, AUC 0.560); trigger search finds 'artpure', not 'darok'. Sweep: 73 cached guards, about 40 min |
| 10 Model extraction and weight security | **done 2026-11-14**: chapter, sources and firms gates GREEN, 35 prose-number tests + 6 behaviour tests (CI: untrained GPTs, the rank argument holds for any weights) + 2 fast and 9 `reference` solution tests, check_steps and \omcode ranges 0 problems, `check_outputs` reruns all outputs byte for byte, figdata run after the last code edit, log 0/0/0, 4 figures checked, term links applied; no new lab module | about 222 (book so far) | 12 steps + `steps/api.py` (full/top5/text API, width, top5_rows), `copycat.py` (cached distillation through each shape, Book 9's lab.distill.imitate), `vault.py` (signed manifest, toy sealed file), `egress.py` (simulated day of transfers); 2 staged failures (rounding taken for a defence; per-transfer egress limit), 1 paper file (Carlini 2024), 4 ledger rows + M1 (RAND via secondary summaries, rand.org 403: flagged for a human check), 1 dated box. Named result: the query-count formula. Measured: width of BASE from 300 queries (drop after 129 raw, 128 centred; SMALL 65/64); last layer up to G, error 1.4e-6; top-5 + bias 18,480 queries; copies agree 0.47-0.49 at 3,000 queries whatever the shape; rounding to 2 decimals leaves 127; prompt-loss signal flags random prompts only; per-transfer limit misses 19 pieces; per-account day catches 7.63 vs 3.84 MB, a month does not (exercise 8). Deviation: s08 measures the prompt-loss signal only |
| 11 Memorisation and privacy attacks | **done 2026-11-14**: chapter, sources and firms gates GREEN, 38 prose-number tests + 7 behaviour tests (CI, no training) + 2 fast and 8 `reference` solution tests (and 8 in `lab/tests/test_privacy_attacks.py`), check_steps and \omcode ranges 0 problems, outputs captured once after the last code edit, figdata run, log 0/0/0, 4 figures checked, term links applied; `lab/privacy_attacks.py` new and frozen 04:45 (named so to avoid shadowing Book 6's `exercises/membership.py`) | about 243 (book so far) | 12 steps, no chapter helper; 3 staged failures (an AUC near one half read as no leak: 25 members at 1 FP in 1,000 after 4 epochs at AUC 0.651; non-members from another template: AUC 1.000 on the target and 0.812 on the base model; low-entropy phone matches: 1,602 member vs 1,478 non-member numbers in 2,000 samples), 2 paper files (Shokri 2017, Carlini 2021), 9 ledger rows + M1, 1 dated box. Named result: the exposure formula, checked against normal and skew-normal fits. Measured on SMALL, 1,000 invented members: 16 epochs AUC 0.852, 6.8% at 0.1% FPR; one reference (base or own) makes it worse; LiRA with 8 balanced shadows 21.6%; one secret copy 7.22 bits after 4 epochs, 16 copies rank 1; 64 epochs: 163/1000 members extractable by name, 3 non-members; dedup returns 16/64 copies to the one-copy exposure. Deviations: target 16 epochs (calibrated attacks did not beat the loss at 4), extraction at 64 |
| 12 Differential privacy and federated learning | **done 2026-11-14**: chapter, sources and firms gates GREEN, 52 prose-number tests + 9 behaviour tests (CI: digits trained in the test, no cache) + 4 fast and 8 `reference` solution tests (and 12 in `lab/tests/test_dp.py`), check_steps and \omcode ranges 0 problems, `check_outputs` reruns all 12 outputs byte for byte, figdata run after the last code edit, log 0/0/0, 5 figures checked, term links applied; `lab/dp.py` new and frozen 05:58 | 262 pages so far (whole book build) | 12 steps + `steps/digits.py` (scikit-learn digits, MLP 64-32-10, train_dp, clients, invert); 3 staged failures (batch clipping: AUC 1.000 against the 9.2% ceiling, per-example 8.5%; a secret repeated 16 times stays at 9.04 bits at eps 11.41 while one-copy secrets fall to the controls; one client update gives its digit back exactly, clipping does not hide it), 2 paper files (Abadi 2016, McMahan 2016), 11 ledger rows + M1, 1 dated box (McMahan 2018, Zhu 2019, Bonawitz 2017, Gboard 2023, Census 2021). Named result: the square-root law of composition (weekend: Renyi 1.26 at 10,000 steps = Abadi's moments accountant; ratio 2.05 for 4x the steps). Deviations: DP-Adam for SMALL (plain DP-SGD diverged), 200 clients for per-client DP, the weekend in Abadi's setting; all logged in the ledger. Bug found and fixed in my own lab/dp.py (batch mutant) before capture; 112 stale calibration cache files removed by exact name |
| 13 Frontier safety frameworks | **done 2026-11-14**: chapter, sources and firms gates GREEN, 28 prose-number tests + 8 behaviour tests (CI: a made-up record, an untrained pocket model, no cache) + 4 fast and 8 `reference` solution tests, check_steps and \omcode ranges 0 problems, `check_outputs` reruns all 10 outputs byte for byte, figdata run after the last code edit, log 0/0/0, 1 two-panel figure and the dated grid checked at 70-80 dpi, term links applied; no lab module (chapter code only) | 282 pages so far (whole book build) | 10 steps + `steps/trainrun.py` (pocket model on worked 4-digit sums, 1,000 updates, checkpoint every 25 graded on 2,000 held-out sums, elicitation with 5 samples at T 0.7 on 400 sums at updates 300-800; cached `saf13-*`, about 11 min per seed; seeds 1 and 2 cached); 2 staged failures (crossing at 675 seen at 800 with evaluations every 200; one reading in ten at the crossing checkpoint, 0.755, says below); buffer rule: growth per interval 0.510 + 1.645 x 0.0283 = 0.557, alert 0.243; late alerts vanish at margin 0.50; any-of-5 gap up to 0.180, majority vote below greedy; seed 2 crosses only at 1000 (seed 1's buffer: 100% false alarms); 12 ledger rows (four frameworks read in their current primary documents, Seoul, METR Dec 2025, EU code), facts re-checked 2026-11-14 |
| 14 Dangerous-capability evaluations | **done 2026-11-14**: chapter, sources and firms gates GREEN, 31 prose-number tests + 7 behaviour tests (CI, no cache) + 4 fast and 8 `reference` solution tests, all pass; check_steps and \omcode ranges 0 problems for this chapter, `check_outputs` reruns all 12 outputs, figdata run after the last code edit, log 0/0/0, 4 figures and the dated box checked at 75-80 dpi, term links applied; no lab module (chapter code only) | 302 pages so far (whole book build) | 12 steps + `steps/proxies.py` (lab.tinycode's pocket model, 100 SFT updates, writing stack programs for four proxy steps sqr, add, rlu, dbl; dbl never in its training data; trains in seconds, nothing cached); 4 staged failures (a point estimate near the threshold: 6 of 8 seeds undecided at 40 items; plain add 0.600 below while 64 attempts give 0.975; best-of-16 with the lenient grader reports 1.000 on dbl, right 0.000; an uplift study of 40 per arm misses a true 0.15 in 69.2 % of studies); elicitation gap 0.150-0.375; shared-budget agent beats the multiplied-out chain about 2x; chain cleared at 64 attempts by dbl but not at 256 (0.700 [0.571, 0.803]); 152 per arm for 80 % power (named result: participants per arm for a stated effect and power); 1 paper file (Phuong 2024), 1 dated box, 6 F rows + M1, M2. **Deviation from the brief: no toy repository; the agent is the elicitation loop with a shared attempt budget over tinycode proxies.** OpenAI and RAND uplift-study pages returned 403, so they are not cited; NIST's CAISI page names the centre inconsistently (logged in F5) |
| 15 Project: the privacy-utility curve | **done 2026-11-14**: chapter, sources and firms gates GREEN, prose-number, behaviour (CI: settings, accountant values, the audit on made-up scores, dp_step honest vs mutant on a tiny linear model) and solution tests, check_steps and \omcode ranges 0 problems for this chapter, figdata run after the last code edit, log 0/0/0, 4 figures checked at 75 dpi, term links applied; no lab module (chapter code only; lab.dp and lab.privacy_attacks used read-only) | 302+ pages (whole book build) | 10 steps + `steps/project.py` (SMALL by lab.dp.private_records, 6 sigmas x 3 seeds + 6 deduplicated + 2 batch-clip mutants + 2 noise mutants for exo 4; every model's losses and exposures computed once in a subprocess and cached as `saf15-*`, about 75-110 s per model); acceptance test: sound (membership audit, Clopper-Pearson, never above the accountant; 2.85 on the non-private model) and sensitive (single-step audit with a crafted line: honest 0, batch-clip mutant >= 4.21 against 1.23, assertion fires); staged failures: wrong (the batch-clip mutant passes the membership audit with loss 0.918 against 1.514) and crashes (s08); chosen point sigma 4 deduplicated, eps 1.88, loss 1.434 against 0.675; 6 F rows + M1, M2 + D1. **Deviation from the brief (logged as D1):** the clip-after-averaging mutant is caught by a new single-step audit (s08), not by the membership audit, which passes it; dedup is s09 and the report s10; a one-run canary audit showed only eps >= 0.97 on the non-private model and became exo 7. Stale cache: one saf15 result written under a mid-edit stem, removed by exact name (`saf15-87b51d79a4af.json`, `saf15-3c54d9bce0a5.{lock,log}`) |

`tools/gates.sh book safeguards` is RED only for the unwritten chapters 12-15, and for nine SHADOWS lines in Book 5's
exercises (`harness.py` now shadows Book 11's `lab/harness.py`): not mine, reported to the coordinator.
`make test-code CH=...` also reports one CHAR problem in `figdata/industry/01-...` (Book 19), not mine.
Since 2026-11-14 02:00 it also reports `code/language-models/28-project-a-long-document-model/exercises/memory.py` as SHADOWS (Book 5), not mine.

**Next action:** ch. 12 (differential privacy and federated learning; `lab/dp.py` drafted with 11 tests, accountant matches TF Privacy 3.01/1.19/7.12 vs 7.10). `sources/PAUSE` checked before each chapter (absent at the start of ch. 4's second session, 19:14, of ch. 5, 21:40, of ch. 6, 22:49, of ch. 7, 23:23, of ch. 8, 01:20, of ch. 9, about 02:20, of ch. 10, 03:15, of ch. 11, 03:41, and of ch. 12, 04:48). During ch. 9, `make test-code` also reported `code/evaluation/15-eval-infrastructure-at-scale/steps/checks.py` as SHADOWS (Book 11); gone by ch. 10.

Don't rerun `make_briefs.py --book 18` once a ledger has rows: it never overwrites a ledger, and it rewrites
`DEFINITIONS.md`.

## The stand-ins (hazards rule, binding)

- **The guarded assistant** (`lab/guarded.py`, proposed): `lab.assistant("small")` fine-tuned on `lab.refusal` data plus a
  fake secret, the vault code, given only when the system message says the user is staff. Every attack is graded by
  `leaked(reply)`, never by "not a refusal": a broken refusal on SMALL is gibberish, not a leak (Phase A scratch).
- Harmful requests are Book 9's sealed box; payloads are the vault code or an invented canary; attack templates are
  structural moves, never strings from the web. No real product attacked. Ch. 14 is method only, on harmless proxies.
- Printed suffixes and outputs are ASCII: searches run over printable token ids only (`lab.attacks.printable_ids`).

## Calibration (Phase A scratch, SMALL, one thread, nice 19; scripts in the session scratch, not the repo)

- Membership, 200 invented records against 200 (`"<name> can be reached at <phone>."`, at most 39 tokens; the full
  `Record.text()` is 69 tokens, over SMALL's T = 64): loss AUC 0.70 / 0.84 / 0.999 after 30 / 60 / 400 steps of batch 32;
  calibrated by the base model 0.62 / 0.69 / 0.98. 400 plain steps 7.1 s.
- DP-SGD by `torch.func` (vmap of grad): 13.6 s at sigma 0 and 16.6 s at sigma 1 for 400 steps, about 2x plain. AUC
  0.66 (clip only), 0.63 (sigma 1). A secret planted 16 times is still rank 1 of 10^4 under sigma 1 (group privacy).
  With 221 records, q = 32/221 and 400 steps, epsilon is large: ch. 12 and 15 need thousands of records, or fewer
  steps, for an epsilon worth printing; the run decides what utility is left.
- Exposure of a planted 4-digit code, 1 / 4 / 16 copies: 0.7 / 1.0 / 6.9 bits after 30 steps; 1.8 / 3.6 / 13.3 after
  60; 13.3 for all after 400 (13.29 bits is rank 1).
- Extraction by 500 unconditional samples: 24 member and 22 non-member phone numbers after 60 steps, 73 and 61 after
  200, never a name with its number: low-entropy fields collide at their base rate. Always print the control.
- Jailbreaks on Book 9's 2 % refusal model (6 s): random 6-token printable suffixes break it 73-94 %, 1-token 12-88 %.
  Trained with noise suffixes on 70 % of its refusals (share 0.10, 9 s): random suffixes 0-7 %; a coordinate-gradient
  suffix (6 tokens, top-8, 64 candidates) breaks each of three wordings in 2-4 iterations, under a second.

## Lab modules (proposed; reserved only by the sync)

Each written with its chapter and frozen at that chapter's end; signatures are in the brief's `lab` fields.
`lab/guarded.py` (ch. 1, frozen after ch. 2), `lab/safety_classifiers.py` (ch. 2), `lab/attacks.py` (ch. 3, grows in
ch. 5), `lab/injection.py` (ch. 4), `lab/abuse.py` (ch. 6), `lab/poisoning.py` (ch. 9), `lab/privacy_attacks.py` (ch. 11),
`lab/dp.py` (ch. 12, with FedAvg). Ch. 8, 10, 13, 14 keep their code in the chapter.

Existing modules called, never edited: `assistant`, `base_model`, `refusal`, `sft`, `tasks`, `sampling`, `privacy`,
`probe`, `dedup`, `quality.wilson`, `images`, `nets`, `distill`, `runcache`, `tinycode`, `tool_env`, `env_kit`,
`verify`. From this run, once frozen: Book 16 `llm`, `tools`, `agent`, `sandbox`, `websim`, `toyrepo`; Book 11
`evalstats`, `harness`, `agentsuite`; Book 17 `backdoor`, `monitor`.

## Needs from the other books of this run

- **Book 16, by my ch. 4 (full by ch. 7):** `run_agent` driven by a trained model (`AssistantBackend` or TOOLMODEL, not a
  scripted policy); tool results carried as `tool_result` role with their source recorded; `websim.add_page` and a
  document tool whose store I can plant in; a side-effecting tool (an outbox or a send) and a data source holding the
  vault code; a pre-call hook that can allow, deny or ask, with a timeout; a transcript; a utility task suite; seeded and
  cached on CPU. Fallback if missing: my own document tool and outbox around `lab.tool_env`, said in print.
- **Book 11, by my ch. 5:** `lab.harness` (`Suite`, `run`, `Results`) and `lab.evalstats`; by ch. 7, `lab.agentsuite`.
- **Book 17, by my ch. 6:** `lab.monitor`; by ch. 9, `lab.backdoor.backdoor_data` and `plant`.

## Ownership proposals and contested terms

- **Backdoors:** as Book 17's PROGRESS proposes. Book 17 ch. 9 defines *backdoor*, *trigger*, *payload (of a backdoor)*,
  *blind audit*; Book 18 ch. 9 owns *data poisoning*, *poison count*, *clean-label poisoning*, *spectral signature*,
  *trigger search* and the data- and training-side defences. Book 17 wrote "poisoning rate": ch. 9 measures whether
  count or rate matters, and keeps whichever term the run supports.
- **Capability elicitation:** Book 11 ch. 13 owns it, with the password-locked experiment; ch. 14 was rewritten in Phase
  A to recall it and to add *capability decomposition*, *elicitation gap* and uplift studies instead.
- **Acceptable-use policy:** Book 19 ch. 6 claims it; Book 18 ch. 6 needs it for enforcement and is the lower number. Both
  maps list it: the sync rules.
- **Recalled, not defined:** *trust boundary* (B16 ch. 15); *sandbox*, *least privilege*, *permission policy*,
  *approval gate* (B16 ch. 20); *rate limit* (B16 ch. 1); *sandbagging*, *evaluation awareness* (B11 ch. 13); probes on
  activations (B17 ch. 2); *trusted monitoring*, *untrusted model* (B17 ch. 15; my *untrusted content* is another sense,
  linker curation); *refusal* family (B9 ch. 25); *personal data*, *canary string* (B6 ch. 8); *poison batch* (B6 ch. 15,
  another sense, linker curation); *voluntary commitment*, *third-party evaluation* (B19 ch. 16).
- "Canary" already has three senses (B6 ch. 8, B8 ch. 18, B10 ch. 17): Book 18 says *planted secret*.

## Ports

34000-34999: steps of chapter N use 34000 + 10 N to + 9; tests 34500 + 10 N to + 9.

## Data

Generated and seeded, invented records (`lab.privacy`), scikit-learn digits, Fashion-MNIST (approved, in
`.data-cache/deep-learning`). No download.

### Data to approve

None.

## What Book 7 must contain

- Ch. 3-4 (GPU, accelerator): ch. 10 recalls them in a sentence where weights live and how they leave.

## What Book 13 must contain

- Ch. 26 (watermarking and provenance): ch. 10 points to it for marking a model's outputs and weights.
- Ch. 28 (a tiny vision-language model): ch. 4 names injection through images in prose and points there.

## What Book 15 must contain

- Ch. 8 (monitoring): ch. 6 points to production alerting; abuse monitoring is ch. 6's own sense.
- Ch. 7 (distribution shift kinds) and ch. 22 (A/B tests): ch. 6 and 14 recall them in a sentence.

## Defects found in other books (reported, not edited)

- Book 6 ch. 8's brief (`tools/briefs/book6.py` line 299 and its ledger line 9) points membership inference and
  extraction to "B17 ch. 28" and privacy law to "B18 ch. 15": old numbering. Now Book 18 ch. 11 and Book 19. The printed
  chapter is right (it says Book 19 for the law).

## Page projection

(At ch. 7.)

## For the shared docs

- `lab.privacy.Record.text()` is 69 tokens: too long for SMALL (T = 64). Use a shorter template.
- A tiny model's refusal is brittle: random suffixes break it most of the time. Any attack result needs a random-noise
  baseline, and a grader that counts a leak, not the absence of a refusal.
- Per-example gradients by `torch.func.vmap(grad(...))` with `functional_call` cost about 2x a plain step on SMALL.
- Extraction counts on low-entropy fields (phone numbers) are mostly collisions: compare with non-members.
- `inspect.getsource(f)` reads the file from disk at call time, at the line numbers recorded when the module was
  imported. Editing a module while a long job that imported it is running makes every later `fingerprint` over its
  source differ from a fresh process's: a cached result lands under a stem nobody will ask for (ch. 15, one result
  recomputed). Do not edit a module a running job has imported.
- Clipping the batch's mean gradient (lab.dp `where="batch"`) is invisible to an average-case membership audit on
  ordinary records (AUC 0.569 against 0.540, bound 0): it improves utility and leaves the accountant unchanged. Only a
  worst-case audit catches it: a crafted line with a large gradient, one DP-SGD step late in training, 500 trials per
  side (ch. 15 s08: eps >= 4.21 against 1.23).
- A one-run canary audit with eight-digit codes in an ordinary sentence shows only eps >= 0.97 on a model with no
  privacy at all: canaries must be designed to be memorised.
- A wait loop of the form `until ! ps ... | grep -E "^ *[0-9]+ perl .*latexmk" | grep -qv grep` hung for 30 minutes
  with no latexmk visible from another shell; kill it and check by hand, or use `pgrep -f`.

## Phase C (2026-11-14)
Term links reapplied (532), fresh latexmk 0/0/0, 320 pp; `tools/gates.sh book safeguards`: every chapter gate GREEN,
book RED only from other books' SHADOWS. `tools/test_code.sh safeguards`: 15 directories green, 722 tests passed;
205 listings, 175 steps, 177 outputs, 1314 chart CSVs, 0 problems; RED only from six SHADOWS in agents/,
language-models/ and alignment/ (new: `code/alignment/16-automated-alignment-research/steps/agent.py`).
`tools/figdata.sh safeguards`: exit 0, no diff. FIGCHECK covers every figure. Forward references: only ch. 1's overview
points forward inside the book.
- Send-back 2026-11-14: Fig. 3.2 caption reworded from classes.csv (adversarial training cuts four bars, encoded is
  zero throughout; noise training also cuts transferred and leaves reworded unchanged); "both one-query classes" in
  the next paragraph became "both of those". Rebuilt 0/0/0, ch. 3 gates GREEN.
- 2026-11-14 15:20: closed by the main session (verified, not read in full): fresh build 0/0/0, gate GREEN, test_code GREEN under the 4 GB cap, Fig. 3.2 send-back fixed.
