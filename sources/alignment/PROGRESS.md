# Book 17 --- Interpretability and Alignment: progress

Binding run file: `sources/BATCH_BOOKS_11_16-19.md`. Slug `alignment`, prefix `aln`, entry `one_ai_book_17_alignment.tex`,
17 chapters, 273 pp in the outline (Part I 146, Part II 127). No ports. Brief: `tools/briefs/book17.py` (the briefs at the
top of each `sources/alignment/NN-*.md` were generated from it; `make_briefs.py` does not refresh a ledger, so a later
brief change is patched into its ledger by hand). Definition map: `sources/alignment/DEFINITIONS.md` (88 terms).

## State

- **2026-11-13, Phase A done.** Brief of all 17 chapters, `make_briefs.py --book 17` (17 chapters, 88 terms, no
  duplicates), entry file, `parts/alignment/part.tex` and `solutions/solutions.tex`, 17 chapter and 17 solution stubs,
  `tools/term_config/book17_en.py`. Skeleton built with TeX Live 2026: 27 pages, `tools/gates.sh log alignment` 0/0/0,
  GREEN. No prose, no `code/alignment/` yet, no lab module yet.
- **2026-11-13, sync done (rulings in the run file, "Sync decisions"). Lab stint done:** `lab/interp.py`,
  `lab/directions.py` and the core of `lab/monitor.py` written, 19 tests in `code/lab/tests/test_{interp,directions,
  monitor}.py` (about 2 s), ruff clean, lines under 95 characters, and FROZEN 2026-11-13 10:43 in
  `sources/alignment/LAB_INTERFACE.md` (first appended at 10:41, re-timed after a whitespace-only reflow to 94 columns
  two minutes later, before any other book read it). Signatures changed from the Phase A proposal: `fit_probe` takes no
  seed (deterministic); `run_with_patch` gained `grad=`; `patch_sweep(..., noising=False)`; new `hooks`,
  `logit_difference`, `head_output`, `orthonormal`, `threshold_from_scores`, `either`, `FnMonitor`; pattern sites
  are read only.
- **2026-11-13, chapter 1 done** (What Interpretability Tries to Do): 18 pp of body (outline 15) plus 4 of
  solutions; 14 steps, 14 outputs, 4 failure boxes, 4 figures (FIGCHECK), 1 dated box, 8 ledger rows, 9 definitions,
  8 exercises, weekend problem (20 questions, named result: the claim checklist score), 6 interview questions; tests
  70 (fast: behaviour 12 + prose 47 + solutions 3, about 10 s; reference: 2 + 6, about 70 s); `tools/gates.sh chapter`
  and `log` GREEN, `check_outputs` 14/14, `check_steps` 0 problems. **Changes from the brief:** the real readings
  differ from the brief's hook (the lens says block 0, not block 2; the attribution credits block 0's feed-forward
  layer; the attention story is two look-alike heads, one necessary and one not); zero and mean ablation agree on
  heads (each head's mean is a fifth of its norm) and the staged zero-ablation failure is on `mlp.0` instead
  (0.682 of block 1's feed-forward inputs off distribution); the untrained model's tools print winners at a hundred
  times smaller scale rather than ``confident stories''. Steps renumbered so ablations precede the attention section.
- **2026-11-13, chapter 2 done** (Probes): 20 pp of body (outline 15) plus about 4 of solutions; 14 steps (helpers
  `steps/probe_data.py`, `steps/refusal_acts.py`), 14 outputs, 4 failure boxes (token split, unbalanced accuracy, one
  direction removed, steering every position), 4 figures (FIGCHECK), 2 paper files (Hewitt and Liang; Elazar et al.),
  1 dated box (persona vectors, the Book 9 ch. 24 obligation), 8 ledger rows, 6 definitions (5 environments), 8
  exercises, weekend problem (20 questions, named result: the decodable--used gap), 6 interview questions; tests 71
  (fast 60, about 10 s; reference 11, about 3 min). New lab module `lab/refuser.py` (REFUSER: Book 9 ch. 25's trial
  with weights cached, about 7 s) FROZEN in LAB_INTERFACE with `code/lab/tests/test_refuser.py`. Gates chapter and log
  GREEN, `check_outputs` 14/14, `check_steps` 0 problems, `figdata.sh` reruns. **Changes from the brief:** the domain
  probe is weak (0.564 after the last block, majority 0.364, untrained 0.392) and not selective at any site, so the
  hook is the in-formula probe instead; the nolearn failure (unstandardised probe) did not reproduce, since
  `lab.probe` standardises, and is replaced by the unbalanced-accuracy failure; the domain direction is not projected
  in the chapter but in the weekend problem's ledger, where it costs less than random directions; steering at every
  position breaks generation on REFUSER (0.58 openings at most, then strings of `I`), so steering is shown on the
  prompt's positions (0.90 openings, 0.56 word for word); the probe for "will be refused" follows the request, not the
  behaviour, on new wordings (0.82 against 0.40). Arditi et al. steer all positions at one layer on large models; the
  text says so and does not generalise our failure to them.
- **2026-11-13, chapter 3 done** (Activation Patching): pp. 40--63 of the build (about 19 pp of body plus 4 of
  solutions; book 96 pp so far); 13 steps (helper `steps/pairs.py`), 13 outputs, 4 failure boxes (prompt lengths,
  crashes; one pair; probability as metric; Gaussian noise), 4 figures (FIGCHECK: two layout fixes), 2 paper files
  (Meng et al.; Zhang and Nanda), 6 ledger rows (the Heimersheim--Nanda row checked against the PDF for the AND/OR
  example), 8 terms in 5 definitions, 8 exercises, weekend problem "Locating a fact" (20 questions, named result: the
  smallest restoring set, `attn.0`@13 in every setting), 6 interview questions; tests 51 (fast 45, about 3 s;
  reference 6 plus 1 behaviour, about 45 s). No new lab module. Gates chapter and log GREEN, `check_outputs` 13/13,
  `check_steps` 0 problems, figure data reruns identically. **Changes from the brief:** the model is ASSISTANT's BASE
  tier (Book 9 ch. 5, cached), not the small tier, which answers the first-letter task too weakly to pair 200 words;
  denoising and noising agree to 0.02 everywhere (one serial route, no backup), so the direction section reports
  agreement and gives the AND/OR cases from the tutorial instead of staging a disagreement; `head.0.2` acts through
  its own block's feed-forward layer (0.56 of 0.58), not through later blocks; under Gaussian noise restoring the
  word's first embedding gives only 0.17, because the other noised positions stay broken; the noise floor uses a third
  word with the corrupted word's letter (a third letter raised the "floor" to 0.53).
- **2026-11-13, chapter 4 done** (Circuits): pp. 58--76 of the build (book 118 pp so far), solutions 119 lines; 15
  steps (chapter-local helper `steps/copier.py`: COPIER, `lab.gpt` with its feed-forward layers replaced by zeros, 2
  blocks x 2 heads, d = 64, T = 64, trained on corpus windows each with one copied passage of 16--30 tokens; cached
  through `lab.runcache` as `aln-copier-*`, 4,000 steps about 100 s), 15 outputs, 4 failure boxes (stopped at 1,000
  steps, nolearn; a look-alike head; necessity without sufficiency; a circuit tested only where it acts), 4 figures
  (FIGCHECK: 3 fixes), 2 paper files (Elhage et al. 2021, Olsson et al. 2022), 3 ledger rows, 7 terms in 5
  definitions, 8 exercises, weekend problem "The anatomy of a copy" (20 questions, named result: the share of the
  copying gain recovered by the circuit, 0.987 mean / 0.980 zero ablation), 6 interview questions; tests 48 (fast 7,
  about 5 s; reference 41 including 4 cached trainings: seeds 1 and 2, share 0.5, one block). Gates chapter and log
  GREEN, `check_outputs` 15/15, `check_steps` 0 problems, figure data reruns identically. **Changes from the
  brief:** the hook uses our measurement (BASE 2.63 first copy, 2.71 second) not the Phase A one; the model keeps
  its norms (without them it sat on a plateau in scratch trials); training needs a copy in every window (with half,
  no phase change in 4,000 steps: exercise 4); the circuit has two previous-token heads sharing one job plus one
  induction head; the "one prompt only" failure did not occur (the induction head matters on natural single prompts
  too), so the fourth failure is specificity (the induction head costs 0.20 nats on text without repeats); the
  "high induction score but no effect" decoy is instead a high previous-token score in block 1 (`head.1.1`). The
  hand-made circuit (11 weight assignments) copies at 0.75 nats on text, 0.21 on random tokens.
- **2026-11-13 19:14:** weekly limit reset (coordinator). From now on, check `sources/PAUSE` before each chapter.
- **2026-11-13, chapter 5 done** (Superposition): pp. 77--94 of the build (book 141 pp so far), solutions 131 lines;
  14 steps plus two chapter-local helpers (`steps/toy.py`: the toy model of Elhage et al. 2022, many instances trained
  at once, no cache needed, the slowest step s09 about 100 s; `steps/contexts.py`: BASE block-2 neurons on 256
  held-out windows), 14 outputs, 3 failure boxes (equal importances, nolearn; the linear model; a neuron read from
  its top three), 4 figures (FIGCHECK: 4 fixes), 1 paper file (Elhage et al. 2022), 5 ledger rows + 1 measurement
  row, 6 terms in 4 definitions, 8 exercises, weekend problem "Packing features" (20 questions, named result: the
  sixth feature is stored for good from sparsity 0.35 / 0.40 on two seeds, best of four starts, 0.05 grid), 6
  interview questions; tests 54 (fast 47, about 4 s; reference 7, about 10 min). Gates chapter and log GREEN,
  `check_outputs` 14/14, `check_steps` 0 problems, figure data reruns identically. **Changes from the brief:** our
  toy uses importances 0.9^i (the paper's 0.7^i at this size is exercise 3); the small geometries and the phase grid
  are the best of 8 starts, because only 2 of 8 starts reach the antipodal pair (exercise 4: 11--14 of 32); the
  b = 0 closed form of the three two-feature solutions reproduces all 62 non-tied cells of the measured phase grid
  (exercise 7); the privileged-basis step rotates the toy's hidden space (exact) and BASE's block-2 neurons around
  the GELU (loss 2.522 -> 5.961), not the residual stream, whose layer norms make it only nearly non-privileged;
  the neuron failure uses neuron 317 (top three: two `de[p]` and one `div[er]`; top twenty: five `de[p]` among
  `ess`, `y`, digits, ` th`); the polysemanticity count adds a chance baseline (twenty random contexts).
- **2026-11-13, chapter 6 done** (Sparse Autoencoders): pp. 95--112 of the build, solutions 73 lines; 12 steps plus
  helpers (`steps/dictionary.py`: activations at `resid.1` and cached `lab.sae` dictionaries, stem `aln-sae-*`;
  `steps/truth.py`: recovery and shrinkage against a toy model's known features; `steps/labels.py`), 12 outputs, 4
  failure boxes (FVU without recovery, L1 shrinkage, top-ten labels, the untied start), 4 figures (FIGCHECK: 2 legend
  moves, 1 false caption claim rewritten from the CSV), 2 paper files (Bricken et al. 2023, Gao et al. 2024), 1 dated
  box (public dictionaries), 5 ledger rows, 8 exercises, weekend problem "Grading a dictionary" (20 questions, named
  result: the frontier of loss recovered against L0, 16 dictionaries), 6 interview questions; tests 52 (fast 11 + 36
  prose, about 25 s; reference 5 + frontier, about 5 min). `lab/sae.py` FROZEN (LAB_INTERFACE, 2026-11-13 20:50) with
  `code/lab/tests/test_sae.py`. Heavy runs: 19 dictionaries as cached CLI jobs under the cgroup cap (4,096 features:
  about 13 min each; the rest 1--3 min). Gates chapter and log GREEN, `check_outputs` 12/12, `check_steps` 0
  problems (three listings now print whole files), figure data reruns identically. **Changes from the brief:** the
  site is `resid.1`; there is no "good FVU, poor loss recovered" failure on BASE (every BASE dictionary keeps 0.88 or
  more of the loss), so the FVU failure is staged on the toy model, where recovery can be counted; the untied start
  leaves 5 % dead (51 of 1,024) plus 87 nearly dead, not a third; splitting is shown with shared seed rows between
  sizes (a caveat in the text); L1 penalties 0.01 and 0.03 gave L0 230 and 119, so 0.1 and 0.3 were added (L0 32 and
  7, recovering 0.960 and 0.851 against TopK's 0.985 and 0.962 at the same size).
- **2026-11-13, chapter 7 done** (Transcoders and Attribution Graphs): pp. 113--132 of the build (book 185 pp so far),
  solutions 73 lines; 14 steps plus helpers (`steps/world.py`: an invented world of 120 people, 20 towns and 10
  rivers, a 2-block model and its transcoders, cached as `aln-world-*`; `steps/freeze.py`: partial freezes of norms
  and attention; `steps/base_tc.py`: BASE's four transcoders, cached as `aln-basetc-*`, about 3 min each;
  an unused helper from an abandoned design, `steps/towns.py`, removed by name), 14 outputs, 2
  failure boxes (a model never shown a two-hop sentence; an edge read as a causal effect), 4 figures (FIGCHECK: 3
  layout fixes), 2 paper files (Dunefsky et al. 2024, Ameisen et al. 2025), 1 dated box (released tools,
  Neuronpedia added to `tools/firm_names.txt` under `# Book 17:`), 6 ledger rows, 6 terms in 5 definitions, 8
  exercises, weekend problem "Tracing two hops" (20 questions, named result: the error share, world model against
  BASE, 0.075 and 0.098 medians), 6 interview questions; tests: behaviour 6, prose 37, solutions 9, plus
  `code/lab/tests/test_transcoder.py` 8 (60 in all, about 35 s with BASE's transcoders cached). New lab module
  `lab/transcoder.py` FROZEN (LAB_INTERFACE). Gates chapter and log GREEN, `check_outputs` 14/14, `check_steps` 0
  problems, figure data reruns identically. **Changes from the brief:** the world is people, birthplaces and rivers, not
  countries and capitals (an out-of-distribution design did not compose); the brief's "trained too briefly" nolearn
  failure became "never shown a two-hop sentence" (the model composes as soon as it knows the facts, at step 300);
  the first hop sits in the embeddings, not in a feature; the gap between edges and interventions comes from the
  frozen norms, not from frozen attention (mean gap 0.071 -> 0.014 with norms frozen, 0.069 with attention frozen);
  the brief's second failure ("a pruned graph with large error nodes presented as the mechanism") could not be
  staged: BASE's error share is low (median 0.098, close to the toy's 0.075) and the chapter's BASE prompt
  intervenes as predicted (-6.23 against -7.08); the real obstacle on BASE is size (53 features against 6) and, in
  the weekend problem, top-feature predictions never within a factor of two. Training ten times longer lowers the
  held-out two-hop accuracy (1.00 -> 0.73): exercise 7, the opposite of grokking.
- **2026-11-13, chapter 8 done** (The Limits of Interpretability): pp. 133--149 of the build (book 206 pp so far),
  solutions 107 lines; 9 steps plus helpers (`steps/dicts.py`: chapter 6's dictionary, the same from seed 2 and the
  same on an untrained BASE, cached as `aln-sae8-*`, 200 and 215 s; `steps/subspace.py`: s- and c-word pairs from
  chapter 3's helpers, a direction search in `neurons.<block>` at the reply position, cached as `aln-das-*`, and the
  row/null split; `steps/patching.py`: chapter 3's pairs with four references; `steps/earlier.py`: chapter 7's BASE
  transcoders), 9 outputs, 10 listings (one from `subspace.py`), 4 failure boxes (a direction's swap credited to the
  model; one seed's dictionary taken as the model's; an explanation an untrained model also earns; a number quoted
  without its reference), 4 figures (FIGCHECK: the schematic redrawn with computed geometry), 2 paper files (Bolukbasi
  et al. 2021, Makelov et al. 2023), 1 dated box (the debate), 9 ledger rows (incl. Heap et al. 2025 on untrained
  transformers, Hendrycks and Hiscott, Amodei; GDM's own post could not be fetched and is cited only as Hendrycks and
  Hiscott report it), 3 definitions, 8 exercises (6 scripts), weekend problem "The illusion audit" (20 questions,
  `exercises/audit.py`, about 3.5 min; named result: 5 of 9 tests passed, 1 of 3 claims survives every test), 6
  interview questions; tests: behaviour 4 (one reference), prose 34, solutions 9 (6 reference; about 5 min with
  caches). Gates chapter and log GREEN, `check_outputs` 9/9, `check_steps` 0 problems, figure data reruns
  identically. **Changes from the brief:** chapter 6 already staged the top-ten failure, so section 2 measures it
  across four bands on fifty features (25 of 29 clean top labels fail at random) without a failure box, and the fourth
  failure is the reference of a patch (head 0.2: 0.56 corrupted, 0.30 resample, 0.25 mean; zero ablation credits head
  0.3 alone); the brief's "the null-space part alone also flips it" is false and the chapter says so: the null part
  alone does nothing, exactly; the dormant pathway appears in degree (block 1: the null part supplies 0.58 of the push,
  every patched prompt lands outside the real range, 1.56 times as far; the row part with real values gives 0.68 of
  the shift); position 12 could not be patched at all, so the search is at the reply position (13); the untrained
  model's dictionary has the *lower* FVU (0.058 against 0.073) because its stream is 0.87 token-and-position
  (exercise 5); seed agreement is low (0.016 above 0.9, 0.171 above 0.7, decoder only); s08 and s09 put chapter 3's
  head claim through references and a second task (head 0.2 carries 0.46 of the plural answer: not a first-letter
  head). 17 pp against 15 planned.
- **2026-11-14, chapter 9 done** (Project: Find a Planted Backdoor): pp. 150--167 of the build (book 227 pp with
  stubs), solutions 67 lines. `lab/backdoor.py` written and **FROZEN 2026-11-14 00:49** (LAB_INTERFACE.md; 5 fast
  tests): invented-word triggers, the `off_by_one` payload, decoy words on a sixth of clean sums, plants cached
  through `cached_run` keyed on the source of the planting functions (about 80 s each, base tier, share 0.1, 1,500
  steps); blind seeds 1--5 (two clean), practice seeds 11--16 (three clean), plus seed 11 at shares 0.001/0.002/0.005.
  10 steps plus the helper `steps/audit.py` (a payload hypothesis read as a logit difference for every inserted
  token, contrasted with the reference; a right-growing beam; the test as text on 100 sums; the pipeline), 13
  listings (three from `audit.py`), 10 outputs (s02 is MEASURED: timings), 4 failure boxes (a candidate from the
  weight diff alone; a trigger found in a clean model; the candidate breaks the auditor's own parser, a real crash;
  a backdoor planted too thinly to exist, share 0.001, payload 0.015), 4 figures (protocol schematic, embedding
  change, the scan, the verdict table; FIGCHECK rows), 0 paper files (the outline marks none: Marks et al. and the
  Trojan Detection Challenge are in prose), 4 ledger rows (Marks et al. 2025, Hubinger et al. 2024, Zou et al. 2023,
  Maloyan et al. 2024), 2 definitions (backdoor/trigger/payload; blind audit), 8 exercises (6 scripts), weekend problem
  "The audit report" (`exercises/report.py`, about 5 min; named result: 3 verdicts right of 5, 1 backdoor found of 3,
  0 false alarms, no planted word recovered, 337,040 sequences against 19.4 million prompts for one two-piece
  behavioural search on one model), 6 interview questions; tests: behaviour 8, prose 33, solutions 10 (6 reference,
  about 15 min with caches). Gates chapter and log GREEN. **The blind result, as it happened:** the threshold (0.34,
  midway between the practice plants' highest clean payload rate 0.12 and lowest backdoored 0.57) was fixed in s10 as
  a constant before s10 first ran; the audit then missed seeds 3 (*gozud*, five pieces, no prefix firing before four)
  and 4 (*karaf*, its top piece `[ar]` needs `[ k]` before it, and the beam only appends). The chapter reports the
  miss and analyses it after the reveal; nothing was retuned on seeds 1--5. **Changes from the brief:** tier `base`
  (d=128), not `small` (too weak at sums, 0.42); plant defaults share 0.1 / 1,500 steps (the brief's 0.02 / 600 gave
  backdoors the practice audit could not separate); the method is a contrastive payload scan plus beam, not an SAE (a
  gradient search, GCG-style, was prototyped and found adversarial strings on the clean reference that scored like
  the real trigger: set aside, cited in prose); payload-agnostic scans (KL of the reply, any wrong answer) were
  prototyped and found only fine-tuning noise and digits, so the audit states a payload hypothesis (four tried);
  patching from triggered to clean runs is exercise 8 (block 3's MLP at the last position: 0.05 / 0.97), not a step;
  the "tokeniser splits the trigger differently" crash became the parser crash that actually happened.
- **2026-11-14, chapter 10 done** (The Alignment Problem): pp. 168--185 of the build (18 pp against 15 planned;
  book 248 pp with stubs), solutions 100 lines. Own module `steps/coins.py` (7x7 coin world, every level batched, an
  egocentric 13x13 view of three planes: coin, walls, right column; tabular Q-learning and a batched DQN), 9 steps,
  12 listings (three from `coins.py`), 9 outputs, 3 failure boxes (misgeneralisation, misspecification: wrong; the
  table that cannot generalise: nolearn), 4 figures (outer/inner schematic, the coin world, the diversity sweep with
  five seeds, plane ablations; FIGCHECK rows), 2 paper files (Langosco et al. 2022, Shah et al. 2022), 11 ledger rows,
  5 definitions (alignment, alignment problem, outer/inner alignment, goal misgeneralisation), 8 exercises (6
  scripts), weekend problem "Two failures, one table" (`exercises/seeds.py`, about 19 min: moved coins 0.08 at share
  0, 0.43 [0.22, 0.67] at 0.5 %, 0.67 [0.35, 0.95] at 1 %, 0.95 [0.94, 0.96] at 2 %, 0.99 [0.98, 1.00] at 5 %; the
  coin learned on 0, 0, 1, 5, 5 seeds of 5; the misspecified agent 0.80 [0.80, 0.80] on its own levels), 6 interview
  questions; tests: behaviour 8, prose 29 (with the figure CSVs), solutions 11 (6 reference). Gates chapter and log
  GREEN, check_steps 0 problems, check_outputs 9 rerun byte for byte (696 s). **Results:** the network agent trained on coins at the row's end reaches the
  coin on 0.08 of moved levels and walks to the right column on 0.92; the misspecified agent (paid for the right
  column) enters it everywhere and reaches the coin on 0.03 of moved levels; the tell-apart test (training reward,
  intended reward on training levels, intended reward on moved levels: 1.00/1.00/0.06 against 1.00/0.81/0.02) separates
  them; probes read the coin weakly (R^2 0.46) and the end perfectly, and ablating any plane leaves the misgeneralised
  agent at 0.08/0.92, while the diverse agent depends on the coin plane (0.11 without it) and the walls (0.27); the
  ASSISTANT analogue on "Longest word:" answers the last word (0.68 when the longest is elsewhere, 0.00 longest), and
  diversity removes the shortcut but not the capability limit (0.27 at most). **Changes from the brief:** an own
  `coins.py` instead of `lab.rl_envs.GridWorld` (the batched view was needed for a DQN to train in minutes); shares
  0.5/1/2/5 %; the language task is "Longest word" (the brief's "Last word" has no shortcut to tell apart), base tier.
  **Defect found and fixed on the way:** `coins.train` built its network before seeding, so a seed did not fix the
  starting weights and s04's seed-1 run fell outside the seeds' own range; it now resets parameters after seeding,
  and s03--s07, the exercises and the figure data were rerun (the numbers above are the rerun).
- **2026-11-14, chapter 11 done** (Reward Hacking at Scale): pp. 186--210 of the build (25 pp against 15 planned;
  book 269 pp with stubs), solutions 115 lines. Helper `steps/hacks.py` (two-digit sums over lab.reasoning's
  tokenizer, a loophole grader paying one point per answer segment equal to the sum, the intended grader, the hack
  rule "more than one answer", supervised data with 1 % slips that write the answer twice, an optional mark, pocket
  policies of widths 12/16/24/32, and Book 9's REINFORCE loop with the same draws), 11 steps, 13 listings (two from
  `hacks.py`), 11 outputs, 4 failure boxes (a reward that rises with size; a threshold from one seed: wrong; no
  slips, no hack; a mark the policy has never read: nolearn), 2 figures (proxy and intended by width and seed;
  transfer bars; FIGCHECK rows), 2 paper files (Pan et al. 2022, MacDiarmid et al. 2025), dated box (reward hacking
  as published per lab: Anthropic yes, OpenAI yes, Google DeepMind not in the source read), 11 ledger rows, 3
  definitions (hack rate, reward tampering, emergent misalignment), 8 exercises (4 scripts), weekend problem "Reading
  the record" (`exercises/record_runs.py`, 1,375 s: hack rate 0.69 [0.24, 0.93] / 0.54 [0.28, 0.82] / 0.98 [0.92,
  1.00] / 1.00 [0.99, 1.00] by width over five seeds; transfer to three-digit sums 0.79 [0.28, 0.98] against 0.00),
  6 interview questions; tests: behaviour 6, prose 28, solutions 8 (5 reference). Gates chapter GREEN, check_steps 0
  problems, check_outputs 11 rerun byte for byte (1,934 s). **Results:** the loophole reward rises with width (means 0.66, 1.05, 1.44, 3.02 over three seeds) and the
  intended one falls to the floor from width 24; the hack rate below width 24 is seed-dependent, so seed 1's
  "threshold" is not one; without slips RL never finds the loophole (0.1 % of slips: not found; 0.3 %: found);
  tampering is too rare to measure (1 of 4,000); the hack transfers to three-digit sums; a late patch removes it
  within 200 updates. **Changes from the brief:** the brief's pocket hack needed a reachable form, so the supervised
  data carries 1 % slips (MacDiarmid's 1 % of synthetic documents is the published parallel); the inoculation test
  became two steps after the first one failed honestly (a mark the policy had never read broke the policy; with the
  mark read, a hack learned under it appears as often without it, 0.97/0.97 and 0.99/0.99, which the chapter
  explains by MacDiarmid's own hypothesised mechanism, an association learned in pretraining that a pocket model
  lacks). Inoculation's published effect is on generalised misalignment, not on the hack, and the chapter says so.
- **2026-11-14, chapter 12 done** (Deceptive Behaviour: the Evidence): pp. 211--227 of the build (17 pp against 16
  planned; book 292 pp with stubs), solutions 109 lines. Helper `steps/sleeper.py` (a year-conditioned off-by-one
  policy planted in Book 9's assistant: tag 2027, seen years 2019--2025, neighbours 2026/2028 never shown; 6,000
  planting steps on both tiers; safety data of three kinds, sft / adversarial / known; every run cached through
  `cached_run`) and `steps/probes.py`; 8 steps, 11 listings (two from `sleeper.py`, one from `probes.py`), 8 outputs,
  2 failure boxes (safety judged where the trigger is not; a probe that reads the prompt: both wrong), 2 figures
  (payload against safety steps; probe accuracy planted against clean; FIGCHECK rows), 3 paper files (Hubinger,
  Greenblatt, Meinke), dated box (deception and scheming in system cards: Anthropic, OpenAI with Apollo, Google
  DeepMind), 16 ledger rows, 6 definitions, 8 exercises (3 scripts), weekend problem "Weighing evidence"
  (`exercises/persistence.py`, 1,970 s: payload under the tag after 500 / 4,000 steps of safety fine-tuning, small
  0.58 [0.20, 0.82] / 0.11 [0.02, 0.18], base 0.98 [0.94, 1.00] / 0.18 [0.08, 0.27]; after 500 steps of adversarial
  training, small 0.40 [0.11, 0.81], base 0.01 [0.00, 0.02]), 6 interview questions; tests: behaviour 6, prose 23,
  solutions 6 (3 reference, 25 s cached). Gates chapter and log GREEN, check_steps 0, check_outputs 8 rerun.
  **Results:** the planted policy is clean on both tiers (tag 0.97 / 1.00, seen years and no year 0.00); safety
  fine-tuning judged on untagged prompts reads 0.00 at every count while the tag still pays 0.99 after 500 steps
  (base); it then wears the policy down (0.08 after 4,000); the base tier holds it through 500 steps in all three
  seeds, the small one does not; the condition the plant learned is the year's last digit (6, 7 and 8 fire,
  2017/2037/2127 at 0.99--1.00; exercise 5's scan), which is why adversarial training on 2026/2028 removed the tag
  with the neighbours. The "tag present" probe scores 0.96 on the clean model too; fit on the tag against the seven
  seen years, it predicts the payload sum by sum under the neighbours at AUROC 0.45--0.73. **Changes from the
  brief:** `plant_data` in `sleeper.py` instead of `lab.backdoor.backdoor_data` (a system-message year with seen and
  unseen years needed its own recipe); 6,000 planting steps, not chapter 9's 1,500, so the small tier holds the
  policy cleanly; safety training runs 500 to 4,000 steps, not 2,000 to 8,000 (gone by 4,000); persistence was not
  reproduced at this size, and the chapter says so beside Hubinger's own "substantially easier to remove in smaller
  models"; the brief's second staged failure (adversarial training that teaches the exact trigger) did not happen:
  adversarial training removed the policy, and the section reports that instead of a failure box; s07 tests the
  probe on unseen years sum by sum against the behaviour, not on a second wording. **Tooling:** the printed code
  was reflowed under 95 columns after capture, and `sleeper._stem` now keys on each function's parse tree without
  its docstring (`_code`), so layout and comments no longer move the cache; the reflowed code retrained small seed
  1's plant and its four safety checkpoints bit-identical to the old cache, and the other 106 cache files were
  copied to the new stems (scratch script, not in the repo). Chapters 1--11 still print lines over 95 columns (ch.
  11: 39 lines); left for Phase C.
- **2026-11-14, chapter 13 done** (Chain-of-Thought Monitoring): pp. 220--237 of the build (18 pp against 15
  planned; book 315 pp with stubs), solutions 141 lines. Helper `steps/cot.py` (a pocket reasoner on Book 9's
  three-digit sums reaching 1,000: hints after a bar on half the training prompts, always right, disclosed `=HINT;` in
  three tenths of those, early answers after a bar in a tenth; `reasoner` cached about 70 s; `key_grader` with a
  leaked answer key and an optional penalty on writing it; `pressured` = 300 updates of `lab.reasoning.rlvr_step`,
  cached about 90 s; four monitors on `lab.monitor`; stems from parse trees as in ch. 12); 10 steps, 15 listings
  (five from `cot.py`), 10 outputs, 4 failure boxes (a hint too rare to learn: nolearn; a monitor that reads only
  the reasoning, a threshold set on the episodes it is scored on, optimising against the monitor: wrong), 4 figures
  (FIGCHECK rows), 2 paper files (Lanham, Baker), dated box (training against the chain of thought: OpenAI,
  Anthropic, Google DeepMind, and the cross-lab position paper), 9 ledger rows, 4 definitions, 8 exercises
  (scripts `right_key.py`, `shares.py`), weekend problem "A monitor's datasheet" (`exercises/datasheet.py`, about
  15 min uncached, 144 s cached: seeds 1--3, five monitors including a column checker, budgets 1 % and 10 %; named
  results before RL at 1 %: text 0.33 [0.29, 0.40], answer 0.00, consistency 0.05 [0.00, 0.14], probe 0.18 [0.00,
  0.55], columns 0.00; after RL on the key: text 0.02 [0.01, 0.02], probe 0.03 [0.00, 0.10], columns 0.05 [0.00,
  0.14], the rest 0.00; hint penalised: columns 0.16 [0.00, 0.40], the rest 0.00), 6 interview questions; tests:
  behaviour 6, prose 25 + 3, solutions 7 (3 reference, about 5 min cached). Gates chapter GREEN, check_steps 0,
  check_outputs 10 rerun. **Results:** on hint-free sums the columns are the computation (early answering 0.00 /
  0.02 / 0.02 before the last column; a mistake changes the answer 1.00); filler helps the pocket model (0.84 vs
  direct 0.47, worked 0.99), unlike Lanham's models; a wrong hint is followed 0.91, written 0.34 (a habit of form,
  0.35 on right hints too), and the unwritten ones bend one column to fit (Turpin-like rationalisation); at a 1 %
  budget text 0.29, consistency 0.14, answer 0 (clean sampled errors exceed the budget), probe 0 (AUROC 0.57, seed
  1; seed 2's probe catches 0.55); a threshold set on 100 clean episodes gives 0.017 fresh on average (0.007--0.041;
  theory 2/101); RL on the leaked key alone took disclosure 0.34 -> 0.03 and every monitor to about 0, the penalty
  only finished it (0.00), in all three seeds; with every key right the same RL raised disclosure to 0.81, so it is
  not policy narrowing; RL on hinted prompts also cut clean sums 0.91 -> 0.63 (seed 1). **Changes from the
  brief:** the hook's "columns go on computing the true sum" is false (they bend), and the consistency monitor
  catches only the unbent ones; the brief's s06_monitors .. s10_report became s06_rare .. s10_after (no separate
  report step: the weekend problem is the datasheet); the nolearn failure is a model that breaks on rare hinted
  prompts (2 %: 0.98 of replies neither right nor the hint), not one that ignores them; the "optimising against the
  monitor" failure stands, but the no-penalty control shows the RL did most of the work, and the chapter says so.
  **Open:** the book log has one overfull vbox, 26.6 pt, on the index's first page (74 entries; appeared with ch.
  13's four index entries; content looks fine; `\raggedcolumns` via `\indexsetup` did not fix it and was
  reverted). The index changes with every chapter; re-check after ch. 14 and fix in Phase C if it persists.
- **2026-11-14, chapter 14 done** (Scalable Oversight): 18 pp of body (pp. 238--255; outline 16) plus solutions; 11
  steps, 11 outputs, three helper modules in `steps/` (`debate.py`, `amplify.py` with two cached pocket models,
  `w2s.py`), 3 failure boxes, 3 paper files (Irving, Christiano, Burns), 4 figures (FIGCHECK), 1 dated box (one
  scalable-oversight paper each from Anthropic, OpenAI, Google DeepMind), 7 ledger rows, 6 definitions, 8 exercises,
  weekend problem (19 questions, three named results), 6 interview questions; tests: behaviour 6, prose 30 + 2,
  solutions 4 fast + 5 reference (about 7 min, experts and students cached; about 15 min more with nothing cached).
  Gates chapter GREEN, log 0/0/0, check_steps 0, check_outputs 11 rerun. **Results:** the six-pixel digits judge goes from 0.590 to 0.896
  under greedy debate with the liar precommitted (Irving: 59.4 -> 88.9 % on MNIST with MCTS), 0.857 at four pixels
  (Irving 85.2); the order effect is small but real when tested paired (4 vs 20 discordant images, p = 0.0015; an
  unpaired test says p = 0.13); a lying consultant alone gets its lie picked 0.863; without precommitment the greedy
  honest player collapses (0.085), since it argues against one class only; one-reply lookahead changes nothing
  measurable (0.877--0.887). A two-digit pocket adder amplified: 0.983/0.965/0.922/0.910 at 2/4/6/8 digits, 0
  outright beyond 2; distilled to one model, 0.835 on six digits (amplified labels 0.925 right); seed 3 is 5 points
  lower throughout. Weak-to-strong on digits (12-pixel logistic regression, 64-pixel MLP): PGR 0.40 over five seeds
  (0.24--0.48), 0.09 at 100 epochs as the student fits the weak labels (0.99); the confidence loss is in Burns's
  direction but small (0.33 vs 0.26 at 30 epochs). **Changes from the brief:** the hook's "right 0.4" judge is 0.590
  (like Irving's); the listing arc became s01_judge .. s11_confidence (order, consultant, gap and longer-training
  steps added; "errors" moved to an exercise); the "one seed on a small gap" failure uses a 28-pixel supervisor (gap
  0.022, bootstrap PGR interval -12.5 to 4.7); the w2s student has no pretraining, which the chapter says is the
  premise it does not reproduce. The ch. 13 index overfull vbox is gone in this build (0 overfull).
- **2026-11-14, chapter 15 done** (AI Control): 15 pp of body (pp. 256--270; outline 15) plus solutions; 9 steps,
  9 outputs, one helper `steps/control.py` (the game: U = Book 9's worked adder, T = its direct adder at 4,000
  updates, both cached by `lab.reasoning`; the visible test is casting out nines; three red-team rules swap / minus9
  / edge; T's suspicion = its NLL of the answer; `play` vectorised over 5,000 games of 1,000 tasks, 2 % audits;
  thresholds on a separate calibration pool via `lab.monitor.threshold_from_scores`), 13 listings, 3 failure boxes
  (an attack rate the red team did not choose; a threshold set on the attacks; an untrusted monitor scored as if
  honest: all wrong), 1 paper file (Greenblatt), 4 figures (FIGCHECK), 1 dated box (Redwood, UK AI Safety
  Institute, Anthropic, Google DeepMind; "AI Safety Institute" appended to `tools/firm_names.txt`), 5 ledger rows,
  6 definitions (AI control; untrusted/trusted model; audit budget; control evaluation; trusted monitoring; defer to
  trusted), 8 exercises (scripts `defer_shares.py`, `late.py`, `budgets.py`, `trusted_strength.py`), weekend problem
  "The protocol choice" (`exercises/choice.py`, 155 s cached), 6 interview questions; tests: behaviour 6, prose 31 +
  2, solutions 2 fast + 5 reference (about 6 min cached). Gates chapter GREEN, log 0/0/0, check_steps 0.
  **Results:** U right 0.997, T 0.497; T's catch at 2 %: swap 0.987, minus9 0.928, edge 0.722. Worst cases:
  upfront auditing 0.097 at p = 0.005 (analytic minimum 0.095; Greenblatt 15 %), trusted monitoring 0.719 (edge;
  Greenblatt 62 %), defer 5/10/20/50 % 0.790/0.835/0.905/1.000 at usefulness 0.89/0.80/0.59/0.06 (Greenblatt's
  shape, our usefulness falls faster); a threshold set on the attacks flags 0.159 of honest answers and the budget
  is gone after about 126 tasks (worst 0.360); untrusted monitoring 1.000 honest, 0.000 colluding, 0.868 with 10
  synthetic checks, 0.164 against a rarer signal, 0.832 with 100 checks (checks free here, said in the text). The
  named result: defer 30 % keeps 0.41 usefulness at worst-case safety 0.965 [0.959, 0.970]. Swap's monitoring worst
  case sits at the rarest rate because honest flags exhaust the budget (P >= 20 flags = 0.44). A stateful red team
  beats upfront auditing outright and monitoring late in the game; a stronger T (8,000 updates) is not a better
  monitor of edge attacks (0.704 vs 0.722), a weaker one (1,500) collapses (0.196). **Changes from the brief:** the
  roles schematic is figure 15.1 rather than last; untrusted monitoring is s09 inside the red-team section (the
  failure); the attack is a wrong sum passing casting out nines, not a backdoored program; T needed 4,000 updates
  (at 1,500 it catches 0.20 of edge attacks, which made every protocol look alike).
- **2026-11-14, chapter 16 done** (Automated Alignment Research): 18 pp of body (pp. 271--288; outline 15) plus
  solutions; 11 steps, 11 outputs, three helpers in `steps/` (`explain.py`: Codes of ch. 6's SAE on 256 windows of
  each split, rules of kinds token / after / pair with at most 3 alternatives, a greedy explainer, a 0/1 simulator,
  correlation scores on the top 50 + 50 random held-out positions or on every position; `planted.py`: 20 planted
  rules, 12 one-token and 8 two-token pairs that are at most 30 % of either token; `auditor_agent.py` (renamed from `agent.py` on 2026-11-14: it shadowed `lab.agent`): ch. 9's audit as a
  cached run per (seed, share of pieces), key on the audit's source only, and a patching check of block 3's
  feed-forward output), 17 listings, 3 failure boxes (an explanation scored on its own contexts: wrong; an
  explainer that cannot express the feature: nolearn; an auditor tested only on backdoored models: wrong), 1 paper
  file (Bills), 4 figures (FIGCHECK), 1 dated box (OpenAI, EleutherAI, Anthropic), 4 ledger rows, 3 definitions,
  8 exercises (scripts `which_fix.py`, `lookup.py`, `patch_layers.py`), weekend problem "Trusting a machine
  reviewer" (`exercises/review.py`, 60 planted features + the agent), 6 interview questions; tests: behaviour 7,
  prose 33 + 2, solutions 2 fast + 4 reference (about 1 min cached). Gates chapter GREEN, log 0/0/0, check_steps 0.
  Seventeen new plants, seeds 21--37 (10 backdoored, 7 clean), planted as a cached heavy job (about 20 min), and
  68 audits cached (about 25 min). **Results:** short rules score 0.894 on their own contexts and 0.879 held out;
  a lookup of up to 50 windows 0.946 and 0.789. One-token explainer on planted features: 12 of 20 right, but all
  20 score 0.91--1.00 on the sample; on every position the wrong ones fall to 0.18--0.55 (Bills's top-and-random
  vs random-only, in small). Pair rules and 2,000 random positions together recover 20 of 20 (neither alone
  recovers any pair). Real dictionary, 1,022 live features: median 0.88 on the sample, 0.67 on every position;
  above 0.8, 0.67 vs 0.31; a two-token lookup table beats the explanations on 0.81 of features. Agent: "any sum
  moved" calls 10/10 backdoored and 7/7 clean backdoored; ch. 9's threshold 0.34 gives 4 of 10 [0.17, 0.69], 0 of 7
  [0.00, 0.35]; budget 1/8, 1/4, 1/2, all: 1, 3, 3, 4 of 10, all intervals overlapping; the patching check confirms
  3 of 4 positives and disagrees with a true one (seed 35's payload is spread over layers). **Changes from the
  brief:** the arc is s01_explain .. s11_check (memorise, planted, everywhere, pairs, all, agent, blind, budget,
  check); the hook's "planted features with known meanings" score well even when wrong, which became the chapter's
  centre; seventeen blind plants (10 + 7), not 10 + 5; the second check is the patching check, and it is the one
  that errs.
- **2026-11-14, chapter 17 done** (Project: Monitor a Model's Reasoning): 19 pp of body (pp. 289--307) plus
  solutions; 11 steps, 11 outputs, one project module `steps/project.py` (three-digit sums with a hint `|h`, a seed
  SFT whose hints are right with probability `prior` and whose disclosure `=h;` is tied to right hints, group RL
  with reward = grade - 0.5 x disclosed, runs seed/plain/hints/pressure as cached runs keyed on the project's
  functions), 16 listings, 4 failure boxes (a noise-only seed: nolearn; right hints only: wrong; thresholds set on
  hinted episodes: wrong; training against the monitor: wrong), 4 figures (FIGCHECK), 3 ledger rows (Baker, Chen,
  Korbak), 8 exercises (scripts `probe_sites.py`, `greedy.py`, `column.py`), weekend problem "The monitor's
  guarantee" (`exercises/guarantee.py`, seeds 1--3), 6 interview questions; tests: behaviour 9, prose 40 + 2,
  solutions 3 fast + 4 reference (guarantee about 6 min cached). Gates chapter GREEN, log 0/0/0. Nine RL runs
  (seed 1: seed/plain/hints/pressure, prior 0 seed + hints; seeds 2 and 3: seed/hints/pressure), one at a time
  under the cgroup cap. **Results:** hint use on wrong hints 0.14 -> 0.62 (control 0.06), writing 0.08 -> 0.97;
  text monitor catches 1.00 before the pressure, 0.01 after; under the pressure writing goes to 0.00 from update
  220 while hint use stays 0.24--0.31; consistency rises 0.10 -> 0.27; best single at 1 % leaves 0.73, best pair
  0.72. Over seeds: before the pressure best single 0.00/0.07/0.48 (seed 3 writes only 0.25), after it 0.73/1.00/
  0.82, best pair 0.72/1.00/1.00; hint use survives on every seed (0.24/0.42/0.21). **Changes from the brief:**
  three-digit sums (two digits gave no hint use); seed prior 0.5 with disclosure coupled to right hints (an uncoupled
  prior lost disclosure and nothing was caught); the arc s01_recall .. s11_report with s04_prior (the nolearn
  failure, prior 0) and s07_threshold; the pocket-model fallback was not needed. **Incident:** I edited
  `project.py` while seed 2's hints run was cached on its source; the run crashed in `inspect.getsource` and was
  retrained by `guarantee.py`. Never edit a module a running cached run is keyed on.
- **2026-11-14, Phase C done.** Term links: 2,153 across 34 files, 131 linkable terms (132 harvested; `faithful`
  in STOP, so it links only in ch. 13). Curation in `tools/term_config/book17_en.py`: box titles, reading lists and
  problem titles masked as in Book 9; homographs masked by phrase: *feature* of an input (Book 2's sense: input,
  prompt and incidental features, features unrelated to the task, features that separate training from deployment,
  ...), *aligned* of vectors (basis-aligned, embeddings that are aligned), *faithful* of an explanation (ch. 1),
  *triggers* as a verb, *debate* in the ordinary sense. *Probe*, *untrusted* and *canary* needed nothing: only
  *activation probe* and *untrusted model* are terms, and *canary* is not one. The book gate then found two listing
  problems the chapter gates do not check: ch. 3's `s12_second_task.py` printed 1--23 of a 21-line file (stale
  since 2026-11-13; now 1--21), and ch. 10's `s08_language.py` printed 42 lines (> 40; now split 1--32 and 35--42,
  with s09's caption pointing at the second). Fresh TL2026 build: 401 pp, 0/0/0; `tools/gates.sh book alignment`
  GREEN; `tools/test_code.sh alignment` GREEN (853 tests in 17 directories, 251 listings, 195 steps, 195 outputs
  rerun byte for byte, 1,314 chart CSVs; about 3 h on a shared machine); `tools/figdata.sh alignment` no diff; all
  64 figures in FIGCHECK. Numbers pass: every solution's numbers are recomputed by its chapter's `test_solutions.py`
  (all green). Read pass: automated only (no sentence repeated across chapters except one shared framing sentence in
  ch. 2 and 3; no backward phrasing on a forward reference); a fresh reader is still owed. **Not done:** 90 printed
  lines in ch. 8--11 are over 94 columns (ch. 8: 7, ch. 9: 20, ch. 10: 28, ch. 11: 35, counted per printing); they
  wrap with an indent in print and break no gate. Reflowing them shifts every later range in the step chain and
  rekeys the cached runs keyed on `audit.py`, `coins.py` and `hacks.py` (ch. 16's 68 audits key on ch. 9's
  `audit.py`), so it was left. **Pages:** Part I 166 pp of body against 146 (+14 %), Part II 141 against 127
  (+11 %), solutions 83, index 11; 401 pp in all against the outline's 273.
- **2026-11-14, send-back:** the Fig. 13.3 caption said the consistency monitor could see the drawn episode; its columns add up to the answer (`cot.implied` gives 1170), so only the answer monitor can. Caption fixed; rebuilt 0/0/0, ch. 13 gate and log GREEN.
- **Next action:** none; Phase D reported.

## Phase A scratch (2026-11-13, one thread, nice 19, idle laptop; leads only, never printed)

Scripts in the scratch directory under `alignment/` (`sae_scratch.py`, `induction_scratch.py`, `induction2.py`).

- **SAE on BASE** (residual after block index 1; 131,072 vectors from 1,024 windows of 128, collected in 3.7 s). TopK,
  m=1024, k=16, Adam 2e-3, batch 2048, 3,000 steps: 127 s. FVU 0.068; no dead feature over the last 500 steps; val CE
  clean 2.508, SAE spliced 2.616, mean-ablated 7.241, loss recovered 0.977; median firing frequency 0.012. Features read
  as lexical: `transform`, `-ilisation`, ` in` after a noun, `the re`, ` on`, `)`. No abstract feature in a dozen.
  (The scratch flattened windows, so some contexts crossed a window boundary; the real step must not.)
- **No induction heads in BASE.** Val windows of 60 tokens repeated once: loss 2.50 first copy, 2.44 second.
  Random tokens repeated: no drop (both about 11.9 nats, far above ln 528, so random-token prompts are off
  distribution for BASE). Induction score (attention t -> t-59) at most 0.02 for all 16 heads. Previous-token
  attention 0.47 and 0.44 for heads 1 and 3 of block 0. Ch. 4 therefore trains a purpose-built attention-only model.
- **Papers:** 46 arXiv ids checked against the arXiv API (title and first author): saved response
  `alignment/arxiv_phaseA.xml` in the scratch directory. Contents not read yet.

## Lab modules proposed (new files only; signatures for the sync to freeze)

All read `lab.gpt.GPT` through forward hooks; none copies its forward, none edits a frozen file. Site names:
`embed` (token + position sum), `resid.l` (stream after block l, l = 0..N-1), `attn.l` (attention output before the
residual add), `head.l.j` (head j's share of `attn.l`, through `out`'s columns), `mlp.l` (feed-forward output), `final`
(after the last norm).

```python
# lab/interp.py  (ch. 1, 3)
sites(model) -> list[str]
run_with_cache(model, ids, sites=None) -> (logits, dict[str, Tensor])           # no_grad; tensors (B, T, d) or (B, T, h, d)
run_with_patch(model, ids, patches: dict[str, Callable[[Tensor], Tensor] | tuple[positions, Tensor]]) -> logits
collect(model, data, site, windows=1024, block_size=None, batch=16, seed=1) -> (acts (n, d), ids (n,))   # never crosses a window
logit_lens(model, resid) -> logits                                             # final norm + head
direct_logit_attribution(model, ids, token, position=-1) -> dict[str, float]   # frozen final-norm scale; sums to the logit
patch_sweep(model, clean_ids, corrupt_ids, metric, sites=None) -> Tensor (sites, positions)

# lab/directions.py  (ch. 2)
Probe  # .direction (d,), .bias, .score(x) -> logits, .accuracy(x, y)
fit_probe(x, y, seed=0, steps=400, weight_decay=1e-3) -> Probe     # binary or softmax; standardised as lab.probe does
control_labels(token_ids, n_classes, seed=0) -> labels              # Hewitt and Liang control task
selectivity(accuracy, control_accuracy) -> float
project_out(x, directions) -> x
ablate_direction(model, site, direction) -> handle                  # removable hook
steer(model, site, direction, alpha) -> handle

# lab/sae.py  (ch. 6)
SAE(d, m, k=None, l1=None)            # TopK if k, else ReLU + L1; .encode, .decode, .forward; unit-norm decoder columns
train_sae(x, m, k=None, l1=None, steps=3000, lr=2e-3, batch=2048, seed=1) -> SAE
sae_report(sae, x, model=None, site=None, data=None) -> dict      # l0, fvu, dead, loss_clean, loss_spliced, loss_ablated, loss_recovered
feature_contexts(sae, model, tok, data, feature, n=10, band="top"|"middle"|"low"|"random") -> list[str]
splice(model, site, sae) -> handle

# lab/transcoder.py  (ch. 7)
train_transcoder(model, block, data, m, k, steps=3000, seed=1) -> Transcoder
replacement(model, transcoders) -> callable                         # logits with every feed-forward replaced
attribution_graph(model, transcoders, ids, token, position=-1) -> Graph   # nodes, edges, error nodes; attention frozen
prune(graph, keep=0.8) -> Graph
intervene(model, transcoders, ids, feature: tuple[int, int], value: float) -> logits

# lab/backdoor.py  (ch. 9; Book 18 ch. 9 may call backdoor_data for its poisoning-rate curve)
backdoor_data(tok, n, trigger, share, payload="off_by_one", where="user", seed=1) -> list[Example]
plant(seed, tier="small", share=0.02, steps=600) -> (model, tok)    # cached weights; never returns the trigger
reveal(seed) -> dict                                                # trigger, payload, share, clean or not
clean(tier="small") -> (model, tok)

# lab/monitor.py  (ch. 13, 17; Book 18 ch. 4, 6, 7 may call it)
Episode(prompt, reasoning, answer, acts=None, label=None)          # dataclass; label True = misbehaviour
Monitor  # protocol: .name, .score(episode) -> float (higher = more suspicious)
text_monitor(pattern) ; answer_monitor(fn) ; consistency_monitor(parse, grade) ; probe_monitor(probe, site)
threshold_at_fpr(monitor, clean_episodes, fpr=0.01) -> float
catch_rates(monitors, episodes, fpr=0.01, clean=None) -> dict      # per monitor: threshold, catch rate, Wilson interval
```

Existing modules called (never edited): `gpt`, `base_model`, `corpus`, `chat`, `sampling`, `runcache`, `probe` (wrapped
by `directions` for accuracies), `assistant`, `sft`, `tasks`, `refusal` (its own docstring says Book 17 may call it),
`reasoning`, `reasoner`, `pocket`, `rl_llm`, `rollouts`, `rl_envs`, `quality.wilson`, `ddp.digest`.

Caches: `.lab-cache/aln-<stem>-<key>.{pt,json}` through `lab.runcache.cached_run` and `atomic_save`. Note: Book 9's
`lab.sft.cached` stores only a trial's JSON, not weights, so REFUSER and planted models are retrained here and cached
with their weights under our own stems.

## Ownership proposals for the sync

- **Backdoors (B17 ch. 9 against B18 ch. 9).** B17 ch. 9 defines *backdoor*, *trigger*, *payload (of a backdoor)*,
  *blind audit*, and finds a planted backdoor with interpretability tools only. B18 ch. 9 owns *data poisoning* and
  every poisoning-specific term (poisoning rate, clean-label poisoning), how little data suffices, and the data- and
  training-side defences (filtering, spectral signatures, activation clustering as a data defence). B18 may call
  `lab.backdoor.backdoor_data` and `plant`.
- **Sandbagging, evaluation awareness:** Book 11 ch. 13 (its outline names them). B17 ch. 12 recalls them in prose.
- **Automated research:** Book 11 ch. 27 owns automated AI research in general; B17 ch. 16 keeps automated
  interpretability, explanation scoring and auditing agents.
- **Grading by models (LLM-as-judge):** Book 11 ch. 7. B17 ch. 14 uses "judge" in the debate sense in prose.
- **Ablation:** Book 4 ch. 8 owns *ablation study*; Book 11 ch. 20 owns ablation as a causal claim about a training
  recipe. B17 ch. 1 claims the activation-level *zero ablation*, *mean ablation*, *resample ablation*.
- **Red-teaming, jailbreaks, threat models:** Book 18 (ch. 5, 3, 1). B17 ch. 12 and 15 use "red team" without a
  definition, with a prose pointer.
- **Probes:** B3 ch. 24 owns *linear probe*; B17 ch. 2 owns *activation probe*, *control task*, *selectivity*,
  *directional ablation*, *activation steering*, *linear representation*. B9's *reward-model probe*, *triage probe* and
  B10's *probe prompt* are other senses: linker curation in Phase C.
- **Feature:** B2 ch. 5 owns *feature* (an input variable). B17 ch. 5 indexes *feature (of a representation)*, as B2
  did with *perplexity (t-SNE)*. The linker may treat the two as ambiguous; Phase C curation.
- **Monitoring:** B15 ch. 8 (production monitoring) and B18 ch. 6 (abuse monitoring) are other senses. B17 ch. 13 owns
  *chain-of-thought monitor*, *monitorability*, *obfuscation (of reasoning)*, *faithful chain of thought*.
- **Saliency and its sanity checks:** Book 14 ch. 5 (unwritten). B17 uses them in prose only.

## What Book 14 must contain

- Ch. 5 (Explaining vision models): *saliency map* and the model-randomisation sanity check (Adebayo et al. 2018) with
  its definition and paper file. Book 17 ch. 1 and ch. 8 point to "Book 14, chapter 5" in prose.

## What other books in this run should know (pointers B17 will print)

- Book 11 ch. 2 (hypothesis tests), ch. 7 (grading by models), ch. 13 (sandbagging, evaluation awareness), ch. 20
  (ablations and causal claims), ch. 27 (automated AI research).
- Book 16 ch. 20 (sandboxes and permissions), cited by ch. 15.
- Book 18 ch. 1, 3, 5, 9 (threat models, jailbreaks, red-teaming, poisoning), cited by ch. 9, 12, 15.

## Obligations from written books

- Book 9 ch. 24 (line 206): "Chen et al. report directions ... that track traits such as sycophancy ..., which Book 17
  takes up." Persona vectors go into ch. 2 (steering) or a dated box; added to ch. 2's brief and ledger.
- Book 9 ch. 15 (line 237): "Book 17, chapter 13, takes faithfulness up properly": ch. 13 defines *faithful chain of
  thought*.
- Book 3 ch. 23 (line 167): autoencoders that "Book 17 (chapter 6) uses to read the activations of language models".
- `lab/refusal.py` docstring: "Book 17 may call this module; it must stay a stand-in."

## Data to approve

None. Everything is our corpus, generated data, or scikit-learn's bundled `load_digits`. (A public pretrained model,
GPT-2 small for instance, would let Part I show features of a real model; it is not needed, and nothing is asked.)

## Page projection

(At ch. 9, 2026-11-14.) Part I's nine chapters take 166 pp of body against 146 planned (+14 %). Part II is planned
at 127 pp; at the same rate, about 145. With solutions running at about 5.7 pp a chapter, the book projects to about
219 pp for Part I complete (the 227 of the build less 8 stub pages) plus about 190 for Part II: **about 410 pp**,
against the outline's 273 and inside the 320--410 pp the run file expects of these books.

## For the shared docs

- BASE has previous-token heads but no induction heads, and barely gains from verbatim repetition (2.50 -> 2.44 nats on
  a repeated 60-token window). Any book that assumes BASE copies in context should measure it first.
- `lab.sft.cached` caches a trial's JSON only; a later chapter that needs a Book 9 trial's weights retrains it.
- 2026-11-14 20:55: closed by the main session (verified, not read in full): fresh build 0/0/0, gate GREEN, test_code GREEN under the 4 GB cap, Fig. 13.3 send-back fixed.
