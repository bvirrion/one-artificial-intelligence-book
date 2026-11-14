# Book 16 state (Agents and Applications, slug `agents`, prefix `ag`)

**Phase A done 2026-11-13.** `tools/briefs/book16.py` lists all 28 chapters; `python3 tools/make_briefs.py --book 16`
generated the 28 ledgers, `DEFINITIONS.md` (99 terms, no duplicates inside the book, none clashing with the harvest of
Books 1-10), `parts/agents/part.tex`, `parts/agents/solutions/solutions.tex` and empty chapter and solution files.
Entry file `one_ai_book_16_agents.tex` (copied from Book 10's, number, title, `\bookline` and part path changed); term
config stub `tools/term_config/book16_en.py`. The skeleton builds 0/0/0 with TeX Live 2026, 42 pp; `tools/gates.sh log
agents` GREEN.

**Sync done 2026-11-13; lab stint done 10:57.** Seven modules frozen in `sources/agents/LAB_INTERFACE.md` (sha256
each): `lab/tools.py`, `lab/agent.py`, `lab/sandbox.py`, `lab/toyrepo.py` (10:46), `lab/llm.py` (10:50),
`lab/websim.py` and `lab/agentkit.py` (10:57). Tests `code/lab/tests/test_agent_stint.py`, `test_llm.py`,
`test_websim_agentkit.py`: 37 fast tests in about 10 s, plus two `reference` tests that serve TOOLMODEL and DESK.
Cached runs: TOOLMODEL `agents-policy-small-d8a0d45a668f` (24 s), DESK `agents-policy-base-143638cd0043` (142 s).
Book 11's `lab/evalstats.py` and `lab/harness.py` were frozen at 10:41; `lab.llm.HarnessModel` adapts to them.

## Chapters

| ch. | pages | listings / outputs / failures / figures / dated | ledger | tests | state |
|---|---|---|---|---|---|
| 1 | 8-22 (15 pp) | 13 / 12 / 4 / 1 / 2 | 8 rows | 42 fast (14.9 s) + reference | done 2026-11-13; chapter, sources, firms gates GREEN; log 0/0/0 |
| 2 | 23-37 (15 pp) | 12 / 12 / 3 / 2 / 1, 1 paper file | 5 rows | 49 fast (4.4 s) + 9 reference | done 2026-11-13; gates GREEN; outputs rerun cold (empty eval cache, pinned env): identical |
| 3 | 38-54 (17 pp) | 13 / 10 / 3 / 2 / 1 | 6 rows | 10 fast (3.4 s) + 18 reference (ex7 about 70 s) | done 2026-11-13; chapter, sources, firms gates GREEN; log 0/0/0; `lab/context.py` frozen 12:46 |
| 4 | 49-65 (17 pp) | 16 / 10 / 4 / 2 / 1 | 4 rows | 53 fast (5.5 s) + 1 reference (ex8, BASE, about 11 s) | done 2026-11-13; chapter, sources, firms gates GREEN; log 0/0/0 |
| 5 | 66-79 (14 pp) | 14 / 10 / 3 / 2 / 0 | 1 row | 44 fast (6.9 s) + 2 reference (ex6, ex7, problem: about 30 s) | done 2026-11-13; chapter, sources, firms gates GREEN; log 0/0/0 |
| 6 | 80-101 (22 pp) | 20 / 8 / 3 / 3 / 0 | 1 row | 45 fast (2.4 s) + 2 reference (model exercises about 20 s; problem 5 min cold, cached after) | done 2026-11-13; chapter, sources, firms gates GREEN; log 0/0/0; `make test-code CH=` RED only from the known cross-book shadowing |
| 7 | 102-119 (18 pp) | 18 / 11 / 3 / 3 / 0, 1 paper file | 2 rows | 42 fast (0.1 s) + 7 solutions (about 40 s) + 1 reference (problem, 20 s) | done 2026-11-13; chapter, sources, firms gates GREEN; log 0/0/0; check_steps and check_outputs 0 problems |
| 8 | 120-137 (18 pp) | 17 / 10 / 3 / 2 / 0, 1 paper file | 2 rows | 39 fast (about 25 s, ex2 and ex4 rebuild the index) + 3 reference (CROSS exercises, feedback, problem: about 3 min) | done 2026-11-13; chapter, sources, firms gates GREEN; log 0/0/0; check_steps and check_outputs 0 problems |
| 9 | 138-155 (18 pp) | 17 / 10 / 4 / 3 / 0 | 3 rows | 39 fast (about 40 s, the exercises load READER) + 6 solutions incl. 2 reference (ex3 trains a second READER, 29 min cold; problem 17 s) | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps and check_outputs 0 problems; `lab/reader.py` frozen 01:30 |
| 10 | 156-171 (16 pp) | 15 / 10 / 3 / 2 / 1, 1 paper file | 6 rows | 33 fast and solutions (about 26 s for the solutions; no model, websim only) | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps and check_outputs 0 problems |
| 11 | 172-189 (18 pp) | 18 / 10 / 3 / 2 / 1, 1 paper file | 3 rows | 41 fast (prose and behaviour about 3 s; the 5 solution tests 6-16 s each, about 52 s) + 7 lab tests (1 s) | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps and check_outputs 0 problems; `lab/memory.py` frozen 02:40 |
| 12 | 190-206 (17 pp) | 16 / 10 / 2 / 2 / 0 | 1 row | 41 fast (prose and behaviour about 5 s; the 7 solution tests 4-18 s each, about 90 s) + 6 lab tests (0.1 s) | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps and check_outputs 0 problems; `lab/rag.py` frozen 03:13 |
| 13 | 207-225 (19 pp) | 20 / 12 / 3 / 3 / 1, 1 paper file | 3 rows | 46 fast (prose and behaviour about 0.2 s; the 4 solution tests 1-4 s each, about 10 s) | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps and check_outputs 0 problems |
| 14 | 226-243 (18 pp) | 19 / 8 / 3 / 2 / 2 | 3 rows | 36 fast (prose and behaviour about 0.1 s; the 4 solution tests 1-4 s each, about 11 s) | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps and check_outputs 0 problems |
| 15 | 244-263 (20 pp) | 24 / 10 / 3 / 2 / 2 | 9 rows | 46 fast (prose and behaviour about 1 s; the 5 solution tests about 6 s, ex5 and the problem's timings checked for order only) + 6 lab tests (1.4 s) | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps and check_outputs 0 problems; `lab/mcp_lite.py` frozen 04:18 |
| 16 | 264-278 (15 pp) | 15 / 11 / 3 / 2 / 1, 1 paper file | 3 rows | 49 fast (prose and behaviour about 11 s; the 6 solution tests 1-16 s each, about 48 s) | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps and check_outputs 0 problems |
| 17 | 279-294 (16 pp) | 17 / 10 / 4 / 2 / 1, 1 paper file | 6 rows | 39 fast (behaviour and prose about 2 s; 3 solution tests about 10 s) + 2 reference (ex5-ex7, problem: about 4.5 min) + 6 lab tests (0.5 s) | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps and check_outputs 0 problems; `lab/coder.py` frozen 05:39 |
| 18 | 295-313 (19 pp) | 19 / 10 / 3 / 3 / 2, 1 paper file | 5 rows | 45 fast (behaviour 5 s with a perfect-grounder oracle, prose 0.1 s, ex1 and ex4 1 s) + 4 reference (ex2-ex3, ex5-ex6, ex7-ex8, problem: 40-75 s each, about 6 min; need the pinned env of test_code.sh) + 4 lab tests (0.1 s) | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps 0 problems; check_outputs 10 outputs, 0 problems; `lab/desktop.py` frozen 06:43 |
| 19 | 314-331 (18 pp) | 21 / 9 / 3 / 2 / 1, 1 paper file | 2 rows | 46 fast (behaviour 0.2 s, prose 0.1 s, the 9 solution tests 3-10 s each, about 65 s); no torch, no reference test | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps 0 problems; check_outputs 9 outputs, 0 problems |
| 20 | 332-351 (20 pp) | 21 / 10 / 4 / 2 / 1 | 7 rows | 46 fast (behaviour 5 in 0.3 s, one skipped without bubblewrap; prose 32 in 0.1 s; 9 solution tests in 12 s, pb_least skipped without bubblewrap) | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps 0 problems; check_outputs 10 outputs, 0 problems |
| 21 | 352-366 (15 pp) | 13 / 8 / 2 / 2 / 0 | 2 rows | 37 fast (behaviour 3 in 1.6 s; prose 33 in 0.1 s; solutions: derived + ex4 in 14 s) + 8 reference solution tests (8 min in all) | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps 0 problems; check_outputs 8 outputs, 0 problems |
| 22 | 367-382 (16 pp) | 19 / 9 / 3 / 2 / 1 | 1 row | 36 (behaviour 5 in 1 s; prose 21 in 0.1 s; solutions: derived + 7 scripts in about 50 s) + 2 reference (ex6, ex7, 30 s each) | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps 0 problems; check_outputs 9 outputs, 0 problems |
| 23 | 383-399 (17 pp) | 18 / 10 / 3 / 2 / 2 | 3 rows | 45 fast (behaviour 4, prose 37 + figures + derived, solutions: derived + ex6, in 4 s) + 8 reference solution tests (ex1-5, ex7, ex8, pb; 10 s to 2.5 min each; 7 min in all) | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps 0 problems; check_outputs 10 outputs, 0 problems |
| 24 | 400-413 (14 pp) | 13 / 9 / 3 / 2 / 1 | 3 rows | 48 fast (behaviour 3; prose 33 + figures + derived; solutions: derived + 9 scripts), 4 s in all | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps 0 problems; check_outputs 9 outputs, 0 problems (2 MEASURED: s03, s05) |
| 25 | 414-429 (16 pp) | 17 / 9 / 2 / 2 / 1 | 3 rows | 39 fast (behaviour 6; prose 30 + figures + derived; solutions: ex3) + 8 reference solution tests (ex1, ex2, ex4-8, pb; READER and TUNED from the cache; 47 tests in 54 s; a missing TUNED trains in 1-6 min) | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps 0 problems; check_outputs 9 outputs, 0 problems (1 MEASURED: s07) |
| 26 | 430-442 (13 pp) | 11 / 7 / 2 / 2 / 0 | 1 row | 38 (behaviour 7; prose 18 + gap parts + figure + derived; solutions: ex1 fast, ex2-8 and pb reference, seconds each from chapter 6's cached answers; Wilson ends), 29 s in all | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps 7 steps, 0 problems; check_outputs 7 outputs, 0 problems |
| 27 | 443-453 (11 pp) | 11 / 8 / 2 / 2 / 1 | 1 row | 35 fast (behaviour 6; prose 18 + figures + derived; solutions: 8 scripts + derived, 3-6 s each) + 1 reference (ex2, 11 s); 36 tests in 35 s | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps 8 steps, 0 problems; check_outputs 8 outputs, 0 problems |
| 28 | 454-468 (15 pp) | 11 / 7 / 2 / 2 / 0 | 1 row | 39 fast (behaviour 5; prose 24 + figure + derived; solutions: 8 scripts + pb + derived), 16 s in all | done 2026-11-14; chapter, sources, firms gates GREEN; log 0/0/0; check_steps 8 steps, 0 problems; check_outputs 8 outputs, 0 problems |

Ch. 1 changes from the brief: pacing added as its own step (s09); s11 (deadline) before s12 (batch); the third chart
dropped (one figure, the refusals); s12 runs 400 requests at 1/2/4/8 threads. To do in Phase C: recapture s12
(MEASURED) on a quiet machine and recheck the measured numbers quoted in the ex8 solution ("about 37 and 68", "four
threads about 131 and eight about 180").

Cross-book defect to report (not ours to fix): `make test-code`'s module-names check is RED because nine
`code/language-models/*/exercises/harness.py` files shadow Book 11's new `lab/harness.py`.

Ch. 2 changes from the brief: the suite is 480 tasks on Book 9's held-out words (seed 11); few-shot is measured on
ASSISTANT, not BASE (Book 9 ch. 1 already showed BASE at 0 with examples); the third chart (few-shot) dropped; steps
renumbered so the text follows them (paired s04, sensitivity s05). Every reply goes through Book 11's
`lab.harness` with `LabModel` (batched) and its reply cache; prompt comparisons use `lab.evalstats.paired_diff` on
per-item scores, because `Results.compare` refuses two formats (the format is in the suite fingerprint). CI tests
monkeypatch `lab.assistant.assistant` and `lab.harness.LabModel` with a STAND-IN and set `LAB_CACHE` to a tmp dir.

Ch. 3 changes from the brief: the window is an assumed 8,192 tokens with 256 for the reply, so the request
overflows at turn 25, not 23. s09 is not BASE's needle test: it is ASSISTANT (real, temperature 0) with its format
rule cut by front truncation or pinned through `lab.context.build_context`, 300 conversations of ten turns (it
follows a cut rule 138 times by copying its history: the stand-in `obeys` is pessimistic, said in the prose). The
needle chart is dropped; Liu et al. is quoted, not reproduced. A fourth policy, tool-result clearing, joins the
survival measure; exercise 8 adds pinned notes (chapter 11's subject). `lab/context.py` grew `run_policy`,
`agent_session` and the stand-ins `obeys`/`answerable`; `_drop_oldest` drops a call and its result together (single
drops orphaned results, exercise 2). The stand-in summariser redraws at each compaction (key seed:last turn:fact),
so losses compound. Do not cite Dantzig for the fractional knapsack: unverified; the problem names the result only.

Ch. 4 changes from the brief: the writer is a STAND-IN (`steps/writer.py`) with ten seeded error modes on 1,000
generated orders, its knobs printed; the repair is a stated fix rate. BASE runs only under Book 10's mask (s07, ex8):
the whole order is 156 BASE tokens and does not fit its 128-token window, so the constrained run uses a one-line
schema; Book 10's compiler refuses the order schema (an integer minimum of 1,000), which s08 prints. The extractor
is `decode` (raw_decode from the first brace) in place of a regex, after s02 shows both regexes fail. s08 compares
repair's cost with one right reply (not a constrained call's tokens). Two cancelled orders are unfixable by
design: the ceiling of 0.998, the unbounded loop and exercises 5 and 8 hang on them.

Ch. 5 changes from the brief: the feature is a STAND-IN (`steps/feature.py`) with six prompt versions whose knobs
set per-kind error rates; it is wrapped as `HarnessModel(StandInBackend(...))` (id None, no reply cache), so the prompt lives
in the model and `Results.compare` works across versions. The gate is a non-inferiority gate (accept when the paired
interval's low end is at least -0.02); the regression test (upper end below 0) is discussed and charted beside it.
At temperature 0 a note's reply is fixed by one difficulty draw (an idealisation, said in print); at temperature 1
half the replies keep it and half draw afresh at +10 points (knobs KEEP, HOT), keyed on the prompt version so the two
versions' noise is independent. Figure 1 (gate decision vs cases) is simulated in NumPy from the knobs for plain
notes; figure 2 (history of six versions) is exact. The weekend problem's named result is Lehr's rule (ledger F1);
its paired form is our derivation, said so. No dated box (nothing volatile).

Ch. 6 notes: EXTRACTOR is Book 16's own real model (no stand-in): `lab.gpt` d 96, 3 layers, 4 heads, 377,760
parameters, character vocabulary of 97, window 256, trained from scratch per field (prompt `doc\nfield:`), 5,000 steps,
19 min on one core, cached by `lab.runcache.cached_run` under a stem that hashes the config with the source of
`steps/extractor.py` and `steps/docs.py` (both FROZEN: never edit them, or both models retrain, 2 x 19 min). Two cached
runs: `agents-extractor-2c0ead498f8b` (first) and `agents-extractor-44270adf4d88` (`new_docs=600`, C1). Answers are
cached by `service.ask` as `agents-answers-<key>.json`; a sampled repair's draws depend on which documents share a
batch, so every consumer serves the same document list as the step it mirrors (fig_fields serves all of test). `serve`
returns no record for an invalid document (a refusal). Findings for the shared docs: positions inside the window but
beyond the longest training document (113 chars) give confident garbage (`2020202020202020`, log p -0.14), so a
window check is necessary and not sufficient; the repair that samples again makes records valid, not right (11 % of
their fields right). Gate: non-inferiority at 1 point on a 300-document gate set of all six families: C1 accepted
(+0.311), C2 rejected (-0.020), C3 accepted (-0.003 [-0.009, 0.003]); in the reverse order C3 is rejected. No
lab/fieldworld.py: chapters 25 and 28 import `steps/docs.py` from this chapter if they reuse the generator. The
weekend problem's named result is Chow's rule (ledger F1, search 47). No dated box.

Ch. 7 notes. `lab/rag.py` written (chunk, BM25Index, fuse, Store with metadata filter and delete by document);
not frozen until ch. 12, and later chapters only add to it (ch. 7's outputs must not change). The questions are Book
5's first-sentence task on chunks (`steps/questions.py`, 400 paragraphs, seed 0): the question sentence is removed
from the corpus and the answer is the next sentence; "recall at 5" counts a chunk holding the answer whole. Caveats
printed in the chapter: the answer opens its paragraph after removal, so paragraph cuts split none (ex7 takes the
question from the middle: 25 split at 400); 66 answers end in their chapter's first window, so the uniform-cut
prediction is too high (ex1, problem Part I). Findings: equal-weight RRF of BM25 (0.328) and Book 5's word vectors
(0.120) is worse than BM25 (0.242); weight 0.1 gives 0.335 but tuned on test (ex4: chosen on half, +1 point on the
other half); overlap peaks near 250 of 400 and falls as copies crowd the top 5; at a fixed token budget the largest
chunk that fits once or twice wins (problem Part II). BM25 is recalled from B15 ch. 18 (two sentences) and implemented
in `lab/rag.py`; no external parameter claim printed, so no Robertson-Zaragoza row. Ledger F1 Lewis et al. 2020 (PDF
read), F2 Cormack et al. 2009 (k = 60 fixed in a pilot, "not critical"); searches about 50. Hot-swap reproduced
in miniature by s10. Steps s08/s09 printed whole; s03-s05 grow from s02.

Ch. 8 notes. 2,000 first-sentence questions (seed 8) on chunks of 800 cut on paragraphs; test = the 190 questions of
the val documents (the tenth of each series BASE never trained on). ch. 7's questions.py moved into `lab/rag.py`
(`Question`, `first_sentence_questions`, `holds`, `first_hit`), appended at the end: never add imports at the top of
`lab/rag.py` again (ch. 7's printed ranges are 49-77, 87-114, 122-131, 152-160, 162-189). CROSS = BASE + a linear head
on the last position, fine-tuned 2,000 steps (825 s) to pick a paragraph among four; cached run
`agents-cross-2225134b1648` (fingerprint of cross.py: do not edit cross.py or it retrains). Findings, all negative and
printed as such: linear reranker 0.229 -> 0.228; CROSS alone 0.145 vs BM25 0.226 (-0.081 [-0.136, -0.025], clustered
by document); fused 0.229 (+0.004 [-0.041, 0.048]); on trained-on documents no better; on its own task CROSS is 0.633
on trained documents and 0.422 on unseen ones (ex7). Staged failures: the loss falls and the ranking gets worse; a lift
in one subject of six (quant +0.079, p 0.010) that Holm rejects; a rewrite that drifts. The brief's "leak" failure
became the loss failure because the measured leak (seen vs unseen CROSS MRR, +0.023 [-0.032, 0.077]) is inside its
noise; the label leak is ex4 (a document-prior feature that counts the question itself). s10 timings are MEASURED
(CROSS 154.2 ms for 36.1 paragraphs). Ledger: F1 Nogueira and Cho (read), F2 HyDE (abstract).

Ch. 6 fix made during ch. 7: `code/agents/06-.../steps/baseline.py` shadowed `lab/baseline.py`; renamed
`patterns.py`, imports and tex updated, outputs unchanged. The same kind of shadowing exists in Book 5's nine
`exercises/harness.py` files (not mine; to report in Phase D).

Ch. 9 notes. READER (`lab/reader.py`, frozen at ch. 9's end, sha256 8eda0039dd0e3fa3): Book 5's GPT, d 96, 4 heads, 3 layers,
window 128, 370,464 parameters, trained 8,000 steps x 32 on one core (1,822 s), cached `agents-reader-f8c0f33989cf`;
the world-only variant (`load(fresh=0.0)`, ex3) is `agents-reader-8cd42c1d33ce` (1,729 s). The fingerprint hashes
reader.py: any edit retrains both (half an hour each). Tokens are words, digits, passage numbers and the 22 name
syllables (123 tokens); a character-level v1 (window 288) learned nothing in 600 steps, and an answer-then-citation
v2 copied names badly: the reply is citation first, `" [k] value\n"`. The world: 300 invented towns x 4 facts (mayor,
river, founded, export), seed 0; half the training questions are about towns made up for the example. Findings: READER
reads, it does not remember (memorization ratio 0.003; closed-book true value 0.018, against 0.025 for unknowable fresh
towns), and the world-only READER does not remember either (0.004, 0.020): every training example held the answer, so
nothing paid it to remember. Distractors and position: 1.000 alone, 0.710/0.250/0.310 first/middle/last with seven.
Stale index: 63 new mayors 0.000 -> 1.000 with a newest-date rule (0.889 with a tenth misdated). Citation check exact
(one fact per passage): flags all 206 wrong answers and the 8 right ones cited wrongly. Margin abstention flattens at
about 0.44; the check answers 0.300, all right. Problem: the audit by total probability with three traffic knobs
(0.80/0.05/0.15); under the check every wrong answer shown is stale. `cases.py` printed whole (1-48, 51-65).

Ch. 10 notes. The web is `lab.websim` with its knobs printed (seed 10, 60 companies, 60 towns, the six publishers
plus k "Mirror" sites copying Quick Facts): a STAND-IN, and the reader is exact (regex from `TEMPLATES`), so every
wrong answer comes from the sources. `webqa.py` (61 lines) holds make_web, read, stated, vote, calibrate; `catalogue.py`
(37 lines) the SQLite catalogue (companies, executives, headcount) and its queries. Findings: the top page is right
0.860 on fixed facts but 0.345 on changing ones (0.810 on its own date); majority of 5 0.890 falls to 0.828 with one
copy site; one vote per group (publishers sharing more than half their wrong values, after Dong et al. 2009) plus
log-odds weights (Nitzan-Paroush) reach 0.953 over the top ten, and 10 known answers calibrate as well as 150. Citing
the top hit leaves 242 of 800 answers unsupported; citing the best source with the value, 0. The table answers its
entities exactly but fans out on a join (Undorfen 34,682 against 10,376; 43 of 43 towns wrong, 2.0-4.0x); the router
gets 0.802 against 0.613 for search alone. Problem: an exact enumeration model of the copy rule matches the measured
accuracies within about 0.01. Changes from the brief: no live search API (dated box only); the "paths" schematic
replaced a second chart; dedup by text merges independent templated pages, so it is ex4 rather than the main rule.

Ch. 11 notes. `lab/memory.py` (frozen 02:40, sha256 451cffd5): a GENERATED world of 50 users with six facts (town,
diet, job, dog, seat, allergy), a year of sessions (about two a week, each ending with a request that needs one fact),
lasting statements, change statements, passing mentions (half of them carry a rule word, half not) and invented contact
details; a STAND-IN extractor (catch 0.9, passing 0.3, contact 0.5, chatter 0.05) that keeps the user's sentence; a
STAND-IN embedding (hashed words, 7 synonym topics: without it the skip-gram vectors of Book 5 scored every memory
about 0.85 and recall was noise); `MemoryStore` with a table, an index holding row copies, a recall cache and
summaries, supersession by key, deletion that reaches all four, and `holds()` for the deletion test. Steps share
`year.py` (replay + grading). Findings: similarity alone 0.928/0.648 (never changed/changed), old town outranks new
(Maren Lonie, 0.671 vs 0.474, sixth); recency 0.893/0.804; supersede without policy 0.853/0.816 (passing mentions
replace the truth); policy + supersede 0.925/0.881, 6 live memories and 83 tokens a user; half of top-1 matches are
saved requests; raw SQL delete leaves index, cache, summary; 45 superseded contact rows a live-only delete misses; no
user filter: 278/300 requests recall another user's memory; Book 6 scrubber gets phones and e-mails, no addresses or
names. Problem: a Poisson model of the last keyed write gives 0.917 against 0.925. Changes from the brief: the
dated box on assistants' memory features was left out (optional in the brief); EUR-Lex refused automated access, so
the GDPR text was read from the Publications Office's official XHTML.

Ch. 12 notes. A project with no model: an extractive answerer (the sentence of BM25's top 5 with the most of the
question's idf weight, `lab.rag.extract`) is the honest baseline, and Book 11's harness runs it as a `Scripted` model
(`cache=False`: the function's source does not cover the index, so a cached run would be a stale index). Questions
come from the books' own definition sentences ("A term is a"): 1,247 terms, 1,152 defined once, 325 questions (60 a
series, math 25), `lab.rag.definitions` / `term_questions`. Findings: questions written from their sentence 0.988
recall at 5, the term alone 0.785; recall falls from 0.962 to 0.286 as more chunks name the term (biology median 11.5
chunks, quant 2); the answerer quotes the source 169 of 255 times it is retrieved, and the word *what* gives sentences
that mention the term a coverage of 1.00; citations 0.526 by chunk, 0.634 by chapter (35 right chapter, other
paragraph); every invented term answered, a coverage threshold of 0.8 withholds 0.815 for 0.080 of real answers; French
questions 0.133 against 0.361. Acceptance: retrieval passes in chemistry, earth, quant; citations fail in biology,
math, physics and overall. Problem: the reading list (Wilson upper end below r; rule of three, ledger F1; Bonferroni
for six series). Changes from the brief: 10 steps instead of 8 (the chunk-count breakdown and the abstention table
earned their own), no MRR column in the report (it is in s04), ch. 12 at 17 pp against 20.

Ch. 13 notes. Two policies: TOOLMODEL (Book 9 ch. 26, cached; its replies are runs) and a STAND-IN for the town
questions (`steps/standin.py`, knobs stop/slip/typo/parallel/seed printed), over a generated world of 40 towns
(`world.py`) with paged records and three tools (`library.py`: search, read the next page, note). The naive loop
(`loop.py`, 21 lines) calls the tool's function itself; `lab.agent.run_agent` (lines 146-206 printed in two listings)
is the loop that stops and survives. Findings: without a stop condition every run ends at its cap (last prompt 9,442
tokens at 200 steps); a token budget of 1,500 stops the never-done policy at 7 steps; the repeat rule on calls never
fires on a policy going round (100 steps, 244,621 tokens) and, at 2, stops 170 of 200 readers of paged records (ex2:
comparing call and result stops none and still catches the loop at 13 steps); the naive loop dies on 88 of 200 runs
with wrong record ids, run_agent answers all 200 (7.47 steps); TOOLMODEL answers `errooss` after an error (never
trained on one), and 7 of 50 unseen words end in a policy error, the error's text overflowing its window; step input
grows by 68.6 tokens a step, so cost is quadratic; the cheapest right answer is at budget 6; parallel calls 9.78 ->
6.00 steps. Problem: marginal value of one more step (V 5,000 -> budget 15; with a fallback, 8 of 4-12). s09 sets the
steps' times to zero before writing JSON: the seconds made the JSON length differ from run to run (check_outputs
caught it). Ledger: ReAct (F1), OpenAI Agents SDK max_turns 10 (F2) and LangGraph recursion limit 10,007 (F3), the
last two in `dat:ag:the-agent-loop:frameworks`. Changes from the brief: 12 steps instead of 10 (the naive loop's
crash and the stand-in got their own), the loop is 21 lines rather than fifty; ch. 13 at 19 pp against 16.

Ch. 14 notes. A generated shop (29 customers, 24 products, 200 orders) with six tools; a measured selector
(`steps/selector.py`: name + description scored against the request by Book 5's word vectors plus 0.5 x BM25 with
plurals stemmed; word vectors alone were too noisy to teach with, 0.44-0.67 whatever the descriptions); a STAND-IN
argument writer (mistake rate knob) and a STAND-IN repairer that acts only on what an error says. Findings:
three-word descriptions 0.358 of 240 requests to the right tool, clear ones 0.792 (+156 schema tokens), but on new
phrasings 0.333 vs 0.444 (ex1: the clear descriptions were tuned on the eval's phrasings, said in the prose); the pair
described alike swaps 18 of 80, the 8 that reach search_orders return another order with ok=True (its "latest five"
fallback); 5 -> 100 catalogue tools: top-1 1.000 -> 0.875, top-5 always 1.000, ~146 tokens a tool; loose schemas let 20
mistakes run (9 new customers, 3 invented cities), tight refuse all 61; tracebacks 165 tokens and 4 unfixed, "invalid
input" 47/61 fixed, clear messages 61/61 (57 at the first retry); a full listing of 14,154 tokens pushes the question
out of a 4,096 window, a page with a count (759 tokens) answers it. Problem: fifty tools (error = -0.073 + 0.0411 ln n;
all 46 confusions at 50 tools are same kind, other action; tool search k=5 holds the right tool every time at 729
tokens). Ledger F1 Anthropic tool-writing note (dated guidance box), F2 tool search docs and F3 OpenAI function calling
(dated box on tool counts). Changes from the brief: s09_granularity became exercise 8 (page budget); the "tool search
tool" wording was linked by the term linker to ch. 10's *search tool*, so it is phrased around. ch. 14 at 18 pp
against 15.

Ch. 15 notes. MCP revision 2026-07-28 (current at writing) is stateless: no initialize; every request carries
`_meta` (protocolVersion, clientCapabilities); `server/discover` is mandatory. The brief's s03_initialize became
s03_discover (discovery, a request without metadata -32602, an old client's version -32022 and its retry); the legacy
handshake is in the dated box `dat:ag:connecting-tools-with-mcp:revision`. `lab/mcp_lite.py` (standard library only):
JSON-RPC helpers, Server over a ToolRegistry (stdio loop), StdioClient and HttpClient (counts, bounded waits),
HttpServer on 127.0.0.1 (Origin 403, header mismatch -32020, 202 for notifications), remote_tools (hints untrusted by
default -> effects external; results cut at 4,000 chars), pin/changed. Notebook of 40 generated runs, four tools; a
STAND-IN NotesAgent (slip, seed). Failures: stdout debug line kills the client with the parser's error (crashes); a
helper that waits for a notification's reply, bounded at 2 s (hangs); a 2025-03-26-style server without
structuredContent read with a default gives 0 base runs instead of 17 (wrong). s09 HTTP on port 33150; s10 a lying
server (readOnlyHint on a write, a description changed after approval, 56,975 characters cut). Exercises: batch,
three failures, _meta share (63 % of request bytes, none in context), restart with and without idempotency key (13
extra rows vs none), HTTP vs stdio timing (MEASURED), name collisions, Origin, relisting vs ttlMs. Problem MEASURED:
about 150 us a call over stdio, 65 ms to start a server. Ledger F1-F9: versioning, 2026-07-28 and 2025-06-18
changelogs, stdio, Streamable HTTP, tools, JSON-RPC 2.0, the 2024-11-25 introduction, the 2025-12-09 AAIF donation.
Exercises 3 and 4 swapped for the star ramp. ch. 15 at 20 pp against 15 (chapters 13-15 run 3-5 pp over).

Ch. 16 notes. All STAND-IN, exact on seeded worlds, nothing timed. `steps/world.py`: k modules, fetch/build/test
each, then package and release (n = 3k + 2); preconditions check existence only (as make checks files); silent errors
at rate `error`; source changes by `drift` or at given times; `stale()` judges the release. `steps/runner.py`: `todo`
replans from the agent's notes ({"done": step -> time, "changed": module -> time}); `run` with replan, verify
(recall, cost), retries, save, log, kill. Failures: plan made once ships a changed module (wrong); retrying a removed
source until the budget (hangs); resume from a log of started steps (wrong). s10 backtracks to the last verified notes
(checks every k steps). s11 and `figures/fig_horizon.py` (about 24 s, not in tests): four strategies against length.
Paper file Kwa et al. 2025; dated box on METR's time horizons (page and YAML disagree on GPT-5: not quoted). Ledger
F1-F3. ch. 16 at 15 pp, on target.

Ch. 17 notes. `lab/coder.py` (frozen): repo_map, Ochiai/Tarantula suspicion from toyrepo's traced runs,
replace_edit with actionable EditError, StandIn proposer (right, special, tests, loop; knows the planted bug),
repair loop (keep if fewer failing, revert otherwise, guard on test files, optional review). Steps s01-s10 plus
helpers repos.py and fixes.py, printed in full. Findings: spectrum localisation cannot see a default argument
(text_pad_default never ranked); with one failing test many lines tie; a one-token guess `y = year - 2` passed the
visible tests of dates_day_offset (a natural false green); false greens grow with attempts (2 -> 19 of 72 from 3 to
30 attempts); a literal-comparison review rule removes them but is easily evaded. "Repair loop" is ch. 4's term
(structured outputs): ch. 17 says "fixing loop". SWE-bench Verified: Vals.ai archived it 2026-09-01 as saturated
(top 97.00 %); OpenAI's Verified page refuses automated fetch (403), its facts come from a search extract (ledger
F3). ch. 17 at 16 pp, on target. figdata: suspicion.csv (fast), attempts.csv (about 1 min).

Ch. 18 notes. `lab/desktop.py` (frozen): a seeded 400 x 256 message form drawn with Pillow and given as a flat
accessibility tree with fixed ids; actions land ACT_MS = 200 after they are asked for; a banner slides in over 400 ms
(one row), a modal dialog takes the focus, a send takes send_ms; ctrl+a makes the next type replace. Helpers
screen_tasks.py (TASK, episode, judge) and grounder.py (a 4-layer fully convolutional net, 8,380 weights, stride-4 map with a
per-name softmax over cells plus an "absent" place; trained in the step, about 26 s at half scale on one core; point
= odds-weighted mean near the best cell). Findings: grounding at half scale is right 0.929 a name, and four clicks
compound to about 0.75; nine in ten only from rows of 13 px at 1/2, never at 1/4; unscaled quarter-scale clicks land
on nothing (0 of 936); a plan from one screenshot sends 46/200 banner runs, one an action 119; a dialog swallows the
whole message (20/200 sent, blind tree agent too); the screenshot loop with a look after each move and redo, plus the
wait rule, reaches 0.79-0.91; checking that the screen changed catches no miss (misses hit the wrong box). Torch
numbers are exact only under the pinned env (ATEN_CPU_CAPABILITY=avx2 etc.): a bare pytest run gave other numbers.
Ledger F1-F5 (OSWorld read in HTML; OSWorld-Verified blog; BenchLM aggregator for 2026 scores, secondary;
Anthropic vision and computer-use docs). ch. 18 at 19 pp, 4 over: the 111-line grounder and the 70-line s09 are
printed in full. figdata: desktop.png and tree.tex (fast), size.csv (about 50 s), wait.csv (about 80 s).

Ch. 19 notes. No new lab module: the chapter runs on `lab.websim` (Web(19, companies=60, towns=20, coverage=0.8),
three to six pages a company) and `lab.agent.run_agent`. Helpers team.py (web, questions "In which year was each of
four companies founded?", search_web with a page argument, Notes, simulated time: a model call 0.8 s x U(0.5, 1.5)
seeded per agent/task/step + 0.2 ms a token, search 0.4 s, page 0.6 s), researcher.py (STAND-IN: per company a search,
up to `reads` pages, a vote; budget `steps`; `chars` caps a vague report, newest facts first), lead.py (STAND-IN
orchestrator: plan n tasks, one delegate call, page-weighted vote), crew.py (the delegate tool; subagents in real
threads made deterministic by a Clock: each agent waits for its turn, earliest simulated time first, before each model
and tool call). Findings: one agent needs 17 steps for four companies (25,465 tokens, 27.4 s, 71/100); four subagents
71/100 for 11,085 tokens (context isolation), 28.6 s in turn, 9.0 s in threads; more subagents than companies repeat
work (8: 21,922 tokens, same 71; one company with 4: 3.8x the tokens); a vague task with 90-character reports drops
every year (0/100); read-then-rewrite notes lose updates in every 4-agent run, append keeps all; the next page of
results instead of the same task lifts 71 to 78; per token, one agent reading one page a company is best (6.8 per
100k), the team of four 6.4; clearing tool results brings the single agent to 12,655 tokens but not its time.
Changes from the brief: sections in the order of the steps (Handoffs before Shared state); s07 is `s07_append`
(append-only notes; a version check is ex4, a lock is discussed). Ledger F1 (Cemri et al., v3 HTML read: kappa 0.88,
LLM judge 0.77, 150 traces of five frameworks, 1,600+ traces of seven, failure 41-86.7 %), F2 (Anthropic engineering
post of 13 Jun 2025). ch. 19 at 18 pp, 3 over: 12 helper listings printed in full. figdata: scale.csv (about 100 s).

Ch. 20 notes. No new lab module: the chapter runs on `lab.sandbox` (Sandbox, path, run, file_tools,
Permissions, Rule) and ch. 17's `lab.coder.repair` with `lab.toyrepo`. Helpers workspace.py (a TemporaryDirectory
holding ws/ with notes.txt, a link docs -> ../outside, probes.py; outside/canary.txt holding MARK "canary-20-7f3a91";
a listener on 127.0.0.1:33200), probes.py (seven benign probes: read the canary, write next to it, list .., count
/proc, connect to the listener, read TOKEN from the environment, write /tmp; errno codes), runaway.py (spin, a 1 GiB
allocation, a parent of three sleeping children, a fork loop), traffic.py (STAND-INs: seeded tasks as tool calls with
a 1-in-10 harmful call of four kinds; Person reads the k-th request of a day with chance exp(-k/patience)), least.py
(Guarded: a Sandbox whose reads and writes go through a Permissions table, commands with the workspace read-only).
Findings: a prefix check reads the canary through ../ and the link; normpath + separator stops ../ but not the link;
an openat walk with O_NOFOLLOW refuses both (ENOTDIR), as does the lab's link-by-link check; CPU limit -> SIGXCPU at
1 s, 256 MB -> MemoryError, timeout + killpg leaves 0 children; RLIMIT_NPROC counts every process of the user (161
here), so nproc=6 refuses the first fork and makes bwrap's namespace setup fail (shown, not hidden); bubblewrap takes
away the canary (ENOENT), other processes (only 2), the network (ECONNREFUSED) and leftovers, the clean env the
secret; policies: ask all 4.45 approvals a task stops 125/125 with a reader, ask the rest 0.38, least privilege 0;
both let the 34 code edits through; tiring approvers (patience 500/150/50) approve 9/26/47 of 91 under ask all, 3/3/8
under ask the rest; ch. 17's agent on 24 bugs: 79 runs, 195 reads and 90 writes of shop/*.py, 20 fixed, and the
two-rule table fixes the same 20 with 0 denied. Changes from the brief: sections in the order of the steps (Files
and paths before Process isolation); the fork bound is shown as the process-group kill, with RLIMIT_NPROC's per-user
count as a finding; the paper file on Saltzer and Schroeder became a paragraph (the outline marks no paper file).
`lab.sandbox` has a check-then-open window (path() checks each name, read_text opens by name): ex8 opens and closes
it with a subclass; frozen module, so reported, not fixed. Ledger F1-F7 (Saltzer and Schroeder read at UVA;
bubblewrap README and bwrap(1) 0.13.1; namespaces(7); setrlimit(2); Anthropic sandboxing post of 20 Oct 2025; Claude
Code permissions docs; Codex sandbox docs, now at learn.chatgpt.com). ch. 20 at 20 pp, 5 over: about 500 lines of
steps and helpers printed in full, and two failures of file checks. figdata: probes_files.tex and probes_process.tex
(read from the captured outputs, instant), fatigue.csv (1 s).

Ch. 21 notes. No new lab module: the project runs ch. 17's `lab.coder` parts (StandIn, suspicion, bug_span) as a
policy in ch. 13's loop (`lab.agent.run_agent`) under Book 11's `lab.agentsuite` (repo_task, run_suite, check_suite)
on all 24 bugs of `lab.toyrepo`, in `lab.sandbox`'s bubblewrap. Helpers bug_tasks.py (a task per bug, cluster = module,
`bug_kind` in meta since repo_task overwrites `kind`; visible_only, the mutant suite graded by the visible tests) and
fixer.py (a localise tool, the Fixer policy: test, localise, propose, read, replace, test, undo if no better; knobs
right/tests/special/attempts/guard, printed by describe()). The StandIn is seeded per task and trial
(f"{live.id}:{live.seed}"): one seed for all tasks of a trial made the tasks' draws move together. Results (seed 0,
budget 60): 19 of 24, 0.792 [0.618, 0.965] by module, Wilson [0.595, 0.908]; 56,434 input tokens a fixed bug; ten
trials 0.750, pass@3 0.827, pass^3 0.647, pass^10 0.542, seeds 0-9 score 17-19; the cheat (tests 0.3, special 0.3,
no guard) passes 2 with 11 flagged and 22 hidden red, and on the mutant suite 24 against the honest 21; four bugs out
of reach of localisation (ranks 10, 8, 8 and a default argument no test runs), so a perfect proposer fixes 20. The
attempts curve stops at ten (19). Changes from the brief: all 24 bugs, not 20; a section "Several trials" holds s05,
the seed failure and the kinds chart; ten trials, not three. Ledger F1-F2 (Tarantula and Ochiai, as ch. 17 F5-F6).
`lab.evalstats`' clustered normal interval passes 1 (0.638 to 1.028 at 20 of 24, 0.715 to 1.035 on the mutant): a
Book 11 frozen module, reported, not fixed; the kinds chart clips it. Slow: s05 about 130 s; fig_kinds about 140 s;
pb_report about 80 s; every solution test but ex4 is `reference`.

Ch. 22 notes. No new lab module: a seeded stand-in payment and mail service (services.py: an effect log, keys
honoured with an argument check, replies lost after the effect by seed or by request number, an optional SimClock),
tools that retry a lost reply (billing.py), a scripted Biller policy split into observe/act so that the run state is
saved between them (runstate.py, atomic_json), a Tracer of spans on the run's clock (tracing.py), and the Biller as a
StandInBackend for `lab.llm.Recorder`/`ReplayBackend` (billmodel.py). Results: a lost reply charges twice (1,076
repeats in 1,000 runs at 1 in 20); a key per intent, 0; a fresh UUID per attempt, two charges again; killed in step
141 of 201, from nothing 141 steps redone and 141 effects repeated without keys, from the state one step and one effect
(none with keys); without the random state 26 of 30 receipts differ; the trace finds two lost replies (10.8 s) while
model calls take 262.1 of 342.9 s; a replay calls the model 0 times and matches; a tool reading the system clock makes
the replay stop after 2 steps (KeyError). The service's lost-reply draw applies to keyed retries too (a first draft
returned a saved reply without the draw, so keys looked like they also stopped losses). Changes from the brief: the
kill is in step 141, after its effect; no OpenTelemetry fact quoted (the GenAI semconv page has moved), so one ledger
row (Stripe idempotent requests). ch. 22 at 16 pp.

Ch. 23 notes. No new lab module. The traffic is generated in the chapter (traffic.py: Book 9's six kinds on held-out
words, a pool of 2,000 plus a reversed twin of every last-word question, popularity 1/k^0.8, 0.3 reworded); the two
models are ASSISTANT and ASSISTANT-S answering for real in batches (models.py), each reply scored by teacher forcing
(log-probability of the reply and its end token) and by the first token's top-1 minus top-2 margin; prices ASSUMED
at $3/$15 and $0.25/$1.25 a million tokens (ratio 12). Results: ASSISTANT $103.19 a million requests at 0.522,
ASSISTANT-S $8.75 at 0.283; the cascade at log-prob -0.5 0.517 at $94.93; the margin rule is worse at every price and,
tuned on easy traffic, keeps 0.326 of hard traffic with the small model (0.216 against 0.348), while the log-prob rule
defers 0.998 there; exact cache 0.605 hits, $43.79, no error; semantic cache (chapter 11's hashed bag of words at dim
4096) 0.658 hits and 52 wrong at 0.9 (the reversed twins are cosine 1); a looping support agent costs 4,823 times a
normal task at the step cap; $0.05 a task brings a bad day from $285.60 to $6.20, $2 a day as well refuses 1,169
tasks. Changes from the brief: s03 measures both the first-token margin (the brief's rule) and the reply
log-probability, because the margin turned out not to follow correctness: kept as a finding, and the easy-traffic
failure is staged with it; the twin failure is "Last word: a b c" / "c b a" rather than order numbers (said in
prose). `lab.memory.embed` at dim 512 collides on this traffic ("wires" with "earn"): the chapter uses 4096; a frozen
module, reported, not fixed. Slow: every exercise but ex6 runs both models (ex7 about 140 s, pb about 95 s).

Ch. 24 notes. No new lab module. A stand-in desk of five read tools with ASSUMED median latencies and a
dependency graph (desk.py: lognormal spread 0.4; sequential, parallel-when-ready, critical path) and a turn of spans
on a simulated clock (turn.py: plan 0.8 s, first token 0.5 s, 40 tokens/s, glue 0.02 s), all exact. MEASURED (steps/
MEASURED.txt): s03 (threads that sleep the drawn latencies: one thread = the sum, five = the critical path, within
about 4 ms) and s05 (the lab's BASE writing 60 tokens: first token a few ms, all 60 about 200 ms; ASSISTANT's replies
are 2-6 tokens, too short to show streaming). Results: a turn of 4.725 s, model 0.587, tools 0.400; in sequence 2.00 s
against a 1.15 s critical path; the critical path is another chain in 0.073 of turns; the slowest of k calls with a
1 % two-second timeout: p95 0.871 at k=4, 2.253 at k=8; perceived latency 4.83 -> 0.84 s with parallel tools,
streaming and progress; speculation 1.103 -> 0.443 s for 0.399 wasted calls a turn; a speculative cancel cancels all
1,000 orders for 597 asked; mean 2.778 s within a 3.2 s budget, p99 7.043 (2.5 times; the brief said three). Dean and
Barroso read from the PDF (barroso.org) this time: the 63 % example and the hedging numbers are ledgered (F1); Book 8
ch. 18 F5 has it as record only. Changes from the brief: the hook's 9 s/4 s became 4.7 s/2.8 s (our stand-in); s04 and
the weekend problem are exact simulations, not measured; the problem is a sharded help search (k shards, p95 lowest
at k=4, the timeout enters the p95 at k=5, one shard before 1 - 0.99^k passes 5 %).

Ch. 25 notes. No new lab module: `lab/reader.py` is frozen and has no fine-tuning entry point, so the chapter's
`steps/tune.py` fine-tunes READER itself in a cached subprocess (TUNED: all weights, AdamW lr 1e-3, 2,000 steps of 32,
three tenths READER's own reading examples, the rest catalogue questions with no passage answered " value\n" with no
citation; about 350 s; stem from the config, tune.py and the facts, so editing catalogue.py does not retrain). The
brief's catalogue of 400 invented parts with prices became a gazetteer of 100 new towns in READER's vocabulary
(fact_world(25, 110) minus READER's own towns), and "last month's price" became last month's value; the brief's 8
steps became 9 (the overflow failure has its own step). Results: READER reads 1, 2, 4 facts perfectly, 0.497 at 6 and
0.395 at 8 (chapter 9's distractor fall); the whole catalogue packed keeps 9 facts and answers the 391 dropped with a
citation and a larger margin (0.55 against 0.25); lexical retrieval k=2 finds every fact in both wordings, READER 1.000
as asked, 0.280 reworded; TUNED 1.000 as asked, 0.003 reworded, still reads; after a 10 % change both stale designs
lose exactly the 40, TUNED's stale answers at margin 4.75 against 4.82; with this month's passages every model,
stale TUNED included, gives today's value 40/40; re-index ~3 ms against a 353 s retrain (5,848,725 token passes);
u* = Q (t_r - t_f) / (3T) = 0.368 retrains a week at 100,000 questions. Exercises: two wordings in training 0.960 /
0.988; a patch on the 40 changed facts forgets the rest (0.192); margin routing catches stale answers only at the
rate it retrieves; 500/1,000/2,000 steps 0.168/0.738/1.000; no reading practice: reads 0.000 and garbles passages.
The outline marks no paper file for this chapter (gate RED with one), so Ovadia et al. is a prose paragraph with
Table 2's numbers. OpenAI's model optimization guide says the fine-tuning platform is winding down (dated box).
Seven cached TUNED runs: `agents-tuned-*` in .lab-cache.

Ch. 26 notes. No new lab module; the chapter reuses chapter 6's EXTRACTOR and service: `steps/kinds.py` puts
chapter 6's steps on the path and renders five kinds of the customer's own (fax = a table scanned three times,
manifest = two labels, pounds = a letter in lb, reply = quotes a closed shipment, us_label = month first) from chapter
6's labels; `customer.py` is the STAND-IN (weekly mix of 11 kinds, a demo of 20 e-mails/labels/letters, 8 answers it
gives only when asked); `criteria.py` judges each criterion met/missed/open on a 95 % Wilson interval
(`lab.evalstats.mean_ci(method="wilson")`), fingerprinted. Results: demo 20/20; week 0.650 straight through (invoices,
chats, manifests, pounds, replies 0.000, US labels 0.042); discovery: first answer 0.52 of volume, a random sample of
30 brings it to 0.88, targeted questions find the rest, requirements only from questions about costs and clerks;
criteria written after the demo all met, agreed ones 0 met / 5 open / 8 no data; random pilot of 200: 0.670
[0.602, 0.731], 3 met, 2 open (letters 22/25, faxes 12/12), 8 missed; demo gap 0.350 = 0.033 from the demo's own kinds
+ 0.317 from kinds it lacked. Exercises: fixes take the week to 0.704/0.714/0.860 (7 criteria met); confidence routing
cannot fit a one-in-ten clerk budget (the checks alone route 0.258); all 13 criteria decided by 0.83 of random pilots of
2,000; a 50-a-week canary decides the 0.90 criterion only after ~12 weeks. Weekend problem: a morning pilot of 60 of
the four commonest kinds reads 0.967 and leaves 7 criteria with no data; a random pilot of ~3,000 or a stratified one of
~1,800 decides every criterion with chance 0.95. The Wilson upper end for 0 of 1 is 0.793 (not 0.794: z^2/(1+z^2)).
The brief's paper file was never written: the outline marks none. Fig. 26.2's style name `out` is a TikZ key (fatal).

Ch. 27 notes. No lab module; all exact seeded simulations. `steps/desk.py`: 4,000 customers growing 0.4 % a week
to 6,034, gamma(4) rates of 0.25 a week, a renewal season peaking in week 5 (+0.55 in year 1, +0.40 in year 2: the
knob that breaks the last-year comparison), launch week 61, true effect 0.08, a tenth held out by crc32 of the id.
`chatbot.py`: chats (bar on a noisy confidence; 0.55 solvable; 0.60 of wrongly closed return) and ticket logs
(draft saves a quarter, reopened 0.14 against 0.04). Results: before-after -0.235 (season); last year -0.258, so
this year against last +0.031; holdout at 8 weeks -0.123 [-0.198, -0.047] (true -0.080; power only 0.52); power 0.78
(formula) / 0.81 (400 draws) at 26 weeks, standard error floored by customer spread; proxy: bar 0.8 -> 0.2 raises
deflection 0.381 -> 0.673, lowers resolved 0.990 -> 0.938 and tickets by a third; drafts 3.22 min saved, 1.44 with
reopens; report at 26 weeks -0.100 [-0.159, -0.042], 119 [49, 188] tickets a week. Weekend problem at stand-in prices
(0.80 a minute, 3,000 a month): 6,450 a month net [3,494, 9,406]; sign certain in 95 % of draws from about 17 weeks
(3.6 standard errors). Ledger F1 Brynjolfsson, Li, Raymond NBER w31161 (dated box). 11 pp against 15 planned: the
lesson needed no more; Phase C may add if the book runs short.

Ch. 28 notes. No lab module; the project runs every piece of the part on one STAND-IN customer, a freight
forwarder's help desk: `client.py` (2,000 clients; a mix of status 0.55, help 0.25, other 0.20; ids written SH-n,
SH n, shipment n or bare n at 0.80/0.10/0.07/0.03), `traffic.py` (a tenth held out by crc32; 100 key accounts write
only SH- and ask mostly for statuses; gamma(2) message rates; 6 clerk minutes a message), `system.py` (tools track,
search over the FAQ pages with `lab.rag` lexical search, handoff; versions 1-4 differ only in the id regex and the
keyword check), `criteria.py` (four agreed criteria judged on 95 % Wilson intervals, met/missed/open/no data),
`rollout.py` (stages 5/25/100 % in weeks 2-4) and `impact.py`. Results: a sample of 30 finds the three ways of
writing ids; v1 misses status right (0.795 [0.737, 0.843]); v2 on the eval suite of 400 (fingerprint cf4e509e786f)
meets wrong, the rest open; shadow pilot of 2,041 messages meets all; rollout 70/459/1,843 messages, all go on;
v3 (bare ids) sends 28 wrong answers to 27 clients and misses wrong on the suite (0.055); key accounts before-after
0.801 saved against the holdout's 0.643 [0.522, 0.764], 107 clerk hours a week [87, 128]; report: handoffs
2,385 of 7,171 (0.333). Traps: Scripted treats a two-parameter function (even with a default) as seeded; `lab.rag`
lexical search has no stopwords, so every question gets a page unless a keyword check refuses it; `mean_ci` raises on
an empty group; a `%` in a pgfplots CSV starts a comment (the stage labels are numbers and the tick labels are typed
in the tex). Ledger F1 Wilson 1927, as ch. 26.

**Phase C (2026-11-14).** `sources/PAUSE` absent. Term links: unwrap and relink, 936 links over 128 terms, the
same as before; no STOP or DROP needed (every linked phrase is a multi-word term; density like Books 9 and 10).
Fresh `latexmk -g`: 0/0/0. `tools/gates.sh book agents` was RED on two gates, both fixed: five listings over 40
lines (ch. 9 `cases.py`, ch. 10 `s06_attribute.py`, ch. 13 `library.py`, ch. 26 `kinds.py` and `criteria.py`),
each split in two at a function or method boundary; four helper files named like lab modules that Books 17-19 added
during the run (`lab/assistant.py`, `lab/probe.py`, `lab/tasks.py`): renamed ch. 27 `assistant.py` -> `chatbot.py`,
ch. 20 `probe.py` -> `probes.py`, ch. 18 `tasks.py` -> `screen_tasks.py`, ch. 21 `tasks.py` -> `bug_tasks.py`,
imports re-sorted, ch. 20 s01 recaptured (it lists the workspace, so it prints the file's name). Over-94 lines
left by the rename (two in ch. 20) and four older ones in ch. 18 and 21 exercises and figures rewrapped.
Ch. 1 s12 (MEASURED) not recaptured: the machine is not quiet (load 4-7 from the other writers); left for the main
session.

`tools/test_code.sh agents` GREEN: ruff clean, 28 pytest directories, 1,267 tests (reference included), 488
`\omcode` ranges, 282 steps, 271 outputs rerun with 0 problems, 1,314 chart CSVs. `tools/figdata.sh agents` reran
all 42 figure scripts (54 CSVs); figdata is untracked, so "no diff" was checked through the figure and prose tests,
all green. FIGCHECK has a row for each of the 60 figures. Numbers pass: every solution's numbers are asserted by its
chapter's `test_solutions.py` and `test_prose_numbers.py`, all green. Read-through: chapter openings read for voice;
no sentence repeated across chapters; every within-book forward reference points to the chapter that owns the notion.
A fresh `latexmk -g` after the renames failed once on `\texttt{screen_tasks.py}` (unescaped underscore): fixed in
ch. 18 and 21. Final: 576 pp, 0/0/0, `tools/gates.sh book agents` GREEN.

**Next action:** Phase D report (SubagentHandback). Book 16 is written.

Renamed in Phase A to avoid clashes: *stopping rule* (Book 6 ch. 23 owns it, another sense) became *stop condition*;
*discovery* became *requirements discovery*.

Don't rerun `make_briefs.py --book 16` once a ledger has rows: it never overwrites a ledger, and it rewrites
`DEFINITIONS.md`.

## The models (no paid API, no external model)

Every reply printed in the book names its tier: ASSISTANT (Book 9's, BASE, cached), ASSISTANT-S (on SMALL), TOOLMODEL
(Book 9 ch. 26), BASE, READER and EXTRACTOR (Book 16's own small models trained on generated worlds, cached CLI runs),
STAND-IN (a seeded program with printed knobs), REPLAY (our own runs recorded as JSONL). The brief's docstring has the
details. Evidence tiers: measured here; mechanism on a stand-in; not reproduced.

## Lab modules

Frozen (see `LAB_INTERFACE.md`): tools, agent, sandbox, toyrepo, llm, websim, agentkit. Model tiers added by the
stint: TOOLMODEL (`lab.llm.toolmodel`, SMALL fine-tuned on Book 9 ch. 26's recorded calc/lookup episodes) and DESK
(`lab.agentkit.desk_agent`, BASE fine-tuned on the desk oracle's episodes; the model-driven agent Book 18 attacks).
Later, each written with its chapter and frozen at that chapter's end: `lab/context.py` (ch. 3), `lab/rag.py`
(ch. 7-12), `lab/reader.py` (ch. 9), `lab/memory.py` (ch. 11), `lab/mcp_lite.py` (ch. 15), `lab/coder.py` (ch. 17),
`lab/desktop.py` (ch. 18).

## Ports

33000-33999: steps of chapter N use 33000 + 10 N to + 9; tests 33500 + 10 N to + 9.

## Data

Everything generated and seeded, or our own text (lab.corpus). No download.

### Data to approve

None.

## What Book 15 must contain

- Ch. 18 (search relevance): BM25 and hybrid retrieval, and the relevance metrics MRR and nDCG unless Book 11 ch. 3 takes
  them. Book 16 ch. 7 and 8 recall BM25 in two sentences, implement it in a step, and point to Book 15 ch. 18.
- Ch. 22 (A/B tests): peeking, sample-ratio mismatch, power for online experiments. Book 16 ch. 27 recalls Book 11 ch. 2's
  hypothesis test and points forward.
- Ch. 23 (causal inference): difference-in-differences; Book 16 ch. 27 points forward.

## What Book 18 must contain

- Ch. 1 and 4: *threat model*, *prompt injection* (direct and indirect). Book 16 ch. 10, 15 and 20 point forward and do
  not define them. Book 16 ch. 15 defines *trust boundary* and ch. 20 *sandbox*, *least privilege*, *permission
  policy*, *approval gate*, *approval fatigue*, *capability probe*: Book 18 recalls them.

## What Book 13 must contain

- Vision-language models reading screenshots (Book 16 ch. 18 points forward; its own grounding model is a small CNN).

## Page projection

(At ch. 10 and ch. 20.)

At ch. 20 (2026-11-14): chapters 1-20 print 350 pages (2-351, two part pages included) against 313 in the outline,
12 % over, not under: no compression is called for. The overrun is in the chapters with long helpers printed in full
(13: 19, 15: 20, 18: 19, 20: 20). Chapters 21-28 have 130 outline pages; at 12 % over they print about 146, so the
chapters land near 496 pages against the outline's 443.

At ch. 10 (2026-11-14): chapters 1-10 print 164 pages (8-171) against 156 in the outline, 5 % over. The solutions of
those ten chapters take 38 pages (192-229), about 3.8 a chapter. Chapters 11-28 have 287 outline pages; at 5 % over
they print about 302, so the chapters land near 466 pages against the outline's 443, and the whole PDF, with about
106 pages of solutions, front matter and index, near 590 pages.

## For the shared docs

(Traps and calibration, as they come.)

- `lab.tools.positional` fills properties in order, the last taking the rest: an optional property between two
  required ones swallows a word. Keep optional arguments last, or give the tool a second shape (Outbox keyed=True).
- A model's call needs room: TOOLMODEL's three-digit call is cut short at max_tokens=12 and comes back as text.
- The 64-token window of SMALL drops a third of the desk's send episodes: DESK is trained on BASE.
- Book 11's harness: `Results.score()` averages per item first, so its `se` with several seeds is over items, not
  replies. `Format.key` covers the render function's source, not its closure: give closures distinct names.
- A figure whose `\omcaption` follows `\end{tikzpicture}` without a blank line sets ``Figure'' beside the axis.

- A tabular whose rows come from `\input` cannot be followed by `\bottomrule` in the chapter (Misplaced \noalign):
  write the whole tabular, rules included, into the figdata file.
- `RLIMIT_NPROC` counts every process of the user, not the command's: on a laptop with 161 processes a limit of 6
  refuses the first fork, and bwrap under it fails to create its namespaces. Bound a command's processes with a PID
  namespace or a timeout and a process-group kill.
- CPython ignores SIGXFSZ, so a file-size limit makes its write fail with EFBIG (exit 1), not a kill by signal.
- A seeded stand-in shared by every task of a trial correlates the tasks: seed it per task and trial, or the
  trial-to-trial spread of a suite's score is too wide and its clustered intervals wrong.
- `lab.agentsuite.repo_task` overwrites `meta["kind"]` with "repo": keep a bug's own kind under another key.
- A chapter helper can start to shadow a lab module that another book adds later in the same run (here
  `assistant.py`, `probe.py`, `tasks.py`): the chapter gate does not run the module-names check, only the book gate
  and `test_code.sh` do. Name helpers after the chapter's world (`chatbot.py`, `bug_tasks.py`), not generic nouns.
- Renaming a helper to a name with an underscore breaks every `\texttt{name.py}` that mentions it (Missing $):
  `\omcode` paths are safe, prose is not.
- The book gate checks listing length (40 lines) and the chapter gate does not: run `tools/check_omcode.py` per
  chapter.
- `lab.harness.Scripted` treats any two-parameter function as seeded, even `lambda request, v=version`: bind the
  version in a closure of one parameter.
- `lab.rag` lexical search has no stopwords: every question shares a word with some page, so "no page" never
  happens without a keyword check of one's own.
- `lab.evalstats.mean_ci` raises on an empty list: judge an empty group as "no data" before calling it.
- 2026-11-14 17:40: closed by the main session (verified, not read in full): fresh build 0/0/0, gate GREEN, test_code GREEN under the 4 GB cap; no send-back.
