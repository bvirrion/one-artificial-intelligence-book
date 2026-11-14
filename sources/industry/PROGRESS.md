# Book 19 (The Industry) state

Slug `industry`, prefix `ind`, entry `one_ai_book_19_industry.tex`, 24 chapters in four parts (History 1-4, The Field
5-11, The Rules 12-16, Careers 17-24), outline ~373 pp all-in. One writer for the whole book, run file
`sources/BATCH_BOOKS_11_16-19.md`. Port 0 (no servers).

## Status

- **2026-11-13, Phase A done.** `tools/briefs/book19.py` lists all 24 chapters; `python3 tools/make_briefs.py --book 19`
  generated the 24 ledgers, `DEFINITIONS.md` (77 terms, no duplicate inside the book, none equal to a term already
  harvested over Books 1-10: 1,499 definitions), `part.tex`, `solutions/solutions.tex` and the empty chapters. Entry
  file copied from Book 10's (number, title, `\bookline`, part path only). `tools/term_config/book19_en.py` created
  empty. Skeleton built with TeX Live 2026: 37 pp, `tools/gates.sh log industry` 0/0/0 GREEN.
- **2026-11-13, sync applied** (run file "Sync decisions", SERIES_DEFINITIONS 2026-11-13 rulings, binding):
  *acceptable-use policy* lost to B18 ch. 6, removed by hand from ch. 6's defines and from `DEFINITIONS.md` (now a
  use); B18 ch. 13 owns *frontier safety framework*; PUE/data-centre power (B7 ch. 26) and hardware cost per run
  (B7 ch. 27) are recalled, not defined; every other claim granted. Listing floor 4 per lesson and 6 per project (in
  `tools/check_chapter.py`), at least one failure box per chapter. Search budget about 500. Bulk files (Epoch CSV,
  job-board JSON) still with the user: hand-typed tables only. No lab stint: **no new `code/lab/` module**; the cost
  model of ch. 11 and the table helpers stay chapter-local code (Book 19 is their only user), so nothing needs freezing.
  No author-written model replies (sync item 4).
- **2026-11-13, downloads approved by the user** (coordinator's message): Epoch AI notable-models CSV (licence checked on
  epoch.ai/data/ai-models: CC BY 4.0, recorded in `data/industry/LICENSES.md`) and the public job boards of Anthropic,
  xAI, Scale AI (Greenhouse) and OpenAI, Cohere (Ashby). Listed in `data/industry/SOURCES.json` with sha256 pins, fetched
  once on 2026-11-13 by `tools/fetch_data.py industry` into `.data-cache/industry/` (about 34 MB, not committed).
  Committed: only derived tables (Epoch: the columns and rows used; boards: counts by role and skill named), each with
  ledger rows, every count in a dated box. Tests that read the raw files are `reference` (CI has no cache).
- **Next action:** none: Phase C done 2026-11-14 (see the end of this file); Phase D report sent.
- **Budget:** about 108 web searches used of ~500 (ch. 11-13: about 13; ch. 14: about 23; ch. 15: about 8; ch. 16: about 1) (ch. 10: 1 search; sources read by curl from anthropic.com, claude.com,
  developers.googleblog.com, ai.google.dev, gemini.google, api-docs.deepseek.com, mistral.ai, epoch.ai, microsoft.com,
  ipo.anthropic.com; one WebFetch).
- Do not rerun `make_briefs.py --book 19` once a ledger has rows or `DEFINITIONS.md` is edited by hand: it never
  overwrites a ledger and it rewrites the map. Patch by hand, or remove one ledger file by exact name first.

## What kind of book this is

A reference book with the fewest tutorials of the series. Its code is analysis over small derived tables typed by hand
from public pages, filings, papers and court records (`data/industry/*.csv`, one ledger id per row, `LICENSES.md`), and a
few small reproductions on stand-ins (a perceptron on XOR, a toy expert system, an exact-match metric on generated
scores, an audit of this repository's own project folders). Every chapter still has captured outputs, at least one
`failure` box with real output (an analysis mistake made on our own table, then fixed), 8 exercises, a weekend problem
and 5-8 interview questions.

**Honest listing counts** (in each brief's "kind" line): ch. 1 8, 2 7, 3 7, 4 8, 5 6, 6 7, 7 8, 8 6, 9 6, 10 7,
11 10 (project), 12 5, 13 5, 14 5, 15 4, 16 6, 17 7, 18 5, 19 5, 20 5, 21 5, 22 7, 23 7, 24 9 (project): 160 in all.
`tools/check_chapter.py` demands 10 per lesson chapter, so 20 of the 22 lessons would fail it as written. Asked of the
main session in the Phase A report: a per-book floor for `industry` (for instance 4 per lesson, 6 per project), or a
ruling to pad. Until the sync answers, chapters are written at these counts.

## Rules special to this book (from the run file; binding)

- No individual's pay anywhere: pay appears only as structure, firm-posted ranges for a role (dated), or official
  occupational statistics. No executive's or named employee's pay, even from a proxy statement.
- A practice, number or event is attributed to a named organisation only with a ledger row for exactly that
  attribution. Every lab held to the same standard: same kind of source, same kind of claim, same sampling rule (the
  same number of postings per lab; system cards sampled by one rule; equal treatment of defendants in case tables).
- Law, regulation, cases, prices, postings, headcounts, valuations, revenues: `dated` boxes, neutral, "as of" dates,
  no legal advice. Criticism only from court or regulator records, with the outcome.
- Volatile facts after the model's knowledge cutoff (mid-2026) are the norm here: search for the latest release of
  every rule, case and price before writing its box (quant trap: a rule proposed for repeal while being written about).
- New lab and company names go in `tools/firm_names.txt` (append-only, under `# Book 19:`), each with a ledger row.
  Planned additions as chapters use them: Google, Alphabet, Amazon, Oracle, CoreWeave, TSMC, AMD, Intel, ASML, SK hynix,
  Samsung, Micron, Broadcom, Alibaba, Ai2, EleutherAI, Stability AI, Midjourney, Reddit, Shutterstock, News Corp,
  Axel Springer, Surge AI, Mercor, METR, Epoch AI, Character.AI if used, Air Canada, Thomson Reuters, Getty Images, GEMA.
- Nothing about the user. No interview question attributed to a firm; all questions new.

## Page plan

Outline ~373 pp all-in (22 lessons of 15-16 pp, two projects of 20). Plan: lesson ~11-12 body pages plus ~3.5-4 of
solutions; project ~15 + 5. Reference chapters have fewer listings and more tables and dated boxes, so the calibration of
Books 1-10 (16-50 % over) may not carry over; projection at ch. 10 and ch. 20 as the run file asks.

## Data plan (no download)

All tables are typed by hand from pages read, one ledger id per row, under `data/industry/`, with `LICENSES.md` ("facts
from the cited pages; the table itself CC BY-NC-SA 4.0"), in the shape of `data/inference/*.csv`. CSV labels without
commas. Planned tables: `timeline.csv` (1), `ilsvrc.csv` (2), `releases.csv` (3, 5, 6), `models.csv` (4, 11, 12, 13),
`accelerators.csv` (4, 7), `orgs.csv` and `org_aliases.csv` (5), `licences.csv` (6), `capex.csv`, `useful_life.csv`,
`rpo.csv` (7), `supply.csv`, `power.csv`, `export_rules.csv` (8), `deals.csv` (9), `api_prices_history.csv` (10),
`ai_act_dates.csv` (12), `instruments.csv`, `thresholds.csv` (13), `cases.csv` (14), `enforcement.csv` (15),
`cards.csv`, `third_party_evals.csv` (16), `postings.csv` (17-21, 23, 24), `venues.csv` (18), `oews.csv` (20).
Generated data, seeded and said so in print: per-digit scores (3), subscriber usage (10), demand curves (11), share-price
paths (23). Bundled: scikit-learn digits (2). Our own: the outline (24), this repository's project folders (22), the
coverage audit's counts (17), the cached BASE model (3).

### Data to approve

None is needed: every chapter can be written on hand-typed tables. Two bulk files would make chapters stronger, and are
listed for the user's decision (not fetched, not probed):

1. **Epoch AI, "Data on Notable AI Models"** (epoch.ai/data, CSV of about a thousand models with parameters, training
   compute, dataset size, cost estimates and sources; licence stated by Epoch as CC BY 4.0, to verify; a few MB). Why:
   ch. 4's trend and ch. 5's counts on a consistent, documented table instead of about 25 hand-typed rows. Without it,
   ch. 4 says its table holds only models whose own reports state their numbers.
2. **Public job-board snapshots** (Greenhouse and Ashby public JSON APIs, the boards the coverage audit read on
   2026-11-05: Anthropic, OpenAI, xAI, Cohere, Scale; a few MB; postings are the firms' text, so only derived counts and
   short typed requirement lines would be kept). Why: ch. 17-21 on all open postings instead of about 40 read one at a
   time. Without it, those chapters read the same number of postings per lab by hand and say so.

## Lab modules (proposed at Phase A; dropped at the sync: the code stays chapter-local)

| Module | Signatures | Taught in |
|---|---|---|
| `lab/costmodel.py` | `TrainingRun(params, tokens, active_params=None, stated_flops=None, gpu_hours=None, price_per_gpu_hour=None)`; `run_flops(run, rule="6PD") -> float`; `implied_utilisation(run, peak_flops) -> float`; `final_run_cost(run, price=None) -> float`; `Programme(final, lines)` with lines `{name: (low, base, high, source)}`; `programme_cost(prog, at="base") -> float`; `serving_year(tokens_per_day, cost_per_million) -> float`; `tornado(fn, base, ranges) -> list[dict]`; `monte_carlo(fn, ranges, n=10000, seed=0) -> np.ndarray` | 11 (used in 4, 7, 10) |
| `lab/pubtables.py` | `load(name) -> list[dict]` (reads `data/industry/<name>.csv`, typed columns); `ledger_ids(slug="industry") -> set[str]`; `check_cited(rows) -> list[str]` (rows whose ledger id is missing from every ledger of the book); `as_of(rows, date) -> list[dict]` | 1 (used throughout) |

Existing modules called: `lab.accounting.flops` (4, 11), `lab.runplan.plan` (11, recalled from Book 6 ch. 24),
`lab.base_model` and `lab.sampling` (3, cached BASE), possibly `lab.dedup.recitation_rate` (14) and `lab.privacy`
(15). Nothing is called from Books 11, 16, 17 or 18.

## Source plan and search budget

Estimate **about 480 web searches and about 1,000 direct fetches**, above the default 400, because Part III's law and
cases move after the model's cutoff and every row of every table is a fetched source:

| Part | Chapters | Searches | Fetches | Heaviest |
|---|---|---|---|---|
| I History | 1-4 | ~70 | ~180 | ch. 4: ~25 model rows from their own papers (arXiv API, model cards) |
| II The field | 5-11 | ~185 | ~380 | ch. 7 (10-K XBRL via data.sec.gov), ch. 8 (annual reports, IEA, BIS rules), ch. 9-10 (deals, prices: each from the parties' own statements) |
| III The rules | 12-16 | ~135 | ~280 | ch. 13 (five jurisdictions, status as of Nov 2026), ch. 14 (dockets and opinions) |
| IV Careers | 17-24 | ~90 | ~160 | ch. 17: ~40 postings read one at a time, the same count per lab |

Prefer known primary URLs over searches: EUR-Lex via `publications.europa.eu/resource/celex/<CELEX>` with an XHTML
Accept header, the Federal Register API, `data.sec.gov` company facts and submissions (plain research UA works), arXiv
API, court opinion pages and CourtListener RECAP docket pages, regulators' own sites, labs' own pages.

**Reachability, checked 2026-11-13 (HEAD only, generic UA):** `data.sec.gov` 200; `www.sec.gov` 403 (needs a contact
e-mail in the UA: never; use XBRL company facts or the Internet Archive); `eur-lex.europa.eu` 202 (bot challenge; use
the CELEX resource URL); CourtListener v4 search API 401 (needs a token: use docket and opinion web pages instead);
`bls.gov` 403 (Internet Archive copy of the page); `jmc.stanford.edu` timed out (another copy of the Dartmouth proposal,
e.g. AI Magazine's 2006 reprint); `copyright.gov`, `artificialintelligenceact.eu` (secondary, for orientation only),
`hai.stanford.edu`, Greenhouse public API 200. If searches run out: the fallbacks of the quant guide section 9.

Running count: Phase A used 0 web searches and 12 HEAD probes.

## Uses from other books (recalled with prose pointers, never redefined)

Written books: B1 (Monte Carlo estimate ch. 20, bootstrap ch. 21, backpropagation as reverse mode ch. 12); B2 (heuristic,
A* ch. 1, STRIPS, classical planning ch. 3, overfitting ch. 5); B3 (multilayer perceptron ch. 7, dropout ch. 13,
convolutional network ch. 16, LSTM ch. 18, attention ch. 19, transformer ch. 20, fine-tuning ch. 21, memorisation
ch. 27); B4 (self-play, AlphaZero ch. 17); B5 (FLOP, parameter count ch. 12, GPT ch. 8, mixture of experts ch. 18, model
release, model config ch. 19, knowledge cutoff ch. 27); B6 (web crawl, opt-out signal, licence metadata, data
provenance ch. 2; synthetic data ch. 7; personal data, PII detector, scrubbing, contamination ch. 8; model card, rerun
test, run manifest ch. 17; scaling law ch. 18; compute budget, compute-optimal model, tokens per parameter ch. 19; run
plan, risk register ch. 24; training logbook ch. 25); B8 (collectives ch. 2, scheduling, useful utilisation ch. 17,
experiment tracking, lineage ch. 22, research platform ch. 26); B9 (few-shot prompt ch. 1, RLHF ch. 6, rater guideline,
inter-rater agreement, gold question, expert data ch. 12, task environment ch. 19, behaviour specification ch. 23,
distillation ch. 27); B10 (utilisation, goodput ch. 9, prompt caching ch. 12, serving engine ch. 16, cost per token,
amortised hardware cost, blended token price, batch tier ch. 24).

This run: B11 (hypothesis testing ch. 2, benchmark design ch. 4, contamination by other paths ch. 5, eval harness ch. 8,
reproducing ch. 24, writing ch. 25, choosing problems ch. 26, automated AI research ch. 27, full reproduction ch. 28);
B16 (working with customers ch. 26, measuring impact ch. 27); B17 (interpretability ch. 1, alignment ch. 10, as
pointers); B18 (threat modelling ch. 1, red-teaming ch. 5, monitoring ch. 6, weight security ch. 10, membership
inference ch. 11, differential privacy ch. 12, frontier safety frameworks ch. 13, dangerous-capability evaluations
ch. 14).

## What Book 7 must contain

(Pointers this book will print; Book 7 is skipped for now.)
- GPU, accelerator, TPU (Book 7 ch. 3-4): ch. 2, 4, 7, 8 recall them in a sentence.
- GPU memory and memory bandwidth, including HBM (ch. 3, 5): ch. 8 recalls.
- CUDA, Triton (ch. 9-10): ch. 20 names them as posting keywords.
- NVLink, InfiniBand (ch. 21): ch. 8 names them.
- Data centres and power, PUE (ch. 26): ch. 7 and 8 recall PUE in a sentence and use operators' published values.
- Cost per run and per token (ch. 27): ch. 7 and 11 give the finance view (capex, useful life, TCO, final-run and
  programme cost); Book 7 ch. 27 should recall those terms or the sync should rule.

## What Books 12-15 must contain

- Book 12 ch. 1 (generative model) and Books 12-13 (image and video generation): ch. 14 names image-generation cases.
- Book 14 (AI for science, AlphaFold): ch. 3's timeline may name it in a dated line.
- Book 15 ch. 19 (ads and auctions), ch. 22 (A/B tests), ch. 26 (data science on an AI product): ch. 10 and 21 point
  forward.

## For the shared docs

- `tools/check_chapter.py`'s floor of 10 listings does not fit a reference book (see the listing counts above).
- Old numbering survives in planning files (not in print): `tools/briefs/book6.py:94` and
  `sources/pretraining/02-where-training-text-comes-from.md:9` say "copyright and training data (B18 ch. 14)" and
  "data markets (B18 ch. 9)": now Book 19 ch. 14 and ch. 9. The printed chapters already say Book~19.

## Chapter log

Searches used: about 28 web searches (budget ~500), about 300 direct fetches (ch. 3 read 81 arXiv search pages, 15,914 titles).

- **Ch. 1 From Dartmouth to Expert Systems, done 2026-11-13.** Body pp. 2-17 (16 pp) plus about 3.5 pp of
  solutions: ~19.5 pp all-in against 15 planned (+30 %). 9 listings (8 steps), 8 outputs, 2 failures (nolearn, wrong),
  3 figures, 1 dated box, 14 ledger rows, 8 exercises, problem of 20 questions, 6 interview questions; 21 tests
  (2 reference); chapter, sources and firms gates GREEN; book 0/0/0. Data: `data/industry/timeline.csv` (19 rows).
  Found in a source: the Dartmouth proposal's six budget lines add to $13,000 against its printed $13,500 (both of
  McCarthy's copies); used in ex. 1 and the problem. Sources disagree on the Fifth Generation end (1992 vs extended
  from 1993); both printed. `tools/firm_names.txt`: IBM, Digital Equipment Corporation, Symbolics, Sun Microsystems.
  Not mine but red in `make test-code`: 9 Book 5 exercise files named `harness.py` now shadow the new
  `lab/harness.py` (Book 11's stint module); reported, not touched. **Length:** trim later chapters toward 12 body
  pages (fewer prose paragraphs per listing, shorter solutions).
- **Ch. 2 The Statistical Turn and the Neural Revival, done 2026-11-13.** Body pp. 24-35 (12 pp) plus about 4 pp of
  solutions: ~16 pp all-in against 15 planned (+7 %). 7 listings (7 steps), 7 outputs, 1 failure (wrong: a top-1 figure
  on the 2010 test set in a top-5 series makes 2012 a regression), 1 paper file (AlexNet), 3 figures, 0 dated boxes
  (history only), 18 ledger rows, 8 exercises, problem of 20 questions (named result: the 2012 gap is 53.6 standard
  errors), 6 interview questions; 23 tests (6 reference: the scikit-learn fits); chapter, sources and firms gates GREEN;
  book 0/0/0 (72 pp). Data: `ilsvrc.csv` (18 rows, results pages via the Internet Archive since image-net.org refuses
  connections), `headline.csv` (2), `spread.csv` (5). Found: the AlexNet abstract's 15.3 % is the entry with extra
  ImageNet Fall 2011 data; on the supplied data the challenge page gives 16.42 % (both printed, labelled). Russakovsky's
  bootstrap 99.9 % intervals match the binomial ones to 0.02 points (ex. 5).
- **Ch. 3 The Transformer Era, done 2026-11-13.** Body pp. 36-49 (14 pp) plus about 4.5 pp of solutions: ~18.5 pp
  all-in against 15 (+23 %). 8 listings (8 steps), 8 outputs, 2 failures (wrong: exact match makes a smooth generated
  family "emerge"; wrong: arXiv's title search matches the stem, so 140 of 146 "transformer" results in 2016 are
  "transform"/"transformation"), 1 paper file (GPT-3), 3 figures, 2 dated boxes (reasoning-model announcements, one
  page per lab: OpenAI, Google, DeepSeek, Anthropic; arXiv counts), 22 ledger rows, 8 exercises, problem of 20, 6
  interview questions; 27 tests (3 reference: base model); gates GREEN; book 0/0/0 (88 pp). Data: `releases.csv` (24
  rows, GPT-2 dates month-precision), `arxiv_transformer.csv` (search hits and literal-title counts, every title read).
  Measured: our BASE model shows no in-context learning even on a continuous metric (log-prob of the answer falls
  from -3.358 to -3.614 with three examples). openai.com refuses the client: its pages read through the Internet
  Archive. **Length:** two chapters over; ch. 4 on aims at 11-12 body pages (fewer exercises' prose, shorter boxes).
- **Ch. 4 The Scaling Record, done 2026-11-13.** Body pp. 51-62 (12 pp) plus about 3 pp of solutions: ~15 pp all-in
  against 15 planned (on budget). 8 listings (8 steps), 8 outputs, 1 failure (wrong: $6PD$ with total parameters makes
  DeepSeek-V3 1.57 times Llama 3.1 405B; active parameters give 18.1 times less, within 1 % of Epoch's 3.3e24),
  3 figures, 1 dated box (Epoch's table: counts and the four rows at or above 1e26, all Epoch's estimates), 19 ledger
  rows, 8 exercises, problem of 20 questions (named result: the line through the 3 largest of each year reaches 1e26 at
  2024.96, 95 % 2024.47-2025.47; the first row above it is Epoch's estimate for Grok 3, Feb 2025), 6 interview
  questions; 27 tests (1 reference: the derived Epoch table against the raw download); chapter, sources and firms
  gates GREEN; book 0/0/0 (103 pp). Data: `models.csv` (8), `accelerators.csv` (4), `epoch_models.csv` (481, derived by
  `derive/derive_epoch.py` from the approved download, CC BY 4.0). Findings: Gopher's compute is 6.31e23 in its own
  report and 5.76e23 in the Chinchilla paper (same organisation); doubling time 5.7 months (5.4-6.1) on all rows, 4.7
  to 5.7 across six defensible subsets, wider than the bootstrap; the GPT-4 report, the Gemini 1.0 report and the
  Claude 3 model card state no size for their largest models (equal claim, same kind of source for each). Hardware
  price-performance uses four NVIDIA consumer cards in FP32 (the only list prices found), limits stated in the text.
- **Ch. 5 Kinds of Lab, done 2026-11-13.** Body pp. 64-72 (9 pp) plus about 3.5 pp of solutions: ~12.5 pp all-in
  against 15 planned (-17 %). 6 listings (6 steps), 6 outputs, 1 failure (wrong: a plain name join of 2023 gives Google
  DeepMind 12 and Meta AI = OpenAI = 7; with a dated alias table and split rows, Google DeepMind 16, Google's units 25,
  Meta 12, and Stanford 8 hidden in joint rows), 2 figures (stacked kinds by year; alias schematic), 2 dated boxes
  (structures from each organisation's own page; AI Index figures), 12 ledger rows, 8 exercises, problem of 20
  questions on an invented field (named result: top five of 2023 split 60/20/20 % big-tech/frontier/startup with the
  alias table, a fifth unclassified without), 6 interview questions; 26 tests (1 reference); gates GREEN; book 0/0/0
  (116 pp). Data: `orgs.csv` (7), `aliases.csv` (10), `ai_index.csv` (6), `epoch_orgs.csv` (880, derived by
  `derive/derive_epoch_orgs.py`, CC BY 4.0). Findings: Epoch writes some 2015 models under "Google DeepMind" and
  uses "DeepMind" until 2024 (names not dated); the AI Index's 60 % for 2023 matches industry alone (58.0 %), not
  with collaborations (83.2 %); today's table holds 58/31/8 models of 2024 for US/China/Europe against the Index's
  40/15/3 (snapshot of 17 March 2025); since 2023 most frontier labs' rows have no compute estimate (OpenAI 52 of 59),
  so a frontier definition resting on Epoch's flag favours labs that disclose. `tools/firm_names.txt`: Alibaba, Ai2,
  EleutherAI. Only own-page structure claims for each lab (equal treatment); no funding figures.
- **Ch. 6 Open and Closed Models, done 2026-11-13.** Body pp. 74-85 (12 pp) plus about 3.5 pp of solutions: ~15.5 pp
  all-in against 15 planned (+3 %). 6 listings (6 steps), 6 outputs, 1 failure (wrong: a checker keyed on the family's
  newest licence approves 3 of 45 uses the release's own terms forbid: Gemma 3 under the Gemma Terms and their
  prohibited-use policy while Gemma 4 is Apache 2.0; Qwen2.5-72B's 100M-user clause while Qwen2.5-7B is Apache 2.0),
  2 figures (Solaiman's release gradient; open against closed compute records), 4 dated boxes (OSAID; four licences;
  NTIA; Epoch's gap report), 19 ledger rows, 8 exercises, problem of 20 on an invented lab (named result: the component
  matrix of the chosen release), 6 interview questions; 23 tests (1 reference); gates GREEN; book 0/0/0 (130 pp).
  Data: `licences.csv` (9, typed from each licence), `epoch_open.csv` (747, derived by `derive/derive_epoch_open.py`,
  CC BY 4.0). Findings: Epoch labels the base Qwen2.5-72B "unrestricted" and its instruct version "restricted use",
  both shipping the same Qwen License Agreement with its 100M clause (read on both model pages); compute-record lag
  median 14.3 months (13 matched, 0.9-30.1), GPT-4 to Llama 3.1-405B 16.3 against Epoch's report's 16; no open
  estimate has reached Gemini 1.0 Ultra's 5e25 (Dec 2023), so the lag measured at each date is 35.2 months and growing,
  but 60 of 65 non-open models of 2026 have no estimate. Deviation from the brief: the gap chart uses training compute
  (from the approved table), not a benchmark series, and the OSI step became prose and a dated box (OSI's own list).
- **Ch. 7 The Economics of Compute, done 2026-11-13.** Body pp. 86-97 (12 pp) plus about 3.5 pp of solutions: ~15.5 pp
  all-in against 16 planned (-3 %). 9 listings (9 steps), 9 outputs, 1 failure (wrong: the same cluster costed at five
  and six years makes Firm B 16.7 % cheaper; real case: Microsoft's depreciation fell from $12.6B to $11.0B in FY2023
  on its four-to-six-year change while its capex rose), 3 figures, 4 dated boxes (capex, lives, prices, backlog), 15
  ledger rows, 8 exercises, problem of 20 (named result: break-even utilisation 33 % at five years against Lambda's
  $5.54 256-GPU cluster price, on invented inputs), 6 interview questions; 24 tests; gates GREEN; book 0/0/0 (144 pp).
  Data: `capex.csv` (12), `useful_life.csv` (6), `rpo.csv` (4), `compute_inputs.csv` (13, five invented and marked).
  Sources: 10-Ks read as PDF/Word copies served by the firms' IR hosts (Alphabet's q4cdn, Microsoft's cdn, CoreWeave's
  q4cdn) or a newspaper's filing archive (Amazon, Meta); Alphabet's 2023 10-K through WebFetch. **Not used:** the
  data.sec.gov XBRL API (the brief's plan): the permission classifier refused it as a bulk-data request, and the
  years were cut to 2023-2025, each firm's latest 10-K. Oracle left out (equal treatment: four filers plus one GPU
  cloud). Findings: Amazon is the only firm that shortened a life (2025, citing AI's pace); RPO figures are four
  different measures (Microsoft's includes all commercial, Amazon's only contracts over a year); CoreWeave's RPO is
  11.8 years of its 2025 revenue, one customer 67 % of revenue. `tools/firm_names.txt`: Alphabet, CoreWeave, Lambda.
- **Ch. 8 The Hardware Supply Chain, done 2026-11-13.** Body pp. 91-103 (13 pp) plus about 3.5 pp of solutions: ~16.5 pp
  all-in against 15 planned (+10 %). 7 listings (7 steps), 7 outputs, 1 failure (wrong: each HBM supplier at its
  largest share in any report sums to 118 %, HHI 5,626, against 3,913 on one basis and quarter), 3 figures (chain
  schematic as NVIDIA's FY2026 10-K names it; HHI by stage with the 1,800 line; IEA/LBNL electricity with ranges), 5
  dated boxes (chain, shares, Merger Guidelines, power, export rules), 22 ledger rows, 8 exercises, problem of 20 on an
  invented five-stage chain (named result: the binding stage, packaging at 80 % for nine months then tools at 90 % to
  month 18), 6 interview questions; 25 tests; gates GREEN; book 0/0/0 (159 pp). Data: `supply.csv` (35),
  `power.csv` (11), `datacentre_chips.csv` (3), `export_rules.csv` (5), `export_caps.csv` (4), all hand-typed.
  Sources: the five BIS rules read in full text from govinfo.gov (federalregister.gov serves a CAPTCHA to clients; its
  API, a bulk route, not used); Counterpoint via WebFetch; TSMC's 2025 annual report chapter fetched by WebFetch and
  text-extracted locally (TSMC hosts refuse curl). Deviations from the brief: the hook and the failure use HBM shares
  (118 %), not accelerator shares (no accelerator market share on one basis in the sources read); the mixed table mixes
  quarters of one basis, and ex. 3 shows the two bases of one quarter (4,762 against 4,574); sections reordered so the
  listing arc runs in order (concentration before power); an s07 listing counts the 2025 rule's caps in H100s (790M TPP
  = 49,899; LPP 26.9M = 1,699). Not stated in any source read: advanced-packaging capacity or shares, accelerator
  market shares, ASML's EUV unit count (only secondary). Findings: the BIS press release of 2025-05-13 says the
  diffusion rule "was issued on January 15, 2025" while the rule text says effective January 13 (published the 15th:
  both right); the A100's TPP (4,992) sits just above the 4,800 line; LBNL's low 2028 rate (13.1 %/yr) equals its
  2014-2023 rate. `tools/firm_names.txt`: TSMC, ASML, SK hynix, Samsung, Micron, SMIC, UMC, GlobalFoundries, Hon Hai,
  Wistron, Fabrinet, Counterpoint, AMD.
- **Ch. 9 Data Markets, done 2026-11-13.** Body pp. 104-113 (10 pp) plus about 3.5 pp of solutions: ~13.5 pp all-in
  against 15 planned (-10 %). 6 listings (6 steps), 6 outputs, 1 failure (wrong: Reddit's $203.0M contract value
  over 2-3 years summed with Wiley's $23M and $40M of fiscal-year revenue = $266.0M, a number that measures nothing),
  2 figures (three revenue lines that include data; cost per item against majority reliability), 3 dated boxes
  (deals, revenue lines, vendors), 18 ledger rows, 8 exercises, problem of 20 (named result: the cost per usable pair,
  $5.65 in house, $2.77-6.58 bought, $0.087 synthetic on invented inputs), 6 interview questions; 19 tests; gates
  GREEN; book 0/0/0 (172 pp). Data: `deals.csv` (8), `data_revenue.csv` (8), `vendors.csv` (5),
  `vendor_figures.csv` (6), all hand-typed. Sources: Reddit S-1 and 10-K, Shutterstock 10-K by curl from sec.gov
  Archives (the EDGAR company browse page refuses clients, so filing URLs came from searches); Wiley's release via
  WebFetch; Appen's ASX announcement from a news site's copy. Deviations from the brief: no press-reported deal values
  at all (the brief allowed them flagged; none could be traced to a party or filing), so the hook uses filed or stated
  figures; the first chart is revenue lines, not deals by year (only one deal states a term); sections reordered to
  follow the listing arc. Findings: Reddit's S-1 says one partner held substantially all licensing contract value, its
  2024 10-K says two; Scale ("90% of the world's leading generative AI model builders") and Labelbox ("Over 90% of
  leading US AI labs") each claim 90 % on undefined bases; Appen's Google contract was 30.3 % of its FY2023 revenue
  and ended on two months' notice. `tools/firm_names.txt`: Reddit, Wiley, Shutterstock, Appen, Labelbox, Mercor,
  Surge AI, News Corp, Financial Times, Associated Press, Upwork. Ch. 8 ledger gained F23 (Google PUE, cited in prose).
- **Ch. 10 Business Models, done 2026-11-13.** Body pp. 114-126 (13 pp) plus about 3.5 pp of solutions: ~16.5 pp
  all-in against 15 planned (+10 %). 8 listings (8 steps), 8 outputs, 1 failure (wrong: a flat plan costed at its
  median subscriber, 80 % margin, while the plan's gross margin is -14.8 %), 3 figures (launch prices on a log axis with
  Epoch's fixed-capability line; cumulative margin from the lightest subscriber at $20 and $30; one lab's filed revenue
  against its run-rate statements), 5 dated boxes (prices, decline, plans, run-rate statements, filing), 25 ledger rows,
  8 exercises, problem of 20 (named result: the break-even cap, 15.43M tokens at $20 and 30.86M at $40 on invented
  inputs), 6 interview questions; 32 tests; gates GREEN; book 0/0/0 (187 pp). Data: `api_prices_history.csv` (14),
  `price_fixed_capability.csv` (6), `price_decline_rates.csv` (5), `consumer_plans.csv` (10),
  `runrate_statements.csv` (10), `filed_revenue.csv` (12), all hand-typed. Sources: each provider's own announcement or
  pricing page (Anthropic, Google, DeepSeek, Mistral AI); OpenAI's pages refuse our reader, so OpenAI has no price or
  statement in the chapter (said in the dated boxes). Anthropic's European prospectus (dated 2026-11-11, BaFin-approved,
  offering under way) and its financial statements, read from ipo.anthropic.com: the only lab figures in a filing; the
  chapter describes the filing and says it does not assess the offering. Deviations from the brief: the failure costs
  the plan at the median subscriber, not the mean (the mean subscriber's margin is the plan's margin by definition, so a
  mean cannot hide the tail); an eighth listing (s08_filed) reads the statements and the filing; the third figure
  draws the filed quarters, not a generated series (s07 keeps the generated one); a Gemini launch price comes from
  Google's pricing page plus the GA post's "same price point as before" (2.5 Pro). Findings: our fit on Epoch's six
  GPT-4-level points gives 42.6x a year against its 40x, but leaving out one point moves it from 31.4x to 75.9x (a
  staircase, not a slope); tier prices moved the other way (Claude Haiku x4, Gemini Flash x6.48); Gemini 2.5 Flash's
  GA repricing raised input and cut output, dearer above 6.67 input tokens per output; the filing defines run-rate as
  28 days x 13 plus subscriptions x 12, the stated run-rate was 1.96x and 2.01x trailing revenue, the filed gross margin
  ran 36.6 %, -94.8 %, 39.5 % and 85.5 % (nine months of 2026), and training and free-use compute sit outside cost of
  revenue (at most $4.8bn of $18.8bn of compute in nine months); the filing's Q4 2025 growth (47.6 %) matches its own
  "48 %". `tools/firm_names.txt`: no new name (Anthropic, Google, DeepSeek, Mistral, Microsoft already listed).
- **Page projection at ch. 10.** Chapters 1-10 all-in: 19.5, 16, 18.5, 15, 12.5, 15.5, 15.5, 16.5, 13.5, 16.5 = ~159 pp
  against ~152 planned (+5 %). Remaining 14 chapters planned at ~221 pp (12 lessons of 15-16, two projects of 20);
  at +5 % about 232 pp. Book about 391 pp of chapters and solutions, about 420 pp as built with front matter and part
  pages, against the outline's ~373 (+5 %). No cut needed.
- **Ch. 11 Project: A Cost Model of a Training Run, done 2026-11-13.** Body pp. 127-141 (15 pp) plus about 3.5 pp of
  solutions: ~18.5 pp all-in against 20 planned (-8 %). 16 listings (a chapter-local module `costmodel.py` printed in
  six pieces, and 10 steps, all new files), 10 outputs, 2 failures (wrong: the final run's $5.576M taken as the cost of
  a model, "a $100M budget builds 17.9"; wrong: a mutant that counts a mixture of experts' total parameters, which the
  cost check passes and the bound on delivered FLOP/s catches at 5,937 TFLOP/s against a 1,979 peak), 4 figures (the
  bill as nested boxes; cumulative life cost at three demand plateaus; a tornado of both runs; the Monte Carlo
  histogram with P10/P50/P90), 3 dated boxes (record, prices and wage, published estimates), 7 ledger rows, 8
  exercises, problem of 20 (named result: a hypothetical 5e26-FLOP programme at 3.47x its final run, 2.74-4.41x P10-P90,
  on stated ranges), 6 interview questions; 36 tests; gates GREEN; book 0/0/0 (204 pp). Data: `runs.csv` (2),
  `run_stages.csv` (6), `cost_inputs.csv` (9, five assumed or record-informed). Sources: DeepSeek-V3 report, Llama 3
  paper and 3.1 model card, NVIDIA's H100 page, Lambda's pricing page, BLS OOH, AI Index 2025 ch. 1. Deviations from the
  brief: the model lives in the chapter's own `costmodel.py`, imported by each step through `sys.path`, not in
  `lab.costmodel` (existing `code/lab/` files are not ours to edit); the programme and the second run share one step
  (s05) and the failure moved to s04, so the arc is record, flops, final, headline, programme, serving, lifetime,
  tornado, mc, acceptance; the acceptance test asks for the stated figures as rounded (the cost equal to $5.576M, the compute to two digits)
  plus a bound on delivered FLOP/s, since "to the cent" is finer than either report states; no H800 peak is published
  on NVIDIA's pages read, so the H100's dense FP8 peak serves as an upper bound, said in the text. Findings: both runs
  delivered about 340 TFLOP/s a GPU over their stated hours (34.5 % of the H100's dense 16-bit peak), below Llama 3's
  stated 38-43 % MFU because the card's hours include more than the main run (9-20 % of them, ex. 4); the AI Index's
  $170M for Llama 3.1 405B implies $5.51 a GPU-hour; at base the programme is 12.4x the final run for DeepSeek-V3 and
  3.5x for Llama 3.1 405B, so a single multiplier carries one scale's assumptions to another (ex. 7: 55x at $1M, 3.1x
  in the limit); the Llama 3.1 card's emissions are 0.29 kg CO2eq per GPU-hour for all three models, consistent with
  one factor applied to hours. `tools/firm_names.txt`: no new name (DeepSeek, Meta, NVIDIA, Lambda already listed).
- **Ch. 12 The EU AI Act, done 2026-11-13.** Body pp. 143-155 (13 pp) plus about 3.5 pp of solutions: ~16.5 pp all-in
  against 15 planned (+10 %). 6 listings (5 steps, s04 printed in two pieces), 5 outputs, 1 failure (wrong: dates
  rebuilt from 6/12/24/36-month offsets counted from publication, each 21 days early), 3 figures (the two tracks with
  articles; ch. 4's models' compute stated and estimated against 10^25 on a log axis; the timeline as enacted and as
  amended), 5 dated boxes (dates, tiers and fines, guidelines, code and signatories, omnibus), 16 ledger rows (8 new, 8
  copied from ch. 4's), 8 exercises, problem of 20 (named result: the compute margin to the presumption, 1.147 / 1.103 /
  0.895 by 6PD / hardware at 38 % / hardware at the guidelines' 50 %, on invented inputs), 6 interview questions; 21
  tests; gates GREEN; book 0/0/0. Data: `ai_act_dates.csv` (10), `ai_act_texts.csv` (6), `gpai_estimation.csv` (4),
  `gpai_peaks.csv` (3), hand-typed. Sources: both regulations from the Publications Office CELEX resource (XHTML), the
  guidelines' PDF from the Commission's library (C(2025) 7719 of 19.11.2025; content approved 18.7.2025), the code page,
  the proposal from the Council register (doc. 15708/25), the Commission's 2024 announcement. Deviations from the
  brief: s04 applies the guidelines' methods to the four models of ch. 4 that state GPU-hours rather than to one
  invented configuration (the invented one is the weekend problem); s05 reads an amendment already adopted, not a
  proposal under way (Regulation (EU) 2026/1744 of 8 July 2026, in force 27 July 2026). Findings: the Act states its
  dates as dates; counting the Commission's own offsets from entry into force still lands a day early; the guidelines'
  6PD text says "total number of model parameters", which for DeepSeek-V3 gives 5.96e25 against 3.29e24 with active
  parameters (18.1x), and its 8-bit hardware estimate at the guidelines' assumed 50 % lands 1 % under 10^25; the omnibus
  moved Annex III high-risk rules by 16 months and Annex I by 12, added two prohibitions from 2 Dec 2026, and left Arts
  51-55 and the threshold unchanged; the code's page lists 22 signatories plus xAI for one chapter (7 Oct 2026). The AI
  Office's list of systemic-risk models (Art. 52(6)) was not found or read. `tools/firm_names.txt`: + Aleph Alpha,
  Almawave, Black Forest Labs, Bria AI, Domyn, Dweve, Fastweb, LINAGORA, Open Hippo, Pleias, Reflection AI, ServiceNow,
  WRITER, AI Studio Delta.
- **Ch. 13 Regulation Elsewhere, done 2026-11-13.** Body pp. 156-169 (14 pp) plus about 3 pp of solutions: ~17 pp
  all-in against 15 planned (+13 %). 6 listings (5 steps, s04 printed in two pieces), 5 outputs, 1 failure (wrong:
  every law by its number alone, which "covers" 157 models through EO 14110's biology clause and the same 4 models under
  four texts), 2 figures (each provision's number with its conditions beside Epoch AI's estimates for 2025-26 models;
  every text on one calendar by jurisdiction), 6 dated boxes (federal, states, UK, China, Korea/Japan/Canada/Brazil,
  summits and the convention), 30 ledger rows (28 new, F29 copied from ch. 12's F1, F30 from ch. 4's F1), 8 exercises,
  problem of 20 (named result: the coverage table of one invented model under the EU, California, New York, Korea and
  China on 1 March 2027), 6 interview questions; 27 tests; gates GREEN; book 0/0/0 (235 pp). Data: `instruments.csv`
  (23), `thresholds.csv` (6), `cac_filings.csv` (4), hand-typed. Sources: Federal Register (govinfo) for EOs 14110,
  14148, 14179, 14365; whitehouse.gov for the Action Plan; SB 53 through the Internet Archive's copy of leginfo (live
  site 403); NY S8828 PDF from legislation.nysenate.gov; leg.colorado.gov; gov.uk; the CAC's Chinese originals; the
  Korean decree PDF from mofa.go.kr; e-Gov; parl.ca; camara.leg.br; elysee.fr; pib.gov.in; the Netherlands' treaty
  database for CETS 225 (coe.int 403). One secondary source: a law firm's alert for SB 53's effective date (1 Jan
  2026). Deviations from the brief: s04 checks every condition on three dates (2024-12-31, 2026-11-13, 2027-01-01)
  rather than one; the EU's row uses the date Chapter V applies (2 Aug 2025), not the entry into force; Colorado
  enters as SB26-189, which repealed and reenacted SB 24-205 before it took effect. Findings: EO 14110's 10^26 clause
  applied for fifteen months and no model in Epoch AI's table was above it then (its biology clause reached 2, by a
  biology-only tag); in the first half of 2025 no compute provision of these texts applied anywhere; the Seoul list
  has 20 organisations, NVIDIA among the four added later; the Paris statement has 65 signatories without the US or
  UK, the New Delhi declaration 92 with both (PIB's own releases say 91 on 24 Feb and 92 later); the CoE convention
  had two ratifications (EU, Bosnia and Herzegovina) and no entry into force. `tools/firm_names.txt`: + G42,
  Inflection AI, Naver, Samsung Electronics, Technology Innovation Institute, Zhipu.ai, Magic, 01.ai ("Minimax" left
  out: as a whole word it would fire on Books 2 and 4's minimax chapters).
- **Ch. 14 Copyright and Training Data, done 2026-11-13.** Body pp. 170-183 (14 pp) plus about 3 pp of solutions:
  ~17 pp all-in against 16 planned (+6 %). 7 listings (5 steps; s03 and s04 printed in two pieces), 5 outputs, 1 failure
  (wrong: complaints counted as lawsuits, "OpenAI 15", when 13 of them are one MDL), 2 figures (every ruling on its
  question by date and side; complaints, proceedings and rulings per year), 3 dated boxes (proceedings, fair-use texts,
  statutory exceptions), 38 ledger rows, 8 exercises, problem of 20 (named result: the holdings matrix of five rulings
  on 13 Nov 2026), 6 interview questions; 26 tests; gates GREEN; book 0/0/0 (253 pp). Data: `cases.csv` (29 rows: 28
  complaints and the MDL), `rulings.csv` (26), hand-typed from the courts' papers. Sources: govinfo USCOURTS opinions
  (N.D. Cal., D. Del.), CourtListener RECAP PDFs (S.D.N.Y. MDL 3143, JPML, C.D. Cal.), the Third and Ninth Circuits'
  own sites, the National Archives (Getty), the Bavarian courts' press release (GEMA), Cornell LII, the Publications
  Office, e-Gov, legislation.gov.uk, gov.uk, copyright.gov. One secondary source: the Authors Guild's report of the Bartz
  final approval (21 July 2026). Deviations from the brief: section order puts "The cases" second (the counting lesson
  first, as the hook says); a fifth question (copyright management information, DMCA 1202) beside acquisition,
  training, model and outputs, since a quarter of the rulings answer it; the chart is by year, not by month (the docket
  number gives the year; exact filing dates were not typed); four suits against Meta before the Kadrey judge enter as
  related, not consolidated. Findings: the 28 complaints are 14 proceedings and the developer ranking flips (OpenAI 15
  -> 3, Meta 6 -> 5); 20 proceedings at the end of 2024 became 11 a year later by joinings alone; 26 rulings in 9
  proceedings, 2 appellate (Ninth Circuit in Doe v. GitHub on s. 1202, 16 Sept 2026; Third Circuit in ROSS, 29 Sept
  2026, affirming no fair use for a non-generative tool); the MDL court held robots.txt is not an access control under
  s. 1201 ("keep off the grass", Ziff Davis, 15 Dec 2025) while the EU makes a machine-readable reservation binding on
  TDM; Getty (no stored works, not an infringing copy) and GEMA (memorised lyrics are reproductions) a week apart on
  different facts. Not read: the Disney docket after consolidation, Getty's Delaware case, the MDL's August 2026 rulings
  reported by secondary sources. `tools/firm_names.txt`: + Stability AI, Midjourney, DeviantArt, Runway, Getty Images,
  Thomson Reuters, ROSS Intelligence, Ziff Davis, GEMA, Entrepreneur Media, Cognella, Raw Story ("GitHub" left out: it
  is named in Books 6, 9, 10 and the evaluation book without ledgers).
- **Ch. 15 Privacy and Liability, done 2026-11-13.** Body pp. 184-195 (12 pp; the brief's 15 less 20 %) plus about
  3 pp of solutions. 5 listings (s01 actions, s02 by question, s03 stale = failure, s04 status on a day, s05
  timeline), 2 figures (chain schematic, stacked bars by question), 3 dated boxes, 8 exercises, weekend problem (the
  erasure request, 20 q., importing ch. 11's `costmodel.py`), 6 interview questions (applied, safety). Table
  `data/industry/enforcement.csv`, 16 rows: 12 actions (Garante x3, DPC x5, four courts) + 4 later decisions that
  change one; ledger F1-F25. 20 tests pass; chapter, sources and firms gates GREEN; check_steps, check_omcode,
  check_outputs 0 problems; book 0/0/0 at 268 pp. Findings: the Garante's EUR 15M fine on OpenAI (decision 755 of
  2 Nov 2024) was taken down after the Tribunale di Roma upheld the opposition (judgment 4153/2026, published
  18 Mar 2026) -- the chapter's stale-status failure, with the ChatGPT limitation (lifted after 29 days), Meta's
  pause (resumed May 2025) and Bouck v. Meta (s. 230 refused 24 Mar 2026, dismissed 11 Jun 2026); obvious status
  table 5/5/1/1 (against/open/measures/for) vs 3/4/2/3 on the day of reading. AI Liability Directive withdrawn
  6 Oct 2025 (EP Legislative Observatory; the OJ notice was not reachable on EUR-Lex). No appellate ruling found on
  s. 230 and a model's own output. Secondary sources: Walters (order is a scan without text; Volokh), Bouck
  (Goldman's blog), the Garcia settlement report (AEI; not in the table). Garcia treated briefly, no details of the
  death, no individual named. `tools/firm_names.txt`: + Air Canada, Character Technologies, Twitter.
- **Ch. 16 Standards and Voluntary Commitments, done 2026-11-13.** Body pp. 197-211 (15 pp, as briefed) plus about
  3 pp of solutions. 6 listings (s01 cards, s02 headings = failure, s03 content, s04 commitments, s05 third parties,
  s06 standards), 2 figures (coverage heatmap with heading dots; who-tests-when schematic), 4 dated boxes,
  8 exercises, weekend problem (audit an invented card, 20 q.; checkable-claim share 35 %), 6 interview questions
  (safety, evals). Tables `cards.csv` (6 cards, first per developer Apr-Aug 2025: o3, Claude 4, Gemini 2.5 Pro,
  Llama 4, Grok 4, DeepSeek-R1-0528), `card_coverage.csv` (60 cells), `commitments.csv` (WH1, WH6, SE2, SE8),
  `third_party.csv` (21 reports), `standards.csv`; ledger F1-F23. 19 tests pass; chapter, sources and firms gates
  GREEN; check_steps, check_omcode, check_outputs 0 problems; book 0/0/0 at 284 pp. Findings: a heading check is
  wrong in 14 of 60 cells (5 false yes: o3 chemistry uses biology as indicator, Claude 4 chemistry and rad/nuclear
  not run internally, Gemini GA deception not completed, Llama 4 CBRNE heading covers chem/bio only; 9 false no,
  mostly Grok 4); all 14 partnership reports concern OpenAI and Anthropic, the 7 others Chinese labs' models; the
  2023 and Seoul signatory lists spell Inflection differently (ex3 shows the naive join's error); NIST's page now
  names the US centre CAISSI while its reports through Sep 2026 are signed CAISI. Secondary: Nextgov on the CAISI
  rename (commerce.gov 403); ISO 42001 read through NIST's crosswalk (iso.org 403). Alibaba attributed via the
  cached Epoch table (F23). `tools/firm_names.txt`: + Z.ai (METR, Moonshot AI, Mistral AI, Inflection, Zhipu are
  printed in other books, left out to avoid breaking their gates).
- **Ch. 17 The Map of Roles, done 2026-11-13.** Body pp. 212-225 (14 pp; the brief's 16 less 12 %) plus about 3 pp of
  solutions. 7 steps in 8 listings (s03 split 1-38, 39-46): s01 postings by family, s02 substring = failure, s03 words,
  s04 audit then/now + hand sample, s05 required/preferred/unmarked, s06 books and reading paths, s07 family-by-book
  matrix; 2 figures (keyword dot plot, family-by-book heatmap with reading-path frames), 2 dated boxes, 8 exercises,
  weekend problem (build the map, 30 invented postings, 20 q.), 6 interview questions (research, applied). First use
  of the approved job-board download: `derive/jobs.py` (shared parser for ch. 18-21 and 23: family rule by title,
  sections typed required/preferred/unmarked by heading, boilerplate >= 3 % of a firm's postings dropped) and
  `derive/derive_jobs.py` + `derive/derive_rl_sample.py` (run by hand, ~20 s; reproduce the committed tables byte for
  byte, checked by a `reference` test). Committed: `keyword_books.csv` (ours) and eight `jobs_*.csv` count tables;
  no posting text, names or pay. Ledger F1-F5 (the boards); the audit and outline are cited as own files in prose
  (the sources gate wants an http URL, so they are not ledger rows). 27 tests pass; gates GREEN; check_* 0 problems;
  book 0/0/0. Findings: substring "rl" in 1,355 of 2,091 postings (world 661, early 429, clearly 410) against 130
  by pattern; audit's 208 core postings of 2026-11-05 vs 198 now, no topic moved > 3.2 points; hand sample agrees
  17/20; OpenAI marks 93 % of postings with an unmarked list ("You might thrive"), xAI 98 % required; Book 18's
  keywords (security) named by a third or more of infra/software/applied postings, off every reading path; Book 8
  on the infra path but named by 2 % (postings say "distributed systems"). "Member of Technical Staff" only at
  Cohere (17). Searches: 0.
- **Ch. 18 Research Scientist, done 2026-11-13.** Body pp. 226-237 (12 pp; the brief's 15 less 20 %) plus about 3 pp
  of solutions. 5 steps in 5 listings: s01 research families and six evidence kinds, s02 naive PhD count = failure
  (31 %), s03 each posting's strongest doctorate line typed (required 8 %), s04 NeurIPS/ICLR/ICML submissions and
  rates, s05 reviewers per paper and the 2014/2021 NeurIPS consistency experiments; 2 figures (doctorate categories
  by firm, venues groupplot), 2 dated boxes, 8 exercises (incl. a noise model fitted to the experiments: rho 0.53
  and 0.56), weekend problem (the publication arithmetic, 20 q.; rejection-twice probability 4.6 % for a top-tenth
  paper at 25 % acceptance), 6 interview questions (research). `derive/derive_phd.py` (imports ch. 17's
  `jobs.py`; reproduces jobs_phd.csv and jobs_evidence.csv byte for byte, `reference` test). Typed tables
  `venues.csv`, `consistency.csv`. Ledger F1-F16. 30 tests pass; gates GREEN; check_* 0 problems; book 0/0/0.
  Findings: 4 of 51 research-scientist postings require a doctorate, all Anthropic natural-science roles, and all
  four also carry Anthropic's firm-wide "Bachelor's degree or an equivalent combination" minimum; the NeurIPS 2023
  sheet's 2022 comparison figures contradict each other (2022 left out); NeurIPS 2025 reviewers 21,921 (sheet) vs
  20,518 (chairs' blog); ICML states no submission counts for 2024-2025; Cortes and Lawrence's text says 25.0 %
  where its table gives 43/166 = 25.9 %. Searches: about 2.
- **Ch. 19 Research Engineer, done 2026-11-13.** Body pp. 238-249 (12 pp; the brief's 15 less 20 %) plus about 3 pp
  of solutions. 7 steps in 7 listings: s01 labels firms give (title family, team named in title, department) =
  failure (one title, several jobs), s02 text classifier and the title-vs-text table, s03 team profiles, s04 book
  coverage of qualification sentences, s05 what the uncovered sentences ask for, s06 duty verbs, s07 levels and years;
  2 figures (title-vs-text heatmap, coverage stacked bars), 1 dated box, 8 exercises (kappa 0.67, margins, MTS
  split, profile distances, widened keyword table, teams by firm, duty spreads), weekend problem (three invented
  MTS postings, 20 q.; per-posting coverage share A 50 %, B 50 %, C 88 %), 6 interview questions (pretraining,
  post-training, evals). `derive/derive_teams.py` (imports ch. 17's `jobs.py`; nine `jobs_*` tables, reproduced
  byte for byte by a `reference` test). Ledger F1-F5 (boards, with departments). 38 tests pass; gates GREEN;
  check_* 0 problems; book 0/0/0. Findings: Cohere's 17 MTS postings are one family and one department but five
  teams by text (11 infrastructure); 57 of 133 research titles name no team; title and text agree on 58 of 76
  (kappa 0.67); 5 of 8 pretraining postings are written in infrastructure words; teams: 8 pretraining, 66
  post-training, 9 evaluation, 28 infrastructure, 22 safety; 57 % of 522 qualification sentences name something a
  book teaches, the rest mostly software engineering (22 %) and dispositions (14 %); chapter 17's keyword table
  misses the spelled-out "evaluation", "reward model" and "scaling law" (exercise 6 and the problem); 106 of 133
  titles name no level, 29 state years (23 of them 5+); one "Market Research Lead" sits in the research-scientist
  family by ch. 17's rule. Searches: 0.
- **Ch. 20 Infrastructure, Kernels and Inference Engineers, done 2026-11-13.** Body pp. 250-260 (11 pp; the brief's 15
  less 27 %) plus about 3 pp of solutions. 5 steps in 5 listings: s01 the 192 systems postings by title sub-family and
  firm, s02 chapter 17's keyword table on the kernel, inference and platform sub-families = failure (Book 7 covers 33 %
  of kernel sentences, Book 8 none of the platform ones), s03 a typed systems-synonym table (25 rows, each sent to the
  outline chapter that teaches it; `data/industry/systems_synonyms.csv`, ours), s04 languages and tools by sub-family,
  s05 two BLS occupations (15-1252, 15-1221; typed `occupations.csv`, public domain); 2 figures (tools heatmap, wage
  ranges), 2 dated boxes, 8 exercises (false positives, data-centre over-reach, gain by book, Rust/C++, firms' split,
  wages, chapters reached and unused rows, dropping "performance"), weekend problem (an invented backend engineer and
  three invented postings, 20 q.; hours to cover each family: kernels 46, inference 41, infrastructure 32 at 0.4 h a
  page, our assumption), 6 interview questions (infra, inference). `derive/derive_systems.py` (imports ch. 17's
  `jobs.py`; five `jobs_systems*` tables reproduced byte for byte by a `reference` test, plus a `reference` mutant with
  an empty synonym table). Ledger F1-F7 (boards; BLS OOH pages read by WebFetch on bls.gov, since curl got 403 and the
  web.archive.org fetch was denied and not worked around). 32 tests pass; gates GREEN; check_* 0 problems; book
  0/0/0 (341 pp as built). Findings: chapter 17's keyword table misses the systems vocabulary (performance,
  distributed systems, observability, Kubernetes, reliability, storage) and maps Kubernetes, C++ and Rust to no book;
  with synonyms kernel coverage goes 47 -> 81 % (Book 7 33 -> 65 %), platforms 23 -> 52 % (Book 8 0 -> 26 %), but
  "performance" alone carries 12 points of the kernel gain and the synonyms over-reach on data-centre roles
  (14 -> 45 %); the physical build-out (data centres, power, hardware) is 62 of 192 systems postings (xAI 46 %,
  Anthropic 41 %, Cohere and Scale AI none); kernel postings name CUDA in only 19 % and Triton in none, inference
  postings name Rust as often as Python (58 %); Rust is named more than C++ in platforms (1.8x) and inference (1.4x);
  the synonym table sends reliability to Book 8 only though Book 10 ch. 18 teaches it for serving (exercise 3).
  Searches: 0 (about 6 WebFetch reads of bls.gov).
- **Page projection at ch. 20.** Chapters 1-20 as built: body pp. 2-260 (259 pp with part pages) plus about 67 pp of
  solutions = ~326 pp against the outline's 308 for chapters 1-20 (+6 %). Chapters 17-20 ran 12-27 % under the brief's
  15 body pages; the remaining four are planned at 65 pp (three lessons of 15, the project of 20). At the recent rate
  about 55-65 pp, so the book comes to about 385-390 pp of chapters and solutions, about 405 pp as built with front
  matter, against the outline's ~373 (+4-5 %). No cut needed; the project (ch. 24) keeps its 20 pp.
- **Ch. 21 Applied AI and Data Science, done 2026-11-14.** Body pp. 261-272 (12 pp; the brief's 15 less 20 %) plus
  about 3.5 pp of solutions. 6 steps in 6 listings: s01 the 245 applied postings by title sub-family and firm (none at
  xAI by ch. 17's rule) and 32 product managers, s02 requirement profiles (ten categories) of five applied sub-families
  against research and software engineering, s03 posted base-salary ranges pooled by family = failure (research
  engineers +17 % over software engineers, because 18 of 72 first stated ranges are Cohere's Canadian ranges counted as
  dollars), s04 (grows from s03) each posting's range for California, New York or Washington (research engineers -3 %),
  s05 which postings state a range by place, and a posting's ranges against each other, s06 applied sentences against
  Books 5, 11, 15, 16 with a typed applied-synonym table (23 rows, `data/industry/applied_synonyms.csv`, ours); 2
  figures (profile heatmap, quartile bands of ranges), 2 dated boxes (ranges; three state laws), 8 exercises, weekend
  problem (design a forward-deployed engineer's week from the duty sentences, 20 q.; share of time on evaluation 7.3 %
  with firms equal, 7.5 % pooled, 2.9 h of 40), 6 interview questions (applied, evals). `derive/pay.py` (ranges and
  places from the cached boards: Greenhouse text, Ashby compensation tiers) and `derive/derive_applied.py` (ten count
  tables, reproduced byte for byte by a `reference` test). **Pay is committed only as counts of postings in $10,000
  bands of a posted range's midpoint, and ratios of a posting's ranges in 0.01 bands: ranges for roles as posted (the
  run file's "firm-posted ranges for a role (dated)"), never anyone's pay; no single range is printed.** Ledger F1-F8
  (boards; NY DOL fact sheet and statute; RCW 49.58.110; California Labor Commissioner FAQ 79 and 89, since
  leginfo.legislature.ca.gov and law.justia.com returned 403: California's effective date is therefore not stated).
  39 tests pass; gates GREEN; check_* 0 problems; book 0/0/0 (357 pp as built). Findings: 98 % of postings in
  California, New York or Washington state a range, 40 % elsewhere in the US, 13 % abroad; xAI states none in its 159
  postings elsewhere in the US (mostly its Memphis and Southaven sites); Cohere states three or four ranges in 56 of
  121 postings, other US states at 0.85 of the three states' at the median and Canada at 1.23 in Canadian dollars;
  dropping non-dollar ranges instead of taking each posting's range for the same place moves research engineers' median
  the wrong way (exercise 4); customers are named by 84 % of applied postings against 12 % of research ones; the
  keyword table covers 15-31 % of applied sentences, 53-68 % with synonyms, mostly through "customers" and "production
  systems" (an upper bound); a bare "ship" in the activity pattern matched "relationship" and "leadership" (fixed with
  a word boundary, kept as problem question 8). Searches: 2 (plus about 9 WebFetch reads of state pages).
- **Ch. 22 Building a Public Record, done 2026-11-14.** Body pp. 274-284 (11 pp; the brief's 15 less 27 %) plus about
  3 pp of solutions. 6 steps in 6 listings, all new: s01 the 36 project folders of Books 1-6 and 8-10 at commit d02d6fa
  (455 Python steps, 469 outputs, 706 test functions, no README), s02 an audit that counts files = failure (36 of 36
  "tested"), s03 the tests run on a clean copy (`git archive HEAD`), reference tests deselected, five minutes each: 35
  pass (1,515 tests), Book 9 ch. 22 stops at the limit, 297 of 1,812 tests deselected (16 %); s04 seeds and machines
  named (244 of 455 steps, 18 of 469 outputs); s05 an evidence score of five components (no 5, five 4s, 27 3s, four
  2s); s06 five items adapted from the NeurIPS 2026 checklist questions 5-8 (training details 20 of 36, compute 21,
  all five 10). 2 figures (component heatmap of the 36 projects; schematic from a result to a rerunnable record), 1
  dated box (NeurIPS checklist, PyTorch and Hugging Face contribution rules), 8 exercises, weekend problem (grade five
  invented records; verifiable in an hour: A, B, E), 6 interview questions (research, applied). Data: this repository
  only, no download; `derive/audit_record.py` (heavy, run once by hand: about 45 min, one project at a time) and
  `derive/checklist.py` write `record_audit.csv`, `record_runs.csv`, `record_checklist.csv` (ours, in LICENSES). The
  audit's own numbers sit in prose tied to the commit, not in a dated box (no external source to ledger). Ledger F1-F3.
  24 tests pass (one `reference`: the static counts reproduced from this working tree). Gates GREEN; check_* 0
  problems in this chapter; book 0/0/0 (369 pp as built). Findings: the audit's first clean copy held only `code/` and
  `data/`, and every project failed collection because each prose-number test reads its chapter: a clean copy is the
  whole commit (told in the prose). The brief's predicted failure (tests that fail on a clean checkout) did not occur;
  the real gaps are no README in any folder, reference tests that make most of the checks in B5 ch. 20 and 28 and B10
  ch. 26 machine-bound, and the audit's own patterns: "seed" misses `default_rng(15)` (B1 ch. 15), the machine pattern
  hits the cluster simulator's simulated machines (B8 ch. 21, one of the five 4-point projects) and a prompt (B9 ch.
  30), and steps counted as Python files miss B10's C++, Rust and shell steps. Post-training's four projects print no
  time, thread count or processor in any output (exercise 6). For Book 9 ch. 22, a reviewer with five minutes cannot
  tell whether its tests pass. Searches: 2 (plus 3 page reads).
- **Ch. 23 Choosing a Team, done 2026-11-14.** Body pp. 285-296 (12 pp; the brief's 15 less 20 %) plus about 3 pp of
  solutions. 7 steps in 7 listings, all new: s01 two invented offers as data (`offers.csv`: A public, $300k salary and
  a $400k grant vesting quarterly; B private, $200k and $800k monthly; both a one-year cliff), s02 the headline annual
  total = failure (both $400,000, "the same offer"), s03 value received by month of leaving (A leads 11 months, B 24,
  equal 13; B behind in cash every month, $800k against $1.6M at month 48), s04 10,000 seeded share-price paths with no
  expected gain, volatility 30 % and 60 % (means equal; B's P10 $883k against $1,355k; B below A on 71 % of paths), s05
  liquidity for B (15 % a year, seven-year forfeiture as one lab's filed RSU terms provide: event within 7 years 69 %,
  mean $1,338k), s06 vesting terms and share sales as filed (`vesting_terms.csv`, `tender_offers.csv`: NVIDIA,
  Alphabet, Meta, Microsoft, Amazon, CoreWeave, Anthropic), s07 equity in the postings (`jobs_equity.csv`, derived by
  `derive/derive_equity.py` from the cached boards: 927 of 2,091 postings mention equity, none states an amount). 2
  figures (value by month of leaving; four-year value by percentile), 2 dated boxes (filings; postings), 8 exercises,
  weekend problem (three invented offers; the ranking changes for good at month 30, C1), 6 interview questions
  (research, applied; a candidate's questions). Ledger F1-F12: the 10-K equity notes and the Anthropic financial
  statements were re-read from the copies saved at chapters 7, 8 and 10 (accessed 2026-11-13), no new fetch; the five
  boards as in ch. 21. No individual's grant or pay, no executive compensation (the filing's executive amendments are
  left out). 28 tests pass (seeded digits `reference`). Gates GREEN; check_* 0 problems in this chapter; build 0/0/1:
  the one overfull is the index page (`\vbox` 6.4 pt too high while `\output` is active, logical p. 373), not a
  chapter; to recheck after ch. 24. Findings: a cliff is stated in 2 of 9 filed rows, both one private firm's options
  (moved from twelve to six months in January 2026, outstanding options included); public filings state years only
  (Amazon also a quarterly frequency); private RSUs at two firms needed a listing besides four years of service;
  Anthropic's 2026 tender price was 4.62x its 2025 repurchase price; Ashby boards flag "Offers Equity" with no value,
  Greenhouse boards say it in a sentence (Scale AI, xAI) or not at all (Anthropic names only donation matching).
  Searches: 0.
- **Ch. 24 Project: Your Portfolio Plan, done 2026-11-14.** Body pp. 297-310 (14 pp; the brief's 20 less 30 %) plus
  about 3 pp of solutions. 9 steps in 9 listings, all new: s01 the series' 70 project chapters from the outline
  (`series_projects.csv`, ours, made by `derive/series.py`: 19 books, 1,400 planned pages, every project 20 pp, 4 GPU
  tier), s02 hours at 2 h a page (30-60 h a project; 2,800 h for all), s03 the research engineer's 20 lines at the 10 %
  threshold from ch. 17's tables, weighted by share, s04 a stated rule mapping lines to projects (pattern or the keyword
  table's book; Python everywhere; Kubernetes covered by none), s05 a greedy cover = failure (19 of 20 lines, 360 h,
  nine projects, one GPU tier, unweighted, no stop), s06 the best plan within 160 h by integer programming (scipy
  `milp`, shortest of equal plans: 75 % of the weight against greedy's 59 %), s07 coverage against hours for both and
  a 5-point stopping rule (240 h, 88 %), s08 the plan as a dated record (six projects, 24 weeks at 10 h a week from
  2026-11-16, ending 2027-05-02, with its uncovered lines), s09 the acceptance test (plan accepted; greedy mutant
  rejected on the budget). 2 figures (coverage against hours; the plan's timeline), 1 dated box (the research
  engineer's lines), 8 exercises, weekend problem (five families, 200 h, deadline 2027-05-31 at 8 h a week; coverage per
  hundred hours 48/41/45/62/57), 6 interview questions (research, applied, pretraining, post-training, inference,
  infra, evals, safety). Ledger F1-F5 (the boards, as ch. 21; the outline is our own text, cited in the sources list,
  not the ledger, as in ch. 17). 25 tests pass (the outline rebuild is `reference`: it holds while the outline is
  unchanged). Gates GREEN; check_* 0 problems in this chapter; book 0/0/0 (400 pp as built; the index overfull of ch.
  23's build is gone). Deviations from the brief: the outline plans every project at 20 pp, so hours do not vary and
  the budget counts projects; the greedy plan holds no redundant project on this role and rule (said in the chapter:
  its fault is the budget and the weights; overlap is exercise 7). Findings: the rule's pattern matches include a
  performance model as "evaluation" (through "benchmark") and a vision-language model as "language models"
  (exercise 2); greedy loses most where lines are many and unequal (research engineer 59 % against 75 % at 160 h;
  infrastructure 79 % against 85 %). Searches: 0.

## Phase C (2026-11-14): done

- Term links: 378 across the book (one wrong-sense link removed after review: the Chinese algorithm filing's
  "the provider, the service's form", now protected in `tools/term_config/book19_en.py`); every link checked by
  target and text; the ch. 15 "deployer" links (Air Canada, the product liability directive) are kept in the AI
  Act's sense.
- Build: 400 pp, 0/0/0. Body 309 pp against the outline's 373 (Parts I-IV 55/86/69/99 against 60/111/76/126);
  solutions 79 pp.
- `tools/gates.sh book industry`: every Book 19 gate green; the run prints RED only for the module-name check,
  which is not this book's: Book 11's new `code/lab/harness.py` shadows nine `exercises/harness.py` in Book 5.
- `tools/test_code.sh industry` (reference tests included): 639 tests, every chapter green after one fix (ch. 24's
  `test_solutions.py` now strips `\omterm` from the solutions, as `test_prose_numbers.py` does); ruff clean; 174
  listings, 161 steps, 161 outputs rerun byte for byte, 1,182 chart CSVs, 0 problems.
- `tools/figdata.sh industry`: no diff. FIGCHECK holds all 58 figures. PDF text scan: no `??`, no stray macros,
  no doubled words outside code and data.

Next action: none; Phase D report sent.

## Coordinator's five items (2026-11-14): done

1. Fig. 13.1: the EU label sits left of its dot ("Union market; rebuttable"); Korea's reads "at least; most
   advanced; broad risk", and the caption says what "at least" means against the others' "more than". All
   labels re-rendered inside the axis.
2. Ch. 22 audit: a step is now a numbered step file `sNN_*` in .py, .cpp, .rs or .sh (Book 10's 16 non-Python
   steps counted, two helper modules no longer counted; 469 steps, one output each); the machine pattern now asks
   for a three-part library version, a thread setting or the processor's kernels (no cluster-simulator, prompt,
   AlphaZero or timing-table hits; 6 outputs in 4 projects). `derive/audit_record.py --static` rewrote
   `record_audit.csv` from a clean copy of the same commit d02d6fa without rerunning the tests;
   `derive/checklist.py` reads the same steps. s01/s04/s05/s06 recaptured; prose, exercise 3 (rewritten: the
   first definition against the new one), solutions 3-7, tests and figure 22.1 updated.
3. Ch. 24: new step s10_published (published books 1-6, 8-11, 16-19 as of November 2026; the same 240 h plan
   from them covers 82 % against 88 %, losing accelerators, kernels, evaluation and multimodal), a dated box
   (own-fact ledger row O1), a sentence in Stage 1 and in the weekend problem, a behaviour test.
4. `tools/firm_names.txt`: Mistral, Inflection AI and Zhipu.ai were already listed; appended Minimax and METR
   under "# Book 19 (continued):" (Book 17's block now follows mine). GitHub and Moonshot AI not appended: they
   would turn the firms gate red in Books 6, 10 and 11 (GitHub as a host in source lists; Moonshot AI in Book 10
   ch. 13 and 20 through the Mooncake paper), whose ledgers are not mine. Ch. 16's ledger F23 now attributes
   Kimi to Moonshot AI from Epoch's table, ready for the name to be added.
5. Depth of ch. 17-24, read as a newcomer:
   - ch. 17: complete; it already shows how a posting is built, how each count goes wrong and is corrected,
     and what postings cannot say.
   - ch. 18: complete; it reads the doctorate line in place, explains what reviewer disagreement means for a
     paper count, and says which evidence in a record is hard to fake.
   - ch. 19: complete apart from one false cross-reference (it said ch. 22 reads engineers' own accounts),
     corrected.
   - ch. 20: two paragraphs added: how a systems engineer sorts a posting's lines into "have", "a chapter
     teaches" and "needs a project", and the unit each sub-family judges a project in.
   - ch. 21: two paragraphs added: how to read a posted range (place, currency, base only, no offer position,
     equity left out), and what an applied candidate can show for the lines no book covers.
   - ch. 22: a section added, "What a reviewer does with an hour": the five steps of a review, which the audit
     automates and which need a person, and what a record should do for that person.
   - ch. 23: a paragraph added on weighing two teams: checking answers against public work and each other,
     specific against general answers, the same questions asked the same way.
   - ch. 24: complete with the published-books plan; the chapter already explains each stage's meaning for the
     reader's plan.
   Build 402 pp, 0/0/0; bodies 311 pp (Parts I-IV 55/86/69/101).
