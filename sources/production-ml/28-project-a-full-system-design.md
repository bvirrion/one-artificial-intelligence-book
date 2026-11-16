# 28. Project: A Full System Design --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** An item is out of stock at checkout, and the shop wants to offer a substitute. We design the system with chapter 27's method, build a small version from this book's parts, and A/B-test it in the simulated shop. The acceptance test: the design's estimates match the small build's measurements, and the test, pre-registered, decides.
- **Sections.** The brief; Stage 1: the design document; Stage 2: data and labels; Stage 3: candidates and ranking; Stage 4: serving within budget; Stage 5: monitoring; Stage 6: the A/B test; What the design got wrong.
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** functional and non-functional requirement, back-of-the-envelope estimate, latency budget (ch. 27); feature store, point-in-time correctness (ch. 2); prediction service (ch. 6); production monitoring, reference window (ch. 8); two-tower model, candidate generation (ch. 15); LambdaMART, inverse propensity weighting (ch. 16); A/B test, guardrail metric, sample-ratio mismatch, sequential test, CUPED (ch. 22); pre-registration (B11 ch. 17); lab.shopservice, lab.recsim, lab.expsim (this book).
- **Listing arc.** s01_brief: the brief and acceptance test; the design document's numbers as a data structure; s02_labels: substitutes accepted or declined: labels from a simulated shop, with position bias; s03_candidates: item-to-item candidates from ch. 15's item tower; recall of accepted substitutes; s04_ranker: a small ranker with price, size and brand features; s05_service: the substitute endpoint on lab.shopservice; p99 against the budget (MEASURED, laptop); s06_estimates: the design's estimates against the build's measurements; s07_monitor: the monitors the design asked for, run on a simulated week with one planted fault; s08_abtest: the pre-registered A/B test in lab.expsim: SRM check, OEC, guardrails, decision; s09_wrong: what the design got wrong, from the measurements (at least one estimate off)
- **Staged failures.** wrong: a substitute ranker trained on accepted offers only (no declined ones): it learns the old rule; wrong: an estimate of QPS from average traffic, not peak: the service fails its budget at the peak; crashes: the substitute endpoint receives an item with no embedding (a new item): handled after the fix
- **Figures.** schematic: the substitution system as designed; chart: estimates against measurements, one bar pair per quantity; chart: the A/B test's running estimate with the sequential boundary
- **Data.** the generated shop (lab.shopworld, seeded; said in print to be generated); no download; lab.recsim and lab.expsim (generated)
- **Weekend problem.** A design that survives contact: from the design's estimates and the build's measurements, to the named result, the error of each estimate and the A/B test's effect on revenue per order with its interval, stated against the pre-registered minimum effect. Interview angles: present your design, then defend it.
- **Facts to verify.** none beyond the book's own: the project is measured here; the brief is invented and says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

The chapter quotes no external source, so the ledger has no rows.

EXCLUDED: nothing to verify. The brief, the traffic (60 million pages a day), the design document's numbers and the shop are invented and the chapter says so; every number is generated (lab.recsim seed 0, the substitution rule in `steps/subshop.py`) or MEASURED on this laptop (s05 only). No firm is named.

## Changed from the brief

- A helper `steps/subshop.py` holds the substitution simulator (accept_prob: taste, popularity, likeness, an asymmetric price gap, dearer five times worse than cheaper), events drawn from the recsim log's views, today's rule (three nearest prices in the category), what the shop sees (examination 1/(k+1), first slot looked at and wanted), a copy of chapter 15's towers (in-batch, logQ, trained on days 0-89, about 6 s, not printed), the candidate stage (50 of the category by the item tower), the ranker (5 features, a small MLP fitted with the examination in the likelihood: chapter 16's examination model rather than its inverse propensity weights), and the log (40,000 events, a tenth exploring). Five excerpts printed.
- Candidates are restricted to the wanted item's category: a first version searched the whole catalogue, and the ranker, trained only on same-category offers, offered other categories and did worse than the rule (in a draft of the simulator, since retuned). The category is now a requirement in the brief.
- Recall of the best substitutes at 50 is 0.509, not the 0.9 the design assumes (the tower orders a category by views, about twice chance): kept as a refuted estimate.
- s05 serves over one ThreadingHTTPServer on port 38281 and toggles the fallback: a first version bound a second port, which collided during capture (Address already in use, probably an ephemeral client port of the first loop). Latency is MEASURED (MEASURED.txt); the design's 4 ms service time is twelve times the measured 0.34 ms.
- s06 adds the peak (a generated day: 2.19 times the mean) and the queue at the design's 4 ms: five workers sized from the mean are 1.21 busy at the peak (the "QPS from the average" failure). The design survives only because the service-time error hides it.
- s07's fault is a renamed history key (60 % of requests without history), not a price feed: input and score monitors fire the same day; the take rate drops two points, within a day's swing (exercise 6: 6.0 days to detect).
- s08: the goal is revenue per out-of-stock order, linearised per shopper by chapter 26's delta method and passed to expsim.difference; the always-valid interval is the inversion of expsim.always_valid_p (tau 1.0). The guardrail is returns per substitute taken: a first version used returns per order, which rose with takes and blocked a change whose substitutes come back less often (said in prose, without the number).
- s09 (what the design got wrong) finds the objective error: the ranker optimises takes (+67 % offline) while the goal is revenue (+14.5 % offline, +15.7 % in the test); ordering by P(take) x price gives +54.0 % offline (exercise 7's test: +55.7 %, dearer substitutes +3.9 points).
- Weekend problem: the named result is "the design's report card". No paper file (outline marks none); no dated box.
