# 27. ML System Design --- brief and source ledger

## Brief

- **Kind.** lesson, 18 pp
- **Hook.** Three design reviews: a fraud system for the shop, a home-feed recommender, and a retrieval step for a support assistant. The same seven questions, asked in the same order, find in each a requirement that nobody stated and a number that does not add up.
- **Sections.** A repeatable method; Requirements; Estimates on the back of an envelope; Data and labels; Model and serving; Monitoring and cost; Worked: fraud; Worked: a feed; Worked: retrieval.
- **Defines.** functional requirement; non-functional requirement; back-of-the-envelope estimate; latency budget.
- **Uses (defined elsewhere).** percentile latency, tail latency (B10 ch. 1, B8 ch. 18); SLO, error budget (B10 ch. 18); cost per token (B10 ch. 24); capacity plan (B10 ch. 15); Little's law (B8); feature store (ch. 2); label delay (ch. 4); model registry, shadow deployment (ch. 5); production monitoring (ch. 8); candidate generation, two-tower model (ch. 15); learning to rank (ch. 16); A/B test, guardrail metric (ch. 22); two-stage retrieval (B16 ch. 8); GPU, accelerator (Book 7 ch. 3-4: prose pointers only).
- **Listing arc.** s01_method: the seven questions as a checklist data structure printed; s02_qps: requests per second at peak from daily users and actions (a calculator); s03_storage: feature and embedding storage by entity count and width; s04_budget: a latency budget split over stages; fan-out to k shards and the tail it adds (B10's recall); s05_fraud: the fraud design's numbers: QPS, budget, label delay, cost of errors; s06_fraud_sim: a small simulation checking the fraud design's p99 under its budget; s07_feed: the feed's numbers: candidates, ranker cost per request, index size; s08_feed_wrong: an estimate off by 1,000 (seconds in a day against milliseconds): caught by a units check; s09_retrieval: the assistant retrieval step: index size, recall needed, latency share; s10_cost: cost per request for each design from stated unit costs (dated where they are prices); s11_review: the review checklist applied to a flawed design document: the three gaps found
- **Staged failures.** wrong: a units slip makes a design a thousand times too small; wrong: a latency budget that ignores fan-out: the median fits, p99 does not; wrong: a design with no plan for labels (the fraud system cannot learn)
- **Figures.** schematic: the seven questions as a flow, with the chapter of this book behind each; schematic: the feed's design: candidate sources, ranker, filters, logging, with latency per stage; chart: p50 and p99 against fan-out k, simulated
- **Data.** generated workloads and stated assumptions; no download
- **Weekend problem.** Does it add up: from daily users, actions per user and per-stage costs, to the named result, the peak QPS, storage and cost per million requests of the feed, each derived and each checked against the small simulation. Interview angles: an ML system design interview, start to finish.
- **Facts to verify.** dated: unit prices used for cost (cloud instance or storage prices) from the provider's public price page, neutral and dated; or stated as assumptions with no price at all; Dean's 'numbers everyone should know' latency table: find a primary source or state the numbers as measured here instead

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

The chapter quotes no external source, so the ledger has no rows.

EXCLUDED: (1) unit prices. No provider's price page was read: the cost listing (s10) uses round unit costs ($0.04 a core-hour, $2.00 an accelerator-hour, $3 a GB-month, half the paid capacity busy) stated in print as assumptions "not any provider's price", so no dated box is needed. (2) The well-known latency table attributed to Jeff Dean ("numbers everyone should know"): not cited. No primary source was searched for; the chapter states every latency it uses (6 ms shard median, 20 us a candidate, 20 ms for the fraud service) as an assumption of the generated workload, and measures the rest by simulation. (3) The error costs ($25 a good order blocked; the amount plus a $15 fee for a fraud passed) are chapter 1's stated assumptions, recalled; the fraud rate (0.5 %), average fraud ($80) and chargeback delay (exponential, mean 20 days, capped at 60) are this chapter's assumptions. No firm is named.

## Changed from the brief

- Sections: "Data and labels" and "Model and serving" were folded into the worked fraud and feed sections (the label plan is the fraud section's failure; serving is the budget section and the fraud simulation); a "Reviewing a design" section was added for s11. Final sections: method; requirements; estimates; latency budget; worked fraud; worked feed; worked retrieval; monitoring and cost; reviewing a design.
- A helper `steps/envelope.py` (quantities with units: parse, multiply, divide, add, compare, convert; UnitError), printed in three excerpts. While the chapter was written it caught the writer's own slip (a time per request read as `ms` instead of `ms/req`). It cannot catch an error of magnitude whose units are right: s10's memory cost was first a million times too big (dollars per request instead of per million) and was found by reading the number.
- s04's fan-out: one call in 110 (0.0091), not the brief's implied 1 in 100, exceeds 30 ms, because a stall is 20 to 60 ms added to a ~6 ms base; at 32 shards 0.254 of requests miss the stage budget.
- s05: a 30-day window labels 0.47 of its frauds; days 60 to 150 label all of them (the delay is capped at 60 days).
- s07 found a real design issue the brief did not ask for: the ranker's 2,000 candidates at 20 us take its whole 40 ms share on one core, so each request must be split across cores or rank fewer candidates.
- s10: the three designs cost $1.60 to $2.72 per million requests, for three different reasons (CPU, memory held, accelerator); the fraud check's errors ($412,500 a day) dwarf its serving ($2.72 a day).
- Weekend problem: the named result is "the feed's design numbers". The simulation confirms the per-user rate (7.97 loads against 8) and corrects the peak factor (2.18 against 2.5, the estimate 15 % high: safe), and finds that the cost estimate's "half the capacity busy" is wrong for a fixed fleet sized for the peak (0.35 busy, $1.26 per million against $0.89).
- Exercises: hedging after a wait (4), the peak by interval (5), quantisation's recall (6), utilisation against the tail (7), summed stage p99s against the total's p99 (8).
- No paper file (the outline marks none); no dated box.
