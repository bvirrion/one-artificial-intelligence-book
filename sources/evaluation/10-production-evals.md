# 10. Production Evals --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** Offline, the new version scores 3 points higher. In production, users retry more often after its replies. Both numbers are right. The offline suite does not contain what users ask, and the retry rate measures what users do, not whether the reply was right.
- **Sections.** Traffic is not a test set; Sampling live traffic; Privacy before evaluation; Signals users give; Online signals against offline scores; Closing the loop.
- **Defines.** production eval; traffic sample; online signal; implicit feedback.
- **Uses (defined elsewhere).** personal data, PII detector, scrubbing (B6 ch. 8); distribution shift (B2 ch. 27); stratified split (B2 ch. 9); golden set, slice (ch. 9); model grader, grader audit (ch. 7); clustered standard error (ch. 2); lab.privacy.find_pii, scrub (B6 ch. 8); A/B test (B15 ch. 22, forward pointer); monitoring, label delay (B15 ch. 8, forward pointer); covariate, label and concept shift (B15 ch. 7, forward pointer).
- **Listing arc.** s01_traffic: a generated week of traffic: task mix drifting by day, a few planted personal details, simulated users; s02_mismatch: offline suite mix against traffic mix: the weights differ; the offline score reweighted; s03_sample: uniform against stratified sampling of traffic for review: interval width per stratum at a fixed budget; s04_privacy: find_pii and scrub before anything is stored; what scrubbing breaks in grading (items lost, counted); s05_users: simulated users who retry, edit or accept; their rules written down as programs; s06_signals: retry rate, edit rate, acceptance against the grader's correctness, per family; s07_disagree: a version that is more often right and retried more (its replies are shorter): the signals disagree; s08_signal_bias: an online signal that rewards verbosity; Goodhart in production (recall B9 ch. 10); s09_label: grade a traffic sample with the audited judge of ch. 7: the online-offline gap with intervals; s10_loop: failures from traffic turned into new golden-set items, deduplicated against the suite
- **Staged failures.** wrong: an offline score on the wrong mix: the version that wins offline loses on traffic; wrong: storing raw traffic for evaluation: personal details in an eval set; wrong: an online signal taken as correctness: retries measure satisfaction with form as much as truth
- **Figures.** chart: offline mix against traffic mix by family; chart: interval width by stratum, uniform against stratified; chart: online signal against graded correctness, per version and family
- **Data.** ASSISTANT-BASE and ASSISTANT-SMALL from lab.assistant (cached, loaded only), generated tasks from lab.tasks; generated traffic with planted personal details (no real person's data)
- **Weekend problem.** What production says: from a traffic sample, scrubbing losses, signal rates and graded correctness to the named result, the version decision under the offline score, the reweighted score and the graded traffic, with intervals, and when they disagree. Interview angles: design production evals with privacy constraints; thumbs-down as a metric.
- **Facts to verify.** dated: a public lab or product document describing sampling of production conversations with privacy controls (e.g. a published privacy-preserving usage analysis), as stated; not reproduced; Kohavi et al. (online experiments) only as a forward pointer to Book 15

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Chatterji, Cunningham, Deming, Hitzig, Ong, Shan, Wadman, "How People Use ChatGPT", NBER Working Paper 34255, September 2025: classifies "a representative sample of ChatGPT conversations" with "a privacy-preserving automated pipeline"; "Practical Guidance," "Seeking Information," and "Writing" "collectively account for nearly 80% of all conversations"; non-work messages "have grown from 53% to more than 70% of all usage"; two authors state they are OpenAI employees | NBER working-paper page (abstract and disclosure) | https://www.nber.org/papers/w34255 | 2026-11-13 | abstract | dat:ev:production-evals:usage, omsources |

## Notes

- Clio (Tamkin et al. 2024) is left to Book 18 ch. 6, which plans it for monitoring; this chapter's dated box uses the NBER usage study instead. The period of the 53 % to 70 % change is not stated on the page read, so the box gives none.
- The versions are A (`assistant(turns=3)`) and B (`assistant()`), chapter 1's pair, run greedily on the laptop over a generated week (7,000 conversations, `steps/traffic.py`); invented people from `lab.privacy.plant_records` (reserved .example hosts). The users are seeded programs whose rule is printed (lst. user).
- DEVIATION: the brief's hook ("offline 3 points higher; users retry more") is measured as offline +1.7 (not decided), reweighted +2.8, graded traffic -0.3 (not decided), retries +0.5 (not decided), own wordings -4.4 (decided). The brief's s07 "more often right and retried more (shorter replies)": A and B reply at the same lengths, so the disagreement shown is per family (gains where errors are invisible, losses where they are noticed) and, in s08, a reply template that moves acceptance by 16.7 points with correctness unchanged.
- DEVIATION: s09 grades with a program that reads the task from the scrubbed text (the traffic is program-gradable), not with ch. 7's judge; the prose says an audited model grader takes its place for open-ended traffic.
- Traffic parameters chosen and stated: 40 % own wordings, 5 % conversations with personal data, mix from Monday to Sunday as printed. The first draft used 25 % own wordings and 700 a day; the chapter uses the final values throughout.
- Kohavi et al. are not cited: online experiments are a forward pointer to Book 15 ch. 22, monitoring to Book 15 ch. 8.
- No step prints a timing, so there is no `steps/MEASURED.txt`.
