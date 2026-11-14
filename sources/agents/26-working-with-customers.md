# 26. Working with Customers --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** A demo built on the twenty documents the customer sent works on all twenty. The customer's real traffic has eleven kinds of document, and the demo saw three. Discovery is the work of finding the other eight before they are in production, and success criteria are the eval you agree on before you build.
- **Sections.** Discovery; Success criteria; From demo to pilot; From pilot to production; Saying what it cannot do.
- **Defines.** requirements discovery; success criterion; demo gap.
- **Uses (defined elsewhere).** change gate, eval-driven development (ch. 5); field-level accuracy (ch. 6); distribution shift (B2 ch. 27); Book 11's harness (B11 ch. 8); canary rollout (B10 ch. 17).
- **Listing arc.** s01_customer: a simulated customer: hidden document kinds, volumes, requirements revealed only when asked (new file); s02_demo: the demo set they send: the system scores perfectly; s03_traffic: a week of their real (simulated) traffic: the score drops; s04_questions: a discovery script: questions that reveal requirements; what each reveals; s05_criteria: success criteria written as an eval with thresholds, agreed before building; s06_pilot: a pilot on a sample of real traffic: the criteria measured with intervals; s07_gap: the demo gap by kind of document
- **Staged failures.** wrong: a perfect demo on the customer's chosen examples; wrong: success criteria written after the results
- **Figures.** chart: demo score against traffic score by kind of document; schematic: discovery to production
- **Data.** simulated customer generated and seeded in the script, said so in print; no download
- **Weekend problem.** The pilot that looked finished: traffic mix, per-kind accuracy and the customer's threshold to the named result, the sample size of a pilot that would have shown the gap.
- **Facts to verify.** Nothing external that needs a source; any practitioner claim quoted only with one

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Edwin B. Wilson, "Probable Inference, the Law of Succession, and Statistical Inference", Journal of the American Statistical Association 22(158), June 1927, pages 209-212: the score interval for a proportion that the chapter's criteria are judged with (`lab.evalstats.wilson`, Book 11) | Crossref record of the article | https://api.crossref.org/works/10.1080/01621459.1927.10502953 | 2026-11-14 | bibliographic record read (publisher page refused the fetch) | sec Success criteria; omsources |
