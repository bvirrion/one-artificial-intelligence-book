# 4. Pretraining Data --- brief and source ledger

## Brief

- **Kind.** questions: 25, 12 pp
- **Hook.** The corpus as an engineering object: what each source brings, what quality filters remove, how near-duplicates are found and what they do, how a mix is weighted and repeated, and how contamination and personal data are caught.
- **Sections.** Sources and extraction: what each source brings, extraction failures that surface late (4); Filtering and quality classifiers: thresholds, what a filter removes that you wanted, a filter's bias (6); Deduplication: exact and near-duplicate, MinHash and banding by the numbers, what duplicates do (6); Mixtures, epochs and repetition: domain weights, upsampling a small source, the value of repeated data (5); Contamination and privacy in the corpus: overlap tests, canary strings, personal data (4).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B6.2; B6.3; B6.4; B6.5; B6.6; B6.7; B6.8; B6.22; B11.5.
- **Listing arc.** stars 7/10/7/1; tags pretraining, research, evals, MLE; frontier lab, any; keep clear of the interviewq boxes of B6.1-9, B6.22 and B11.5; Book 20 (interviews-1) ch. 9 (leakage) where a question is a split leak rather than a corpus one
- **Data.** exact banding probabilities for MinHash with a seeded check on shingled text; a seeded quality-filter simulation with a planted bias
- **Facts to verify.** public facts about a named crawl or corpus, if any: ledger rows; none planned

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

No crawl, corpus, paper or firm is named. Every size, rate and threshold is given in the stem as an assumption, and every derived number is recomputed in `code/interviews-2/04-pretraining-data/tests/test_solutions.py`: hash collisions, MinHash estimates with exact random permutations (and a keyed BLAKE2b family in `python/iv_corpus.py`), banding probabilities, shingle similarity under seeded edits, seeded chains of near-duplicates, a quality filter with a planted register bias, n-gram tests under seeded edits, and temperature sampling.
