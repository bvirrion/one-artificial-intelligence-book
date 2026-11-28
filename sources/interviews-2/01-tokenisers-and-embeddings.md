# 1. Tokenisers and Embeddings --- brief and source ledger

## Brief

- **Kind.** questions: 20, 10 pp
- **Hook.** Tokenisers and embeddings as numbers and as bugs: what a merge buys, what a vocabulary costs, how a tokenisation fault reaches the model, how scripts fare in a shared vocabulary, and what vector search trades for its speed.
- **Sections.** Byte-pair encoding by hand and its costs: merges, vocabulary size against sequence length and embedding parameters (5); Tokeniser bugs that reach the model: leading spaces, digit splitting and arithmetic, normalisation, special tokens and templates (5); Many scripts in one vocabulary: tokens per byte, cost and context per language (3); Embeddings: tied input and output, cosine geometry, anisotropy, rows that never trained (3); Retrieval with embeddings: exact against approximate search, recall at k against cost, index memory (4).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B5.2; B5.3; B5.4; B5.5; B5.24; B5.14 (weight tying); B16.7; B15.18.
- **Listing arc.** stars 6/8/5/1; tags research, pretraining, applied, MLE, inference; any (a few frontier lab, applied AI); keep clear of the interviewq boxes of B5.2-6 and B5.24 (and their exercises and weekend problems), B16.7-8; Book 20 (interviews-1) ch. 6 q4 (perplexity conversions)
- **Data.** a byte-level BPE trained in the script on a fixed paragraph of our own text, merges and counts printed by the test; exact and IVF-style approximate search on seeded vectors: recall at k against probes
- **Facts to verify.** none expected: arithmetic and mechanisms derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

Every number is derived in the answer and recomputed in `code/interviews-2/01-tokenisers-and-embeddings/tests/test_solutions.py`: exact arithmetic, the lab's `accounting` as a second route for the table and head counts, a byte-level BPE trained on a paragraph of our own (`python/iv_tokens.py`), torch's AdamW against the closed form for unused rows, and seeded simulations of a shared embedding direction and of an inverted file (`python/iv_vectors.py`). Two facts come from the repository itself: the frozen 512-token table `data/language-models/merges_512.json`, and the base corpus `data/language-models/one_course_corpus.txt.xz` (ASCII only, 93 byte values, no `EF BC` pair). Answer 20's lookup rate ($10^9$ per core per second) and BLAS rate (50 GFLOP/s per core) are stated as assumptions, not facts.
