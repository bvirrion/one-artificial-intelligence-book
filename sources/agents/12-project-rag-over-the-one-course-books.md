# 12. Project: RAG over the One Course Books --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** Ask a question about the One Course books and get an answer with the passages it came from. The acceptance test is a retrieval eval and an answer eval, run by Book 11's harness on questions whose source we know.
- **Sections.** The goal and the acceptance test; Stage 1: questions with known sources; Stage 2: the index; Stage 3: retrieval, measured; Stage 4: answers with citations; Stage 5: the evals; What it cannot do.
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** retrieval-augmented generation, chunk, chunk overlap, metadata filter, rank fusion (ch. 7); two-stage retrieval, query rewriting (ch. 8); citation precision, attributable answer, stale index (ch. 9); recall at k (B5 ch. 5); Book 11's harness (B11 ch. 8); atomic claim (B5 ch. 27).
- **Listing arc.** s01_questions: questions built from the books' own definitions and their source paragraphs (new file); s02_index: lab.rag over the corpus with the chosen chunking; s03_retrieval_eval: recall at k and MRR per domain, with intervals; s04_answer: an extractive answerer: the best sentence of the top chunks, with its citation; s05_answer_eval: answer overlap and citation precision through the harness; s06_failures: the failure eval of ch. 9 run here; s07_languages: questions in French against English chunks: what breaks; s08_report: the acceptance report and the list of what it cannot do
- **Staged failures.** wrong: questions written from the same paragraph as the chunk they test: a retrieval eval that measures string overlap; wrong: citation of the right chapter, wrong paragraph
- **Figures.** schematic: the system end to end; chart: recall at 5 and answer score by domain, with intervals
- **Data.** One Course corpus via lab.corpus.load_documents (our own text, CC BY-NC-SA); no download
- **Weekend problem.** The reading list: from per-domain recall and answer scores to the named result, the domains where the system can be trusted at a stated error rate.
- **Facts to verify.** None beyond earlier ledgers

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | With no event in n trials, the 95 % upper bound on the event rate is about 3/n, the "rule of three" | J. A. Hanley and A. Lippman-Hand, "If nothing goes wrong, is everything all right? Interpreting zero numerators", JAMA 249(13), 1983, pp. 1743-1745 | https://jamanetwork.com/journals/jama/article-abstract/389714 | 2026-11-14 | Bibliographic record and abstract (search results): zero numerators, upper 95 % bound about 3/n; the derivation (1 - p)^n = 0.05, -ln 0.05 = 3.0, is recomputed in pb_reading.py | pb:ag:project-rag-over-the-one-course-books:1, its solution, omsources |
