# 8. Reranking and Query Rewriting --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** The chunk that answers the question is in the first fifty results at rank fourteen, and the model is shown five. A second stage that reads query and chunk together moves it up; rewriting the question finds it in the first place. Both have a price, and a lift smaller than the noise is not a lift.
- **Sections.** Two stages; A reranker we can train; Measuring the lift; Rewriting the query; What the lift costs.
- **Defines.** two-stage retrieval; query rewriting; multi-query retrieval.
- **Uses (defined elsewhere).** reranker, bidirectional encoder (B5 ch. 22); recall at k (B5 ch. 5); mean reciprocal rank, nDCG (B15 ch. 18, or B11 ch. 3 if Book 11 defines them: decided at the sync); paired comparison (B6 ch. 11); hypothesis test (B11 ch. 2); logistic regression (B2 ch. 7); rank fusion, chunk (ch. 7).
- **Listing arc.** s01_depth: recall at 5, 20, 50 of ch. 7's fused retriever: the gap a second stage can close (new file); s02_features: query-chunk features: both scores, term overlap, position, length; s03_learned: a logistic-regression reranker on held-out queries; MRR before and after; s04_leak: the same reranker trained with queries from the test documents: a lift that vanishes; s05_cross: a small cross-encoder from Book 5 ch. 22's recipe trained here on our pairs (if it fits in minutes): lift against the linear one; s06_paired: the lift with a paired interval over queries; s07_rewrite: rules that expand a query (synonyms from word vectors); recall change; s08_multi: three rewrites, fused: recall and the cost in searches; s09_drift: a rewrite that changes the question: the right answer to another question; s10_cost: milliseconds per query per stage, measured (MEASURED)
- **Staged failures.** wrong: a reranker that learnt the test documents: lift from leakage; wrong: a rewrite drifts from the question and retrieves confidently; wrong: a lift of one point on fifty queries, inside its interval, reported as a win
- **Paper files.** Nogueira and Cho 2019, passage re-ranking (arXiv 1901.04085)
- **Figures.** chart: recall at k against k for one and two stages; chart: MRR lift with paired intervals for each method
- **Data.** One Course corpus via lab.corpus.load_documents (our own text, CC BY-NC-SA); no download; queries from lab.retrieval's first-sentence task
- **Weekend problem.** Is the reranker worth forty milliseconds: the named result, the latency price per point of MRR at which the second stage pays, from the measured lift and costs.
- **Facts to verify.** Nogueira and Cho 2019, Passage re-ranking with BERT, arXiv 1901.04085 (paper file); Gao et al. 2022, HyDE, arXiv 2212.10496 (query rewriting by a hypothetical document), cited, not reproduced

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Nogueira and Cho 2019: BERT-large as a binary relevance classifier over the query (at most 64 tokens) and the passage concatenated (at most 512 tokens), [CLS] into a single-layer network; fine-tuned with cross-entropy on relevant passages and non-relevant ones from BM25's top 1,000; MS MARCO training set about 400M tuples, trained on 12.8M pairs (100k iterations of 128, about 30 hours on a TPU v3-8), under 2 % of it; MRR@10 dev 36.5 / eval 35.8 against BM25 (Lucene) 16.7 / 16.5 and IRNet 27.8 / 28.1 (27 % relative on eval); TREC-CAR MAP 33.5 against tuned BM25 15.3; 100k training pairs already 1.4 points above IRNet; BERT pretrained only on the half of Wikipedia used by TREC-CAR's training set, to keep test documents out of pretraining | R. Nogueira, K. Cho, "Passage Re-ranking with BERT" | https://arxiv.org/abs/1901.04085 (v5 PDF read) | 2026-11-13 | full text read (three pages, Table 1, Figure 1, section 3.2) | paper file; leakage failure; weekend problem |
| F2 | HyDE: an instruction-following model writes a hypothetical document for the query, an unsupervised contrastive encoder (Contriever) embeds it, and the embedding retrieves real documents; reported to outperform Contriever and to be comparable to fine-tuned retrievers on web search, QA and fact verification, in several languages; arXiv preprint, 20 Dec. 2022 | L. Gao, X. Ma, J. Lin, J. Callan, "Precise Zero-Shot Dense Retrieval without Relevance Labels" | https://arxiv.org/abs/2212.10496 | 2026-11-13 | abstract read | section Rewriting the query (cited, not reproduced) |
