# 5. Embeddings and Vector Search --- brief and source ledger

## Brief

- **Kind.** lesson, 16 pp
- **Hook.** Our approximate index nearly always finds the true nearest neighbour, in a small fraction of the time, and the paragraph it returns is still the wrong one, because there are two recalls and we only measured one.
- **Sections.** From a paragraph to a vector; Exact search and what it costs; Hashing the space; Inverted lists; Graphs; Two recalls.
- **Defines.** text embedding; exact nearest-neighbour search; approximate nearest neighbours; recall at k; locality-sensitive hashing; inverted file index; HNSW; retrieval.
- **Uses (defined elsewhere).** word vector (ch. 2); cosine similarity (B1 ch. 2); k-means (B2 ch. 19); precision and recall (B2 ch. 9); tf-idf if used (B15 ch. 18 owns BM25).
- **Listing arc.** s01_embed: average word vectors of ch. 2's SGNS by paragraph, 20 000 paragraphs of the base corpus; normalised; s02_weighted: frequency-weighted average (SIF style): a sharp check of whether it helps; s03_task: self-labelled retrieval: first sentence as query, its paragraph as the right answer; s04_exact: exact search by matrix product; time per query (MEASURED) and linear growth with N; s05_quality: answer recall at 1, 10 by exact search: the ceiling for this embedding; s06_dot_not_cos: skip the normalisation: long paragraphs win; s07_lsh: random-hyperplane hashing; buckets, recall at 10 of the true neighbours against bits; s08_ivf: k-means lists, nprobe sweep, recall against time; s09_hnsw_layer0: greedy search on a flat proximity graph; local minima shown; s10_hnsw: layers from scratch, M and ef; build time on 10 000 vectors (under 60 s, or fewer vectors); s11_curve: recall against queries per second for all three on the same axes; s12_query_in_index: test with queries drawn from the index: the failure; s13_two_recalls: ANN recall against answer recall on one table: where the budget should go
- **Staged failures.** wrong: dot product on unnormalised vectors: the same few long paragraphs dominate every result; wrong: queries that are themselves in the index give recall near 1 at any setting; wrong: 95% neighbour recall, poor answers: the index is not the bottleneck; hangs (only if real): a graph search with no visited set on a cyclic graph, stopped by a timeout
- **Paper files.** Malkov and Yashunin, Efficient and Robust Approximate Nearest Neighbor Search Using HNSW Graphs
- **Figures.** chart: recall against queries per second, three methods, log x; schematic: HNSW layers and a greedy path; schematic: IVF lists and nprobe; chart: exact search time against N
- **Lab components.** lab/retrieval.py: embed_paragraphs(texts, vectors), ExactIndex, IVFIndex, HNSWIndex (each .build(x), .search(q, k)), recall_at_k(found, truth): Book 16 ch. 7-12 call it
- **Data.** ch. 2's vectors, retrained or cached under .lab-cache/; base corpus paragraphs
- **Weekend problem.** Pricing a retrieval system: from memory per vector and a query budget to the named result, the cheapest index meeting a recall target at a given N. Interview angles: IVF against HNSW memory, filtered search, drift when embeddings change.
- **Facts to verify.** Indyk and Motwani 1998; Charikar 2002 random hyperplanes; Jégou et al. 2011 inverted files with product quantisation; Malkov and Yashunin 2016/2018, arXiv 1603.09320; Aumüller et al. ann-benchmarks, arXiv 1807.05614; Arora, Liang and Ma 2017 SIF embeddings; dated: libraries and vector stores in use, with public documentation only

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | LSH invented for approximate nearest neighbours, STOC 1998 pp. 604-613; (1+eps) relaxation | P. Indyk, R. Motwani (preliminary version PDF) | https://users.cs.utah.edu/~pandey/courses/cs6968/spring23/papers/ann.pdf | 2026-11-05 | search result and course notes, https://people.csail.mit.edu/indyk/madalgo3b.pdf | section 3 |
| F2 | Random hyperplane hash: Pr[h(u)=h(v)] = 1 - theta(u,v)/pi, section 3; STOC 2002 | M. S. Charikar | https://www.cs.princeton.edu/courses/archive/spr04/cos598B/bib/CharikarEstim.pdf | 2026-11-05 | pdftotext | section 3, exercise 6 |
| F3 | Product quantisation with inverted files (IVFADC), IEEE TPAMI 2011 | H. Jegou, M. Douze, C. Schmid | https://hal.archives-ouvertes.fr/file/index/docid/825085/filename/jegou_pq_postprint.pdf | 2026-11-05 | abstract and search results | problem, sources |
| F4 | HNSW: layered graphs, exponentially decaying level, l = floor(-ln(unif(0,1)) mL), mL = 1/ln(M) simple choice, Mmax0 = 2M, heuristic for neighbours, logarithmic scaling, stronger at high recall and on clustered data | Y. Malkov, D. Yashunin | https://arxiv.org/abs/1603.09320 | 2026-11-05 | pdftotext, abstract, algorithm 1, section 4 | section 5, paper file |
| F5 | ANN-Benchmarks tool; recall definition; compares algorithms by quality against performance | M. Aumuller, E. Bernhardsson, A. Faithfull | https://arxiv.org/abs/1807.05614 | 2026-11-05 | pdftotext | section 5 |
| F6 | SIF weights a/(a + p(w)); second step removes a first principal component | Arora, Liang, Ma, as described in a critique | https://arxiv.org/abs/1909.13494 | 2026-11-05 | search results; the paper's own PDF could not be fetched | section 2 |
| F7 | Faiss, from Meta's research group (facebookresearch): Flat 4d bytes, IVFFlat 4d + 8, HNSWFlat 4d + x M 2 4 | Faiss wiki, Faiss indexes | https://github.com/facebookresearch/faiss/wiki/Faiss-indexes | 2026-11-05 | read | dat:lm:vectors:libraries, exercise 1 |

## Not from a source

Every other number is this chapter's own run. Prices in the problem are made up, and the chapter says so.

## What the runs changed from the brief

- 14,643 pairs, not 20,000: that's what the base corpus holds at the length limits.
- "95 % and the paragraph is still wrong": 98 % at nprobe 8, and 13.8 %. Exact search scores the same, so the hook says so.
- Our Python HNSW loses to IVF and to exact search on wall clock at this N. Reads per query (249 against 910 at 95 %) are the portable measure, and the chapter gives that reason rather than a claim about the algorithm.
- The no-visited hang is real on a four-node cycle, so it is staged with a printed limit.
- Corpus artefact: first-sentence samples can show LaTeX source; the caption says so.

## EXCLUDED

- Named vector databases and their adoption: only one library's public memory table is used.
