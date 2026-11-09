# 2. Word Vectors --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** The famous king - man + woman = queen, on our own vectors, returns king. Excluding the three query words, as the usual code quietly does, the answer improves and the method looks far better than it is.
- **Sections.** Words that keep the same company; Counts, then PPMI, then SVD; Skip-gram with negative sampling; Are the vectors any good?; Analogies, honestly.
- **Defines.** distributional hypothesis; word vector; co-occurrence matrix; pointwise mutual information; PPMI; skip-gram; negative sampling; word2vec; frequent-word subsampling; analogy test.
- **Uses (defined elsewhere).** cosine similarity (B1 ch. 2); singular value decomposition (B1 ch. 7); mutual information (B1 ch. 24); logistic regression (B2 ch. 7); stochastic gradients (B1 ch. 26); embedding layer (B3, see contested terms).
- **Listing arc.** s01_words: lower-case word tokens of the base corpus, vocabulary of the 20 000 commonest; print counts; s02_cooc: window-5 co-occurrence as a sparse matrix; nearest neighbours by raw counts are all 'the' and 'of'; s03_ppmi: PPMI by hand; neighbours improve; explain the positive clip; s04_svd: scipy.sparse.linalg.svds to 100 dimensions, neighbours again; try the eigenvalue weight 0 and 1; s05_sgns_batch: one positive and k negatives, the loss, a single gradient step on a small vocabulary; s06_sgns_train: full skip-gram with plain torch embeddings, under 60 s, loss printed; s07_subsample: add Mikolov's frequency subsampling; time and neighbours; s08_neighbours: same probe words for PPMI-SVD and SGNS, side by side; s09_analogy: 3CosAdd on our own analogy set (singular/plural, verb tenses, element/symbol, unit/quantity); s10_no_exclude: the same without excluding the query words: the failure; s11_baseline: 'always answer the nearest neighbour of b': how much of the accuracy it alone earns; s12_bias_probe: inspect how the method's output reflects the corpus's own wording (nearest terms of a domain word per subject)
- **Staged failures.** wrong: query words excluded inside the scorer: reported accuracy hides that the raw vector offset mostly returns the input; nolearn: a learning rate of 1 on SGNS: the vectors go to NaN or all neighbours are one word; say which happens; wrong: raw count cosine looks like a similarity but tracks frequency
- **Paper files.** Mikolov et al. 2013, Distributed Representations of Words and Phrases; Levy and Goldberg 2014, Neural Word Embedding as Implicit Matrix Factorization
- **Figures.** chart: 2-D projection of 40 science words (from B2 ch. 20's PCA), axes labelled as projection; chart: analogy accuracy with and without exclusion, per relation, beside the baseline; schematic: a skip-gram window with positives and negatives
- **Lab components.** none
- **Data.** base corpus text (lab.corpus.load_text), about 1.3M words; the analogy set is ours, committed in the chapter's code
- **Weekend problem.** How good is word arithmetic? From a confusion table of analogies to the named result, the offset's real margin: accuracy above the do-nothing baseline per relation. Interview angles: negative sampling objective, PPMI link, analogy pitfalls.
- **Facts to verify.** Mikolov et al. 2013, arXiv 1301.3781 and 1310.4546: exact objectives, subsampling formula, reported analogy accuracies; Levy and Goldberg 2014 'Neural word embedding as implicit matrix factorization'; Levy, Goldberg and Dagan 2015 TACL 'Improving distributional similarity...'; Linzen 2016 and Rogers et al. 2017 on analogy evaluation; Nissim et al. 2020 'Fair is better than sensational'

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Distributional hypothesis first formulated in the 1950s by linguists like Joos (1950), Harris (1954), Firth (1957) | Jurafsky and Martin, SLP draft of 2026-08-19, embeddings chapter | https://web.stanford.edu/~jurafsky/slp3/5.pdf | 2026-11-05 | pdftotext, lines 35-40 | section 1 |
| F2 | Negative sampling objective replaces each log P(wO|wI); k 5-20 small data, 2-5 large; noise U(w)^(3/4)/Z outperformed unigram and uniform | Mikolov et al. 2013 | https://arxiv.org/pdf/1310.4546 | 2026-11-05 | pdftotext, section 2.2 | section 3, paper file |
| F3 | Subsampling: discard with P = 1 - sqrt(t/f(wi)); t typically around 1e-5; results use a large news corpus; subsampling speeds training several times | Mikolov et al. 2013 | https://arxiv.org/pdf/1310.4546 | 2026-11-05 | section 2.3, section 3 | section 3 |
| F4 | Table 1: NEG-5 59, NEG-15 61 total accuracy without subsampling; with 1e-5: 60, 61, on the analogical reasoning task; input words discarded from search; 300 dimensions | Mikolov et al. 2013 | https://arxiv.org/pdf/1310.4546 | 2026-11-05 | section 3 and Table 1 | paper file |
| F5 | SGNS implicitly factorises PMI(w,c) - log k; suggests SVD over shifted PPMI | Levy and Goldberg, NIPS 2014 | https://papers.nips.cc/paper_files/paper/2014/file/b78666971ceae55a8e87efb7cbfd9ad4-Paper.pdf | 2026-11-05 | eq. 6-7 | paper file, exercise 7 |
| F6 | Hyperparameters explain much of the advantage attributed to embeddings (adapted across methods); TACL 3, 211-225, 2015 | Levy, Goldberg and Dagan | https://aclanthology.org/Q15-1016.pdf | 2026-11-05 | abstract, section 1 | paper file |
| F7 | Without exclusion, nearest neighbour of a*-a+b was b in 93% of cases and a* in 5%, never a; only-b baselines | Linzen 2016 | https://arxiv.org/pdf/1606.07736 | 2026-11-05 | section on results | failure box |
| F8 | Default word2vec, gensim and Bolukbasi code do not allow input terms to be returned; large drop when unconstrained; a query's forced-answer effect | Nissim, van Noord and van der Goot 2020 | https://arxiv.org/pdf/1905.09866 | 2026-11-05 | section 3, 4.1 | last section |
| F9 | Vector offset and BATS evaluation, exclusion effect | Rogers, Drozd and Li 2017 | https://aclanthology.org/S17-1017.pdf | 2026-11-05 | section with Fig. 2 | sources |
| F10 | Mikolov 2013a's corpus and tables (Google News, 1.6 billion words mentioned) | Mikolov et al. 2013a | https://arxiv.org/pdf/1301.3781 | 2026-11-05 | abstract, section 4 | sources |

## Not from a source

All numbers printed are this chapter's runs on the base corpus. The analogy set is ours, and printed in the chapter. It has 12 pairs in each of 5 relations; the vocabulary lacks some, so the counts are 132, 132, 132, 110, 90.

## What the runs changed from the brief

- "king" is not in the 10,000-word vocabulary of our science and finance text. The hook uses atoms - atom + cell.
- Vocabulary 10,000 (not 20,000): the 20,000th word occurs once. Least common kept occurs 7 times.
- Raw counts do not give "the" and "of": they give a mix. Measured instead as a median frequency rank, 187 against 795.
- lr=1 explodes: loss reaches inf at step 38, so "say which happens": it goes to infinity (before nan).
- Skip-gram at 10M pairs loses to SVD at the same analogies; 41M pairs narrows it. Exercise 8.
- Window 2 makes the offset earn +0.356 on plurals; window 10, +0.023. The brief had no such point: it went in exercise 5.

## EXCLUDED

- Word frequencies of the original training corpus and other accuracy tables: not needed.
