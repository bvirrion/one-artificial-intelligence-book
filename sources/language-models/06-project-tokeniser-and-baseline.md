# 6. Project: Tokeniser and Baseline --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** Before any model: a corpus, a tokeniser, a split and a score. Our first counting baseline beats every model we could train. Then we see that its counts included the validation text. The honest score is the one every later model must beat.
- **Sections.** The corpus and its licence; Train the tokeniser; A split that means something; The bigram baseline; A better counting model; The acceptance tests.
- **Defines.** bigram baseline; score ladder.
- **Uses (defined elsewhere).** token, byte-pair encoding (ch. 3); n-gram, perplexity, interpolation (ch. 1); additive smoothing (B1 ch. 22); tokeniser fairness (ch. 4); data leakage (B2 ch. 10).
- **Listing arc.** s01_corpus: walk through what tools/make_corpus.py keeps and drops (printed sample paragraphs, no rerun: rerunning would rewrite frozen data); print its size and digest; s02_train: lab.tokenizer.train(text, 512); compare with data/language-models/merges_512.json byte for byte (Phase A scratch: identical); s03_stats: 263 478 tokens, chars per token, commonest tokens, longest tokens; s04_roundtrip: decode(encode(x)) == x on every paragraph; s05_split: lab.trainer.split; why sequential and why no shuffling of tokens; say plainly that the sample's last 10% lies wholly in the Earth-science text, so this validation set is also a domain shift (measure it against an interleaved split); lab.corpus holds out whole chapters instead; s06_bigram: bigram_val_loss with k = 0.1 gives 3.69, the number chapter 7 quotes; hand version equals lab's; s07_ngram: token n-grams n = 1..5 on the same split; interpolation weights chosen on a slice of training text (Phase A scratch: fixed-weight trigram 3.14); s08_leak: counts taken over the whole file: the failure; s09_ladder: print the score ladder: uniform 6.24, unigram, bigram 3.69, best n-gram; s10_samples: samples at each rung, seed fixed; s11_digest: digest of merges and token tensor, the check every later chapter can call; s12_mutants: acceptance tests against four mutants: wrong merges order, stripped whitespace, leak, off-by-one split; s13_vocab_sweep: same ladder at vocabulary 256, 512, 1024, normalised per character (loss per token alone misleads)
- **Staged failures.** wrong: counting over the validation text: the baseline beats every model of the next chapters; wrong: comparing losses per token across vocabulary sizes: the larger vocabulary looks worse; per character reverses it; nolearn: k = 100: the counts drown; score near uniform; crashes: an empty context in the hand-written back-off, KeyError, fixed with a default
- **Figures.** chart: the score ladder, per token and per character; chart: token length histogram; schematic: corpus to tokens to split, with what each artefact is
- **Lab components.** lab/baseline.py: ngram_val_loss(tokens, n, vocab_size, weights=None, k=0.1) -> float, score_ladder(tokens, vocab_size) -> dict: Book 6 ch. 16 and Book 11 call them. Must agree with the frozen lab.trainer.bigram_val_loss at n=2
- **Data.** sample corpus (lab.data.load_sample)
- **Weekend problem.** The baseline ladder: the named result is the table of scores every later model must beat, with a confidence interval from bootstrapped slices. Interview angles: why a baseline first, how a test catches a leak, what the bigram gets right.
- **Facts to verify.** License text and sources in data/language-models/LICENSES.md; Nothing external beyond the corpus's own licence

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Citation: A. P. Dempster, N. M. Laird and D. B. Rubin, "Maximum likelihood from incomplete data via the EM algorithm", JRSS Series B 39(1), 1977 | publisher's page | https://academic.oup.com/jrsssb/article/39/1/1/7027539 | 2026-11-05 | title, authors, volume, issue and year as listed; pages not printed (1-22 there, 1-38 with discussion elsewhere) | sources |
| F2 | Jelinek and Mercer 1980 interpolation, weights fitted on held-out data by EM | Book 5 ch. 1 ledger F2, F5 (SLP3 ch. 3, Katz 1987 reference [6]) | https://web.stanford.edu/~jurafsky/slp3/3.pdf | 2026-11-05 | as recorded in ch. 1 | section 5, sources |
| F3 | Katz 1987 back-off, IEEE Trans. ASSP 35(3) | Book 5 ch. 1 ledger F6 | https://www.cis.upenn.edu/~danroth/Teaching/CS598-05/Papers/Katz87.pdf | 2026-11-05 | as recorded in ch. 1 | sources |
| F4 | Perplexity comparable only with identical vocabularies | Book 5 ch. 1 ledger F3 (SLP3 section 3.3) | https://web.stanford.edu/~jurafsky/slp3/3.pdf | 2026-11-05 | as recorded in ch. 1 | section 9 |

## From this repository (no URL: the files are part of the book)

- The sample is CC BY-NC-SA 4.0, One Course; merges derived from it carry the same licence; model weights are not stored or published (data/language-models/LICENSES.md (this repository); read in full; used in section 1)
- What make_corpus.py keeps (chapter prose of at least 120 characters, ASCII, no maths or leftover LaTeX, ending as a sentence) and drops (figures, tables, exercises, problems, solutions); every k-th paragraph kept; book order physics, biology, chemistry, Earth sciences (tools/make_corpus.py (this repository); read in full; used in section 1)
- Chapter 7 quotes the bigram baseline 3.69 and its model's 3.63 (parts/language-models/07-causal-self-attention.tex (pilot); lines 154 and 340; used in hook, interview 1)

## Not from a source

Every other number is this chapter's own run. Two checks were made outside the steps, in scratch, because the steps can't read the other books: the last 681 paragraphs of the sample (from character 326 569) are all from the Earth sciences book, found with `make_corpus.clean` on its sources; and 36 % of the training characters come from it (509 559 training characters). The EM proposition and its proof are standard (Dempster et al.); the proof is written here.

## What the runs changed from the brief

- The brief's leak (counts over the whole file) is staged as s11: trigram 3.808 honest, 2.650 leaked.
- The brief's fixed-weight trigram 3.14 (Phase A scratch) is not what the lab gives: EM weights on the fitting split give 3.445 for orders 3 to 5 alike (orders 4 and 5 get weight 0). Back-off gives 3.011 (order 6, strength 30).
- The sample's last 10 % is all Earth sciences, as the brief said, but Earth sciences is also 36 % of training; the interleaved split scores 3.717, worse than the lab's 3.691. So validation is not a domain-shift test; exercise 8 measures real shift (0.2-0.7 nats by subject on the base corpus).
- Per token vs per character: the brief expected per character to reverse the ranking. It doesn't for counting models: bytes win both ways (1.974, 1.985, 2.015 bits per character at 256, 512, 1024). The failure box teaches that the size of the gap (2.9x per token, 2 % per character) is what misleads.
- The brief's s08_leak..s13_vocab_sweep numbering became s11..s17, after a hand-written EM (s08) and a back-off crash and fix (s09, s10).
- The four mutants: merges out of order passes the round trip and fails only the stored encoding; a fifth bug (weights fitted on validation) passes all four tests and gains 0.0002 nats (exercise 7).
- Bootstrap: with blocks of 200 tokens, the back-off interval is 2.970-3.051; scaled to the base corpus's 405 583 validation tokens, the half-width is about 0.0135, so chapter 13's 0.05 is outside validation-sampling noise; seed noise is a different matter.

## EXCLUDED

- Page numbers for Dempster et al. (two ranges in circulation).
