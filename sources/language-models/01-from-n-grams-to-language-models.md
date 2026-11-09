# 1. From N-grams to Language Models --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** A six-gram model of the sample corpus scores a superb perplexity on the text it counted, an infinite one on text it did not, and its samples are whole sentences copied from the books. The same counting with n = 3 is much duller and much better. Characters only: tokens wait for chapter 3.
- **Sections.** Counting the next character; When a count is zero; Perplexity; Longer contexts, and where they stop paying; Blending orders; What the simplest model already does.
- **Defines.** language model; n-gram; bigram; perplexity; interpolation; backoff.
- **Uses (defined elsewhere).** probability, conditioning (B1 ch. 16); maximum likelihood (B1 ch. 21); additive smoothing, here with a constant k (B1 ch. 22); entropy, cross-entropy (B1 ch. 23); train, validation and test (B2 ch. 5); overfitting (B2 ch. 5).
- **Listing arc.** s01_read: read one_course_sample.txt, print length, alphabet size, first line (new file); s02_counts: Counter of (previous char, next char); print the ten largest; s03_table: conditional probabilities for one context as a table; s04_sample: sample 200 characters from the bigram table, seed fixed; s05_split: first 90% counts, last 10% scored; same split as lab.trainer.split; s06_loss_zero: average -log p on validation with raw counts: the crash below; s07_add_k: add k, rerun; loss now finite; s08_choose_k: sweep k over 1, 0.1, 0.01, 0.001 on validation; s09_perplexity: exp(loss), and read it as an equivalent number of equally likely choices; uniform guess check = alphabet size; s10_ngram: generalise to n with dict-of-Counter contexts; n = 1..6 table of train and validation perplexity; s11_train_score: the train column read on its own: the failure below; s12_copying: share of 30-character windows of each sample found verbatim in the training text, by n; s13_interpolate: fixed-weight blend of orders 1..4; weights chosen on validation, score on a held-out slice
- **Staged failures.** crashes: math.log(0) on the first unseen pair, ValueError: math domain error; wrong: scoring on the text you counted; perplexity falls towards 1 as n grows while validation gets worse; wrong (exercise or second box): choosing k on the test slice, a leak measured as an optimistic score
- **Figures.** chart: train and validation perplexity against n, log axis; heatmap: bigram table of the 27 commonest characters; chart: share of verbatim windows against n
- **Lab components.** none in lab: the token-level version arrives in chapter 6 as lab/baseline.py
- **Data.** data/language-models/one_course_sample.txt, read as characters
- **Weekend problem.** The audit of a counting model: from a table of counts and a held-out text to the named result, the order at which a corpus runs out (the largest n whose validation perplexity still falls), with its growth in corpus size. Interview angles: perplexity meaning, why unseen is fatal, why not n = 20.
- **Facts to verify.** Shannon 1948 on n-gram approximations of English and his samples; Jelinek and Mercer interpolation; Katz 1987 backoff; Any textbook figure quoted (Jurafsky and Martin, SLP3)

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Shannon's series: zero-order (independent, equiprobable), first-order (letter frequencies), second-order (digram), third-order (trigram); 27-symbol alphabet; second-order sample begins "ON IE ANTSOUTINYS ARE T INCTORE ST BE S DEAMY" | C. E. Shannon, "A Mathematical Theory of Communication", Bell System Technical Journal 27, 379-423, 623-656, 1948 (reprint with corrections) | https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf | 2026-11-05 | pdftotext, section 3, "The series of approximations to English" | section 1 |
| F2 | Interpolation weights must sum to 1; learned from a held-out corpus by maximising its likelihood; EM converges on locally optimal weights (Jelinek and Mercer, 1980) | Jurafsky and Martin, Speech and Language Processing, draft of 2026-08-19, ch. 3 | https://web.stanford.edu/~jurafsky/slp3/3.pdf | 2026-11-05 | pdftotext, section 3.6.3 | section 5, exercise 8 |
| F3 | Perplexity as weighted average branching factor; perplexity comparable only with identical vocabularies | Jurafsky and Martin, SLP3, ch. 3 | https://web.stanford.edu/~jurafsky/slp3/3.pdf | 2026-11-05 | section 3.3 | section 3 |
| F4 | Add-k smoothing; k chosen on a devset | Jurafsky and Martin, SLP3, ch. 3 | https://web.stanford.edu/~jurafsky/slp3/3.pdf | 2026-11-05 | section 3.6.2 | section 2 |
| F5 | Citation: F. Jelinek and R. L. Mercer, "Interpolated estimation of Markov source parameters from sparse data", in Pattern Recognition in Practice, eds Gelsema and Kanal, North-Holland, 1980 | Katz 1987, reference [6]; SLP3 | https://www.cis.upenn.edu/~danroth/Teaching/CS598-05/Papers/Katz87.pdf | 2026-11-05 | page 401 of Katz. Page numbers conflict between secondary lists (381-397, 547-573), so print none. The chapter itself was not read: only its use as reported | section 5, sources |
| F6 | Katz back-off: reduces unreliable low-count estimates with renormalised Turing estimates and redistributes the freed mass through lower-order conditional distributions, recursively; IEEE Trans. ASSP 35(3), 400-401, March 1987; statistics from about 750,000 words; bigram perplexities 117-119, trigram 88-91 across three methods; "the novelty lies in the nonlinear back-off procedure" | S. M. Katz, "Estimation of probabilities from sparse data for the language model component of a speech recognizer" | https://www.cis.upenn.edu/~danroth/Teaching/CS598-05/Papers/Katz87.pdf | 2026-11-05 | full paper read (two pages) | section 5 |
| F7 | Stupid backoff: no discounting, not a true probability distribution (Brants et al., 2007) | SLP3, section 3.6.4 | https://web.stanford.edu/~jurafsky/slp3/3.pdf | 2026-11-05 | as read | section 5 |

## Not from a source

Everything else printed is this chapter's own run on `one_course_sample.txt`. The recursion with a fixed strength is this book's simple form, also used by `lab.baseline`; it is not Katz's formula, and the chapter says so.

## What the runs changed from the brief

- The brief's six-gram did not copy: 0.000 of 30-character windows at n=6. Copying starts near n=10 and reaches 0.959 at n=20. So the hook uses n=20.
- "n=3 is much better" is not the best: n=5 wins at k=0.1 on this split.
- k-on-the-test-slice is a real leak of small size here, 0.004 on average: an honest exercise, not a dramatic box.
- Rule test: 8x text per order fits the sample's slices, and fails on the 7.3 MB wider corpus (best order still 5). Printed in the problem.

## EXCLUDED

- Jelinek and Mercer's page numbers (secondary lists disagree).
