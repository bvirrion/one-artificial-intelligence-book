# 23. Entropy and Cross-Entropy --- brief and source ledger

## Brief

- **Kind.** lesson (15 pp), 1 paper file
- **Hook.** Text stored in bytes costs 8 bits a character. Counting letters says 4.28 will do. Why, and what stops it going lower? The answer also turns out to be the loss that almost every classifier minimises.
- **Sections.** Surprise; Entropy; Bits and nats; A code you can build; The wrong code; Cross-entropy as a loss; Infinite loss; What accuracy cannot see.
- **Defines.** surprise; entropy; bit; nat; prefix code; Huffman code; cross-entropy.
- **Uses (defined elsewhere).** likelihood and maximum likelihood (ch. 21); additive smoothing (ch. 22); softmax and classifiers as models (Book 2 ch. 7: this chapter's model is a probability table); why not squared error (Book 3 ch. 8 owns that comparison); perplexity (Book 5 ch. 1, a pointer); decision-tree splits (Book 2 ch. 13, a pointer).
- **Listing arc.** s01 surprise -log2 p: the fair coin, the sure thing, the rare event; s02 entropy of a distribution; a fair and a biased coin; s03 log against log2: the same formula gives nats or bits; mixing them gives a wrong entropy with no error; s04 p = 0: p * log p is nan; scipy.special.xlogy; s05 character frequencies of the corpus (trial on 300 000 lower-cased characters: 4.28 bits, 50 symbols; print the case-kept figure too); s06 Huffman's code with heapq; s07 mean length lies between H and H + 1; encode and decode the corpus; the round-trip test; s08 a code built on the wrong frequencies: its cost is the cross-entropy; s09 H(p, q) is at least H(p); swapping the arguments gives a different number and no error; s10 predict each character from the one before with a probability table; the average of -log q is the loss, and its minimiser is the table of frequencies (by calculus for two classes); s11 cross-entropy is negative log-likelihood (recall ch. 21); the uniform model's loss is ln K, the first number Book 5 ch. 7 predicts at ln 512; s12 q = 0 on an event that happens: infinite loss, and a clip or smoothing fixes it (recall ch. 22); s13 two models with one accuracy and very different cross-entropy; s14 Shannon's approximations: sample text from order 0, 1, 2, 3 character models; Laptop: all in seconds on the 567 kB corpus; use 300 000 characters where counting is in Python
- **Staged failures.** wrong: nats reported as bits; wrong: nan from 0 log 0; wrong: cross-entropy's arguments swapped; nolearn: infinite loss from a zero probability
- **Paper files.** Shannon 1948, A Mathematical Theory of Communication: read the paper (the Harvard-hosted PDF was fetched in the trial and pdftotext should do). Problem: how much can a message be compressed, and sent reliably? Key idea: entropy as the limit. Derivation: the uniqueness argument and the coding bound in the form we use. What actually mattered: the definition, and the separation of model and code. What superseded it: Huffman's optimal code (1952) and arithmetic coding, for practice; the limit stands. Small reproduction: the approximations of s14 and the bound of s07
- **Figures.** chart: entropy of a coin against p; schematic: a small Huffman tree; chart: entropy and Huffman mean length across several distributions; chart: cross-entropy against q for a fixed p
- **Data.** data/language-models/one_course_sample.txt, read only.
- **Weekend problem.** The telegraph budget. Named result: the source-coding bound in practice: entropy, Huffman length and Shannon lengths for a small alphabet by hand, then block coding of pairs and triples closing the gap by a measured amount.
- **Facts to verify.** Shannon 1948, Bell System Technical Journal 27, pages and quotes from the paper; Huffman 1952, Proceedings of the IRE; Shannon's 1951 estimate for English, only if quoted

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Shannon 1948 defines entropy, credits the word "bit" to J. W. Tukey, derives the form of H in Theorem 2 from three requirements, gives the zero- to third-order approximations to English with a 27-symbol alphabet, and proves the coding bound with lengths log2(1/p_s) <= m_s < 1 + log2(1/p_s) from the cumulative probability; credits Nyquist and Hartley with the earlier basis | C. E. Shannon, "A Mathematical Theory of Communication", Bell System Technical Journal 27 (1948), 379-423, 623-656; reprint with corrections hosted at Harvard | https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf | 2026-11-05 | "Reprinted with corrections from The Bell System Technical Journal, Vol. 27, pp. 379-423, 623-656, July, October, 1948."; "binary digits, or more briefly bits, a word suggested by J. W. Tukey. A device with two stable positions, such as a relay or a flip-flop circuit, can store one bit of information."; "Theorem 2: The only H satisfying the three above assumptions is of the form: H = -K sum p_i log p_i where K is a positive constant."; "we have assumed a 27-symbol 'alphabet,' the 26 letters and a space"; the third-order approximation: "Each letter is chosen with probabilities which depend on the preceding two letters"; "The binary code for message s is obtained by expanding P_s as a binary number. The expansion is carried out to m_s places"; "the important papers of Nyquist and Hartley" | Surprise, Entropy, Shannon's approximations, paper file, omsources |
| F2 | Huffman's minimum-redundancy code was published in Proceedings of the I.R.E. 40(9), September 1952, pp. 1098-1101 | D. A. Huffman, "A Method for the Construction of Minimum-Redundancy Codes", Proc. IRE 40(9) (1952), 1098-1101, DOI 10.1109/JRPROC.1952.273898; Crossref record, and the paper's scan hosted at the University of Crete | https://api.crossref.org/works/10.1109/JRPROC.1952.273898 ; https://www.csd.uoc.gr/~hy474/bibliography/Huffman.pdf | 2026-11-05 | Crossref: title, container "Proceedings of the IRE", volume 40, issue 9, pages 1098-1101, 1952. Scan's page header: "1098 PROCEEDINGS OF THE I.R.E. September 1952"; title and author as cited. The scan's body has no text layer and was not read | A code you can build, paper file, omsources |

## EXCLUDED

- Shannon's 1951 estimate of the entropy of printed English: not read, so not quoted.
- How close arithmetic coding comes to the entropy for a whole message (the usual "within two bits"): not checked against a source, so the text says only that it doesn't round each symbol to whole bits.
- Huffman's own proof of optimality and the paper's wording: the scan has no text layer. The optimality among prefix codes for single symbols is stated as mathematics, and the bound the chapter proves doesn't depend on it.

## Not from a source

- Every number is computed from our own corpus (`data/language-models/one_course_sample.txt`, CC BY-NC-SA 4.0, One Course) or from `code_sample.txt.xz` (Python from another One Course repository, MIT), both read only, or from seeded random draws. No dataset is downloaded.
- Kraft's inequality and the source-coding bound are proved in the text, using Gibbs' inequality, which chapter 24 proves.
- The five-symbol tree, the telegraph source (0.7, 0.2, 0.1) and the wrong belief (0.6, 0.3, 0.1) are invented.

## What the experiments changed

- The brief's trial figure of 4.28 bits on 300 000 lower-cased characters and 50 symbols is confirmed: 4.2776.
- The wrong-code step first smoothed both distributions over the union of symbols, which moved H(p) to 4.2793 and broke the link with the previous listings. It now keeps the prose's 50 symbols and its raw frequencies, and drops the 4% of Python characters that prose never uses.
- The order-3 sample has no "the" or "and", as I had expected; the caption describes what the run printed.
- In the weekend problem, triples cost more per symbol than pairs (gap 0.0186 against 0.0082): a question now asks why the bound allows it.
- The 4-character model does not beat the 3-character one on held-out text (2.5100 against 2.5052): exercise 8 asks why.

