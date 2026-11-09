# 3. Tokenisers --- brief and source ledger

## Brief

- **Kind.** lesson, 16 pp
- **Hook.** A model trained with one merges file and fed by another still runs, still prints fluent-looking nonsense, and its loss jumps by a number we can predict. Everything it was trained on was silently renumbered.
- **Sections.** Characters, words, and pieces in between; Byte-pair encoding by hand; Encoding and decoding; Pieces: where merges may not cross; Tokens against characters; How tokeniser bugs reach the model.
- **Defines.** token; tokeniser; byte-pair encoding; merge; vocabulary.
- **Uses (defined elsewhere).** UTF-8 and bytes (introduced here in a sentence, owned by ch. 4); n-gram (ch. 1).
- **Listing arc.** s01_bytes: a short sentence as UTF-8 bytes; ids 0-255 explain why any text encodes; s02_pairs: count adjacent pairs on one string; s03_merge: lab's _merge function written by hand, one merge applied; s04_ten: loop ten merges, print the merges and the shrinking length; s05_encode: encode new text by lowest merge rank (grows to Tokenizer._encode_piece); s06_decode: decode and round-trip test on one sentence; s07_no_pieces: train on the whole text: merges cross word boundaries, the first merges are 'e ' and ' t'; s08_pieces: the PIECE regex, why a leading space belongs to the word; compare token counts; s09_cache: piece cache; time before and after on the sample (MEASURED); s10_same_as_lab: our train equals lab.tokenizer.train on a short text; from here on the book imports it; s11_vocab_curve: tokens per character against vocabulary size 256..2048, on a held-out slice; s12_partial: decode of one token that ends inside a multibyte character; s13_wrong_order: encoder that applies merges in order of first appearance, not rank; s14_swapped: train a 30 s model with merges A, evaluate with merges B
- **Staged failures.** crashes: UnicodeDecodeError on a token ending inside a character, then the errors='replace' fix and what that hides; wrong: merges applied in the wrong order: every round-trip test passes, token count worsens by a measured share; wrong: swapped merges files: no error, loss far worse on data that looks fine; a digest of the merges is the test; wrong (exercise): whitespace stripped before encoding: round-trip fails only on some inputs
- **Paper files.** Sennrich, Haddow and Birch 2016, Neural Machine Translation of Rare Words with Subword Units
- **Figures.** schematic: merges as a tree over one word; chart: tokens per character against vocabulary size; table figure: one paragraph coloured by token, from a script
- **Lab components.** none new. Teaches code/lab/tokenizer.py as it stands (frozen): function names must match
- **Data.** sample corpus (lab.data.load_sample)
- **Weekend problem.** The price of a vocabulary: from pair counts to the named result, the tokens-per-character curve and its knee, with the memory of the merge table. Interview angles: BPE training cost, why the leading space, why tokens are not words.
- **Facts to verify.** Gage 1994 'A new algorithm for data compression'; Sennrich, Haddow and Birch 2016, arXiv 1508.07909; GPT-2's byte-level BPE and regex (OpenAI's released encoder); SentencePiece, Kudo and Richardson 2018, arXiv 1808.06226

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Gage's byte pair encoding: replace the commonest adjacent pair of bytes by an unused byte; the pair table goes before the packed data; C Users Journal, February 1994 | P. Gage, "A New Algorithm for Data Compression" | https://drdobbs.com/a-new-algorithm-for-data-compression/184402829?pgno=3 | 2026-11-05 | read; scan also at https://jacobfilipp.com/DrDobbs/articles/CUJ/1994/9402/gage/gage.htm | section 2 |
| F2 | Sennrich et al. adapt BPE from bytes to characters; end-of-word symbol; number of merges the only hyperparameter; pairs across word boundaries not considered; Algorithm 1 | R. Sennrich, B. Haddow, A. Birch, ACL 2016 | https://arxiv.org/abs/1508.07909 | 2026-11-05 | pdftotext of v5, section 3.2 | section 2, paper file |
| F3 | Network vocabularies 30,000-80,000; rare-word unigram F1 36.8->41.8 % EN-DE, 26.5->29.7 % EN-RU; ensembles +0.3-1.3 BLEU over WDict; differences up to 1 BLEU between models on the development set | same | https://arxiv.org/abs/1508.07909 | 2026-11-05 | pdftotext of v5, sections 1 and 4.2 | paper file |
| F4 | GPT-2's released encoder: regex with optional leading space, Unicode letter and number classes, contraction cases; bytes_to_unicode; ranks by merge order with a cache | OpenAI, gpt-2, src/encoder.py | https://raw.githubusercontent.com/openai/gpt-2/master/src/encoder.py | 2026-11-05 | file read, lines 40-70 | section 4, paper file |
| F5 | SentencePiece: subword tokenizer needing no pre-tokenisation, offers BPE and a unigram language model | T. Kudo, J. Richardson, EMNLP 2018 | https://arxiv.org/abs/1808.06226 | 2026-11-05 | pdftotext | paper file |

## Not from a source

Every other number is this chapter's own run on `one_course_sample.txt`. The ASCII regular expression is this project's simplification of GPT-2's.

## What the runs changed from the brief

- "Its loss jumps by a number we can predict" failed. The swapped loss, 6.885, is above a uniform guess (6.238) and above the estimate from token frequencies alone (about 5.3), so the hook states what happens and no prediction.
- "The first merges are 'e ' and ' t'": with no pieces they are 'e ', 's ', 'th'. Pieces change only 20 tokens in 27,186, so the chapter gives the honest reasons for pieces: one spelling per word, cheap training, a cache.
- "Knee" in the problem: the curve has no sharp knee, the slope per doubling is -0.78, -0.24, -0.20. The problem says so.
- Exercise 8 is new: rank is not the minimum (25,917 against 25,715).
- Incremental training did not grow its gain with the table size on this text: 11 and 10 times. The exercise asks rather than asserts.

## EXCLUDED

- Any claim about what vocabulary production models use: not needed, and volatile.
