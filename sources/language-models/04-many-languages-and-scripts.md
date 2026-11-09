# 4. Many Languages and Scripts --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** The same paragraph of physics, in eight languages, costs very different numbers of tokens under our tokeniser. A reader of Hindi pays several times what a reader of English pays, for the same content and the same model.
- **Sections.** Bytes, code points, what a reader sees; Normalisation; Scripts that behave differently; Our tokeniser on eight languages; Training for fairness; Comparing models across languages.
- **Defines.** Unicode; code point; UTF-8; grapheme cluster; Unicode normalisation; NFC; NFKC; tokeniser fairness.
- **Uses (defined elsewhere).** token, byte-pair encoding (ch. 3); perplexity (ch. 1); cross-entropy (B1 ch. 23).
- **Listing arc.** s01_counts: one sentence per language: bytes, code points, grapheme clusters (combining-mark count with unicodedata; no regex package). Steps print non-Latin text with ascii() or as code points: pdfLaTeX listings cannot show it; s02_nfc: 'e' + combining acute against the precomposed form: not equal, different bytes, same on screen; s03_normalise: NFC fixes it; NFKC also turns superscript 2 into 2 and folds ligatures, measured on the corpus; s04_slice: cutting a Devanagari word at a code point; Arabic stored in reading order, printed by code point; s05_load: load_language for the eight aligned samples: sizes, non-ASCII share; s06_english_tok: frozen 512-token tokeniser on all eight: tokens per character and per byte (Phase A scratch on 50 kB of physics: en 0.47, fr/nl/es/pt/id 0.58-0.63, ar 1.80, hi 2.54 per character); s07_pieces_accents: PIECE sends accented letters to the 'other' branch: a French word falls into three pieces, merges cannot cross; s08_same_paragraph: the first paragraph of one chapter, aligned by construction, tokens per language, the ratio to English; paragraphs elsewhere are aligned only by chapter; s09_own_tok: a 512-token tokeniser trained on each language in turn, same table (Phase A scratch: 0.40-0.54 per character, about 1-2 s to train on 200 kB); s10_mixed_tok: shared budget of 512 tokens on all eight: who gains, who loses; s11_equal_share: mix weighted by language instead of by bytes, ratio moves; s12_model_loss: a 30 s model on the mixed corpus; loss per token and per character by language; s13_per_token_trap: the ranking by loss per token against per character: the failure
- **Staged failures.** wrong: unnormalised text: duplicate check and dictionary lookup miss equal strings, counted on the corpus; crashes: bytes cut mid-character raise UnicodeDecodeError on a Hindi string and pass silently on English; wrong: per-token loss ranks the languages the opposite way from per-character loss: a language looks 'easy' because it costs more tokens
- **Figures.** chart: tokens per character by language under the three tokenisers; schematic: bytes, code points, grapheme for one Hindi syllable (the entry file is pdfLaTeX only: draw byte boxes with transliteration, or a pre-rendered PDF if the main session allows one); chart: per-token against per-character loss by language
- **Lab components.** lab/corpus.py provides load_language(lang) from the first stint on
- **Data.** NEW data/language-models/languages/{en,fr,nl,es,pt,id,hi,ar}.txt.xz: about 200 kB each, same physics and biology chapters in the same order, from the 96-97 tier editions only
- **Weekend problem.** The cost of a language: from aligned counts to the named result, the fairness ratio (worst language's tokens per character over the best's) for each of the three training mixes. Interview angles: NFC vs NFKC, token prices across languages, measuring multilingual quality.
- **Facts to verify.** Unicode Standard Annex 15 (normalisation forms) and Annex 29 (grapheme clusters); Petrov et al. 2023, arXiv 2305.15425; Ahia et al. 2023, arXiv 2305.13707 on tokens across languages: their measured ratios

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | NFC, NFD, NFKC, NFKD; canonical and compatibility equivalence; NFKC removes formatting distinctions; must not be blindly applied to arbitrary text; Unicode 18.0, revision 58, 2026-08-12 | Unicode Standard Annex 15 | https://www.unicode.org/reports/tr15/ | 2026-11-05 | read | section 2 |
| F2 | Grapheme clusters correspond to user-perceived characters; extended clusters; some conjuncts not in the default rules; Unicode 18.0, revision 49, 2026-09-01 | Unicode Standard Annex 29 | https://www.unicode.org/reports/tr29/ | 2026-11-05 | read | section 1 |
| F3 | UTF-8 has 1 to 4 bytes per code point; code space U+0000..U+10FFFF | Unicode UTF FAQ | https://www.unicode.org/faq/utf_bom.html | 2026-11-05 | read | section 1 |
| F4 | Devanagari vowel signs stored after the consonant; U+093F displayed to the left; rendering rules R15, R16; virama | The Unicode Standard 18.0, chapter 12 | http://www.unicode.org/versions/Unicode18.0.0/core-spec/chapter-12/ | 2026-11-05 | read | section 1 |
| F5 | ChatGPT and GPT-4's tokenizer uses about 1.6 times as many tokens for Italian as English, 2.6 Bulgarian, 3 Arabic, up to 15 for Shan | A. Petrov, E. La Malfa, P. Torr, A. Bibi, arXiv:2305.15425 | https://arxiv.org/abs/2305.15425 | 2026-11-05 | pdftotext, introduction | section 3 |
| F6 | Languages in their own scripts need up to 5 times more tokens; attributed there to imbalance in tokeniser training data | O. Ahia et al., arXiv:2305.13707 | https://arxiv.org/abs/2305.13707 | 2026-11-05 | pdftotext | section 3 |

## Not from a source

Every other number is this chapter's own run on `data/language-models/languages/`.

## What the runs changed from the brief

- "Counted on the corpus" failed: all nine texts are unchanged by NFC and by NFKC. The failure is staged on a decomposed copy of the French text, and the chapter says so.
- Fairness is measured on aligned counts (same 48 paragraphs), not tokens per character, since a character is not the same content in each script.
- "Mix weighted by language" did not move the ratio the hoped way: equal bytes gives 1.71 against 1.42. Tripling Hindi gives 1.21. Printed.
- The bits per character ranking is also misleading; the chapter adds a third ranking, size of the aligned text, and that spread (1.17) is the honest measure. Three seeds checked in exercise 7.
- Paragraphs: all 473 are aligned, so measuring on the same paragraphs replaces the brief's "aligned only by chapter".
- The figure of one Hindi syllable uses names, not glyphs: the entry file is pdfLaTeX only.
- The opening paragraph has an artefact, e-15 for a power of ten: the print is cut to its first 70 characters, which stop before it.

## EXCLUDED

- Prices per token of commercial services: volatile and not needed.
