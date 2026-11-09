# Data licences

| File | Contents | Licence |
|---|---|---|
| `one_course_sample.txt` | Every second eligible paragraph of chapter prose from the English One Physics, One Biology, One Chemistry and One Earth and Space Sciences books (grades 10-12 and university years), made by `tools/make_corpus.py` | CC BY-NC-SA 4.0, One Course (one-course.com) |
| `merges_512.json` | Byte-pair merges trained on that file | Derived from it: CC BY-NC-SA 4.0 |
| `one_course_corpus.txt.xz`, `one_course_corpus.index.tsv` | The wide corpus: chapter prose with short inline maths, ASCII only, from the English One Math, One Physics, One Biology, One Chemistry, One Earth and Space Sciences books (all years) and One Quant Book Books 1-17, with domain tags. Made by `make_base_corpus.py` | CC BY-NC-SA 4.0, One Course (one-course.com). All the source books carry that licence and the same copyright holder |
| `languages/{en,fr,nl,es,pt,id,hi,ar}.txt.xz` | The same paragraphs of the same physics and biology chapters in eight editions, made by `make_base_corpus.py` | CC BY-NC-SA 4.0, One Course. The translations are that licence's adaptations, by the same holder |
| `code_sample.txt.xz` | Python files from `one-quant-book/code` (its tests left out), ASCII only, made by `make_base_corpus.py` | MIT, as in that repository's `LICENSE-CODE` |
| `published_configs.csv` | Shapes of 46 published language models (layers, width, heads, head width, feed-forward width, vocabulary, context, reported parameters), copied by hand from the ten papers cited in its `source` column; ledger rows in `sources/language-models/15-choosing-hyperparameters.md` | Facts from the cited papers; the table itself CC BY-NC-SA 4.0, One Course |

Model weights trained on this text are not stored or published. Their licence is an open question (`OUTLINE.md`, Open points).
