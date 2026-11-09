"""Exercise 6: deduplication across the sources of the mix. A web page is dropped when at least 80 % of its 5-word
shingles also occur in the books; then the pages and tokens left in each stream, and how much of the books'
validation split, the held-out text of the chapter's training runs, is in the web text."""
from collections import Counter

import numpy as np
from lab.chat import load_tokenizer
from lab.corpus import load_documents
from lab.dedup import shingles
from lab.pipeline import PipelineConfig, looks_like_code, run_pipeline

tok = load_tokenizer()
books = [text for _, _, text in load_documents("base", "train")]
in_books = np.unique(np.concatenate([shingles(text) for text in books]))
report = run_pipeline(PipelineConfig(out="pretraining-09/lab"))
contained = {}
for url, text in report.texts.items():
    s = shingles(text)
    contained[url] = float(np.isin(s, in_books).mean()) if len(s) else 0.0
bins = Counter(min(int(c * 10), 9) for c in contained.values())
print("web pages by share of their shingles found in the books:",
      {f"{b / 10:.1f}-{(b + 1) / 10:.1f}": bins[b] for b in range(10)})
book_tokens = sum(len(tok.encode(t)) for t in books)
print(f"books: {len(books):,} documents, {book_tokens:,} tokens")
for stream in ("prose", "code"):
    urls = [u for u, t in report.texts.items() if looks_like_code(t) == (stream == "code")]
    left = [u for u in urls if contained[u] < 0.8]
    tokens = [sum(len(tok.encode(report.texts[u])) for u in group) for group in (urls, left)]
    print(f"{stream}: {len(urls):,} pages, {tokens[0]:,} tokens; after dropping what the books contain:"
          f" {len(left):,} pages, {tokens[1]:,} tokens ({tokens[1] / max(1, tokens[0]):.1%})")
web = np.unique(np.concatenate([shingles(t) for t in report.texts.values()]))
val = [shingles(text) for _, _, text in load_documents("base", "val")]
share = [float(np.isin(s, web).mean()) for s in val if len(s)]
print(f"validation documents: {len(share)}; mean share of their shingles in the web text {sum(share) / len(share):.3f};"
      f" half or more: {sum(x >= 0.5 for x in share)}")
