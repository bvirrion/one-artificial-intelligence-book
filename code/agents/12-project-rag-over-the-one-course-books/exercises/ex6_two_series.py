"""Exercise 6: the terms two series define: the answer without a filter, and with a metadata
filter on the series the reader names."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.rag import Store, definitions, extract, first_hit  # noqa: E402
from project import CHUNKS, DOCS, STORE  # noqa: E402

stores = {}
for c in CHUNKS:
    stores.setdefault(c.meta["domain"], []).append(c)
for domain, chunks in stores.items():
    stores[domain] = Store()
    stores[domain].add(chunks)
cases = [(t, d, q) for t, v in sorted(definitions(DOCS).items())
         if len({d for d, _ in v}) > 1 for d, q in v]
plain = sum(first_hit([extract(STORE, q.question).chunk], q) > 0 for _, _, q in cases)
named = sum(first_hit([extract(stores[d], q.question).chunk], q) > 0 for _, d, q in cases)
print(f"{len({t for t, _, _ in cases})} terms, {len(cases)} definitions")
print(f"a definition cited, no filter: {plain}; with the series named: {named}")
