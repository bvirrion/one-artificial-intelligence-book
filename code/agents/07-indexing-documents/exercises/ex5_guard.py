"""Exercise 5: a filter on a key that no chunk has should stop the request, not answer it from
nothing. A guard around Store.search, and the three filters of s06."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.rag import Store, chunk  # noqa: E402
from questions import questions  # noqa: E402


def guarded(store, query, k, mode="lexical", where=None):
    keys = set().union(*(c.meta for c in store.chunks))
    unknown = sorted(set(where or {}) - keys)
    if unknown:
        raise KeyError(f"no chunk has the metadata {unknown}; known: {sorted(keys)}")
    hits = store.search(query, k, mode, where)
    if not hits:
        raise LookupError(f"filter {where} matched no chunk for {query[:40]!r}")
    return hits


docs, items = questions()
store = Store()
for domain, doc_id, text in docs:
    meta = {"domain": domain, "level": doc_id.split("/")[1]}
    store.add(chunk(doc_id, text, 800, boundary="paragraph", meta=meta))
for where in ({"domain": "physics"}, {"subject": "physics"}, {"domain": "phyiscs"}):
    try:
        print(f"{where}: {len(guarded(store, items[0].question, 5, where=where))} chunks")
    except (KeyError, LookupError) as err:
        print(f"{where}: {type(err).__name__}: {err}")
