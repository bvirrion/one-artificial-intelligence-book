from lab.rag import Store, chunk
from lab.retrieval import embed_paragraphs, load_vectors
from questions import questions, whole

docs, items = questions()
vectors = load_vectors()  # Book 5's word vectors, for the dense search of section 7.4
store = Store(lambda texts: embed_paragraphs(texts, vectors, a=1e-3))
for domain, doc_id, text in docs:
    meta = {"domain": domain, "level": doc_id.split("/")[1]}  # e.g. physics, grade-10
    store.add(chunk(doc_id, text, 800, boundary="paragraph", meta=meta))
print(f"{len(store)} chunks; the first, {store.chunks[0].id}:\n  {store.chunks[0].meta}")
domain_of = {doc_id: domain for domain, doc_id, _ in docs}
physics = [it for it in items if domain_of[it.doc_id] == "physics"]
for where in (None, {"domain": "physics"}):
    found = [store.search(it.question, 5, "lexical", where) for it in physics]
    ok = sum(whole(f, it) for f, it in zip(found, physics, strict=True)) / len(physics)
    print(f"{len(physics)} physics questions, filter {where}: recall at 5 {ok:.3f}")


def prompt(question, chunks):
    sources = "\n".join(f"[{c.id}] {c.text}" for c in chunks) or "(none)"
    return f"Answer from the sources.\nSources:\n{sources}\nQuestion: {question}"


hits = store.search(physics[0].question, 5, "lexical", where={"subject": "physics"})
print(f"filter {{'subject': 'physics'}}: {len(hits)} chunks")
print(prompt(physics[0].question, hits))
