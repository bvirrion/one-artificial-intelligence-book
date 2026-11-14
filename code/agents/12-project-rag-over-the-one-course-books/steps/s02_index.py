from collections import Counter

from lab.corpus import load_documents
from lab.rag import Store, chunk, first_hit, term_questions

docs = load_documents()
questions = term_questions(docs)
chunks = [c for domain, doc_id, text in docs
          for c in chunk(doc_id, text, 800, boundary="paragraph", meta={"domain": domain})]
store = Store()  # BM25 only: the best single search of chapter 7
store.add(chunks)
per = Counter(c.meta["domain"] for c in chunks)
print(f"{len(chunks):,} chunks of at most 800 characters, whole paragraphs, "
      f"mean {sum(len(c.text) for c in chunks) / len(chunks):.0f}")
print(", ".join(f"{d} {n:,}" for d, n in sorted(per.items())))
whole = sum(any(first_hit([c], q) for c in chunks if c.doc_id == q.doc_id)
            for _, q in questions)
print(f"source sentences lying whole in one chunk: {whole} of {len(questions)}")
_, q = questions[34]
print(q.question)
for r, c in enumerate(store.search(q.question, 5, mode="lexical"), start=1):
    print(f"{r} {c.id:52} {'<- the source' if first_hit([c], q) else ''}".rstrip())
