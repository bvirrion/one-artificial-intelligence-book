from collections import Counter

from lab.corpus import load_documents
from lab.rag import definitions, term_questions

docs = load_documents()  # (domain, chapter, text): every chapter of six One Course series
found = definitions(docs)
once = sum(len(v) == 1 for v in found.values())
series = Counter(len({d for d, _ in v}) for v in found.values() if len(v) > 1)
print(f"{len(found):,} terms with a sentence \"A term is a\", {once:,} of them defined once")
print(f"defined more than once: {len(found) - once}, of which {series[1]} within one series "
      f"and {len(found) - once - series[1]} in two or more")
questions = term_questions(docs)
per = Counter(domain for domain, _ in questions)
print(f"{len(questions)} questions: " + ", ".join(f"{d} {n}" for d, n in sorted(per.items())))
for _, q in questions[::110]:
    print(f"\n{q.question}\n  {q.doc_id}, characters {q.start}-{q.end}\n  {q.answer[:88]}")
