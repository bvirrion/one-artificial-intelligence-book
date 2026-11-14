"""The project's system and its two suites, for Book 11's harness."""
from lab.corpus import load_documents
from lab.harness import RAW, Grade, Item, Suite, first_line, program, token_f1
from lab.rag import Question, Store, chunk, extract, first_hit, term_questions

DOCS = load_documents()  # (domain, chapter, text): every chapter of six One Course series
QUESTIONS = term_questions(DOCS)
CHUNKS = [c for domain, doc_id, text in DOCS
          for c in chunk(doc_id, text, 800, boundary="paragraph", meta={"domain": domain})]
BY_ID = {c.id: c for c in CHUNKS}
STORE = Store()  # BM25 only: the best single search of chapter 7
STORE.add(CHUNKS)


def retrieve(question: str) -> str:
    """The system's first stage as a model: the ids of the top 5 chunks, one per line."""
    return "\n".join(c.id for c in STORE.search(question, 5, mode="lexical"))


def answer(question: str) -> str:
    """The whole system as a model: a quoted sentence, then the chunk it is cited from."""
    a = extract(STORE, question)
    return f"{a.text}\n[{a.chunk.id}]" if a else "I found nothing on that."


def source(item: Item) -> Question:
    return Question(item.prompt, item.target, *item.meta["source"])


def rank(item, reply):  # scores 1 / the rank of the source's chunk; passed if in the top 5
    r = first_hit([BY_ID[i] for i in reply.split()], source(item))
    return Grade(1 / r if r else 0.0, r > 0, f"rank {r}")


def cites(item, reply):  # the cited chunk holds the source sentence whole
    cited = reply.rsplit("\n", 1)[-1].strip("[]")
    return cited in BY_ID and first_hit([BY_ID[cited]], source(item)) == 1


def suite(name, grader, questions=QUESTIONS):
    items = [Item(f"{name}-{i:03d}", q.question, q.answer,
                  {"domain": domain, "source": (q.doc_id, q.start, q.end)})
             for i, (domain, q) in enumerate(questions)]
    return Suite(name, items, grader, format=RAW)


RETRIEVAL = suite("rag-retrieval", program(rank, "reciprocal rank"))
ANSWERS = suite("rag-answers", first_line(token_f1(0.5)))
CITATIONS = suite("rag-citations", program(cites, "cites the source"))
