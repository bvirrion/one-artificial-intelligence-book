"""Chapter 8's questions and first stage: 2,000 questions of chapter 7's kind, chunks of
800 characters cut on paragraphs, and BM25's top 50 for each question. The test questions are
those of the documents Book 5's BASE never trained on, a tenth of each series."""
from functools import cache

from lab.corpus import load_documents
from lab.rag import BM25Index, chunk, first_sentence_questions

DEPTH = 50  # the candidates the first stage hands to the second


@cache
def load():
    unseen = {doc_id for _, doc_id, _ in load_documents(split="val")}
    docs, qs = first_sentence_questions(load_documents(), n=2000, seed=8)
    chunks = [c for _, d, text in docs for c in chunk(d, text, 800, boundary="paragraph")]
    bm25 = BM25Index().build([c.text for c in chunks])
    first = [[i for i, _ in bm25.search(q.question, DEPTH)] for q in qs]
    test = [q.doc_id in unseen for q in qs]
    return qs, chunks, bm25, first, test
