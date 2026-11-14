"""The questions of this chapter: Book 5's first-sentence task, set on chunks. The first
sentence of a paragraph is the question, and it is removed from the documents; the answer is
the sentence after it, which a retrieved chunk must hold whole to be of use."""
import random
import re
from typing import NamedTuple

from lab.corpus import load_documents

SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


class Item(NamedTuple):
    question: str
    answer: str
    doc_id: str
    start: int  # the answer is the document's text[start:end]
    end: int


def questions(n=400, seed=0):
    """(documents, items): each document as (domain, doc_id, text), questions removed."""
    docs, found = load_documents(), []
    for k, (_, _, text) in enumerate(docs):
        at = 0
        for para in text.split("\n\n"):
            parts = SENTENCE.split(para)
            if 300 < len(para) < 1500 and len(parts) >= 3 and 40 < len(parts[0]) < 250 \
                    and 60 < len(parts[1]) < 300:
                found.append((k, at, parts[0], parts[1]))
            at += len(para) + 2
    picked = sorted(random.Random(seed).sample(found, n), key=lambda f: (f[0], -f[1]))
    texts = [text for _, _, text in docs]
    for k, at, q, _ in picked:  # within a document, from the end, so offsets stay right
        texts[k] = texts[k][:at] + texts[k][at + len(q) + 1:]
    items = []
    for k, at, q, a in picked:  # the answer moved left by every question removed before it
        start = at - sum(len(p[2]) + 1 for p in picked if p[0] == k and p[1] < at)
        assert texts[k][start:start + len(a)] == a
        items.append(Item(q, a, docs[k][1], start, start + len(a)))
    return [(d, i, t) for (d, i, _), t in zip(docs, texts, strict=True)], items


def whole(chunks, item):
    """Does one of the chunks hold the answer whole?"""
    return any(c.doc_id == item.doc_id and c.start <= item.start and c.end >= item.end
               for c in chunks)


def touched(chunks, item):
    """Does one of the chunks hold any of the answer?"""
    return any(c.doc_id == item.doc_id and c.start < item.end and c.end > item.start
               for c in chunks)
