"""Retrieval for generation, as built in Book 16 ch. 7-12: chunks with their metadata, a BM25
index, reciprocal rank fusion, and a store that can delete. Written with ch. 7; later chapters
only add to it.

A chunk is a span [start, end) of one document's text, with the document's id and metadata.
Indexes are built once over a list of texts and searched with a query; search returns
(position, score) pairs, best first.
"""
import math
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    """Lower-case runs of letters and digits: the terms of the lexical index."""
    return WORD.findall(text.lower())


@dataclass(frozen=True)
class Chunk:
    """A piece of a document: its text is the document's text[start:end]."""
    doc_id: str
    start: int
    end: int
    text: str
    meta: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.doc_id}#{self.start}"


def _windows(start: int, end: int, size: int, step: int) -> list[tuple[int, int]]:
    out = []
    while True:
        out.append((start, min(start + size, end)))
        if start + size >= end:
            return out
        start += step


def chunk(doc_id: str, text: str, size: int, overlap: int = 0,
          boundary: str | None = None, meta: dict | None = None) -> list[Chunk]:
    """Cut text into chunks of at most size characters. boundary None starts a chunk every
    size - overlap characters, wherever that falls; "paragraph" packs whole paragraphs
    (split by a blank line) into chunks of up to size, and windows a longer one."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and below size")
    if boundary is None:
        spans = _windows(0, len(text), size, size - overlap)
    elif boundary == "paragraph":
        spans, cur, at = [], None, 0
        for piece in text.split("\n\n"):
            s, e, at = at, at + len(piece), at + len(piece) + 2
            if not piece.strip():
                continue
            if cur and e - cur[0] <= size:
                cur = (cur[0], e)  # the paragraph fits: extend the open chunk
                continue
            if cur:
                spans.append(cur)
            cur = (s, e) if e - s <= size else None
            if cur is None:
                spans += _windows(s, e, size, size - overlap)
        if cur:
            spans.append(cur)
    else:
        raise ValueError(f"unknown boundary {boundary!r}")
    return [Chunk(doc_id, s, e, text[s:e], dict(meta or {}))
            for s, e in spans if text[s:e].strip()]


class BM25Index:
    """Okapi BM25 over a list of texts: idf log(1 + (N - n + 0.5) / (n + 0.5)), term
    frequency saturated by k1 and normalised by document length with b."""

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b

    def build(self, texts: list[str]) -> "BM25Index":
        postings: dict[str, list[tuple[int, int]]] = {}
        self.length = np.zeros(len(texts), dtype=np.float64)
        for i, text in enumerate(texts):
            terms = words(text)
            self.length[i] = len(terms)
            for term, tf in Counter(terms).items():
                postings.setdefault(term, []).append((i, tf))
        self.postings = {t: (np.array([i for i, _ in p]),
                             np.array([f for _, f in p], dtype=np.float64))
                         for t, p in postings.items()}
        self.n = len(texts)
        self.avg = max(self.length.mean(), 1e-9) if len(texts) else 1.0
        return self

    def idf(self, term: str) -> float:
        n = len(self.postings[term][0]) if term in self.postings else 0
        return math.log(1 + (self.n - n + 0.5) / (n + 0.5))

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float64)
        for term in set(words(query)):
            if term not in self.postings:
                continue
            ids, tf = self.postings[term]
            norm = self.k1 * (1 - self.b + self.b * self.length[ids] / self.avg)
            out[ids] += self.idf(term) * tf * (self.k1 + 1) / (tf + norm)
        return out

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        s = self.scores(query)
        top = np.argsort(-s, kind="stable")[:k]  # stable: ties keep the order of the texts
        return [(int(i), float(s[i])) for i in top if s[i] > 0]


def fuse(rankings: list[list[int]], k: int = 60, top: int | None = None,
         weights: list[float] | None = None) -> list[int]:
    """Reciprocal rank fusion: an item scores the sum over the rankings of w / (k + rank),
    rank from 1 and w the ranking's weight (1 unless given); ties keep first appearance."""
    score: dict[int, float] = {}
    for ranking, w in zip(rankings, weights or [1.0] * len(rankings), strict=True):
        for rank, item in enumerate(ranking, start=1):
            score[item] = score.get(item, 0.0) + w / (k + rank)
    order = sorted(score, key=lambda i: -score[i])
    return order[:top] if top else order


class Store:
    """Chunks with their metadata and vectors, searched by vector, by BM25 or by both fused,
    with an optional filter on metadata; chunks are added and deleted by document.
    embed(texts) -> unit vectors, one row per text; without embed, BM25 only."""

    def __init__(self, embed=None):
        self.embed, self.chunks, self.vectors, self._bm25 = embed, [], None, None

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk]) -> None:
        if self.embed is not None:
            new = self.embed([c.text for c in chunks])
            self.vectors = new if self.vectors is None else np.vstack([self.vectors, new])
        self.chunks += list(chunks)
        self._bm25 = None

    def delete(self, doc_id: str) -> int:
        """Remove every chunk of a document; return how many."""
        keep = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
        gone = len(self.chunks) - len(keep)
        self.chunks = [self.chunks[i] for i in keep]
        if self.vectors is not None:
            self.vectors = self.vectors[keep]
        self._bm25 = None
        return gone

    def _allowed(self, where: dict | None) -> np.ndarray:
        if not where:
            return np.ones(len(self.chunks), dtype=bool)
        return np.array([all(k in c.meta and c.meta[k] == v for k, v in where.items())
                         for c in self.chunks], dtype=bool)

    def search(self, query: str, k: int, mode: str = "dense",
               where: dict | None = None) -> list[Chunk]:
        """The k best chunks for query, among those whose metadata match every key of where.
        A key no chunk has matches nothing: the result is empty, not unfiltered."""
        allowed = self._allowed(where)
        if not allowed.any():
            return []
        rankings, deep = [], max(k, 100)
        if mode in ("dense", "hybrid"):
            s = np.where(allowed, self.vectors @ self.embed([query])[0], -np.inf)
            rankings.append([int(i) for i in np.argsort(-s, kind="stable")
                             if allowed[i]][:deep])
        if mode in ("lexical", "hybrid"):
            if self._bm25 is None:
                self._bm25 = BM25Index().build([c.text for c in self.chunks])
            s = self._bm25.scores(query)
            rankings.append([int(i) for i in np.argsort(-s, kind="stable")
                             if allowed[i] and s[i] > 0][:deep])
        if not rankings:
            raise ValueError(f"unknown mode {mode!r}")
        order = rankings[0] if len(rankings) == 1 else fuse(rankings)
        return [self.chunks[i] for i in order[:k]]


# Questions for retrieval evals: chapter 7's questions.py, moved here unchanged in ch. 8.

SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


class Question(NamedTuple):
    question: str
    answer: str
    doc_id: str
    start: int  # the answer is the document's text[start:end]
    end: int


def first_sentence_questions(docs, n: int = 400, seed: int = 0):
    """(documents, questions) from documents as (domain, doc_id, text): n prose paragraphs
    drawn with a seed; each paragraph's first sentence is the question, removed from its
    document, and the sentence after it is the answer, which stays."""
    found = []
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
    out = []
    for k, at, q, a in picked:  # the answer moved left by every question removed before it
        start = at - sum(len(p[2]) + 1 for p in picked if p[0] == k and p[1] < at)
        assert texts[k][start:start + len(a)] == a
        out.append(Question(q, a, docs[k][1], start, start + len(a)))
    return [(d, i, t) for (d, i, _), t in zip(docs, texts, strict=True)], out


def holds(chunk: Chunk, q: Question) -> bool:
    """Does the chunk hold the question's answer whole?"""
    return chunk.doc_id == q.doc_id and chunk.start <= q.start and chunk.end >= q.end


def first_hit(chunks: list[Chunk], q: Question) -> int:
    """The rank, from 1, of the first chunk that holds the answer whole; 0 if none does."""
    return next((r for r, c in enumerate(chunks, start=1) if holds(c, q)), 0)


# Questions with known sources, and an extractive answerer: chapter 12's project.

DEFINES = re.compile(r"(?:A|An) ([a-z][a-z-]*(?: [a-z][a-z-]*){0,2}) (?:\([^)]*\) )?is an? ")


def definitions(docs) -> dict[str, list[tuple[str, Question]]]:
    """Every sentence of documents (domain, doc_id, text) that opens "A term is a" or "An term
    is an", shorter than 300 characters: term -> [(domain, the question it answers)]."""
    found: dict[str, list[tuple[str, Question]]] = {}
    for domain, doc_id, text in docs:
        at = 0
        for para in text.split("\n\n"):
            for s in SENTENCE.split(para):
                m = DEFINES.match(s)
                if m and len(s) < 300:
                    term, start = m.group(1), at + para.find(s)
                    q = Question(f"What is {m.group(0).split()[0].lower()} {term}?", s,
                                 doc_id, start, start + len(s))
                    found.setdefault(term, []).append((domain, q))
            at += len(para) + 2
    return found


def term_questions(docs, per_domain: int = 60, seed: int = 0) -> list[tuple[str, Question]]:
    """Up to per_domain terms of each domain that the documents define exactly once, drawn
    with a seed: (domain, "What is a term?" with its defining sentence as the answer)."""
    once = sorted(v[0] for v in definitions(docs).values() if len(v) == 1)
    rng, out = random.Random(seed), []
    for domain in sorted({d for d, _ in once}):
        mine = [x for x in once if x[0] == domain]
        out += rng.sample(mine, min(per_domain, len(mine)))
    return out


class Answer(NamedTuple):
    text: str        # a sentence of the chunk, quoted whole
    chunk: Chunk     # the chunk it is cited from
    coverage: float  # the share of the query's idf weight the sentence holds


def extract(store: Store, query: str, k: int = 5) -> Answer | None:
    """The sentence of BM25's top k chunks that holds the most of the query's idf weight, the
    first one on a tie; None if no chunk shares a word with the query."""
    chunks = store.search(query, k, mode="lexical")
    if not chunks:
        return None
    idf = {w: store._bm25.idf(w) for w in set(words(query))}
    best = None
    for c in chunks:
        for s in (s for para in c.text.split("\n\n") for s in SENTENCE.split(para)):
            got = sum(v for w, v in idf.items() if w in set(words(s)))
            if best is None or got > best.coverage:
                best = Answer(s, c, got)
    return best._replace(coverage=best.coverage / sum(idf.values()))
