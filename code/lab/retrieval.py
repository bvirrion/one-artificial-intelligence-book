"""Vector search, as built in Book 5 ch. 5: embeddings from word vectors, and the three index families.

Every index has build(x) and search(q, k). Vectors are unit length and similarity is the dot product, so search
returns the ids of the k largest dot products, best first. Book 16 calls these for retrieval.
"""
import heapq
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch

from lab.corpus import load_documents
from lab.runcache import cache_dir, cached_run

WORD = re.compile(r"[a-z]+")
VECTOR_STEP = Path(__file__).resolve().parents[1] / "language-models/02-word-vectors/steps/s07_subsample.py"


def load_vectors() -> dict:
    """Book 5 ch. 2's skip-gram vectors: {"vocab", "word", "context", "freq", ...}. Trains them once if not cached."""
    cached_run("lm02-sgns", [sys.executable, str(VECTOR_STEP)], outputs=(".pt",))
    return torch.load(cache_dir() / "lm02-sgns.pt", weights_only=False)


def first_sentence_task() -> tuple[list[str], list[str], list[str]]:
    """Self-labelled retrieval on the base corpus: each first sentence is a query, the rest of its paragraph its answer.

    Paragraphs of 200 to 2000 characters. Returns (queries, answers, domains), in corpus order.
    """
    queries, answers, domains = [], [], []
    for domain, _, text in load_documents("base"):
        for paragraph in text.split("\n\n"):
            if 200 < len(paragraph) < 2000 and ". " in paragraph:
                cut = paragraph.index(". ") + 1
                queries.append(paragraph[:cut])
                answers.append(paragraph[cut + 1 :])
                domains.append(domain)
    return queries, answers, domains


def normalise(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def embed_paragraphs(texts: list[str], vectors: dict, a: float | None = None) -> np.ndarray:
    """Mean of the word vectors of each text, unit length. With a, each word weighs a / (a + its frequency)."""
    index = {w: i for i, w in enumerate(vectors["vocab"])}
    table = np.asarray(vectors["word"], dtype=np.float32)
    weight = np.ones(len(index), dtype=np.float32)
    if a is not None:
        freq = np.asarray(vectors["freq"], dtype=np.float32)
        weight = a / (a + freq / freq.sum())
    out = np.zeros((len(texts), table.shape[1]), dtype=np.float32)
    for i, text in enumerate(texts):
        ids = [index[w] for w in WORD.findall(text.lower()) if w in index]
        if ids:
            out[i] = (table[ids] * weight[ids, None]).sum(axis=0)
    return normalise(out)


def recall_at_k(found: np.ndarray, truth: np.ndarray) -> float:
    """The share of truth's ids, row by row, that appear in the same row of found."""
    truth = np.asarray(truth)
    if truth.ndim == 1:
        truth = truth[:, None]
    hits = sum(len(set(f.tolist()) & set(t.tolist())) for f, t in zip(np.asarray(found), truth, strict=True))
    return hits / truth.size


class ExactIndex:
    """Compare the query with everything: the reference every approximate index is measured against."""

    def build(self, x: np.ndarray) -> "ExactIndex":
        self.x = x
        return self

    def search(self, q: np.ndarray, k: int) -> np.ndarray:
        scores = np.atleast_2d(q) @ self.x.T
        top = np.argpartition(-scores, min(k, scores.shape[1] - 1), axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1)
        return np.take_along_axis(top, order, axis=1)


class LSHIndex:
    """Random-hyperplane hashing: vectors on the same side of every plane share a bucket, in each of several tables."""

    def __init__(self, bits: int = 12, tables: int = 1, seed: int = 0):
        self.bits, self.tables, self.seed = bits, tables, seed

    def _codes(self, x: np.ndarray, planes: np.ndarray) -> np.ndarray:
        return ((np.atleast_2d(x) @ planes.T) > 0) @ (1 << np.arange(self.bits))

    def build(self, x: np.ndarray) -> "LSHIndex":
        rng = np.random.default_rng(self.seed)
        self.x = x
        self.planes = [rng.standard_normal((self.bits, x.shape[1]), dtype=np.float32) for _ in range(self.tables)]
        self.buckets = []
        for planes in self.planes:
            table: dict[int, list[int]] = {}
            for i, code in enumerate(self._codes(x, planes).tolist()):
                table.setdefault(code, []).append(i)
            self.buckets.append(table)
        return self

    def search(self, q: np.ndarray, k: int) -> np.ndarray:
        out = np.full((len(np.atleast_2d(q)), k), -1, dtype=np.int64)
        for r, v in enumerate(np.atleast_2d(q)):
            ids = set()
            for planes, table in zip(self.planes, self.buckets, strict=True):
                ids.update(table.get(int(self._codes(v, planes)[0]), []))
            found = np.fromiter(ids, dtype=np.int64, count=len(ids))
            best = found[np.argsort(-(self.x[found] @ v))[:k]]
            out[r, : len(best)] = best
        return out


class IVFIndex:
    """An inverted file: k-means cells, and a query reads only its nprobe nearest cells."""

    def __init__(self, nlist: int = 100, nprobe: int = 8, seed: int = 0, iters: int = 10):
        self.nlist, self.nprobe, self.seed, self.iters = nlist, nprobe, seed, iters

    def build(self, x: np.ndarray) -> "IVFIndex":
        rng = np.random.default_rng(self.seed)
        self.x = x
        self.centres = x[rng.choice(len(x), self.nlist, replace=False)].copy()
        for _ in range(self.iters):
            cell = np.argmax(x @ self.centres.T, axis=1)
            for c in range(self.nlist):
                if (cell == c).any():
                    self.centres[c] = x[cell == c].mean(axis=0)
            self.centres = normalise(self.centres)
        cell = np.argmax(x @ self.centres.T, axis=1)
        self.lists = [np.flatnonzero(cell == c) for c in range(self.nlist)]
        return self

    def search(self, q: np.ndarray, k: int) -> np.ndarray:
        q = np.atleast_2d(q)
        out = np.full((len(q), k), -1, dtype=np.int64)
        cells = np.argsort(-(q @ self.centres.T), axis=1)[:, : self.nprobe]
        for r, v in enumerate(q):
            ids = np.concatenate([self.lists[c] for c in cells[r]])
            best = ids[np.argsort(-(self.x[ids] @ v))[:k]]
            out[r, : len(best)] = best
        return out


class HNSWIndex:
    """Hierarchical navigable small world graphs: a greedy descent through sparse layers, then a beam search below."""

    def __init__(self, M: int = 16, ef_construction: int = 64, ef_search: int = 32, seed: int = 0):
        self.M, self.ef_construction, self.ef_search, self.seed = M, ef_construction, ef_search, seed

    def _layer_search(self, v: np.ndarray, entry: list[int], ef: int, layer: int) -> list[tuple[float, int]]:
        """Beam search on one layer: returns up to ef (similarity, id) pairs, best first."""
        links, x = self.links[layer], self.x
        seen = set(entry)
        scores = x[entry] @ v
        frontier = [(-float(s), i) for s, i in zip(scores, entry, strict=True)]
        best = [(float(s), i) for s, i in zip(scores, entry, strict=True)]
        heapq.heapify(frontier)
        heapq.heapify(best)
        while frontier:
            score, i = heapq.heappop(frontier)
            if -score < best[0][0] and len(best) >= ef:
                break
            new = [j for j in links.get(i, ()) if j not in seen]
            if not new:
                continue
            seen.update(new)
            for s, j in zip((x[new] @ v).tolist(), new, strict=True):
                if len(best) < ef or s > best[0][0]:
                    heapq.heappush(frontier, (-s, j))
                    heapq.heappush(best, (s, j))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted(best, reverse=True)

    def _select(self, candidates: list[tuple[float, int]], m: int) -> list[int]:
        """Keep a candidate only if it is nearer the new point than to any neighbour kept so far: links spread out."""
        kept: list[int] = []
        for s, j in candidates:
            if len(kept) == m:
                break
            if not kept or (self.x[kept] @ self.x[j]).max() < s:
                kept.append(j)
        return kept

    def build(self, x: np.ndarray) -> "HNSWIndex":
        rng = np.random.default_rng(self.seed)
        self.x = x
        self.links: list[dict[int, list[int]]] = [{}]
        self.entry, self.top = 0, 0
        m_l = 1 / math.log(self.M)
        for i in range(len(x)):
            level = int(-math.log(1 - rng.random()) * m_l)
            while len(self.links) <= level:
                self.links.append({})
            if i == 0:
                self.top = level
                for layer in range(level + 1):
                    self.links[layer][0] = []
                continue
            entry = [self.entry]
            for layer in range(self.top, level, -1):
                entry = [self._layer_search(x[i], entry, 1, layer)[0][1]]
            for layer in range(min(level, self.top), -1, -1):
                found = self._layer_search(x[i], entry, self.ef_construction, layer)
                m_max = 2 * self.M if layer == 0 else self.M
                chosen = self._select(found, self.M)
                self.links[layer][i] = chosen
                for j in chosen:
                    self.links[layer].setdefault(j, []).append(i)
                    if len(self.links[layer][j]) > m_max:
                        scores = x[self.links[layer][j]] @ x[j]
                        order = sorted(zip(scores.tolist(), self.links[layer][j], strict=True), reverse=True)
                        self.links[layer][j] = self._select(order, m_max)
                entry = [j for _, j in found]
            for layer in range(self.top + 1, level + 1):
                self.links[layer][i] = []
            if level > self.top:
                self.top, self.entry = level, i
        return self

    def search(self, q: np.ndarray, k: int) -> np.ndarray:
        q = np.atleast_2d(q)
        out = np.full((len(q), k), -1, dtype=np.int64)
        for r, v in enumerate(q):
            entry = [self.entry]
            for layer in range(self.top, 0, -1):
                entry = [self._layer_search(v, entry, 1, layer)[0][1]]
            best = [j for _, j in self._layer_search(v, entry, max(self.ef_search, k), 0)[:k]]
            out[r, : len(best)] = best
        return out
